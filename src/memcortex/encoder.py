"""Sparse random and 2D patch-projected k-WTA SDR encoder accelerated by Numba."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import prange
from numpy.typing import ArrayLike, NDArray

from memcortex._numba import njit
from memcortex.config import Config


@dataclass(frozen=True, slots=True)
class EncodedSDR:
    """Sparse Distributed Representation output produced by :class:`KWTASparseEncoder`.

    Attributes:
        active_indices: Sorted winning neuron indices per sample, shape ``(B, k_active)``.
        active_values: Normalized spike amplitudes per sample, shape ``(B, k_active)``.
        packed_bits: Bit-packed active masks in ``uint64`` words, shape ``(B, n_words)``.
        n_neurons: Total SDR dimensionality.
        k_active: Exact number of active neurons per sample.
    """

    active_indices: NDArray[np.int32]
    active_values: NDArray[np.float32]
    packed_bits: NDArray[np.uint64]
    n_neurons: int
    k_active: int

    @property
    def batch_size(self) -> int:
        """Number of encoded samples in this batch."""
        return int(self.active_indices.shape[0])

    @property
    def active_fraction(self) -> float:
        """Exact fraction of active neurons per sample."""
        return float(self.k_active) / float(self.n_neurons)

    @property
    def sparsity(self) -> float:
        """Fraction of silent (zero) neurons per sample."""
        return 1.0 - self.active_fraction

    def to_dense(self, *, binary: bool = False) -> NDArray[np.float32]:
        """Materialize a dense ``(B, n_neurons)`` spike tensor for inspection or testing."""
        out = np.zeros((self.batch_size, self.n_neurons), dtype=np.float32)
        rows = np.arange(self.batch_size, dtype=np.intp)[:, None]
        if binary:
            out[rows, self.active_indices] = np.float32(1.0)
        else:
            out[rows, self.active_indices] = self.active_values
        return out


@njit(cache=True)
def _topk_minheap_with_vals(
    scores: NDArray[np.float32],
    k: int,
    out_idx: NDArray[np.int32],
    out_val: NDArray[np.float32],
) -> None:
    """Select exact top-k entries via an L1-resident min-heap, sorted ascending by index."""
    n_neurons = scores.shape[0]
    h_val = np.empty(k, dtype=np.float32)
    h_idx = np.empty(k, dtype=np.int32)
    for i in range(k):
        h_val[i] = scores[i]
        h_idx[i] = i

    for start in range(k // 2 - 1, -1, -1):
        pos = start
        val = h_val[pos]
        idx = h_idx[pos]
        while True:
            left = (pos << 1) + 1
            if left >= k:
                break
            right = left + 1
            best = left
            if right < k and h_val[right] < h_val[left]:
                best = right
            if h_val[best] < val:
                h_val[pos] = h_val[best]
                h_idx[pos] = h_idx[best]
                pos = best
            else:
                break
        h_val[pos] = val
        h_idx[pos] = idx

    for j in range(k, n_neurons):
        s = scores[j]
        if s > h_val[0]:
            pos = 0
            while True:
                left = (pos << 1) + 1
                if left >= k:
                    break
                right = left + 1
                best = left
                if right < k and h_val[right] < h_val[left]:
                    best = right
                if h_val[best] < s:
                    h_val[pos] = h_val[best]
                    h_idx[pos] = h_idx[best]
                    pos = best
                else:
                    break
            h_val[pos] = s
            h_idx[pos] = j

    for i in range(k):
        out_idx[i] = h_idx[i]
        out_val[i] = h_val[i]
    for i in range(1, k):
        key_i = out_idx[i]
        key_v = out_val[i]
        p = i - 1
        while p >= 0 and out_idx[p] > key_i:
            out_idx[p + 1] = out_idx[p]
            out_val[p + 1] = out_val[p]
            p -= 1
        out_idx[p + 1] = key_i
        out_val[p + 1] = key_v


@njit(parallel=True, cache=True)
def _encode_batch_njit(
    x: NDArray[np.float32],
    indptr: NDArray[np.int32],
    indices: NDArray[Any],
    weights: NDArray[np.float32],
    k_active: int,
    n_words: int,
    eps_norm: float,
    graded: bool,
) -> tuple[NDArray[np.int32], NDArray[np.float32], NDArray[np.uint64]]:
    """Compute contrast-normalized sparse CSR projections and exact k-WTA SDRs."""
    batch_size = x.shape[0]
    input_dim = x.shape[1]
    n_neurons = indptr.shape[0] - 1
    active_idx = np.empty((batch_size, k_active), dtype=np.int32)
    active_val = np.empty((batch_size, k_active), dtype=np.float32)
    packed = np.zeros((batch_size, n_words), dtype=np.uint64)
    eps_f = np.float32(eps_norm)

    for b in prange(batch_size):
        scores = np.empty(n_neurons, dtype=np.float32)
        x_normed = np.empty(input_dim, dtype=np.float32)
        row_top = np.empty(k_active, dtype=np.int32)
        row_val = np.empty(k_active, dtype=np.float32)

        s_norm = np.float32(0.0)
        for d in range(input_dim):
            v = x[b, d]
            s_norm += v * v
        inv_norm = (
            np.float32(1.0 / np.sqrt(s_norm)) if s_norm > np.float32(1e-12) else np.float32(0.0)
        )
        for d in range(input_dim):
            x_normed[d] = x[b, d] * inv_norm

        for j in range(n_neurons):
            start = indptr[j]
            end = indptr[j + 1]
            dot = np.float32(0.0)
            energy = np.float32(0.0)
            for p in range(start, end):
                xv = x_normed[indices[p]]
                dot += weights[p] * xv
                energy += xv * xv
            scores[j] = dot / np.sqrt(energy + eps_f) - np.float32(1e-10) * np.float32(j)

        _topk_minheap_with_vals(scores, k_active, row_top, row_val)

        if graded:
            sq = np.float32(0.0)
            for t in range(k_active):
                rv = row_val[t]
                rv = rv if rv > np.float32(0.0) else np.float32(0.0)
                row_val[t] = rv
                sq += rv * rv
            if sq > np.float32(1e-12):
                inv_sq = np.float32(1.0 / np.sqrt(sq))
                for t in range(k_active):
                    row_val[t] *= inv_sq
            else:
                uni = np.float32(1.0 / np.sqrt(float(k_active)))
                for t in range(k_active):
                    row_val[t] = uni
        else:
            uni = np.float32(1.0 / np.sqrt(float(k_active)))
            for t in range(k_active):
                row_val[t] = uni

        for t in range(k_active):
            idx = row_top[t]
            active_idx[b, t] = idx
            active_val[b, t] = row_val[t]
            w_idx = idx >> 6
            bit = np.uint64(1) << np.uint64(idx & 63)
            packed[b, w_idx] |= bit

    return active_idx, active_val, packed


def _zero_mean_unit_filter(
    weights: NDArray[np.float32],
    rng: np.random.Generator,
) -> NDArray[np.float32]:
    """Center filter weights to zero mean and unit L2 norm."""
    filt = np.asarray(weights, dtype=np.float32)
    filt = np.asarray(filt - np.float32(filt.mean()), dtype=np.float32)
    norm = float(np.linalg.norm(filt))
    if norm < 1e-8:
        filt = np.asarray(rng.standard_normal(weights.shape[0]), dtype=np.float32)
        filt = np.asarray(filt - np.float32(filt.mean()), dtype=np.float32)
        norm = max(float(np.linalg.norm(filt)), 1e-8)
    return np.asarray(filt / np.float32(norm), dtype=np.float32)


def _sample_local_patch_filter(
    height: int,
    width: int,
    patch_size: int,
    use_gabor: bool,
    rng: np.random.Generator,
    idx_dtype: type[np.int16] | type[np.int32],
) -> tuple[NDArray[Any], NDArray[np.float32]]:
    """Build a single localized 2D receptive field (oriented Gabor or random patch)."""
    half = patch_size // 2
    if rng.random() < 0.88 and height > 6 and width > 6:
        cy = int(rng.integers(2, height - 2))
        cx = int(rng.integers(2, width - 2))
    else:
        cy = int(rng.integers(0, height))
        cx = int(rng.integers(0, width))

    coords: list[int] = []
    local_dy: list[int] = []
    local_dx: list[int] = []
    for dy in range(-half, half + 1):
        rr = cy + dy
        if 0 <= rr < height:
            for dx in range(-half, half + 1):
                cc = cx + dx
                if 0 <= cc < width:
                    coords.append(rr * width + cc)
                    local_dy.append(dy)
                    local_dx.append(dx)

    c_arr = np.asarray(coords, dtype=idx_dtype)
    if use_gabor and c_arr.size >= 4:
        dy_arr = np.asarray(local_dy, dtype=np.float32)
        dx_arr = np.asarray(local_dx, dtype=np.float32)
        theta = float(rng.uniform(0.0, np.pi))
        freq = float(rng.uniform(0.6, 1.4))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        sigma = max(1.0, float(patch_size) * 0.35)
        rot_x = dx_arr * np.cos(theta) + dy_arr * np.sin(theta)
        env = np.exp(-(dx_arr * dx_arr + dy_arr * dy_arr) / (2.0 * sigma * sigma))
        raw = (env * np.cos(freq * rot_x + phase)).astype(np.float32)
    else:
        raw = rng.standard_normal(c_arr.size).astype(np.float32)

    return c_arr, _zero_mean_unit_filter(raw, rng)


def _sample_global_filter(
    input_dim: int,
    fan_in: int,
    rng: np.random.Generator,
    idx_dtype: type[np.int16] | type[np.int32],
) -> tuple[NDArray[Any], NDArray[np.float32]]:
    """Build a global sparse random projection receptive field."""
    k_conn = min(fan_in, input_dim)
    cols = rng.choice(input_dim, size=k_conn, replace=False).astype(idx_dtype)
    cols.sort()
    raw = rng.standard_normal(k_conn).astype(np.float32)
    return cols, _zero_mean_unit_filter(raw, rng)


def _build_sparse_csr_bank(
    config: Config,
) -> tuple[NDArray[np.int32], NDArray[Any], NDArray[np.float32]]:
    """Construct deterministic CSR receptive fields sized for low resident memory."""
    rng = np.random.default_rng(config.seed)
    idx_dtype: type[np.int16] | type[np.int32] = (
        np.int16 if config.input_dim <= 32_767 else np.int32
    )

    n_global = (
        round(config.sdr_dim * config.global_fraction)
        if config.spatial_shape is not None
        else config.sdr_dim
    )
    n_local = config.sdr_dim - n_global
    n_gabor = round(n_local * config.gabor_fraction)

    indptr = np.zeros(config.sdr_dim + 1, dtype=np.int32)
    idx_chunks: list[NDArray[Any]] = []
    weight_chunks: list[NDArray[np.float32]] = []

    if config.spatial_shape is not None and n_local > 0:
        height, width = config.spatial_shape
        for j in range(n_local):
            ps = int(config.patch_sizes[j % len(config.patch_sizes)])
            cols, filt = _sample_local_patch_filter(
                height=height,
                width=width,
                patch_size=ps,
                use_gabor=(j < n_gabor),
                rng=rng,
                idx_dtype=idx_dtype,
            )
            idx_chunks.append(cols)
            weight_chunks.append(filt)
            indptr[j + 1] = indptr[j] + cols.size

    for j in range(n_local, config.sdr_dim):
        cols, filt = _sample_global_filter(
            input_dim=config.input_dim,
            fan_in=config.fan_in,
            rng=rng,
            idx_dtype=idx_dtype,
        )
        idx_chunks.append(cols)
        weight_chunks.append(filt)
        indptr[j + 1] = indptr[j] + cols.size

    indices = np.concatenate(idx_chunks).astype(idx_dtype, copy=False)
    weights = np.concatenate(weight_chunks).astype(np.float32, copy=False)
    return indptr, indices, weights


def validate_feature_batch(x: ArrayLike, input_dim: int) -> NDArray[np.float32]:
    """Validate and coerce 1D/2D numeric inputs while rejecting NaN and Inf."""
    arr = np.asarray(x)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number) or np.issubdtype(
        arr.dtype, np.complexfloating
    ):
        raise ValueError(f"Expected real numeric input array, got dtype {arr.dtype!r}")
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    elif arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D input array, got {arr.ndim}D shape {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError("Input batch must contain at least one sample")
    if arr.shape[1] != input_dim:
        raise ValueError(f"Expected input feature dim {input_dim}, got {arr.shape[1]}")

    arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(arr_f32)):
        raise ValueError("Input contains NaN or Inf values")
    return arr_f32


class KWTASparseEncoder:
    """Stateless sparse random/2D-patch k-WTA SDR encoder accelerated by Numba."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.n_words = config.sdr_dim // 64
        self.indptr, self.indices, self.weights = _build_sparse_csr_bank(config)

    def encode(self, x: ArrayLike) -> EncodedSDR:
        """Encode 1D or 2D inputs into exact ``k_active`` sparse representations.

        This method is strictly stateless and safe for concurrent/evaluation calls.
        """
        x_f32 = validate_feature_batch(x, self.config.input_dim)
        active_idx, active_val, packed = _encode_batch_njit(
            x_f32,
            self.indptr,
            self.indices,
            self.weights,
            self.config.k_active,
            self.n_words,
            self.config.eps_norm,
            self.config.graded_sdr,
        )
        return EncodedSDR(
            active_indices=active_idx,
            active_values=active_val,
            packed_bits=packed,
            n_neurons=self.config.sdr_dim,
            k_active=self.config.k_active,
        )

    def encode_dense(self, x: ArrayLike, *, binary: bool = False) -> NDArray[np.float32]:
        """Encode inputs directly into a dense ``(B, sdr_dim)`` matrix."""
        return self.encode(x).to_dense(binary=binary)

    def synaptic_ops_per_sample(self) -> int:
        """Number of active CSR projection multiply-accumulate operations per input."""
        return int(self.indices.size)

    def resident_bytes(self) -> dict[str, int]:
        """Exact ``.nbytes`` breakdown of all NumPy arrays owned by the encoder."""
        indptr_b = int(self.indptr.nbytes)
        indices_b = int(self.indices.nbytes)
        weights_b = int(self.weights.nbytes)
        return {
            "indptr": indptr_b,
            "indices": indices_b,
            "weights": weights_b,
            "total_bytes": indptr_b + indices_b + weights_b,
        }
