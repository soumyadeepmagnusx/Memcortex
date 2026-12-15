"""Unit tests for the Numba-accelerated k-WTA SDR encoder."""

from __future__ import annotations

import numpy as np
import pytest

from memcortex.config import Config
from memcortex.encoder import (
    KWTASparseEncoder,
    _encode_batch_njit,
    _topk_minheap_with_vals,
    _zero_mean_unit_filter,
)


def _popcount_rows(packed: np.ndarray) -> np.ndarray:
    counts = np.zeros(packed.shape[0], dtype=np.int64)
    for r in range(packed.shape[0]):
        total = 0
        for w in range(packed.shape[1]):
            total += int(packed[r, w]).bit_count()
        counts[r] = total
    return counts


@pytest.mark.parametrize(
    "cfg",
    [
        Config.vision_28x28(seed=42),
        Config.streaming(input_dim=64, n_classes=4, seed=42),
        Config.lightweight(seed=42),
    ],
)
def test_exact_kwta_sparsity_and_bitpacking(cfg: Config) -> None:
    """Encoder must activate exactly k_active unique neurons (~1-2%) on all finite inputs."""
    encoder = KWTASparseEncoder(cfg)
    rng = np.random.default_rng(7)
    x = rng.uniform(0.0, 1.0, size=(12, cfg.input_dim)).astype(np.float32)
    # Include edge-case zero and constant vectors
    x[0] = 0.0
    x[1] = 1.0

    encoded = encoder.encode(x)
    assert encoded.active_indices.shape == (12, cfg.k_active)
    assert encoded.active_values.shape == (12, cfg.k_active)
    assert encoded.packed_bits.shape == (12, cfg.sdr_dim // 64)
    assert 0.01 <= encoded.active_fraction <= 0.025
    assert np.isclose(encoded.sparsity, 1.0 - cfg.k_active / cfg.sdr_dim)

    # Every row has exact unique ascending indices and exact bit-packed popcount
    for row in encoded.active_indices:
        assert np.all(row >= 0) and np.all(row < cfg.sdr_dim)
        assert np.all(np.diff(row) > 0)
    assert np.all(_popcount_rows(encoded.packed_bits) == cfg.k_active)

    dense_bin = encoded.to_dense(binary=True)
    assert dense_bin.shape == (12, cfg.sdr_dim)
    assert np.all(dense_bin.sum(axis=1) == cfg.k_active)

    dense_graded = encoder.encode_dense(x, binary=False)
    assert np.all((dense_graded != 0.0).sum(axis=1) == cfg.k_active)


def test_encoder_1d_determinism_and_statelessness() -> None:
    """Single 1D inputs must encode deterministically with zero internal mutation."""
    cfg = Config.vision_28x28(seed=99)
    encoder = KWTASparseEncoder(cfg)
    x = np.linspace(0.0, 1.0, cfg.input_dim, dtype=np.float32)

    indptr_before = encoder.indptr.tobytes()
    indices_before = encoder.indices.tobytes()
    weights_before = encoder.weights.tobytes()

    first = encoder.encode(x)
    second = encoder.encode(x)

    assert np.array_equal(first.active_indices, second.active_indices)
    assert np.allclose(first.active_values, second.active_values)
    assert np.array_equal(first.packed_bits, second.packed_bits)
    assert encoder.indptr.tobytes() == indptr_before
    assert encoder.indices.tobytes() == indices_before
    assert encoder.weights.tobytes() == weights_before


def test_encoder_rejects_nan_inf_and_bad_shapes() -> None:
    """Encoder must strictly reject NaN, Inf, non-numeric, empty, and wrong-shape inputs."""
    cfg = Config.vision_28x28()
    encoder = KWTASparseEncoder(cfg)

    valid = np.ones((3, cfg.input_dim), dtype=np.float32)
    with_nan = valid.copy()
    with_nan[1, 10] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        encoder.encode(with_nan)

    with_inf = valid.copy()
    with_inf[2, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or Inf"):
        encoder.encode(with_inf)

    with_neginf = np.full(cfg.input_dim, -np.inf, dtype=np.float32)
    with pytest.raises(ValueError, match="NaN or Inf"):
        encoder.encode(with_neginf)

    with pytest.raises(ValueError, match="feature dim"):
        encoder.encode(np.zeros((2, cfg.input_dim - 1), dtype=np.float32))

    with pytest.raises(ValueError, match="at least one sample"):
        encoder.encode(np.zeros((0, cfg.input_dim), dtype=np.float32))

    with pytest.raises(ValueError, match="1D or 2D"):
        encoder.encode(np.zeros((2, 28, 28), dtype=np.float32))

    with pytest.raises(ValueError, match="real numeric"):
        encoder.encode(np.zeros((2, cfg.input_dim), dtype=bool))


def test_encoder_large_input_dim_int32_indices() -> None:
    """Dimensions > 32767 must switch CSR indices to int32 and compile cleanly."""
    cfg = Config(
        input_dim=40_000,
        n_classes=4,
        sdr_dim=128,
        k_active=2,
        spatial_shape=None,
        global_fraction=1.0,
        fan_in=16,
        episodic_capacity=32,
        episodic_max_bytes=8_192,
    )
    encoder = KWTASparseEncoder(cfg)
    assert encoder.indices.dtype == np.int32
    x = np.ones((2, 40_000), dtype=np.float32)
    encoded = encoder.encode(x)
    assert encoded.active_indices.shape == (2, 2)


def test_encoder_numba_python_parity_and_degenerate_filter() -> None:
    """Pure-Python Numba fallbacks and degenerate filter normalization must match exactly."""
    rng = np.random.default_rng(123)
    scores = rng.standard_normal(128).astype(np.float32)
    jit_idx = np.empty(8, dtype=np.int32)
    jit_val = np.empty(8, dtype=np.float32)
    py_idx = np.empty(8, dtype=np.int32)
    py_val = np.empty(8, dtype=np.float32)

    _topk_minheap_with_vals(scores, 8, jit_idx, jit_val)
    _topk_minheap_with_vals.py_func(scores, 8, py_idx, py_val)
    assert np.array_equal(jit_idx, py_idx)
    assert np.allclose(jit_val, py_val, atol=1e-6)

    cfg_graded = Config.streaming(input_dim=32, n_classes=4, seed=42)
    cfg_binary = Config.streaming(input_dim=32, n_classes=4, seed=42, graded_sdr=False)
    for cfg in (cfg_graded, cfg_binary):
        enc = KWTASparseEncoder(cfg)
        x = rng.uniform(-1.0, 1.0, size=(4, 32)).astype(np.float32)
        x[0] = 0.0  # trigger zero-energy fallback path
        jit_out = enc.encode(x)
        py_ai, py_av, py_pb = _encode_batch_njit.py_func(
            x,
            enc.indptr,
            enc.indices,
            enc.weights,
            cfg.k_active,
            enc.n_words,
            cfg.eps_norm,
            cfg.graded_sdr,
        )
        assert np.array_equal(jit_out.active_indices, py_ai)
        assert np.allclose(jit_out.active_values, py_av, atol=1e-6)
        assert np.array_equal(jit_out.packed_bits, py_pb)

    constant_filt = np.ones(16, dtype=np.float32)
    normalized = _zero_mean_unit_filter(constant_filt, rng)
    assert abs(float(normalized.mean())) < 1e-6
    assert np.isclose(float(np.linalg.norm(normalized)), 1.0, atol=1e-5)
