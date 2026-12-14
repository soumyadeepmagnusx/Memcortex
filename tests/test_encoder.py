"""Unit tests for the Numba-accelerated k-WTA SDR encoder."""

from __future__ import annotations

import numpy as np
import pytest

from memcortex.config import Config
from memcortex.encoder import KWTASparseEncoder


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
