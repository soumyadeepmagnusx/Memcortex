"""Unit tests for <= 64 KiB episodic memory, balanced replay, and metaplastic plasticity."""

from __future__ import annotations

import numpy as np

from memcortex.config import EPISODIC_HARD_LIMIT_BYTES, Config
from memcortex.memory import EpisodicMemoryStore
from memcortex.plasticity import MetaplasticConsolidator


def _make_random_sdrs(
    rng: np.random.Generator,
    n_samples: int,
    sdr_dim: int,
    k_active: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate distinct k-sparse index rows and their uint64 bit-packed matrices."""
    n_words = sdr_dim // 64
    idx = np.empty((n_samples, k_active), dtype=np.int32)
    packed = np.zeros((n_samples, n_words), dtype=np.uint64)
    for i in range(n_samples):
        chosen = rng.choice(sdr_dim, size=k_active, replace=False).astype(np.int32)
        chosen.sort()
        idx[i] = chosen
        for col in chosen:
            c = int(col)
            packed[i, c >> 6] |= np.uint64(1) << np.uint64(c & 63)
    return idx, packed


def test_episodic_hard_cap_and_class_balance_under_heavy_overflow() -> None:
    """Heavy multi-task overflow must keep store <= 65,536 B and classes balanced."""
    cfg = Config.vision_28x28(seed=42)
    store = EpisodicMemoryStore(cfg)
    rng = np.random.default_rng(123)

    seen_mask = np.zeros(cfg.n_classes, dtype=np.uint8)
    class_seen_total = np.zeros(cfg.n_classes, dtype=np.int64)

    # Stream 5 sequential tasks with heavy sample counts (5,000 patterns total >> 240 slots)
    for task_id in range(5):
        c0, c1 = 2 * task_id, 2 * task_id + 1
        idx0, p0 = _make_random_sdrs(rng, 500, cfg.sdr_dim, cfg.k_active)
        idx1, p1 = _make_random_sdrs(rng, 500, cfg.sdr_dim, cfg.k_active)
        batch_idx = np.vstack([idx0, idx1])
        batch_packed = np.vstack([p0, p1])
        batch_y = np.concatenate(
            [np.full(500, c0, dtype=np.int64), np.full(500, c1, dtype=np.int64)]
        )
        store.write_batch(batch_idx, batch_packed, batch_y, seen_mask, class_seen_total, rng)

        summary = store.summary()
        assert summary["bytes_used"] <= EPISODIC_HARD_LIMIT_BYTES
        assert summary["bytes_used"] == store.nbytes()
        assert summary["occupied"] <= cfg.episodic_capacity

    final_summary = store.summary()
    assert final_summary["bytes_used"] <= 65_536
    assert final_summary["occupied"] == cfg.episodic_capacity
    assert final_summary["evictions"] > 0

    counts = final_summary["per_class_counts"]
    assert len(counts) == cfg.n_classes
    expected_per_class = cfg.episodic_capacity // cfg.n_classes
    for c in range(cfg.n_classes):
        assert counts[c] == expected_per_class


def test_surprise_gated_consolidation_merges_redundant_patterns() -> None:
    """Repeating near-identical SDRs must merge into existing slots without overflow."""
    cfg = Config.lightweight(input_dim=64, n_classes=4, seed=7)
    store = EpisodicMemoryStore(cfg)
    rng = np.random.default_rng(7)
    seen_mask = np.zeros(4, dtype=np.uint8)
    class_seen_total = np.zeros(4, dtype=np.int64)

    base_idx, base_packed = _make_random_sdrs(rng, 1, cfg.sdr_dim, cfg.k_active)
    rep_idx = np.repeat(base_idx, 50, axis=0)
    rep_packed = np.repeat(base_packed, 50, axis=0)
    rep_y = np.zeros(50, dtype=np.int64)

    store.write_batch(rep_idx, rep_packed, rep_y, seen_mask, class_seen_total, rng)
    summary = store.summary()
    assert summary["occupied"] == 1
    assert summary["merges_consolidated"] >= 49
    assert summary["evictions"] == 0
    assert summary["per_class_counts"] == {0: 1}


def test_stratified_class_balanced_replay_sampling() -> None:
    """Replay sampling must yield strictly even class counts regardless of input skew."""
    cfg = Config.vision_28x28(seed=99)
    store = EpisodicMemoryStore(cfg)
    rng = np.random.default_rng(99)
    seen_mask = np.zeros(cfg.n_classes, dtype=np.uint8)
    class_seen_total = np.zeros(cfg.n_classes, dtype=np.int64)

    # Skewed insertion: 400 samples for classes 0-1, 15 samples for classes 8-9
    for cls, count in [(0, 400), (1, 400), (8, 15), (9, 15)]:
        idx, packed = _make_random_sdrs(rng, count, cfg.sdr_dim, cfg.k_active)
        y = np.full(count, cls, dtype=np.int64)
        store.write_batch(idx, packed, y, seen_mask, class_seen_total, rng)

    replayed = store.sample_replay(80, rng, noise_bits=2)
    assert replayed is not None
    rep_idx, rep_val, rep_y = replayed
    assert rep_idx.shape == (80, cfg.k_active)
    assert rep_val.shape == (80, cfg.k_active)
    # Every active replay row retains unit L2 norm even with bit dropout noise
    assert np.allclose(np.linalg.norm(rep_val, axis=1), 1.0, atol=1e-5)

    unique_cls, cls_counts = np.unique(rep_y, return_counts=True)
    assert set(unique_cls.tolist()) == {0, 1, 8, 9}
    assert np.all(cls_counts == 20)

    # Filtered replay excluding current classes must also be stratified
    old_only = store.sample_replay(40, rng, only_classes={0, 1})
    assert old_only is not None
    _, _, old_y = old_only
    u_old, c_old = np.unique(old_y, return_counts=True)
    assert set(u_old.tolist()) == {0, 1}
    assert np.all(c_old == 20)


def test_metaplasticity_protects_consolidated_synapses() -> None:
    """Metaplastic importance omega must dampen weight drift on consolidated synapses."""
    rng = np.random.default_rng(11)
    idx_a, _ = _make_random_sdrs(rng, 20, 128, 8)
    val_a = np.full((20, 8), np.float32(1.0 / np.sqrt(8.0)), dtype=np.float32)
    y_a = np.zeros(20, dtype=np.int64)

    # Conflicting update sharing active features but targeting class 1
    y_conflict = np.ones(20, dtype=np.int64)

    cfg_shielded = Config(
        input_dim=64,
        n_classes=2,
        sdr_dim=128,
        k_active=8,
        spatial_shape=None,
        global_fraction=1.0,
        episodic_capacity=32,
        metaplasticity_strength=2.5,
        neuromod_gain=0.3,
    )
    cfg_unshielded = Config(
        input_dim=64,
        n_classes=2,
        sdr_dim=128,
        k_active=8,
        spatial_shape=None,
        global_fraction=1.0,
        episodic_capacity=32,
        metaplasticity_strength=0.0,
        neuromod_gain=0.3,
    )

    p_shielded = MetaplasticConsolidator(cfg_shielded)
    p_unshielded = MetaplasticConsolidator(cfg_unshielded)
    p_shielded.seen_mask[:] = 1
    p_unshielded.seen_mask[:] = 1

    for _ in range(10):
        p_shielded.step(idx_a, val_a, y_a, lr=0.4)
        p_unshielded.step(idx_a, val_a, y_a, lr=0.4)

    p_shielded.consolidate_task(idx_a, y_a, {0})
    p_unshielded.consolidate_task(idx_a, y_a, {0})
    assert float(p_shielded.omega[:, 0].max()) > 0.5
    w0_before_shielded = p_shielded.w_slow[:, 0].copy()
    w0_before_unshielded = p_unshielded.w_slow[:, 0].copy()

    for _ in range(10):
        p_shielded.step(idx_a, val_a, y_conflict, lr=0.4)
        p_unshielded.step(idx_a, val_a, y_conflict, lr=0.4)

    drift_shielded = float(np.linalg.norm(p_shielded.w_slow[:, 0] - w0_before_shielded))
    drift_unshielded = float(np.linalg.norm(p_unshielded.w_slow[:, 0] - w0_before_unshielded))
    assert drift_shielded < drift_unshielded * 0.6
