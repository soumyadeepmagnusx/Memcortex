"""Unit tests for <= 64 KiB episodic memory, balanced replay, and metaplastic plasticity."""

from __future__ import annotations

import numpy as np
import pytest

from memcortex._math import masked_softmax
from memcortex.config import EPISODIC_HARD_LIMIT_BYTES, Config
from memcortex.memory import (
    EpisodicMemoryStore,
    episodic_similarity_batch,
    find_best_match_in_slots,
    popcount64,
    unpack_packed_sdr_batch,
)
from memcortex.plasticity import (
    MetaplasticConsolidator,
    slow_logits_njit,
    three_factor_plasticity_step_njit,
)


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


def test_memory_and_plasticity_numba_python_parity() -> None:
    """Compiled Numba memory and plasticity kernels must match their .py_func behavior."""
    rng = np.random.default_rng(77)
    words = [
        np.uint64(0),
        np.uint64(1),
        np.uint64(0xF0F0F0F0F0F0F0F0),
        np.uint64(0xFFFFFFFFFFFFFFFF),
    ]
    with np.errstate(over="ignore"):
        for w in words:
            assert popcount64(w) == popcount64.py_func(w) == int(w).bit_count()

    idx_q, pack_q = _make_random_sdrs(rng, 4, 128, 8)
    _, pack_m = _make_random_sdrs(rng, 6, 128, 8)
    slots = np.array([0, 2, 4, 5], dtype=np.intp)

    with np.errstate(over="ignore"):
        assert find_best_match_in_slots(pack_q[0], pack_m, slots) == (
            find_best_match_in_slots.py_func(pack_q[0], pack_m, slots)
        )
        jit_sims = episodic_similarity_batch(pack_q, pack_m, 8)
        py_sims = episodic_similarity_batch.py_func(pack_q, pack_m, 8)
        assert np.allclose(jit_sims, py_sims, atol=1e-6)

    # Test unpacking including an under-filled zero word row
    sparse_packed = pack_q.copy()
    sparse_packed[-1, :] = np.uint64(0)
    jit_u_i, jit_u_v = unpack_packed_sdr_batch(sparse_packed, 8)
    py_u_i, py_u_v = unpack_packed_sdr_batch.py_func(sparse_packed, 8)
    assert np.array_equal(jit_u_i, py_u_i)
    assert np.allclose(jit_u_v, py_u_v, atol=1e-6)

    cfg = Config.streaming(input_dim=32, n_classes=3, seed=5, sdr_dim=128, k_active=8)
    p_jit = MetaplasticConsolidator(cfg)
    p_py = MetaplasticConsolidator(cfg)
    p_jit.seen_mask[:] = 1
    p_py.seen_mask[:] = 1
    vals = np.full((4, 8), np.float32(1.0 / np.sqrt(8.0)), dtype=np.float32)
    tgts = np.array([0, 1, 2, 0], dtype=np.int64)

    three_factor_plasticity_step_njit(
        idx_q,
        vals,
        tgts,
        p_jit.seen_mask,
        p_jit.w_slow,
        p_jit.b_slow,
        p_jit.w_anchor,
        p_jit.b_anchor,
        p_jit.omega,
        p_jit.omega_b,
        0.4,
        1e-4,
        0.2,
        0.25,
    )
    three_factor_plasticity_step_njit.py_func(
        idx_q,
        vals,
        tgts,
        p_py.seen_mask,
        p_py.w_slow,
        p_py.b_slow,
        p_py.w_anchor,
        p_py.b_anchor,
        p_py.omega,
        p_py.omega_b,
        0.4,
        1e-4,
        0.2,
        0.25,
    )
    assert np.allclose(p_jit.w_slow, p_py.w_slow, atol=1e-6)
    assert np.allclose(p_jit.b_slow, p_py.b_slow, atol=1e-6)

    l_jit = slow_logits_njit(idx_q, vals, p_jit.w_slow, p_jit.b_slow)
    l_py = slow_logits_njit.py_func(idx_q, vals, p_py.w_slow, p_py.b_slow)
    assert np.allclose(l_jit, l_py, atol=1e-6)


def test_memory_edge_cases_and_small_capacity_eviction() -> None:
    """Empty store queries, sub-class capacity eviction, and masked softmax fallbacks."""
    cfg_tight = Config(
        input_dim=32,
        n_classes=6,
        sdr_dim=64,
        k_active=4,
        spatial_shape=None,
        global_fraction=1.0,
        episodic_capacity=4,
        episodic_max_bytes=256,
    )
    store = EpisodicMemoryStore(cfg_tight)
    rng = np.random.default_rng(19)
    assert store.per_class_counts() == {}
    assert store.sample_replay(8, rng) is None

    _, q_pack = _make_random_sdrs(rng, 2, cfg_tight.sdr_dim, cfg_tight.k_active)
    assert store.query_class_probabilities(q_pack, np.zeros(6, dtype=bool)) is None

    seen = np.zeros(6, dtype=np.uint8)
    totals = np.zeros(6, dtype=np.int64)
    # Empty write must be a safe no-op
    store.write_batch(
        np.empty((0, 4), dtype=np.int32),
        np.empty((0, 1), dtype=np.uint64),
        np.empty(0, dtype=np.int64),
        seen,
        totals,
        rng,
    )

    # Stream 6 classes into 4-slot store -> exercises _evict_from_most_overrepresented cleanly
    for cls in range(6):
        idx, pack = _make_random_sdrs(rng, 5, cfg_tight.sdr_dim, cfg_tight.k_active)
        store.write_batch(idx, pack, np.full(5, cls, dtype=np.int64), seen, totals, rng)

    assert store.occupied == 4
    assert store.evictions > 0
    assert store.sample_replay(8, rng, only_classes={99}) is None
    sub_rep = store.sample_replay(2, rng)
    assert sub_rep is not None and sub_rep[2].shape[0] == 2

    cfg_too_tight = Config.streaming(input_dim=32, n_classes=4, episodic_capacity=4)
    cfg_too_tight.episodic_max_bytes = 10
    with pytest.raises(ValueError, match="exceeds hard cap"):
        EpisodicMemoryStore(cfg_too_tight)

    logits = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 4.0]], dtype=np.float32)
    orig = logits.copy()
    probs_uniform = masked_softmax(logits, np.ones(3, dtype=bool))
    assert np.array_equal(logits, orig)
    assert np.allclose(probs_uniform, np.full((2, 3), 1.0 / 3.0, dtype=np.float32))
