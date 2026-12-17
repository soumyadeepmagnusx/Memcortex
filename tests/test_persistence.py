"""Unit tests for pickle-free .npz checkpointing and deterministic RNG resume."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from memcortex import Config, DualPathwayModel


def _make_synthetic_tasks(seed: int = 17) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    tasks: list[tuple[np.ndarray, np.ndarray]] = []
    for t_id in range(3):
        c0, c1 = 2 * t_id, 2 * t_id + 1
        x0 = rng.normal(loc=float(c0 + 1), scale=0.35, size=(45, 32)).astype(np.float32)
        x1 = rng.normal(loc=-float(c1 + 1), scale=0.35, size=(45, 32)).astype(np.float32)
        x = np.vstack([x0, x1])
        y = np.concatenate([np.full(45, c0, dtype=np.int64), np.full(45, c1, dtype=np.int64)])
        tasks.append((x, y))
    return tasks


def test_checkpoint_is_pickle_free_and_roundtrips_cleanly(tmp_path: Path) -> None:
    """Saved .npz checkpoints must load cleanly with allow_pickle=False and zero object arrays."""
    cfg = Config.streaming(input_dim=32, n_classes=6, seed=42)
    model = DualPathwayModel.from_config(cfg)
    tasks = _make_synthetic_tasks()
    model.fit_task(*tasks[0], task_id=0)

    ckpt_path = tmp_path / "checkpoints" / "memcortex_t0.npz"
    rng_before = repr(model._rng.bit_generator.state)
    saved_path = model.save(ckpt_path)
    assert saved_path == ckpt_path
    assert ckpt_path.is_file()
    # Saving must never advance RNG state
    assert repr(model._rng.bit_generator.state) == rng_before

    with np.load(ckpt_path, allow_pickle=False) as raw_archive:
        assert len(raw_archive.files) > 0
        for key in raw_archive.files:
            assert raw_archive[key].dtype != np.dtype("object")

    restored = DualPathwayModel.load(ckpt_path)
    assert restored.config == model.config
    assert restored.resident_bytes() == model.resident_bytes()
    assert restored.memory_summary() == model.memory_summary()
    assert restored.train_ops_stats == model.train_ops_stats
    assert repr(restored._rng.bit_generator.state) == rng_before

    probe_x = tasks[0][0][:12]
    assert np.array_equal(model.predict_proba(probe_x), restored.predict_proba(probe_x))


def test_resumed_training_matches_uninterrupted_run_bit_for_bit(tmp_path: Path) -> None:
    """Resuming training from a saved .npz must match an uninterrupted run bit-for-bit."""
    cfg = Config.lightweight(input_dim=32, n_classes=6, seed=2026)
    tasks = _make_synthetic_tasks(seed=99)

    uninterrupted = DualPathwayModel.from_config(cfg)
    uninterrupted.fit_task(*tasks[0], task_id=0)

    ckpt_path = tmp_path / "resume_state.npz"
    uninterrupted.save(ckpt_path)
    resumed = DualPathwayModel.load(ckpt_path)

    for task_id in (1, 2):
        uninterrupted.fit_task(*tasks[task_id], task_id=task_id)
        resumed.fit_task(*tasks[task_id], task_id=task_id)

    assert np.array_equal(uninterrupted.plasticity.w_slow, resumed.plasticity.w_slow)
    assert np.array_equal(uninterrupted.plasticity.b_slow, resumed.plasticity.b_slow)
    assert np.array_equal(uninterrupted.plasticity.omega, resumed.plasticity.omega)
    assert np.array_equal(uninterrupted.memory.patterns, resumed.memory.patterns)
    assert np.array_equal(uninterrupted.memory.labels, resumed.memory.labels)
    assert np.array_equal(uninterrupted.memory.counts, resumed.memory.counts)
    assert np.array_equal(uninterrupted.memory.valid, resumed.memory.valid)
    assert uninterrupted.memory_summary() == resumed.memory_summary()
    assert uninterrupted.train_ops_stats == resumed.train_ops_stats
    assert repr(uninterrupted._rng.bit_generator.state) == repr(resumed._rng.bit_generator.state)

    x_eval = np.vstack([t[0] for t in tasks])
    assert np.array_equal(uninterrupted.predict_proba(x_eval), resumed.predict_proba(x_eval))
    assert np.array_equal(uninterrupted.predict(x_eval), resumed.predict(x_eval))


def test_load_rejects_invalid_checkpoint(tmp_path: Path) -> None:
    """Loading an unrecognized or version-mismatched .npz must raise ValueError."""
    bad_path = tmp_path / "bad.npz"
    np.savez(bad_path, foo=np.array([1, 2, 3], dtype=np.int32))
    with pytest.raises(ValueError, match="missing format_version"):
        DualPathwayModel.load(bad_path)

    wrong_ver = tmp_path / "wrong_ver.npz"
    np.savez(wrong_ver, format_version=np.frombuffer(b"v999", dtype=np.uint8))
    with pytest.raises(ValueError, match="Unsupported checkpoint version"):
        DualPathwayModel.load(wrong_ver)


def test_load_rejects_corrupted_archives(tmp_path: Path) -> None:
    """Loading truncated, shape-mismatched, or CSR-corrupted checkpoints must fail cleanly."""
    cfg = Config.streaming(input_dim=16, n_classes=4, seed=9)
    model = DualPathwayModel.from_config(cfg)
    good_path = tmp_path / "good.npz"
    model.save(good_path)

    with np.load(good_path, allow_pickle=False) as arc:
        base_payload = {k: np.array(arc[k], copy=True) for k in arc.files}

    def _write_corrupt(name: str, mutator: dict[str, np.ndarray] | None, drop: str | None) -> Path:
        d = {k: v.copy() for k, v in base_payload.items()}
        if drop is not None:
            d.pop(drop)
        if mutator is not None:
            d.update(mutator)
        p = tmp_path / name
        savez_fn = cast(Any, np.savez)
        savez_fn(p, allow_pickle=False, **d)
        return p

    with pytest.raises(ValueError, match="missing required keys"):
        DualPathwayModel.load(_write_corrupt("missing_key.npz", None, drop="ep_patterns"))

    with pytest.raises(ValueError, match="expected"):
        DualPathwayModel.load(
            _write_corrupt("bad_shape.npz", {"w_slow": np.zeros((2, 2), dtype=np.float32)}, None)
        )

    bad_indptr = base_payload["encoder_indptr"].copy()
    bad_indptr[-1] = bad_indptr[-1] + 5
    with pytest.raises(ValueError, match="Corrupt encoder CSR dimensions"):
        DualPathwayModel.load(_write_corrupt("bad_csr.npz", {"encoder_indptr": bad_indptr}, None))

    bad_valid = base_payload["ep_valid"].copy()
    bad_valid[0] = 7
    with pytest.raises(ValueError, match="ep_valid"):
        DualPathwayModel.load(_write_corrupt("bad_valid.npz", {"ep_valid": bad_valid}, None))

    bad_rng = np.frombuffer(b'{"bit_generator": "MT19937"}', dtype=np.uint8)
    with pytest.raises(ValueError, match="Unsupported bit generator"):
        DualPathwayModel.load(_write_corrupt("bad_rng.npz", {"rng_state_json": bad_rng}, None))

    bad_indptr_start = base_payload["encoder_indptr"].copy()
    bad_indptr_start[0] = 1
    with pytest.raises(ValueError, match="Corrupt encoder_indptr"):
        DualPathwayModel.load(
            _write_corrupt("bad_indptr_start.npz", {"encoder_indptr": bad_indptr_start}, None)
        )

    bad_weights = base_payload["encoder_weights"].copy()
    bad_weights[0] = np.nan
    with pytest.raises(ValueError, match="non-finite weights"):
        DualPathwayModel.load(
            _write_corrupt("bad_weights.npz", {"encoder_weights": bad_weights}, None)
        )

    bad_labs = base_payload["ep_labels"].copy()
    bad_labs[0] = 99
    bad_v = base_payload["ep_valid"].copy()
    bad_v[0] = 1
    with pytest.raises(ValueError, match="out-of-range ep_labels"):
        DualPathwayModel.load(
            _write_corrupt("bad_labs.npz", {"ep_labels": bad_labs, "ep_valid": bad_v}, None)
        )

    with pytest.raises(ValueError, match="ep_counters"):
        DualPathwayModel.load(
            _write_corrupt("bad_cnt.npz", {"ep_counters": np.array([1, 2], dtype=np.int64)}, None)
        )

    malformed_rng = np.frombuffer(b'{"bit_generator": "PCG64", "state": "bad"}', dtype=np.uint8)
    with pytest.raises(ValueError, match="Malformed PCG64"):
        DualPathwayModel.load(
            _write_corrupt("malformed_rng.npz", {"rng_state_json": malformed_rng}, None)
        )

    bad_json = np.frombuffer(b"{not valid json", dtype=np.uint8)
    with pytest.raises(ValueError, match="Malformed JSON metadata"):
        DualPathwayModel.load(_write_corrupt("bad_json.npz", {"rng_state_json": bad_json}, None))

    bad_stats = np.frombuffer(b"[1, 2]", dtype=np.uint8)
    with pytest.raises(ValueError, match="train_ops_stats_json"):
        DualPathwayModel.load(
            _write_corrupt("bad_stats.npz", {"train_ops_stats_json": bad_stats}, None)
        )
