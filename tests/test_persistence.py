"""Unit tests for pickle-free .npz checkpointing and deterministic RNG resume."""

from __future__ import annotations

from pathlib import Path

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
