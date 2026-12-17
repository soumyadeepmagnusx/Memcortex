"""Unit tests for stateless dual-pathway model, resident memory accounting, and sparse ops."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from memcortex import Config, ContinualLearnerProtocol, DualPathwayModel, MemCortex


def _collect_all_ndarrays(obj: Any, prefix: str = "") -> dict[str, bytes]:
    """Recursively snapshot every resident NumPy array on an object graph."""
    snapshots: dict[str, bytes] = {}
    for attr, val in vars(obj).items():
        name = f"{prefix}{attr}"
        if isinstance(val, np.ndarray):
            snapshots[name] = val.tobytes()
        elif hasattr(val, "__dict__") and not isinstance(val, Config):
            snapshots.update(_collect_all_ndarrays(val, prefix=f"{name}."))
    return snapshots


def _audit_total_nbytes(obj: Any) -> int:
    """Recursively sum exact .nbytes of every NumPy array held by obj."""
    total = 0
    for val in vars(obj).values():
        if isinstance(val, np.ndarray):
            total += int(val.nbytes)
        elif hasattr(val, "__dict__") and not isinstance(val, Config):
            total += _audit_total_nbytes(val)
    return total


@pytest.mark.parametrize(
    "cfg",
    [
        Config.vision_28x28(seed=42),
        Config.streaming(input_dim=64, n_classes=4, seed=42),
        Config.lightweight(seed=42),
    ],
)
def test_resident_bytes_exact_accounting_and_strict_limits(cfg: Config) -> None:
    """resident_bytes() must exactly equal all resident array bytes and stay < 4.0 MB."""
    model = DualPathwayModel(cfg)
    report = model.resident_bytes()

    assert report["episodic_bytes"] <= 65_536
    assert report["episodic_bytes"] <= cfg.episodic_max_bytes
    assert report["total_bytes"] < 4_000_000
    assert report["total_bytes"] == (
        report["encoder_bytes"] + report["episodic_bytes"] + report["slow_bytes"]
    )
    assert report["total_bytes"] == _audit_total_nbytes(model)


def test_inference_is_100_percent_stateless() -> None:
    """predict_proba, predict, and evaluate must never mutate arrays, RNG, or counters."""
    cfg = Config.lightweight(input_dim=64, n_classes=4, seed=123)
    model = MemCortex.from_config(cfg)

    rng = np.random.default_rng(0)
    x_probe = rng.normal(size=(16, 64)).astype(np.float32)
    y_probe = np.arange(16, dtype=np.int64) % 4

    # Cold-start statelessness (before any training)
    cold_arrays = _collect_all_ndarrays(model)
    cold_rng = repr(model._rng.bit_generator.state)
    cold_stats = dict(model.train_ops_stats)
    cold_probs = model.predict_proba(x_probe)
    assert cold_probs.shape == (16, 4)
    assert np.allclose(cold_probs.sum(axis=1), 1.0)
    assert _collect_all_ndarrays(model) == cold_arrays
    assert repr(model._rng.bit_generator.state) == cold_rng
    assert model.train_ops_stats == cold_stats

    # Train 2 sequential tasks
    x_t0 = rng.normal(loc=1.0, size=(60, 64)).astype(np.float32)
    y_t0 = np.repeat([0, 1], 30)
    x_t1 = rng.normal(loc=-1.0, size=(60, 64)).astype(np.float32)
    y_t1 = np.repeat([2, 3], 30)
    model.fit_task(x_t0, y_t0, task_id=0)
    model.fit_task(x_t1, y_t1, task_id=1)

    trained_arrays = _collect_all_ndarrays(model)
    trained_rng = repr(model._rng.bit_generator.state)
    trained_stats = dict(model.train_ops_stats)

    probs = model.predict_proba(x_probe)
    preds = model.predict(x_probe)
    eval_report = model.evaluate(x_probe, y_probe)

    assert probs.shape == (16, 4)
    assert preds.shape == (16,)
    assert np.array_equal(preds, np.argmax(probs, axis=1))
    assert "accuracy" in eval_report and "ops_per_image" in eval_report

    assert _collect_all_ndarrays(model) == trained_arrays
    assert repr(model._rng.bit_generator.state) == trained_rng
    assert model.train_ops_stats == trained_stats


def test_sparse_operation_counters_and_nan_guards() -> None:
    """Sparse op counters must reflect active connections and model must reject invalid inputs."""
    cfg = Config.vision_28x28(seed=42)
    model = DualPathwayModel(cfg)

    ops = model.active_synaptic_ops_per_image()
    assert ops["encoder_ops"] == model.encoder.indices.size
    assert ops["slow_readout_ops"] == cfg.k_active * cfg.n_classes
    assert ops["total_synaptic_ops"] < ops["dense_equivalent_ops"]
    assert float(ops["ops_compression_ratio"]) > 10.0

    bad_x = np.zeros((4, cfg.input_dim), dtype=np.float32)
    bad_x[0, 5] = np.nan
    good_y = np.zeros(4, dtype=np.int64)

    with pytest.raises(ValueError, match="NaN or Inf"):
        model.fit_task(bad_x, good_y)
    with pytest.raises(ValueError, match="NaN or Inf"):
        model.predict(bad_x)
    with pytest.raises(ValueError, match="NaN or Inf"):
        model.evaluate(bad_x, good_y)

    good_x = np.ones((4, cfg.input_dim), dtype=np.float32)
    with pytest.raises(ValueError, match="Labels must be in"):
        model.fit_task(good_x, np.array([0, 1, 2, cfg.n_classes], dtype=np.int64))


def test_continual_learning_retention_and_streaming_partial_fit() -> None:
    """Dual-pathway model must retain old tasks without exceeding episodic budget."""
    cfg = Config.lightweight(input_dim=784, n_classes=6, seed=42)
    model = DualPathwayModel(cfg)
    rng = np.random.default_rng(42)

    # Create 6 well-separated spatial digit-like 28x28 prototypes across 3 tasks
    prototypes = np.zeros((6, 28, 28), dtype=np.float32)
    prototypes[0, 4:24, 4:10] = 1.0
    prototypes[1, 4:24, 18:24] = 1.0
    prototypes[2, 4:10, 4:24] = 1.0
    prototypes[3, 18:24, 4:24] = 1.0
    prototypes[4, 10:18, 8:20] = 1.0
    for r in range(4, 24):
        prototypes[5, r, r] = 1.0

    def sample_classes(classes: tuple[int, int], n_per: int) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for cls in classes:
            base = prototypes[cls].reshape(1, 784)
            noise = rng.normal(0.0, 0.12, size=(n_per, 784)).astype(np.float32)
            xs.append(np.clip(base + noise, 0.0, 1.0))
            ys.append(np.full(n_per, cls, dtype=np.int64))
        return np.vstack(xs), np.concatenate(ys)

    for task_id, pair in enumerate([(0, 1), (2, 3), (4, 5)]):
        x_tr, y_tr = sample_classes(pair, 80)
        model.fit_task(x_tr, y_tr, task_id=task_id)

    x_te, y_te = sample_classes((0, 1), 40)
    x_te2, y_te2 = sample_classes((2, 3), 40)
    x_te3, y_te3 = sample_classes((4, 5), 40)
    x_all = np.vstack([x_te, x_te2, x_te3])
    y_all = np.concatenate([y_te, y_te2, y_te3])

    report = model.evaluate(x_all, y_all)
    assert report["accuracy"] >= 0.90
    assert report["resident_bytes"]["episodic_bytes"] <= 65_536
    assert report["resident_bytes"]["total_bytes"] < 4_000_000
    assert model.train_ops_stats["tasks_fitted"] == 3

    # Verify streaming preset partial_fit
    stream_cfg = Config.streaming(input_dim=32, n_classes=4, seed=7)
    stream_model = DualPathwayModel(stream_cfg)
    x_s = rng.normal(size=(40, 32)).astype(np.float32)
    y_s = np.arange(40, dtype=np.int64) % 4
    stream_out = stream_model.partial_fit(x_s, y_s)
    assert stream_out["samples"] == 40
    assert stream_model.predict(x_s).shape == (40,)


def test_model_protocol_validation_edges_and_blend_disabled() -> None:
    """Protocol conformance, label/epoch validation, budget caps, and slow-only blending."""
    cfg = Config.streaming(
        input_dim=16,
        n_classes=4,
        episodic_blend_weight=0.0,
        max_resident_bytes=1_000_000,
        seed=5,
    )
    model = DualPathwayModel.from_config(cfg)
    assert isinstance(model, ContinualLearnerProtocol)

    x_ok = np.ones((8, 16), dtype=np.float32)
    with pytest.raises(ValueError, match="integer class labels"):
        model.fit_task(x_ok, np.zeros(8, dtype=bool))
    with pytest.raises(ValueError, match="1D label"):
        model.fit_task(x_ok, np.zeros((8, 1), dtype=np.int64))
    with pytest.raises(ValueError, match="does not match sample count"):
        model.fit_task(x_ok, np.zeros(4, dtype=np.int64))

    y_ok = np.arange(8, dtype=np.int64) % 4
    with pytest.raises(ValueError, match="epochs"):
        model.fit_task(x_ok, y_ok, epochs=0)
    with pytest.raises(ValueError, match="replay_steps"):
        model.fit_task(x_ok, y_ok, replay_steps=-1)

    res_nc = model.fit_task(x_ok, y_ok, consolidate=False)
    assert res_nc["samples"] == 8
    probs = model.predict_proba(x_ok[:3])
    assert probs.shape == (3, 4) and np.allclose(probs.sum(axis=1), 1.0)

    cfg_too_small_ram = Config.streaming(input_dim=16, n_classes=4, max_resident_bytes=100)
    with pytest.raises(ValueError, match="exceeds budget"):
        DualPathwayModel(cfg_too_small_ram)

    # Verify informative __repr__ and slow-only fallback when episodic store is empty
    cfg_blend = Config.streaming(input_dim=16, n_classes=4, episodic_blend_weight=0.25, seed=8)
    m_blend = DualPathwayModel.from_config(cfg_blend)
    m_blend.fit_task(x_ok, y_ok)
    assert "DualPathwayModel(" in repr(m_blend)
    assert "EpisodicMemoryStore(" in repr(m_blend.memory)

    m_blend.memory.valid.fill(0)
    m_blend.memory.labels.fill(-1)
    probs_slow_only = m_blend.predict_proba(x_ok[:3])
    assert probs_slow_only.shape == (3, 4) and np.allclose(probs_slow_only.sum(axis=1), 1.0)
    # Next task wakes cleanly even when old classes were cleared from episodic memory
    m_blend.fit_task(x_ok, np.full(8, 3, dtype=np.int64), replay_steps=2)
