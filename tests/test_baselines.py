"""API parity, memory budget, and statelessness tests across all continual learners."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pytest
from baselines import (
    DERPP300,
    BudgetedReplay,
    ContinualLearner,
    LwF,
    NaiveSGD,
    OnlineEWC,
    OnlineSI,
    Replay300,
)

from memcortex import Config, ContinualLearnerProtocol, DualPathwayModel


def _build_all_learners(
    input_dim: int = 32,
    n_classes: int = 6,
    seed: int = 42,
) -> list[tuple[str, Any]]:
    cfg = Config.streaming(input_dim=input_dim, n_classes=n_classes, seed=seed)
    return [
        ("MemCortex", DualPathwayModel.from_config(cfg)),
        ("NaiveSGD", NaiveSGD(input_dim=input_dim, n_classes=n_classes, hidden_dim=64, seed=seed)),
        (
            "OnlineEWC",
            OnlineEWC(input_dim=input_dim, n_classes=n_classes, hidden_dim=64, seed=seed),
        ),
        ("OnlineSI", OnlineSI(input_dim=input_dim, n_classes=n_classes, hidden_dim=64, seed=seed)),
        ("LwF", LwF(input_dim=input_dim, n_classes=n_classes, hidden_dim=64, seed=seed)),
        (
            "BudgetedReplay",
            BudgetedReplay(input_dim=input_dim, n_classes=n_classes, hidden_dim=64, seed=seed),
        ),
        (
            "Replay300",
            Replay300(input_dim=input_dim, n_classes=n_classes, hidden_dim=64, seed=seed),
        ),
        (
            "DERPP300",
            DERPP300(input_dim=input_dim, n_classes=n_classes, hidden_dim=64, seed=seed),
        ),
    ]


def _snapshot_ndarrays(obj: Any) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for k, v in vars(obj).items():
        if isinstance(v, np.ndarray):
            out[k] = v.tobytes()
        elif hasattr(v, "__dict__") and not isinstance(v, Config):
            for sub_k, sub_v in _snapshot_ndarrays(v).items():
                out[f"{k}.{sub_k}"] = sub_v
    return out


@pytest.mark.parametrize("name,learner", _build_all_learners())
def test_api_parity_and_stateless_evaluation(name: str, learner: Any) -> None:
    """Every learner must share identical API signatures, keys, and stateless inference."""
    assert isinstance(learner, ContinualLearnerProtocol)
    if name != "MemCortex":
        assert isinstance(learner, ContinualLearner)

    for method in (
        "fit_task",
        "partial_fit",
        "predict_proba",
        "predict",
        "evaluate",
        "resident_bytes",
        "active_synaptic_ops_per_image",
    ):
        assert callable(getattr(learner, method)), f"{name} missing {method}"

    sig_fit = inspect.signature(learner.fit_task)
    assert set(sig_fit.parameters) >= {"x", "y", "task_id", "epochs", "consolidate", "replay_steps"}

    rng = np.random.default_rng(123)
    x0 = rng.normal(loc=1.5, scale=0.4, size=(40, 32)).astype(np.float32)
    y0 = np.repeat([0, 1], 20).astype(np.int64)
    x1 = rng.normal(loc=-1.5, scale=0.4, size=(40, 32)).astype(np.float32)
    y1 = np.repeat([2, 3], 20).astype(np.int64)

    fit0 = learner.fit_task(x0, y0, task_id=0, epochs=2)
    fit1 = learner.fit_task(x1, y1, task_id=1, epochs=2)
    assert fit0["samples"] == 40
    assert fit1["samples"] == 40

    part = learner.partial_fit(x0[:10], y0[:10])
    assert part["samples"] == 10

    snap_before = _snapshot_ndarrays(learner)
    rng_before = repr(learner._rng.bit_generator.state)

    x_eval = np.vstack([x0[:12], x1[:12]])
    y_eval = np.concatenate([y0[:12], y1[:12]])
    probs = learner.predict_proba(x_eval)
    preds = learner.predict(x_eval)
    eval_out = learner.evaluate(x_eval, y_eval)

    assert probs.shape == (24, 6)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert preds.shape == (24,)
    assert np.array_equal(preds, np.argmax(probs, axis=1))
    assert set(eval_out) >= {
        "accuracy",
        "accuracy_pct",
        "n_samples",
        "per_class_accuracy",
        "resident_bytes",
        "ops_per_image",
    }

    rb = learner.resident_bytes()
    assert set(rb) >= {"encoder_bytes", "episodic_bytes", "slow_bytes", "total_bytes", "total_mb"}
    assert rb["total_bytes"] == rb["encoder_bytes"] + rb["episodic_bytes"] + rb["slow_bytes"]

    assert _snapshot_ndarrays(learner) == snap_before
    assert repr(learner._rng.bit_generator.state) == rng_before

    # NaN rejection parity
    bad_x = x_eval.copy()
    bad_x[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        learner.predict(bad_x)


def test_budgeted_replay_and_300_buffer_capacities() -> None:
    """BudgetedReplay must stay <= 65,536 B on 784-dim inputs; Replay300/DERPP300 hold 300."""
    budgeted = BudgetedReplay(input_dim=784, n_classes=10, hidden_dim=128, seed=42)
    assert budgeted.buffer_capacity == 20
    assert budgeted.resident_bytes()["episodic_bytes"] <= 65_536

    r300 = Replay300(input_dim=784, n_classes=10, hidden_dim=128, seed=42)
    d300 = DERPP300(input_dim=784, n_classes=10, hidden_dim=128, seed=42)
    assert r300.buffer_capacity == 300
    assert d300.buffer_capacity == 300
    assert d300.resident_bytes()["episodic_bytes"] > r300.resident_bytes()["episodic_bytes"]


def test_baselines_cold_start_and_hyperparameter_validation() -> None:
    """Cold-start baseline predictions must be uniform; invalid params must raise ValueError."""
    x_probe = np.zeros((3, 16), dtype=np.float32)
    sgd = NaiveSGD(input_dim=16, n_classes=4, hidden_dim=16, seed=1)
    cold = sgd.predict_proba(x_probe)
    assert cold.shape == (3, 4) and np.allclose(cold, 0.25)

    with pytest.raises(ValueError, match="lr"):
        NaiveSGD(input_dim=16, n_classes=4, lr=0.0)
    with pytest.raises(ValueError, match="ewc_lambda"):
        OnlineEWC(input_dim=16, n_classes=4, ewc_lambda=-1.0)
    with pytest.raises(ValueError, match="damping"):
        OnlineSI(input_dim=16, n_classes=4, damping=0.0)
    with pytest.raises(ValueError, match="distill_temp"):
        LwF(input_dim=16, n_classes=4, distill_temp=0.0)
    with pytest.raises(ValueError, match="alpha"):
        DERPP300(input_dim=16, n_classes=4, alpha=-0.5)
    with pytest.raises(ValueError, match="exceeds max_episodic_bytes"):
        BudgetedReplay(input_dim=20_000, n_classes=4, max_episodic_bytes=65_536)
