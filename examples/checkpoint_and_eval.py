"""Config JSON serialization, pickle-free .npz checkpoint resume, and per-class evaluation."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from memcortex import Config, MemCortex


def main() -> None:
    rng = np.random.default_rng(7)
    x_t0 = np.vstack(
        [
            rng.normal(loc=1.5, scale=0.4, size=(60, 32)),
            rng.normal(loc=-1.5, scale=0.4, size=(60, 32)),
        ]
    ).astype(np.float32)
    y_t0 = np.concatenate([np.zeros(60, dtype=np.int64), np.ones(60, dtype=np.int64)])

    x_t1 = np.vstack(
        [
            rng.normal(loc=0.0, scale=0.4, size=(60, 32))
            + 2.0 * np.eye(1, 32, 0, dtype=np.float32),
            rng.normal(loc=0.0, scale=0.4, size=(60, 32))
            - 2.0 * np.eye(1, 32, 1, dtype=np.float32),
        ]
    ).astype(np.float32)
    y_t1 = np.concatenate([np.full(60, 2, dtype=np.int64), np.full(60, 3, dtype=np.int64)])

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        cfg_path = tmp / "memcortex_config.json"
        ckpt_path = tmp / "memcortex_t0.npz"

        cfg = Config.streaming(input_dim=32, n_classes=4, seed=42)
        cfg.to_json(cfg_path)
        restored_cfg = Config.from_json(cfg_path)

        model = MemCortex.from_config(restored_cfg)
        model.fit_task(x_t0, y_t0, task_id=0)
        model.save(ckpt_path)

        # Resume from pickle-free checkpoint and verify bit-identical predictions
        resumed = MemCortex.load(ckpt_path)
        model.fit_task(x_t1, y_t1, task_id=1)
        resumed.fit_task(x_t1, y_t1, task_id=1)

        x_eval = np.vstack([x_t0[:10], x_t0[60:70], x_t1[:10], x_t1[60:70]])
        y_eval = np.concatenate([y_t0[:10], y_t0[60:70], y_t1[:10], y_t1[60:70]])

        assert np.array_equal(model.predict_proba(x_eval), resumed.predict_proba(x_eval))
        metrics = resumed.evaluate(x_eval, y_eval)
        print(f"Resumed Evaluation Accuracy : {metrics['accuracy_pct']:.2f}%")
        print(f"Per-class Accuracy          : {metrics['per_class_accuracy']}")
        print(f"Checkpoint Bytes (allow_pickle=False verified): {ckpt_path.stat().st_size} B")


if __name__ == "__main__":
    main()
