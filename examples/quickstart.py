"""Minimal sequential 3-task continual learning quickstart with MemCortex."""

from __future__ import annotations

import numpy as np

from memcortex import Config, MemCortex


def _make_synthetic_vision_tasks(
    seed: int = 42,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    prototypes = np.zeros((6, 28, 28), dtype=np.float32)
    prototypes[0, 4:24, 4:9] = 1.0
    prototypes[1, 4:24, 19:24] = 1.0
    prototypes[2, 4:9, 4:24] = 1.0
    prototypes[3, 19:24, 4:24] = 1.0
    prototypes[4, 10:18, 8:20] = 1.0
    for r in range(4, 24):
        prototypes[5, r, r] = 1.0

    tasks: list[tuple[np.ndarray, np.ndarray]] = []
    test_xs, test_ys = [], []
    for task_id, (c0, c1) in enumerate(((0, 1), (2, 3), (4, 5))):
        del task_id
        tr_xs, tr_ys = [], []
        for cls in (c0, c1):
            base = prototypes[cls].reshape(1, 784)
            tr_xs.append(np.clip(base + rng.normal(0.0, 0.22, size=(100, 784)), 0.0, 1.0))
            tr_ys.append(np.full(100, cls, dtype=np.int64))
            test_xs.append(np.clip(base + rng.normal(0.0, 0.22, size=(40, 784)), 0.0, 1.0))
            test_ys.append(np.full(40, cls, dtype=np.int64))
        tasks.append((np.vstack(tr_xs).astype(np.float32), np.concatenate(tr_ys)))

    return tasks, np.vstack(test_xs).astype(np.float32), np.concatenate(test_ys)


def main() -> None:
    cfg = Config.vision_28x28(n_classes=6, seed=42)
    model = MemCortex.from_config(cfg)
    tasks, x_test, y_test = _make_synthetic_vision_tasks(seed=42)

    for task_id, (x_train, y_train) in enumerate(tasks):
        model.fit_task(x_train, y_train, task_id=task_id)

    metrics = model.evaluate(x_test, y_test)
    rb = metrics["resident_bytes"]
    ops = metrics["ops_per_image"]
    ep = model.memory_summary()

    print(f"Task-agnostic Accuracy : {metrics['accuracy_pct']:.2f}%")
    print(f"Per-class Accuracy     : {metrics['per_class_accuracy']}")
    print(f"Episodic Store         : {ep['kib_used']:.2f} KiB ({ep['bytes_used']} B <= 65,536 B)")
    print(f"Total Resident Arrays  : {rb['total_mb']:.4f} MB ({rb['total_bytes']} B < 4.0 MB)")
    print(
        f"Sparse Ops / Image     : {ops['total_synaptic_ops']} "
        f"({ops['ops_compression_ratio']:.1f}x fewer than dense)"
    )


if __name__ == "__main__":
    main()
