"""3-seed Split-MNIST validation script (5 tasks x 2 digits, task-agnostic inference)."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
import warnings
from pathlib import Path
from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from memcortex import Config, DualPathwayModel

MNIST_TASKS: tuple[tuple[int, int], ...] = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9))
DEFAULT_MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def _load_npz_arrays(
    path: Path,
) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float32], NDArray[np.int64]]:
    with np.load(path) as data:
        if "X_train" in data:
            x_tr = np.asarray(data["X_train"], dtype=np.float32)
            y_tr = np.asarray(data["y_train"], dtype=np.int64)
            x_te = np.asarray(data["X_test"], dtype=np.float32)
            y_te = np.asarray(data["y_test"], dtype=np.int64)
        elif "x_train" in data:
            x_tr = np.asarray(data["x_train"], dtype=np.float32).reshape(-1, 784)
            y_tr = np.asarray(data["y_train"], dtype=np.int64)
            x_te = np.asarray(data["x_test"], dtype=np.float32).reshape(-1, 784)
            y_te = np.asarray(data["y_test"], dtype=np.int64)
        else:
            raise KeyError(f"Unrecognized MNIST archive keys in {path}: {list(data.keys())}")
    if float(x_tr.max()) > 1.5:
        x_tr /= np.float32(255.0)
        x_te /= np.float32(255.0)
    return x_tr, y_tr, x_te, y_te


def _make_synthetic_split_mnist(
    seed: int = 0,
    n_train_per_class: int = 600,
    n_test_per_class: int = 150,
) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float32], NDArray[np.int64]]:
    """Structured 28x28 synthetic benchmark used only when --synthetic is explicitly requested."""
    rng = np.random.default_rng(seed)
    templates = np.zeros((10, 28, 28), dtype=np.float32)
    for c in range(10):
        row_start = 4 + (c % 5) * 3
        col_start = 4 + (c // 5) * 10
        templates[c, row_start : row_start + 8, col_start : col_start + 8] = 1.0
        templates[c, 6 + c : 8 + c, 6:22] = 0.7

    def sample(n_per: int) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        xs, ys = [], []
        for c in range(10):
            base = templates[c].reshape(1, 784)
            noise = rng.normal(0.0, 0.22, size=(n_per, 784)).astype(np.float32)
            xs.append(np.clip(base + noise, 0.0, 1.0))
            ys.append(np.full(n_per, c, dtype=np.int64))
        return np.vstack(xs), np.concatenate(ys)

    x_tr, y_tr = sample(n_train_per_class)
    x_te, y_te = sample(n_test_per_class)
    return x_tr, y_tr, x_te, y_te


def load_split_mnist(
    data_path: str | Path | None = None,
    *,
    synthetic: bool = False,
) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float32], NDArray[np.int64]]:
    """Load 60k/10k MNIST arrays from explicit path, local cache, or URL download."""
    if synthetic:
        return _make_synthetic_split_mnist()

    candidates: list[Path] = []
    if data_path is not None:
        candidates.append(Path(data_path))
    env_path = os.environ.get("MEMCORTEX_MNIST_PATH")
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(
        [
            Path("experiments/.cache/mnist_784.npz"),
            Path.home() / ".cache" / "memcortex" / "mnist_784.npz",
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            return _load_npz_arrays(candidate)

    cache_target = Path("experiments/.cache/mnist_784.npz")
    cache_target.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(DEFAULT_MNIST_URL, cache_target)
    return _load_npz_arrays(cache_target)


def run_seed(
    seed: int,
    x_tr: NDArray[np.float32],
    y_tr: NDArray[np.int64],
    x_te: NDArray[np.float32],
    y_te: NDArray[np.int64],
) -> dict[str, Any]:
    """Run a full 5-task Split-MNIST continual learning sequence for one seed."""
    cfg = Config.vision_28x28(n_classes=10, seed=seed)
    model = DualPathwayModel.from_config(cfg)
    t_start = time.perf_counter()

    n_tasks = len(MNIST_TASKS)
    acc_matrix = np.zeros((n_tasks, n_tasks), dtype=np.float64)

    for task_id, (c0, c1) in enumerate(MNIST_TASKS):
        tr_mask = (y_tr == c0) | (y_tr == c1)
        model.fit_task(x_tr[tr_mask], y_tr[tr_mask], task_id=task_id)
        for eval_id in range(task_id + 1):
            ec0, ec1 = MNIST_TASKS[eval_id]
            te_mask = (y_te == ec0) | (y_te == ec1)
            acc_matrix[task_id, eval_id] = float(
                model.evaluate(x_te[te_mask], y_te[te_mask])["accuracy_pct"]
            )

    full_eval = model.evaluate(x_te, y_te)
    rb = model.resident_bytes()
    ops = model.active_synaptic_ops_per_image()
    ep_summary = model.memory_summary()

    final_avg_task_acc = float(acc_matrix[-1, :].mean())
    forgetting_pp = float(
        np.mean([acc_matrix[k, k] - acc_matrix[-1, k] for k in range(n_tasks - 1)])
    )
    elapsed_s = time.perf_counter() - t_start

    return {
        "seed": seed,
        "final_avg_task_acc_pct": final_avg_task_acc,
        "overall_acc_pct": float(full_eval["accuracy_pct"]),
        "forgetting_pp": forgetting_pp,
        "final_task_accuracies_pct": [float(v) for v in acc_matrix[-1, :]],
        "episodic_bytes": int(rb["episodic_bytes"]),
        "episodic_kib": float(ep_summary["kib_used"]),
        "total_resident_bytes": int(rb["total_bytes"]),
        "total_resident_mb": float(rb["total_mb"]),
        "ops_per_image": int(ops["total_synaptic_ops"]),
        "ops_compression_ratio": float(ops["ops_compression_ratio"]),
        "active_sparsity_pct": cfg.active_sparsity * 100.0,
        "per_class_episodic_counts": ep_summary["per_class_counts"],
        "cpu_time_s": elapsed_s,
    }


def main() -> None:
    warnings.simplefilter("error", numba.NumbaWarning)

    parser = argparse.ArgumentParser(description="Validate MemCortex on 3-seed Split-MNIST.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 101, 2026])
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    x_tr, y_tr, x_te, y_te = load_split_mnist(args.data_path, synthetic=args.synthetic)
    print(f"Dataset loaded: train={x_tr.shape}, test={x_te.shape}", flush=True)

    results = [run_seed(seed, x_tr, y_tr, x_te, y_te) for seed in args.seeds]
    for res in results:
        print(
            f"Seed {res['seed']:4d}: "
            f"AvgTask={res['final_avg_task_acc_pct']:.2f}% | "
            f"Overall={res['overall_acc_pct']:.2f}% | "
            f"Forgetting={res['forgetting_pp']:.2f} pp | "
            f"Episodic={res['episodic_kib']:.2f} KiB ({res['episodic_bytes']} B) | "
            f"Resident={res['total_resident_mb']:.4f} MB ({res['total_resident_bytes']} B) | "
            f"Time={res['cpu_time_s']:.2f}s",
            flush=True,
        )

    avg_acc = float(np.mean([r["final_avg_task_acc_pct"] for r in results]))
    std_acc = float(np.std([r["final_avg_task_acc_pct"] for r in results]))
    avg_overall = float(np.mean([r["overall_acc_pct"] for r in results]))
    std_overall = float(np.std([r["overall_acc_pct"] for r in results]))
    avg_forget = float(np.mean([r["forgetting_pp"] for r in results]))
    std_forget = float(np.std([r["forgetting_pp"] for r in results]))
    ep_kib = float(np.max([r["episodic_kib"] for r in results]))
    ep_bytes = int(np.max([r["episodic_bytes"] for r in results]))
    tot_mb = float(np.mean([r["total_resident_mb"] for r in results]))
    tot_bytes = int(np.max([r["total_resident_bytes"] for r in results]))

    summary = {
        "seeds": args.seeds,
        "mean_avg_task_acc_pct": avg_acc,
        "std_avg_task_acc_pct": std_acc,
        "mean_overall_acc_pct": avg_overall,
        "std_overall_acc_pct": std_overall,
        "mean_forgetting_pp": avg_forget,
        "std_forgetting_pp": std_forget,
        "episodic_kib": ep_kib,
        "episodic_bytes": ep_bytes,
        "total_resident_mb": tot_mb,
        "max_resident_bytes": tot_bytes,
        "per_seed": results,
    }
    print(
        "\nSUMMARY (3-seed mean +/- std): "
        f"AvgTask={avg_acc:.2f} +/- {std_acc:.2f}% | "
        f"Overall={avg_overall:.2f} +/- {std_overall:.2f}% | "
        f"Forgetting={avg_forget:.2f} +/- {std_forget:.2f} pp | "
        f"Episodic={ep_kib:.2f} KiB ({ep_bytes} B) | "
        f"Resident={tot_mb:.4f} MB ({tot_bytes} B)",
        flush=True,
    )

    if args.json_out is not None:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
