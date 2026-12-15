"""3-seed Split-MNIST validation script (5 tasks x 2 digits, task-agnostic inference)."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numba
import numpy as np
from numpy.typing import NDArray

from experiments.common import (
    atomic_write_json,
    evaluate_split_learner,
    load_mnist_dataset,
)
from memcortex import Config, DualPathwayModel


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
    metrics = evaluate_split_learner(model, x_tr, y_tr, x_te, y_te)
    ep_summary = model.memory_summary()

    return {
        "seed": seed,
        "final_avg_task_acc_pct": metrics["final_avg_task_acc_pct"],
        "overall_acc_pct": metrics["overall_acc_pct"],
        "forgetting_pp": metrics["forgetting_pp"],
        "final_task_accuracies_pct": metrics["final_task_accs_pct"],
        "episodic_bytes": metrics["episodic_bytes"],
        "episodic_kib": float(ep_summary["kib_used"]),
        "total_resident_bytes": metrics["total_resident_bytes"],
        "total_resident_mb": metrics["total_resident_mb"],
        "ops_per_image": metrics["ops_per_image"],
        "ops_compression_ratio": metrics["ops_compression_ratio"],
        "active_sparsity_pct": cfg.active_sparsity * 100.0,
        "per_class_episodic_counts": ep_summary["per_class_counts"],
        "cpu_time_s": metrics["cpu_time_s"],
    }


def main() -> None:
    warnings.simplefilter("error", numba.NumbaWarning)

    parser = argparse.ArgumentParser(description="Validate MemCortex on 3-seed Split-MNIST.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 101, 2026])
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    x_tr, y_tr, x_te, y_te = load_mnist_dataset(args.data_path, synthetic=args.synthetic)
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
        atomic_write_json(Path(args.json_out), summary)


if __name__ == "__main__":
    main()
