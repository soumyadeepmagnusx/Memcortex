"""Controlled Split-MNIST ablation study (--no-sleep, --no-kwta, --no-metaplasticity, etc.)."""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numba
import numpy as np

from experiments.common import (
    SPLIT_TASKS,
    atomic_write_csv,
    atomic_write_json,
    load_mnist_dataset,
)
from memcortex import Config, DualPathwayModel

ABLATION_VARIANTS: tuple[str, ...] = (
    "full",
    "no_sleep",
    "no_kwta",
    "no_metaplasticity",
    "no_dual_readout",
)


def _run_ablation_seed(
    variant: str,
    seed: int,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    consolidate = True
    if variant == "no_sleep":
        consolidate = False
        overrides["replay_steps"] = 0
    elif variant == "no_kwta":
        # Non-sparse dense-like activation ablation (50% active neurons instead of ~1.76% k-WTA)
        overrides["k_active"] = 1024
    elif variant == "no_metaplasticity":
        overrides["metaplasticity_strength"] = 0.0
        overrides["neuromod_gain"] = 0.0
    elif variant == "no_dual_readout":
        overrides["episodic_blend_weight"] = 0.0
    elif variant != "full":
        raise ValueError(f"Unknown ablation variant: {variant!r}")

    cfg = Config.vision_28x28(n_classes=10, seed=seed, **overrides)
    model = DualPathwayModel.from_config(cfg)
    t_start = time.perf_counter()

    n_tasks = len(SPLIT_TASKS)
    acc_matrix = np.zeros((n_tasks, n_tasks), dtype=np.float64)
    for task_id, (c0, c1) in enumerate(SPLIT_TASKS):
        tr_mask = (y_tr == c0) | (y_tr == c1)
        model.fit_task(x_tr[tr_mask], y_tr[tr_mask], task_id=task_id, consolidate=consolidate)
        for eval_id in range(task_id + 1):
            ec0, ec1 = SPLIT_TASKS[eval_id]
            te_mask = (y_te == ec0) | (y_te == ec1)
            acc_matrix[task_id, eval_id] = float(
                model.evaluate(x_te[te_mask], y_te[te_mask])["accuracy_pct"]
            )

    elapsed_s = time.perf_counter() - t_start
    full_eval = model.evaluate(x_te, y_te)
    rb = model.resident_bytes()
    ops = model.active_synaptic_ops_per_image()
    return {
        "variant": variant,
        "seed": seed,
        "final_avg_task_acc_pct": float(acc_matrix[-1, :].mean()),
        "overall_acc_pct": float(full_eval["accuracy_pct"]),
        "forgetting_pp": float(
            np.mean([acc_matrix[k, k] - acc_matrix[-1, k] for k in range(n_tasks - 1)])
        ),
        "bwt_pp": float(
            np.mean([acc_matrix[-1, k] - acc_matrix[k, k] for k in range(n_tasks - 1)])
        ),
        "active_sparsity_pct": cfg.active_sparsity * 100.0,
        "episodic_bytes": int(rb["episodic_bytes"]),
        "episodic_kib": float(rb["episodic_bytes"]) / 1024.0,
        "total_resident_bytes": int(rb["total_bytes"]),
        "total_resident_mb": float(rb["total_mb"]),
        "ops_per_image": int(ops["total_synaptic_ops"]),
        "ops_compression_ratio": float(ops["ops_compression_ratio"]),
        "cpu_time_s": elapsed_s,
    }


def run_ablation_study(
    *,
    mode: str = "quick",
    variants: list[str] | None = None,
    seeds: list[int] | None = None,
    synthetic: bool = False,
    data_path: str | Path | None = None,
    output_dir: str | Path = "experiments/results",
) -> dict[str, Any]:
    """Execute controlled ablation conditions on Split-MNIST and export JSON/CSV."""
    warnings.simplefilter("error", numba.NumbaWarning)

    selected_variants = list(ABLATION_VARIANTS) if not variants else list(variants)
    if seeds is not None and len(seeds) > 0:
        selected_seeds = list(seeds)
    else:
        selected_seeds = [0, 1, 2] if mode == "full" else [42]
    train_cap = 200 if mode == "quick" else None
    test_cap = 60 if mode == "quick" else None

    x_tr, y_tr, x_te, y_te = load_mnist_dataset(
        data_path,
        synthetic=synthetic,
        n_train_per_class=train_cap,
        n_test_per_class=test_cap,
    )

    out_root = Path(output_dir)
    summary_variants: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for variant in selected_variants:
        runs = [_run_ablation_seed(variant, s, x_tr, y_tr, x_te, y_te) for s in selected_seeds]
        avg_acc = float(np.mean([r["final_avg_task_acc_pct"] for r in runs]))
        std_acc = float(np.std([r["final_avg_task_acc_pct"] for r in runs]))
        avg_forget = float(np.mean([r["forgetting_pp"] for r in runs]))
        std_forget = float(np.std([r["forgetting_pp"] for r in runs]))
        avg_bwt = float(np.mean([r["bwt_pp"] for r in runs]))
        sparsity = float(runs[0]["active_sparsity_pct"])
        ep_bytes = int(runs[0]["episodic_bytes"])
        ep_kib = float(runs[0]["episodic_kib"])
        tot_bytes = int(runs[0]["total_resident_bytes"])
        tot_mb = float(runs[0]["total_resident_mb"])
        ops_img = int(np.mean([r["ops_per_image"] for r in runs]))
        cpu_mean = float(np.mean([r["cpu_time_s"] for r in runs]))
        cpu_std = float(np.std([r["cpu_time_s"] for r in runs]))

        summary_variants[variant] = {
            "variant": variant,
            "n_seeds": len(runs),
            "final_avg_task_acc_pct_mean": avg_acc,
            "final_avg_task_acc_pct_std": std_acc,
            "forgetting_pp_mean": avg_forget,
            "forgetting_pp_std": std_forget,
            "bwt_pp_mean": avg_bwt,
            "active_sparsity_pct": sparsity,
            "episodic_bytes": ep_bytes,
            "episodic_kib": ep_kib,
            "total_resident_bytes": tot_bytes,
            "total_resident_mb": tot_mb,
            "ops_per_image": ops_img,
            "cpu_time_s_mean": cpu_mean,
            "cpu_time_s_std": cpu_std,
            "per_seed": runs,
        }
        csv_rows.append(
            {
                "variant": variant,
                "n_seeds": len(runs),
                "final_avg_task_acc_pct_mean": round(avg_acc, 4),
                "final_avg_task_acc_pct_std": round(std_acc, 4),
                "forgetting_pp_mean": round(avg_forget, 4),
                "forgetting_pp_std": round(std_forget, 4),
                "bwt_pp_mean": round(avg_bwt, 4),
                "active_sparsity_pct": round(sparsity, 4),
                "episodic_bytes": ep_bytes,
                "episodic_kib": round(ep_kib, 4),
                "total_resident_bytes": tot_bytes,
                "total_resident_mb": round(tot_mb, 4),
                "ops_per_image": ops_img,
                "cpu_time_s_mean": round(cpu_mean, 4),
                "cpu_time_s_std": round(cpu_std, 4),
            }
        )
        print(
            f"[ablation] {variant:18s} | AvgAcc={avg_acc:.2f} +/- {std_acc:.2f}% | "
            f"Forget={avg_forget:.2f} +/- {std_forget:.2f} pp | Sparsity={sparsity:.2f}%",
            flush=True,
        )

    payload = {"mode": mode, "seeds": selected_seeds, "variants": summary_variants}
    atomic_write_json(out_root / "ablation_results.json", payload)
    atomic_write_csv(out_root / "ablation_results.csv", csv_rows)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled MemCortex Split-MNIST ablations.")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="experiments/results")
    parser.add_argument("--no-sleep", action="store_true")
    parser.add_argument("--no-kwta", action="store_true")
    parser.add_argument("--no-metaplasticity", action="store_true")
    parser.add_argument("--no-dual-readout", action="store_true")
    args = parser.parse_args()

    chosen: list[str] = []
    if args.no_sleep:
        chosen.append("no_sleep")
    if args.no_kwta:
        chosen.append("no_kwta")
    if args.no_metaplasticity:
        chosen.append("no_metaplasticity")
    if args.no_dual_readout:
        chosen.append("no_dual_readout")
    variants = ["full", *chosen] if chosen else list(ABLATION_VARIANTS)

    run_ablation_study(
        mode=args.mode,
        variants=variants,
        seeds=args.seeds,
        synthetic=args.synthetic,
        data_path=args.data_path,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
