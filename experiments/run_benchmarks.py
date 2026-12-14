"""Resumable multi-benchmark runner (Split-MNIST, Split-Fashion-MNIST, Concept Drift)."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numba
import numpy as np

from experiments.common import (
    ALL_LEARNER_NAMES,
    atomic_write_csv,
    atomic_write_json,
    build_learner,
    evaluate_concept_drift_learner,
    evaluate_split_learner,
    generate_concept_drift_stream,
    load_fashion_mnist_dataset,
    load_mnist_dataset,
)

BENCHMARK_NAMES: tuple[str, ...] = (
    "split_mnist",
    "split_fashion_mnist",
    "concept_drift",
)


def _aggregate_records(
    benchmark: str,
    learner_order: list[str],
    per_learner_runs: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    metric_keys = (
        ("final_avg_task_acc_pct", "overall_acc_pct", "forgetting_pp", "bwt_pp")
        if benchmark in ("split_mnist", "split_fashion_mnist")
        else ("prequential_acc_pct", "post_drift_acc_pct", "final_window_acc_pct")
    )
    common_keys = (
        "episodic_bytes",
        "episodic_kib",
        "total_resident_bytes",
        "total_resident_mb",
        "ops_per_image",
        "ops_compression_ratio",
        "cpu_time_s",
    )

    summary_learners: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for learner in learner_order:
        runs = sorted(per_learner_runs.get(learner, []), key=lambda r: int(r["seed"]))
        if not runs:
            continue
        agg: dict[str, Any] = {
            "learner": learner,
            "n_seeds": len(runs),
            "seeds": [int(r["seed"]) for r in runs],
        }
        csv_row: dict[str, Any] = {"benchmark": benchmark, "learner": learner, "n_seeds": len(runs)}

        for key in (*metric_keys, *common_keys):
            vals = np.asarray([float(r[key]) for r in runs], dtype=np.float64)
            mean_val = float(vals.mean())
            std_val = float(vals.std())
            agg[f"{key}_mean"] = mean_val
            agg[f"{key}_std"] = std_val
            csv_row[f"{key}_mean"] = round(mean_val, 4)
            csv_row[f"{key}_std"] = round(std_val, 4)

        agg["per_seed"] = runs
        summary_learners[learner] = agg
        csv_rows.append(csv_row)

    return {"benchmark": benchmark, "learners": summary_learners}, csv_rows


def _load_valid_checkpoint(ckpt_path: Path) -> dict[str, Any] | None:
    if not ckpt_path.is_file():
        return None
    try:
        parsed = json.loads(ckpt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, dict) or "seed" not in parsed or "learner" not in parsed:
        return None
    return parsed


def run_benchmarks(
    *,
    mode: str = "quick",
    benchmarks: list[str] | None = None,
    learners: list[str] | None = None,
    seeds: list[int] | None = None,
    synthetic: bool = False,
    mnist_path: str | Path | None = None,
    fmnist_path: str | Path | None = None,
    output_dir: str | Path = "experiments/results",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute requested continual learning benchmarks with safe per-seed resume."""
    warnings.simplefilter("error", numba.NumbaWarning)

    selected_benchmarks = (
        list(BENCHMARK_NAMES)
        if not benchmarks or "all" in benchmarks
        else list(dict.fromkeys(benchmarks))
    )
    selected_learners = (
        list(ALL_LEARNER_NAMES)
        if not learners or "all" in learners
        else list(dict.fromkeys(learners))
    )
    if seeds is not None and len(seeds) > 0:
        selected_seeds = list(seeds)
    elif mode == "full":
        selected_seeds = list(range(10))
    else:
        selected_seeds = [42]

    is_quick = mode == "quick"
    train_cap = 200 if is_quick else None
    test_cap = 60 if is_quick else None
    drift_steps = 640 if is_quick else 1600

    out_root = Path(output_dir)
    ckpt_root = out_root / "checkpoints"
    all_outputs: dict[str, Any] = {}

    for bench in selected_benchmarks:
        if bench == "split_mnist":
            x_tr, y_tr, x_te, y_te = load_mnist_dataset(
                mnist_path,
                synthetic=synthetic,
                n_train_per_class=train_cap,
                n_test_per_class=test_cap,
            )
            vision = True
            input_dim = 784
            n_classes = 10
        elif bench == "split_fashion_mnist":
            x_tr, y_tr, x_te, y_te = load_fashion_mnist_dataset(
                fmnist_path,
                synthetic=synthetic,
                n_train_per_class=train_cap,
                n_test_per_class=test_cap,
            )
            vision = True
            input_dim = 784
            n_classes = 10
        elif bench == "concept_drift":
            vision = False
            input_dim = 64
            n_classes = 4
        else:
            raise ValueError(f"Unknown benchmark {bench!r}")

        per_learner_runs: dict[str, list[dict[str, Any]]] = {name: [] for name in selected_learners}
        for learner_name in selected_learners:
            for seed in selected_seeds:
                ckpt_path = ckpt_root / bench / f"{learner_name}_seed{seed}.json"
                cached = None if overwrite else _load_valid_checkpoint(ckpt_path)
                if cached is not None:
                    res = cached
                    print(f"[{bench}] {learner_name:15s} seed={seed:2d} (resumed)", flush=True)
                else:
                    learner = build_learner(
                        learner_name,
                        input_dim=input_dim,
                        n_classes=n_classes,
                        seed=seed,
                        vision=vision,
                        quick=is_quick,
                    )
                    if bench in ("split_mnist", "split_fashion_mnist"):
                        res = evaluate_split_learner(learner, x_tr, y_tr, x_te, y_te)
                    else:
                        x_s, y_s, regimes = generate_concept_drift_stream(
                            seed=seed,
                            n_steps=drift_steps,
                            input_dim=input_dim,
                            n_classes=n_classes,
                        )
                        res = evaluate_concept_drift_learner(learner, x_s, y_s, regimes)
                    res["benchmark"] = bench
                    res["learner"] = learner_name
                    res["seed"] = seed
                    atomic_write_json(ckpt_path, res)
                    if bench in ("split_mnist", "split_fashion_mnist"):
                        print(
                            f"[{bench}] {learner_name:15s} seed={seed:2d} | "
                            f"Acc={res['final_avg_task_acc_pct']:.2f}% | "
                            f"Forget={res['forgetting_pp']:.2f} pp | "
                            f"Ep={res['episodic_kib']:.2f} KiB | "
                            f"RAM={res['total_resident_mb']:.3f} MB",
                            flush=True,
                        )
                    else:
                        print(
                            f"[{bench}] {learner_name:15s} seed={seed:2d} | "
                            f"Preq={res['prequential_acc_pct']:.2f}% | "
                            f"PostDrift={res['post_drift_acc_pct']:.2f}% | "
                            f"Ep={res['episodic_kib']:.2f} KiB",
                            flush=True,
                        )

                per_learner_runs[learner_name].append(res)
                agg_json, csv_rows = _aggregate_records(bench, selected_learners, per_learner_runs)
                atomic_write_json(out_root / f"{bench}_results.json", agg_json)
                atomic_write_csv(out_root / f"{bench}_results.csv", csv_rows)

        final_agg, _ = _aggregate_records(bench, selected_learners, per_learner_runs)
        all_outputs[bench] = final_agg

    return all_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run resumable MemCortex benchmarks.")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["all"],
        choices=["all", *BENCHMARK_NAMES],
    )
    parser.add_argument(
        "--learners",
        nargs="+",
        default=["all"],
        choices=["all", *ALL_LEARNER_NAMES],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--mnist-path", type=str, default=None)
    parser.add_argument("--fmnist-path", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="experiments/results")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    run_benchmarks(
        mode=args.mode,
        benchmarks=args.benchmarks,
        learners=args.learners,
        seeds=args.seeds,
        synthetic=args.synthetic,
        mnist_path=args.mnist_path,
        fmnist_path=args.fmnist_path,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
