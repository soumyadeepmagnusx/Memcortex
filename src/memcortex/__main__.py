"""Command-line entrypoint for MemCortex diagnostics, quickstart, and self-contained checks."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import warnings
from collections.abc import Sequence
from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from memcortex import __version__
from memcortex.config import EPISODIC_HARD_LIMIT_BYTES, RESIDENT_HARD_LIMIT_BYTES, Config
from memcortex.model import DualPathwayModel


def _make_synthetic_tasks(
    *,
    seed: int = 42,
    n_classes: int = 10,
    n_train_per_class: int = 120,
    n_test_per_class: int = 40,
) -> tuple[
    list[tuple[NDArray[np.float32], NDArray[np.int64]]],
    NDArray[np.float32],
    NDArray[np.int64],
]:
    """Generate deterministic 28x28 multi-task data without external dataset downloads."""
    rng = np.random.default_rng(seed)
    templates = np.zeros((n_classes, 28, 28), dtype=np.float32)
    for c in range(n_classes):
        r0 = 3 + (c % 5) * 4
        c0 = 4 + (c // 5) * 10
        templates[c, r0 : r0 + 7, c0 : c0 + 8] = 1.0
        templates[c, 5 + c : 7 + c, 4:24] = 0.65

    tasks: list[tuple[NDArray[np.float32], NDArray[np.int64]]] = []
    test_xs: list[NDArray[np.float32]] = []
    test_ys: list[NDArray[np.int64]] = []

    for task_id in range(n_classes // 2):
        c_a, c_b = 2 * task_id, 2 * task_id + 1
        tr_xs, tr_ys = [], []
        for cls in (c_a, c_b):
            base = templates[cls].reshape(1, 784)
            tr_noise = rng.normal(0.0, 0.24, size=(n_train_per_class, 784)).astype(np.float32)
            tr_xs.append(np.clip(base + tr_noise, 0.0, 1.0))
            tr_ys.append(np.full(n_train_per_class, cls, dtype=np.int64))

            te_noise = rng.normal(0.0, 0.24, size=(n_test_per_class, 784)).astype(np.float32)
            test_xs.append(np.clip(base + te_noise, 0.0, 1.0))
            test_ys.append(np.full(n_test_per_class, cls, dtype=np.int64))

        tasks.append((np.vstack(tr_xs), np.concatenate(tr_ys)))

    return tasks, np.vstack(test_xs), np.concatenate(test_ys)


def _cmd_info(*, as_json: bool = False) -> int:
    presets: dict[str, dict[str, Any]] = {}
    for name, cfg in (
        ("vision_28x28", Config.vision_28x28()),
        ("streaming", Config.streaming()),
        ("lightweight", Config.lightweight()),
    ):
        model = DualPathwayModel.from_config(cfg)
        rb = model.resident_bytes()
        ops = model.active_synaptic_ops_per_image()
        presets[name] = {
            "input_dim": cfg.input_dim,
            "n_classes": cfg.n_classes,
            "sdr_dim": cfg.sdr_dim,
            "k_active": cfg.k_active,
            "active_sparsity_pct": round(cfg.active_sparsity * 100.0, 4),
            "episodic_bytes": int(rb["episodic_bytes"]),
            "episodic_kib": round(float(rb["episodic_bytes"]) / 1024.0, 3),
            "total_resident_bytes": int(rb["total_bytes"]),
            "total_resident_mb": round(float(rb["total_mb"]), 4),
            "ops_per_image": int(ops["total_synaptic_ops"]),
            "ops_compression_ratio": round(float(ops["ops_compression_ratio"]), 2),
        }

    payload = {
        "package": "memcortex",
        "version": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "torch_loaded": "torch" in sys.modules,
        "tensorflow_loaded": "tensorflow" in sys.modules,
        "episodic_hard_limit_bytes": EPISODIC_HARD_LIMIT_BYTES,
        "resident_hard_limit_bytes": RESIDENT_HARD_LIMIT_BYTES,
        "presets": presets,
    }
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"MemCortex v{__version__} | Python {payload['python']} | "
            f"NumPy {np.__version__} | Numba {numba.__version__}"
        )
        print("DL Frameworks: zero (torch=False, tensorflow=False)")
        for name, info in presets.items():
            print(
                f"  - {name:12s}: sdr={info['sdr_dim']} k={info['k_active']} "
                f"({info['active_sparsity_pct']:.2f}% active) | "
                f"episodic={info['episodic_kib']:.2f} KiB | "
                f"total={info['total_resident_mb']:.4f} MB | "
                f"ops/img={info['ops_per_image']} ({info['ops_compression_ratio']:.1f}x)"
            )
    return 0


def _cmd_quickstart(*, seed: int = 42) -> int:
    cfg = Config.vision_28x28(n_classes=6, seed=seed)
    model = DualPathwayModel.from_config(cfg)
    tasks, x_te, y_te = _make_synthetic_tasks(seed=seed, n_classes=6)

    t0 = time.perf_counter()
    for t_id, (x_tr, y_tr) in enumerate(tasks):
        model.fit_task(x_tr, y_tr, task_id=t_id)
    metrics = model.evaluate(x_te, y_te)
    elapsed = time.perf_counter() - t0

    rb = metrics["resident_bytes"]
    ops = metrics["ops_per_image"]
    print(
        f"[quickstart] 3 tasks (6 classes) | Accuracy={metrics['accuracy_pct']:.2f}% | "
        f"Episodic={rb['episodic_bytes'] / 1024.0:.2f} KiB | "
        f"TotalRAM={rb['total_mb']:.4f} MB | "
        f"Ops/img={ops['total_synaptic_ops']} ({ops['ops_compression_ratio']:.1f}x) | "
        f"Time={elapsed:.2f}s"
    )
    return 0


def _eval_split_variant(
    *,
    seed: int,
    consolidate: bool,
    preset: str = "vision_28x28",
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    extra = overrides or {}
    cfg = (
        Config.lightweight(n_classes=10, seed=seed, **extra)
        if preset == "lightweight"
        else Config.vision_28x28(n_classes=10, seed=seed, **extra)
    )
    model = DualPathwayModel.from_config(cfg)
    tasks, x_te, y_te = _make_synthetic_tasks(
        seed=seed,
        n_classes=10,
        n_train_per_class=100,
        n_test_per_class=40,
    )
    t0 = time.perf_counter()
    acc_mat = np.zeros((5, 5), dtype=np.float64)
    for t_id, (x_tr, y_tr) in enumerate(tasks):
        model.fit_task(x_tr, y_tr, task_id=t_id, consolidate=consolidate)
        for eval_t in range(t_id + 1):
            c0, c1 = 2 * eval_t, 2 * eval_t + 1
            mask = (y_te == c0) | (y_te == c1)
            acc_mat[t_id, eval_t] = float(
                model.evaluate(x_te[mask], y_te[mask])["accuracy_pct"]
            )
    elapsed = time.perf_counter() - t0
    rb = model.resident_bytes()
    ops = model.active_synaptic_ops_per_image()
    return {
        "avg_task_acc_pct": float(acc_mat[-1, :].mean()),
        "forgetting_pp": float(np.mean([acc_mat[k, k] - acc_mat[-1, k] for k in range(4)])),
        "episodic_kib": float(rb["episodic_bytes"]) / 1024.0,
        "total_mb": float(rb["total_mb"]),
        "sparsity_pct": cfg.active_sparsity * 100.0,
        "ops_per_image": int(ops["total_synaptic_ops"]),
        "cpu_time_s": elapsed,
    }


def _cmd_benchmark_quick(*, seed: int = 42, as_json: bool = False) -> int:
    results = {
        "vision_28x28": _eval_split_variant(seed=seed, consolidate=True, preset="vision_28x28"),
        "lightweight": _eval_split_variant(seed=seed, consolidate=True, preset="lightweight"),
    }
    if as_json:
        print(json.dumps(results, indent=2))
    else:
        for name, res in results.items():
            print(
                f"[benchmark-quick] {name:12s} | AvgAcc={res['avg_task_acc_pct']:.2f}% | "
                f"Forget={res['forgetting_pp']:.2f} pp | "
                f"Ep={res['episodic_kib']:.2f} KiB | RAM={res['total_mb']:.4f} MB | "
                f"Time={res['cpu_time_s']:.2f}s"
            )
    return 0


def _cmd_benchmark_ablation(*, seed: int = 42, as_json: bool = False) -> int:
    variants: list[tuple[str, bool, dict[str, Any]]] = [
        ("full", True, {}),
        ("no_sleep", False, {"replay_steps": 0}),
        ("no_kwta", True, {"k_active": 1024}),
        ("no_metaplasticity", True, {"metaplasticity_strength": 0.0, "neuromod_gain": 0.0}),
        ("no_dual_readout", True, {"episodic_blend_weight": 0.0}),
    ]
    out: dict[str, dict[str, Any]] = {}
    for name, consolidate, overrides in variants:
        res = _eval_split_variant(seed=seed, consolidate=consolidate, overrides=overrides)
        out[name] = res
        if not as_json:
            print(
                f"[benchmark-ablation] {name:18s} | AvgAcc={res['avg_task_acc_pct']:.2f}% | "
                f"Forget={res['forgetting_pp']:.2f} pp | Sparsity={res['sparsity_pct']:.2f}% | "
                f"Ep={res['episodic_kib']:.2f} KiB"
            )
    if as_json:
        print(json.dumps(out, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the MemCortex CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="memcortex",
        description="MemCortex: CPU-native neuromorphic continual learning CLI.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Print package, runtime, and preset memory budgets.")
    p_info.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_quick = sub.add_parser("quickstart", help="Run a minimal 3-task continual learning demo.")
    p_quick.add_argument("--seed", type=int, default=42)

    p_bquick = sub.add_parser("benchmark-quick", help="Run a fast synthetic 5-task verification.")
    p_bquick.add_argument("--seed", type=int, default=42)
    p_bquick.add_argument("--json", action="store_true")

    p_babl = sub.add_parser("benchmark-ablation", help="Run a fast synthetic 5-task ablation.")
    p_babl.add_argument("--seed", type=int, default=42)
    p_babl.add_argument("--json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    warnings.simplefilter("error", numba.NumbaWarning)
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "info":
        return _cmd_info(as_json=bool(args.json))
    if args.command == "quickstart":
        return _cmd_quickstart(seed=int(args.seed))
    if args.command == "benchmark-quick":
        return _cmd_benchmark_quick(seed=int(args.seed), as_json=bool(args.json))
    if args.command == "benchmark-ablation":
        return _cmd_benchmark_ablation(seed=int(args.seed), as_json=bool(args.json))
    parser.error(f"Unknown command: {args.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
