"""Tests for multi-benchmark runners, safe per-seed resume, and ablation study."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from experiments.ablation_study import run_ablation_study
from experiments.run_benchmarks import run_benchmarks


def test_resumable_quick_synthetic_benchmarks_across_all_suites(tmp_path: Path) -> None:
    """run_benchmarks must execute all 3 benchmarks, emit JSON/CSV, and safely resume."""
    out_dir = tmp_path / "results"
    learners = ["MemCortex", "NaiveSGD", "BudgetedReplay", "DERPP300"]

    first = run_benchmarks(
        mode="quick",
        benchmarks=["split_mnist", "split_fashion_mnist", "concept_drift"],
        learners=learners,
        seeds=[42],
        synthetic=True,
        output_dir=out_dir,
    )
    assert set(first) == {"split_mnist", "split_fashion_mnist", "concept_drift"}

    for bench in ("split_mnist", "split_fashion_mnist", "concept_drift"):
        json_path = out_dir / f"{bench}_results.json"
        csv_path = out_dir / f"{bench}_results.csv"
        assert json_path.is_file()
        assert csv_path.is_file()

        data = json.loads(json_path.read_text(encoding="utf-8"))
        assert set(data["learners"]) == set(learners)
        for name in ("MemCortex", "BudgetedReplay"):
            assert data["learners"][name]["episodic_kib_mean"] <= 64.0

        with csv_path.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == len(learners)

    # Record mtime of existing seed=42 checkpoint and resume adding seed=101
    ckpt_42 = out_dir / "checkpoints" / "split_mnist" / "MemCortex_seed42.json"
    mtime_before = ckpt_42.stat().st_mtime_ns

    resumed = run_benchmarks(
        mode="quick",
        benchmarks=["split_mnist"],
        learners=["MemCortex", "NaiveSGD"],
        seeds=[42, 101],
        synthetic=True,
        output_dir=out_dir,
    )
    # Seed=42 checkpoint must NOT be recomputed on resume
    assert ckpt_42.stat().st_mtime_ns == mtime_before
    assert resumed["split_mnist"]["learners"]["MemCortex"]["n_seeds"] == 2
    assert resumed["split_mnist"]["learners"]["MemCortex"]["seeds"] == [42, 101]


def test_ablation_study_all_conditions_quick_synthetic(tmp_path: Path) -> None:
    """ablation_study must execute full and all 4 controlled ablations with valid metrics."""
    out_dir = tmp_path / "ablation"
    res = run_ablation_study(
        mode="quick",
        seeds=[42],
        synthetic=True,
        output_dir=out_dir,
    )
    variants = res["variants"]
    assert set(variants) == {
        "full",
        "no_sleep",
        "no_kwta",
        "no_metaplasticity",
        "no_dual_readout",
    }
    assert variants["full"]["episodic_kib"] <= 64.0
    assert variants["full"]["total_resident_mb"] < 4.0
    assert variants["no_kwta"]["active_sparsity_pct"] > 20.0
    assert (out_dir / "ablation_results.json").is_file()
    assert (out_dir / "ablation_results.csv").is_file()
