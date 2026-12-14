"""Tests for zero-dependency SVG figure generation from JSON artifacts."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from experiments.plot_results import generate_all_figures


def test_generate_all_svg_figures_valid_xml_and_metrics(tmp_path: Path) -> None:
    """plot_results must emit 4 well-formed SVGs directly from saved JSON artifacts."""
    out_figs = tmp_path / "figures"
    generated = generate_all_figures(
        results_dir="experiments/results",
        figures_dir=out_figs,
    )
    assert len(generated) == 4
    expected_names = {
        "split_mnist_accuracy_vs_forgetting.svg",
        "resident_memory_vs_accuracy.svg",
        "ablation_impact.svg",
        "split_fashion_mnist_comparison.svg",
    }
    assert {p.name for p in generated} == expected_names

    for svg_path in generated:
        assert svg_path.is_file()
        content = svg_path.read_text(encoding="utf-8")
        root = ET.fromstring(content)
        assert root.tag.endswith("svg")
        assert len(content) > 1000

    mnist_svg = (out_figs / "split_mnist_accuracy_vs_forgetting.svg").read_text(encoding="utf-8")
    assert "DER++-300" in mnist_svg
    assert "MemCortex (Ours)" in mnist_svg
