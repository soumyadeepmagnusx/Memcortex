"""Zero-dependency publication-grade SVG chart generator from experiment JSON artifacts."""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.common import atomic_write_text

DISPLAY_NAMES: dict[str, str] = {
    "MemCortex": "MemCortex (Ours)",
    "DERPP300": "DER++-300",
    "Replay300": "Replay-300",
    "BudgetedReplay": "Budgeted Replay (<=64 KiB)",
    "LwF": "LwF",
    "OnlineEWC": "Online EWC",
    "OnlineSI": "Online SI",
    "NaiveSGD": "Naive SGD",
}

ABLATION_LABELS: dict[str, str] = {
    "full": "Full MemCortex",
    "no_dual_readout": "w/o Dual Readout",
    "no_metaplasticity": "w/o Metaplasticity",
    "no_sleep": "w/o Sleep Replay",
    "no_kwta": "w/o k-WTA Sparsity",
}

LEARNER_COLORS: dict[str, str] = {
    "MemCortex": "#0f766e",
    "DERPP300": "#2563eb",
    "Replay300": "#4f46e5",
    "BudgetedReplay": "#d97706",
    "LwF": "#7c3aed",
    "OnlineEWC": "#64748b",
    "OnlineSI": "#475569",
    "NaiveSGD": "#94a3b8",
}


def _svg_header(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
        "<defs>",
        "  <style>",
        "    .bg { fill: #ffffff; }",
        "    .panel { fill: #f8fafc; stroke: #cbd5e1; stroke-width: 1; }",
        "    .title { font-family: 'Segoe UI', Arial, sans-serif; font-size: 18px; "
        "font-weight: 700; fill: #0f172a; }",
        "    .subtitle { font-family: 'Segoe UI', Arial, sans-serif; font-size: 12px; "
        "fill: #475569; }",
        "    .panel-title { font-family: 'Segoe UI', Arial, sans-serif; font-size: 13.5px; "
        "font-weight: 700; fill: #1e293b; }",
        "    .axis-label { font-family: 'Segoe UI', Arial, sans-serif; font-size: 11px; "
        "fill: #334155; }",
        "    .tick { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.5px; "
        "fill: #475569; }",
        "    .value { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.5px; "
        "font-weight: 600; fill: #0f172a; }",
        "    .ref-label { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10px; "
        "font-weight: 600; }",
        "    .grid { stroke: #e2e8f0; stroke-width: 1; }",
        "    .axis { stroke: #64748b; stroke-width: 1.2; }",
        "    .err { stroke: #0f172a; stroke-width: 1.4; }",
        "  </style>",
        "</defs>",
        f'<rect class="bg" x="0" y="0" width="{width}" height="{height}" rx="8" />',
    ]


def _draw_horizontal_bar_panel(
    lines: list[str],
    *,
    x0: float,
    y0: float,
    w: float,
    h: float,
    panel_title: str,
    x_axis_label: str,
    labels: list[str],
    means: list[float],
    stds: list[float],
    colors: list[str],
    x_max: float,
    x_ticks: list[float],
    ref_lines: list[tuple[float, str, str]],
    value_fmt: str = "{:.1f}",
    show_y_labels: bool = True,
) -> None:
    lines.append(
        f'<rect class="panel" x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" rx="6" />'
    )
    lines.append(
        f'<text class="panel-title" x="{x0 + 14:.1f}" y="{y0 + 22:.1f}">'
        f"{html.escape(panel_title)}</text>"
    )

    pad_l = 165.0 if show_y_labels else 26.0
    pad_r = 72.0
    pad_t = 40.0
    pad_b = 46.0
    px = x0 + pad_l
    py = y0 + pad_t
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    def x_pos(val: float) -> float:
        return px + (max(0.0, min(val, x_max)) / x_max) * pw

    # Grid & X ticks
    for tick in x_ticks:
        tx = x_pos(tick)
        lines.append(
            f'<line class="grid" x1="{tx:.1f}" y1="{py:.1f}" x2="{tx:.1f}" y2="{py + ph:.1f}" />'
        )
        lines.append(
            f'<text class="tick" x="{tx:.1f}" y="{py + ph + 16:.1f}" text-anchor="middle">'
            f"{tick:g}</text>"
        )

    lines.append(
        f'<line class="axis" x1="{px:.1f}" y1="{py:.1f}" x2="{px:.1f}" y2="{py + ph:.1f}" />'
    )
    lines.append(
        f'<line class="axis" x1="{px:.1f}" y1="{py + ph:.1f}" '
        f'x2="{px + pw:.1f}" y2="{py + ph:.1f}" />'
    )
    lines.append(
        f'<text class="axis-label" x="{px + pw / 2:.1f}" y="{y0 + h - 10:.1f}" '
        f'text-anchor="middle">{html.escape(x_axis_label)}</text>'
    )

    n_bars = len(labels)
    slot_h = ph / float(max(1, n_bars))
    bar_h = min(24.0, slot_h * 0.62)

    for idx, (lab, mean_v, std_v, col) in enumerate(
        zip(labels, means, stds, colors, strict=True)
    ):
        cy = py + (idx + 0.5) * slot_h
        by = cy - bar_h / 2.0
        bw = max(1.5, x_pos(mean_v) - px)
        if show_y_labels:
            weight = 'font-weight="700"' if idx == 0 else ""
            lines.append(
                f'<text class="axis-label" {weight} x="{px - 8:.1f}" y="{cy + 4:.1f}" '
                f'text-anchor="end">{html.escape(lab)}</text>'
            )
        lines.append(
            f'<rect x="{px:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" '
            f'fill="{col}" rx="3" />'
        )
        if std_v > 0.0:
            ex_lo = x_pos(max(0.0, mean_v - std_v))
            ex_hi = x_pos(min(x_max, mean_v + std_v))
            lines.append(
                f'<line class="err" x1="{ex_lo:.1f}" y1="{cy:.1f}" '
                f'x2="{ex_hi:.1f}" y2="{cy:.1f}" />'
            )
            lines.append(
                f'<line class="err" x1="{ex_lo:.1f}" y1="{cy - 3.5:.1f}" '
                f'x2="{ex_lo:.1f}" y2="{cy + 3.5:.1f}" />'
            )
            lines.append(
                f'<line class="err" x1="{ex_hi:.1f}" y1="{cy - 3.5:.1f}" '
                f'x2="{ex_hi:.1f}" y2="{cy + 3.5:.1f}" />'
            )

        val_txt = value_fmt.format(mean_v)
        if std_v > 0.0:
            val_txt = f"{val_txt} ± {std_v:.2f}"
        label_x = max(x_pos(mean_v + std_v), px + bw) + 6.0
        lines.append(
            f'<text class="value" x="{label_x:.1f}" y="{cy + 3.5:.1f}">'
            f"{html.escape(val_txt)}</text>"
        )

    # Reference vertical dashed thresholds
    for idx_r, (r_val, r_label, r_col) in enumerate(ref_lines):
        rx = x_pos(r_val)
        lines.append(
            f'<line x1="{rx:.1f}" y1="{py:.1f}" x2="{rx:.1f}" y2="{py + ph:.1f}" '
            f'stroke="{r_col}" stroke-width="1.5" stroke-dasharray="5,4" />'
        )
        ly = py + 11.0 + idx_r * 13.0
        anchor = "end" if rx > px + pw * 0.72 else "start"
        dx = -5.0 if anchor == "end" else 5.0
        lines.append(
            f'<text class="ref-label" x="{rx + dx:.1f}" y="{ly:.1f}" '
            f'text-anchor="{anchor}" fill="{r_col}">{html.escape(r_label)}</text>'
        )


def plot_split_accuracy_and_forgetting(
    results: dict[str, Any],
    *,
    title: str,
    subtitle: str,
    out_path: Path,
    include_mnema_refs: bool = True,
) -> Path:
    """Render two-panel Accuracy (%) vs Forgetting (pp) bar comparison SVG."""
    learners_map: dict[str, Any] = results["learners"]
    ordered = sorted(
        learners_map.values(),
        key=lambda r: float(r["final_avg_task_acc_pct_mean"]),
        reverse=True,
    )
    names = [str(r["learner"]) for r in ordered]
    labels = [DISPLAY_NAMES.get(n, n) for n in names]
    acc_m = [float(r["final_avg_task_acc_pct_mean"]) for r in ordered]
    acc_s = [float(r["final_avg_task_acc_pct_std"]) for r in ordered]
    fg_m = [float(r["forgetting_pp_mean"]) for r in ordered]
    fg_s = [float(r["forgetting_pp_std"]) for r in ordered]
    colors = [LEARNER_COLORS.get(n, "#475569") for n in names]

    width, height = 1040, 460
    lines = _svg_header(width, height, title)
    lines.append(f'<text class="title" x="24" y="34">{html.escape(title)}</text>')
    lines.append(f'<text class="subtitle" x="24" y="54">{html.escape(subtitle)}</text>')

    acc_refs = (
        [(80.0, "Target >80%", "#0f766e"), (77.12, "MNEMA 77.12%", "#b45309")]
        if include_mnema_refs
        else []
    )
    fg_refs = (
        [(6.0, "Target <6 pp", "#0f766e"), (6.53, "MNEMA 6.53 pp", "#b45309")]
        if include_mnema_refs
        else []
    )

    _draw_horizontal_bar_panel(
        lines,
        x0=20.0,
        y0=72.0,
        w=545.0,
        h=368.0,
        panel_title="Final Average Task Accuracy (% ↑ higher is better)",
        x_axis_label="Accuracy (%)",
        labels=labels,
        means=acc_m,
        stds=acc_s,
        colors=colors,
        x_max=100.0,
        x_ticks=[0, 20, 40, 60, 80, 100],
        ref_lines=acc_refs,
        show_y_labels=True,
    )
    _draw_horizontal_bar_panel(
        lines,
        x0=580.0,
        y0=72.0,
        w=440.0,
        h=368.0,
        panel_title="Average Forgetting (pp ↓ lower is better)",
        x_axis_label="Forgetting (percentage points)",
        labels=labels,
        means=fg_m,
        stds=fg_s,
        colors=colors,
        x_max=110.0,
        x_ticks=[0, 20, 40, 60, 80, 100],
        ref_lines=fg_refs,
        show_y_labels=False,
    )
    lines.append("</svg>")
    atomic_write_text(out_path, "\n".join(lines) + "\n")
    return out_path


def plot_resident_memory_vs_accuracy(
    results: dict[str, Any],
    *,
    out_path: Path,
) -> Path:
    """Render Total Resident Array Payload (MB) vs Final Accuracy (%) Pareto SVG."""
    learners_map: dict[str, Any] = results["learners"]
    width, height = 880, 500
    title = "Split-MNIST (10 Seeds): Total Resident Memory Payload vs. Accuracy"
    subtitle = (
        "Pareto frontier of resident NumPy array payload (MB) vs. task-agnostic accuracy; "
        "MemCortex beats all baselines under <4.0 MB & <=64 KiB episodic limits."
    )
    lines = _svg_header(width, height, title)
    lines.append(f'<text class="title" x="24" y="34">{html.escape(title)}</text>')
    lines.append(f'<text class="subtitle" x="24" y="54">{html.escape(subtitle)}</text>')

    lines.append('<rect class="panel" x="24" y="72" width="832" height="404" rx="6" />')
    px, py, pw, ph = 92.0, 96.0, 730.0, 326.0
    x_max = 6.2
    y_max = 100.0

    def x_pos(mb: float) -> float:
        return px + (mb / x_max) * pw

    def y_pos(acc: float) -> float:
        return py + ph - (acc / y_max) * ph

    # Shaded Pareto target quadrant (< 4.0 MB, > 80.0% accuracy)
    qx1 = x_pos(0.0)
    qx2 = x_pos(4.0)
    qy1 = y_pos(100.0)
    qy2 = y_pos(80.0)
    lines.append(
        f'<rect x="{qx1:.1f}" y="{qy1:.1f}" width="{qx2 - qx1:.1f}" '
        f'height="{qy2 - qy1:.1f}" fill="#ccfbf1" fill-opacity="0.45" />'
    )
    lines.append(
        f'<text class="ref-label" x="{qx1 + 10:.1f}" y="{qy1 + 16:.1f}" '
        'fill="#0f766e">Target Region (&gt;80% Acc, &lt;4.0 MB)</text>'
    )

    for mb_tick in [0, 1, 2, 3, 4, 5, 6]:
        tx = x_pos(float(mb_tick))
        lines.append(
            f'<line class="grid" x1="{tx:.1f}" y1="{py:.1f}" '
            f'x2="{tx:.1f}" y2="{py + ph:.1f}" />'
        )
        lines.append(
            f'<text class="tick" x="{tx:.1f}" y="{py + ph + 17:.1f}" text-anchor="middle">'
            f"{mb_tick} MB</text>"
        )

    for acc_tick in [0, 20, 40, 60, 80, 100]:
        ty = y_pos(float(acc_tick))
        lines.append(
            f'<line class="grid" x1="{px:.1f}" y1="{ty:.1f}" '
            f'x2="{px + pw:.1f}" y2="{ty:.1f}" />'
        )
        lines.append(
            f'<text class="tick" x="{px - 8:.1f}" y="{ty + 4:.1f}" text-anchor="end">'
            f"{acc_tick}%</text>"
        )

    lines.append(
        f'<line class="axis" x1="{px:.1f}" y1="{py:.1f}" x2="{px:.1f}" y2="{py + ph:.1f}" />'
    )
    lines.append(
        f'<line class="axis" x1="{px:.1f}" y1="{py + ph:.1f}" '
        f'x2="{px + pw:.1f}" y2="{py + ph:.1f}" />'
    )
    lines.append(
        f'<text class="axis-label" x="{px + pw / 2:.1f}" y="{py + ph + 40:.1f}" '
        'text-anchor="middle">Total Resident NumPy Array Payload (MB ↓ lower is better)</text>'
    )
    lines.append(
        f'<text class="axis-label" x="42" y="{py + ph / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 42 {py + ph / 2:.1f})">Final Average Task Accuracy (% ↑)</text>'
    )

    # Budget threshold lines
    x_4mb = x_pos(4.0)
    y_80 = y_pos(80.0)
    lines.append(
        f'<line x1="{x_4mb:.1f}" y1="{py:.1f}" x2="{x_4mb:.1f}" y2="{py + ph:.1f}" '
        'stroke="#0f766e" stroke-width="1.5" stroke-dasharray="5,4" />'
    )
    lines.append(
        f'<line x1="{px:.1f}" y1="{y_80:.1f}" x2="{px + pw:.1f}" y2="{y_80:.1f}" '
        'stroke="#0f766e" stroke-width="1.5" stroke-dasharray="5,4" />'
    )

    # MNEMA reference marker (4.39 MB, 77.12%)
    mx, my = x_pos(4.39), y_pos(77.12)
    lines.append(
        f'<polygon points="{mx:.1f},{my - 7:.1f} {mx + 7:.1f},{my:.1f} '
        f'{mx:.1f},{my + 7:.1f} {mx - 7:.1f},{my:.1f}" '
        'fill="#b45309" stroke="#ffffff" stroke-width="1.5" />'
    )
    lines.append(
        f'<text class="ref-label" x="{mx + 10:.1f}" y="{my + 4:.1f}" fill="#b45309">'
        "MNEMA Baseline (4.39 MB, 77.12%)</text>"
    )

    # Explicit non-overlapping label offsets (dx, dy, anchor)
    label_offsets: dict[str, tuple[float, float, str]] = {
        "MemCortex": (12.0, -8.0, "start"),
        "DERPP300": (12.0, -8.0, "start"),
        "Replay300": (12.0, 12.0, "start"),
        "BudgetedReplay": (12.0, 4.0, "start"),
        "LwF": (12.0, -10.0, "start"),
        "NaiveSGD": (-10.0, -10.0, "end"),
        "OnlineEWC": (12.0, 12.0, "start"),
        "OnlineSI": (-10.0, -10.0, "end"),
    }

    for name, rec in learners_map.items():
        mb = float(rec["total_resident_mb_mean"])
        acc = float(rec["final_avg_task_acc_pct_mean"])
        cx = x_pos(mb)
        cy = y_pos(acc)
        col = LEARNER_COLORS.get(name, "#475569")
        r = 8.0 if name == "MemCortex" else 6.0
        lines.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{col}" '
            'stroke="#ffffff" stroke-width="1.6" />'
        )
        dx, dy, anchor = label_offsets.get(name, (10.0, 4.0, "start"))
        d_name = DISPLAY_NAMES.get(name, name).replace(" (<=64 KiB)", "")
        lbl = f"{d_name} ({mb:.2f} MB, {acc:.1f}%)"
        weight = 'font-weight="700"' if name == "MemCortex" else ""
        lines.append(
            f'<text class="value" {weight} x="{cx + dx:.1f}" y="{cy + dy:.1f}" '
            f'text-anchor="{anchor}" fill="{col}">{html.escape(lbl)}</text>'
        )

    lines.append("</svg>")
    atomic_write_text(out_path, "\n".join(lines) + "\n")
    return out_path


def plot_ablation_impact(ablation_data: dict[str, Any], *, out_path: Path) -> Path:
    """Render controlled Split-MNIST ablation impact (Accuracy & Forgetting) SVG."""
    variants_map: dict[str, Any] = ablation_data["variants"]
    order = ["full", "no_dual_readout", "no_metaplasticity", "no_sleep", "no_kwta"]
    keys = [k for k in order if k in variants_map]
    labels = [ABLATION_LABELS.get(k, k) for k in keys]
    acc_m = [float(variants_map[k]["final_avg_task_acc_pct_mean"]) for k in keys]
    acc_s = [float(variants_map[k]["final_avg_task_acc_pct_std"]) for k in keys]
    fg_m = [float(variants_map[k]["forgetting_pp_mean"]) for k in keys]
    fg_s = [float(variants_map[k]["forgetting_pp_std"]) for k in keys]
    colors = [
        "#0f766e"
        if k == "full"
        else "#dc2626"
        if k in ("no_sleep", "no_kwta")
        else "#d97706"
        for k in keys
    ]

    width, height = 1020, 390
    title = "Controlled Split-MNIST Ablation Study (Full 60k/10k, 3 Seeds)"
    subtitle = (
        "Disabling k-WTA sparsity, sleep replay, or metaplasticity sharply degrades retention; "
        "all components preserve <= 64 KiB episodic & 0.92 MB total RAM."
    )
    lines = _svg_header(width, height, title)
    lines.append(f'<text class="title" x="24" y="34">{html.escape(title)}</text>')
    lines.append(f'<text class="subtitle" x="24" y="54">{html.escape(subtitle)}</text>')

    _draw_horizontal_bar_panel(
        lines,
        x0=20.0,
        y0=72.0,
        w=530.0,
        h=298.0,
        panel_title="Final Average Task Accuracy (% ↑)",
        x_axis_label="Accuracy (%)",
        labels=labels,
        means=acc_m,
        stds=acc_s,
        colors=colors,
        x_max=100.0,
        x_ticks=[0, 20, 40, 60, 80, 100],
        ref_lines=[(80.0, "Target >80%", "#0f766e")],
        show_y_labels=True,
    )
    _draw_horizontal_bar_panel(
        lines,
        x0=565.0,
        y0=72.0,
        w=435.0,
        h=298.0,
        panel_title="Forgetting (pp ↓ lower is better)",
        x_axis_label="Forgetting (percentage points)",
        labels=labels,
        means=fg_m,
        stds=fg_s,
        colors=colors,
        x_max=20.0,
        x_ticks=[0, 4, 8, 12, 16, 20],
        ref_lines=[(6.0, "Target <6 pp", "#0f766e")],
        show_y_labels=False,
    )
    lines.append("</svg>")
    atomic_write_text(out_path, "\n".join(lines) + "\n")
    return out_path


def generate_all_figures(
    *,
    results_dir: str | Path = "experiments/results",
    figures_dir: str | Path = "docs/figures",
) -> list[Path]:
    """Generate all 4 publication-grade SVG figures from saved JSON artifacts."""
    res_root = Path(results_dir)
    fig_root = Path(figures_dir)
    fig_root.mkdir(parents=True, exist_ok=True)

    mnist_json = json.loads((res_root / "split_mnist_results.json").read_text(encoding="utf-8"))
    fmnist_json = json.loads(
        (res_root / "split_fashion_mnist_results.json").read_text(encoding="utf-8")
    )
    ablation_json = json.loads((res_root / "ablation_results.json").read_text(encoding="utf-8"))

    generated = [
        plot_split_accuracy_and_forgetting(
            mnist_json,
            title="Full 60k/10k Split-MNIST: Accuracy vs. Forgetting (10 Seeds)",
            subtitle=(
                "Task-agnostic 5-task class-incremental evaluation (mean +/- SD); "
                "MemCortex achieves 88.62% acc and 4.51 pp forgetting in 61.64 KiB."
            ),
            out_path=fig_root / "split_mnist_accuracy_vs_forgetting.svg",
            include_mnema_refs=True,
        ),
        plot_resident_memory_vs_accuracy(
            mnist_json,
            out_path=fig_root / "resident_memory_vs_accuracy.svg",
        ),
        plot_ablation_impact(
            ablation_json,
            out_path=fig_root / "ablation_impact.svg",
        ),
        plot_split_accuracy_and_forgetting(
            fmnist_json,
            title="Full 60k/10k Split-Fashion-MNIST Comparison (3 Seeds)",
            subtitle=(
                "MemCortex matches unconstrained DER++-300 accuracy (74.63% vs 74.70%) "
                "with 15.1x less episodic memory and 2.4x lower forgetting."
            ),
            out_path=fig_root / "split_fashion_mnist_comparison.svg",
            include_mnema_refs=False,
        ),
    ]
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate zero-dependency SVG benchmark figures.")
    parser.add_argument("--results-dir", type=str, default="experiments/results")
    parser.add_argument("--figures-dir", type=str, default="docs/figures")
    args = parser.parse_args()

    paths = generate_all_figures(results_dir=args.results_dir, figures_dir=args.figures_dir)
    for path in paths:
        print(f"Generated: {path}")


if __name__ == "__main__":
    main()
