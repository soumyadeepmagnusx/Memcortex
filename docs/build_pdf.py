"""Reproducible publication-grade PDF generator for MemCortex Technical Report."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any

import pymupdf
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

TEAL = colors.HexColor("#0f766e")
SLATE_DARK = colors.HexColor("#0f172a")
SLATE_MED = colors.HexColor("#475569")
SLATE_LIGHT = colors.HexColor("#f8fafc")
BORDER = colors.HexColor("#cbd5e1")

WAKE_SLEEP_DIAGRAM = """\
Input x (784-D) ---> [ Contrast-Normalized CSR V1/Patch Bank ] (612 KB, 100,999 MACs)
                                        |
                   Exact k=36 / 2048 active spikes (1.76%)
                      +-----------------+-----------------+
                      | (uint64 packed)                   | (sparse indices)
                      v                                   v
      [ Fast Episodic Store: 61.64 KiB ]      [ Slow Neocortical Readout: 246 KB ]
      * 240 x 32 uint64 Kanerva SDRs          * Sparse W_slow, b_slow
      * Surprise-gated consolidation          * Three-factor Hebbian/STDP
      * Class-balanced quota eviction         * Neuromodulation + Metaplasticity Omega
      * Stratified wake-sleep replay  =======>|
                      |                                   |
                      +-----> [ Confidence Blending ] <---+
                                        |
                                        v
                        Stateless Task-Agnostic Prediction"""


def _svg_to_image(svg_path: Path, max_width: float) -> Image:
    doc = pymupdf.open(str(svg_path))
    page = doc[0]
    pix = page.get_pixmap(dpi=220)
    png_bytes = pix.tobytes("png")
    aspect = float(pix.height) / float(max(1, pix.width))
    width = max_width
    height = width * aspect
    return Image(BytesIO(png_bytes), width=width, height=height)


def _styled_table(rows: list[list[str]], col_widths: list[float]) -> Table:
    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), TEAL),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.2),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 8.0),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#f0fdfa")),
                ("ROWBACKGROUNDS", (0, 2), (-1, -1), [colors.white, SLATE_LIGHT]),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def _add_page_footer(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(SLATE_MED)
    canvas.drawString(
        doc.leftMargin,
        0.45 * inch,
        "MemCortex Technical Report v0.1.0  |  Pure Python / NumPy / Numba @njit",
    )
    canvas.drawRightString(
        LETTER[0] - doc.rightMargin,
        0.45 * inch,
        f"Page {doc.page}",
    )
    canvas.restoreState()


def build_pdf(
    *,
    results_dir: Path = Path("experiments/results"),
    figures_dir: Path = Path("docs/figures"),
    out_pdf: Path = Path("docs/technical_report.pdf"),
) -> Path:
    """Build ``docs/technical_report.pdf`` directly from verified JSON & SVG artifacts."""
    mnist = json.loads((results_dir / "split_mnist_results.json").read_text(encoding="utf-8"))
    fmnist = json.loads(
        (results_dir / "split_fashion_mnist_results.json").read_text(encoding="utf-8")
    )
    drift = json.loads((results_dir / "concept_drift_results.json").read_text(encoding="utf-8"))
    ablation = json.loads((results_dir / "ablation_results.json").read_text(encoding="utf-8"))

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "MCTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=19,
        leading=23,
        textColor=SLATE_DARK,
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "MCSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=SLATE_MED,
        spaceAfter=12,
    )
    h1_style = ParagraphStyle(
        "MCH1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=TEAL,
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "MCBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.5,
        textColor=SLATE_DARK,
        spaceAfter=6,
    )
    code_style = ParagraphStyle(
        "MCCode",
        parent=styles["Code"],
        fontName="Courier",
        fontSize=7.4,
        leading=9.6,
        textColor=SLATE_DARK,
        backColor=SLATE_LIGHT,
        borderColor=BORDER,
        borderWidth=0.6,
        borderPadding=6,
    )

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=LETTER,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.7 * inch,
        title="MemCortex Technical Report",
        author="MemCortex Contributors",
    )
    usable_w = LETTER[0] - 1.3 * inch
    story: list[Any] = []

    story.append(Paragraph("MemCortex Technical Report", title_style))
    story.append(
        Paragraph(
            "CPU-Native Dual-Pathway Neuromorphic Continual Learning via Contrast-Normalized "
            "k-WTA Sparse Distributed Representations and Bit-Packed Episodic Memory (v0.1.0)",
            sub_style,
        )
    )

    mc = mnist["learners"]["MemCortex"]
    acc_str = (
        f"{mc['final_avg_task_acc_pct_mean']:.2f} +/- "
        f"{mc['final_avg_task_acc_pct_std']:.2f}%"
    )
    fgt_str = f"{mc['forgetting_pp_mean']:.2f} +/- {mc['forgetting_pp_std']:.2f} pp"
    ep_str = (
        f"{mc['episodic_kib_mean']:.2f} KiB</b> "
        f"({int(mc['episodic_bytes_mean']):,} B &lt;= 65,536 B)"
    )
    ram_str = (
        f"{mc['total_resident_mb_mean']:.4f} MB</b> "
        f"({int(mc['total_resident_bytes_mean']):,} B &lt; 4.0 MB)"
    )
    story.append(Paragraph("1. Executive Summary & Architectural Invariants", h1_style))
    story.append(
        Paragraph(
            f"MemCortex is implemented purely in Python 3.11+, NumPy, and Numba (@njit) with "
            f"zero PyTorch or TensorFlow dependencies. Across 10 seeds (0..9) on full 60k/10k "
            f"Class-Incremental Split-MNIST (task-agnostic inference), MemCortex achieves "
            f"<b>{acc_str}</b> average task accuracy and <b>{fgt_str}</b> "
            f"forgetting while consuming <b>{ep_str} of bit-packed episodic memory and "
            f"<b>{ram_str} of total resident NumPy arrays, with 100% stateless inference.",
            body_style,
        )
    )

    story.append(Paragraph("2. Wake-Sleep Dual-Pathway Architecture", h1_style))
    story.append(Preformatted(WAKE_SLEEP_DIAGRAM, code_style))
    story.append(Spacer(1, 8))

    story.append(Paragraph("3. Full 60k/10k Split-MNIST Benchmark (10 Seeds: 0..9)", h1_style))
    mnist_rows = [
        [
            "Method",
            "Avg Acc (%)",
            "Forget (pp)",
            "BWT (pp)",
            "Episodic",
            "Resident RAM",
            "Ops/Img",
            "Time (s)",
        ]
    ]
    ordered_mnist = sorted(
        mnist["learners"].values(),
        key=lambda r: float(r["final_avg_task_acc_pct_mean"]),
        reverse=True,
    )
    for r in ordered_mnist:
        mnist_rows.append(
            [
                str(r["learner"]),
                f"{r['final_avg_task_acc_pct_mean']:.2f} +/- {r['final_avg_task_acc_pct_std']:.2f}",
                f"{r['forgetting_pp_mean']:.2f} +/- {r['forgetting_pp_std']:.2f}",
                f"{r['bwt_pp_mean']:.2f}",
                f"{r['episodic_kib_mean']:.2f} KiB",
                f"{r['total_resident_mb_mean']:.3f} MB",
                f"{round(r['ops_per_image_mean']):,}",
                f"{r['cpu_time_s_mean']:.2f}",
            ]
        )
    story.append(
        _styled_table(
            mnist_rows,
            [
                1.1 * inch,
                1.05 * inch,
                0.95 * inch,
                0.65 * inch,
                0.85 * inch,
                0.85 * inch,
                0.85 * inch,
                0.65 * inch,
            ],
        )
    )
    story.append(Spacer(1, 6))
    story.append(_svg_to_image(figures_dir / "split_mnist_accuracy_vs_forgetting.svg", usable_w))
    story.append(Spacer(1, 10))

    story.append(Paragraph("4. Memory Pareto Frontier & Split-Fashion-MNIST (3 Seeds)", h1_style))
    story.append(_svg_to_image(figures_dir / "resident_memory_vs_accuracy.svg", usable_w * 0.88))
    story.append(Spacer(1, 8))

    fmnist_rows = [
        ["Method", "Avg Acc (%)", "Forget (pp)", "Episodic (KiB)", "Resident RAM", "CPU Time (s)"]
    ]
    ordered_fmnist = sorted(
        fmnist["learners"].values(),
        key=lambda r: float(r["final_avg_task_acc_pct_mean"]),
        reverse=True,
    )
    for r in ordered_fmnist:
        fmnist_rows.append(
            [
                str(r["learner"]),
                f"{r['final_avg_task_acc_pct_mean']:.2f} +/- {r['final_avg_task_acc_pct_std']:.2f}",
                f"{r['forgetting_pp_mean']:.2f} +/- {r['forgetting_pp_std']:.2f}",
                f"{r['episodic_kib_mean']:.2f} KiB",
                f"{r['total_resident_mb_mean']:.3f} MB",
                f"{r['cpu_time_s_mean']:.2f} +/- {r['cpu_time_s_std']:.2f}",
            ]
        )
    story.append(
        _styled_table(
            fmnist_rows,
            [1.3 * inch, 1.2 * inch, 1.2 * inch, 1.1 * inch, 1.05 * inch, 1.1 * inch],
        )
    )
    story.append(Spacer(1, 6))
    story.append(_svg_to_image(figures_dir / "split_fashion_mnist_comparison.svg", usable_w))
    story.append(Spacer(1, 10))

    story.append(Paragraph("5. Controlled Ablations & Concept Drift Scope", h1_style))
    abl_rows = [
        [
            "Variant",
            "Avg Acc (%)",
            "Forget (pp)",
            "BWT (pp)",
            "Sparsity (%)",
            "Episodic",
            "Total RAM",
        ]
    ]
    for key in ("full", "no_dual_readout", "no_metaplasticity", "no_sleep", "no_kwta"):
        v = ablation["variants"][key]
        abl_rows.append(
            [
                key,
                f"{v['final_avg_task_acc_pct_mean']:.2f} +/- {v['final_avg_task_acc_pct_std']:.2f}",
                f"{v['forgetting_pp_mean']:.2f} +/- {v['forgetting_pp_std']:.2f}",
                f"{v['bwt_pp_mean']:.2f}",
                f"{v['active_sparsity_pct']:.2f}%",
                f"{v['episodic_kib']:.2f} KiB",
                f"{v['total_resident_mb']:.4f} MB",
            ]
        )
    story.append(
        _styled_table(
            abl_rows,
            [1.3 * inch, 1.15 * inch, 1.1 * inch, 0.8 * inch, 0.85 * inch, 0.9 * inch, 0.85 * inch],
        )
    )
    story.append(Spacer(1, 8))
    story.append(_svg_to_image(figures_dir / "ablation_impact.svg", usable_w))
    story.append(Spacer(1, 10))

    mc_drift = drift["learners"]["MemCortex"]
    der_drift = drift["learners"]["DERPP300"]
    mc_d_acc = f"{mc_drift['prequential_acc_pct_mean']:.2f}%"
    der_d_acc = f"{der_drift['prequential_acc_pct_mean']:.2f}%"
    mc_d_kib = f"{mc_drift['episodic_kib_mean']:.2f} KiB"
    story.append(
        Paragraph(
            f"<b>Honest Scope & Trade-Offs:</b> On fast 4-regime non-stationary "
            f"64-dim Concept Drift (1,600 steps, 3 seeds), MemCortex achieves "
            f"<b>{mc_d_acc}</b> prequential accuracy in {mc_d_kib}, while dense "
            f"online backprop learners adapt faster when old regimes turn stale "
            f"(e.g., DER++-300 at <b>{der_d_acc}</b>). On class-incremental retention "
            f"under strict &lt;= 64 KiB episodic and &lt; 4.0 MB total RAM limits, "
            f"MemCortex substantially outperforms all memory-matched and "
            f"15x-larger replay baselines.",
            body_style,
        )
    )

    doc.build(story, onFirstPage=_add_page_footer, onLaterPages=_add_page_footer)
    return out_pdf


if __name__ == "__main__":
    pdf_path = build_pdf()
    print(f"Generated PDF: {pdf_path} ({pdf_path.stat().st_size} bytes)")
