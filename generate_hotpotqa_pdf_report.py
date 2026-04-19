from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _fmt(v: float) -> str:
    return f"{v:.4f}"


def _ms(v: float) -> str:
    return f"{v:.1f}"


def build_pdf(results_path: Path, output_path: Path) -> None:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    agg = data.get("aggregate", {})
    per_type = data.get("per_type", {})

    styles = getSampleStyleSheet()
    title_style = styles["Title"]
    heading_style = styles["Heading2"]
    body_style = styles["BodyText"]

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )

    story = []
    story.append(Paragraph("LA-MMARAG x HotPotQA Evaluation Report", title_style))
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}<br/>"
            f"Source file: {results_path.name}<br/>"
            f"Evaluated samples: {agg.get('evaluated', 0)} (skipped: {agg.get('skipped', 0)})",
            body_style,
        )
    )
    story.append(Spacer(1, 0.45 * cm))

    story.append(Paragraph("Aggregate Metrics", heading_style))
    metric_rows = [
        ["Metric", "Value"],
        ["Answer Exact Match (EM)", _fmt(agg.get("answer_em", 0.0))],
        ["Answer Token F1", _fmt(agg.get("answer_f1", 0.0))],
        ["Supporting Facts Precision", _fmt(agg.get("sp_precision", 0.0))],
        ["Supporting Facts Recall", _fmt(agg.get("sp_recall", 0.0))],
        ["Supporting Facts F1", _fmt(agg.get("sp_f1", 0.0))],
        ["Supporting Facts EM", _fmt(agg.get("sp_em", 0.0))],
        ["Joint EM", _fmt(agg.get("joint_em", 0.0))],
        ["Joint F1 (Primary)", _fmt(agg.get("joint_f1", 0.0))],
        ["ROUGE-L", _fmt(agg.get("rouge_l", 0.0))],
        ["Faithfulness", _fmt(agg.get("faithfulness", 0.0))],
        ["Avg Latency (ms/query)", _ms(agg.get("avg_latency_ms", 0.0))],
    ]
    metric_table = Table(metric_rows, colWidths=[11.5 * cm, 4.0 * cm])
    metric_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (1, 1), (1, -1), "RIGHT"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
            ]
        )
    )
    story.append(metric_table)
    story.append(Spacer(1, 0.45 * cm))

    story.append(Paragraph("Breakdown by Question Type", heading_style))
    per_type_rows = [["Type", "Count", "Answer EM", "Answer F1", "SP F1", "Joint F1"]]
    for qtype in sorted(per_type.keys()):
        row = per_type[qtype]
        per_type_rows.append(
            [
                qtype,
                str(row.get("count", 0)),
                _fmt(row.get("answer_em", 0.0)),
                _fmt(row.get("answer_f1", 0.0)),
                _fmt(row.get("sp_f1", 0.0)),
                _fmt(row.get("joint_f1", 0.0)),
            ]
        )

    type_table = Table(per_type_rows, colWidths=[3.5 * cm, 2.0 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm])
    type_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
            ]
        )
    )
    story.append(type_table)
    story.append(Spacer(1, 0.5 * cm))

    story.append(Paragraph("Interpretation", heading_style))
    insights = [
        f"Joint F1 is {_fmt(agg.get('joint_f1', 0.0))}, which indicates answer and citation quality are currently both limiting final score.",
        f"Supporting Facts F1 is {_fmt(agg.get('sp_f1', 0.0))} with recall {_fmt(agg.get('sp_recall', 0.0))}, suggesting relevant documents are often retrieved but precision can improve.",
        f"Answer F1 is {_fmt(agg.get('answer_f1', 0.0))}; short-answer calibration for HotPotQA style should improve this most.",
        f"Average latency is {_ms(agg.get('avg_latency_ms', 0.0))} ms/query.",
    ]
    for i, text in enumerate(insights, 1):
        story.append(Paragraph(f"{i}. {text}", body_style))
        story.append(Spacer(1, 0.12 * cm))

    doc.build(story)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    results = root / "hotpotqa_results.json"
    output = root / "hotpotqa_evaluation_report.pdf"

    if not results.exists():
        raise FileNotFoundError(f"Results file not found: {results}")

    build_pdf(results, output)
    print(f"PDF report created: {output}")
