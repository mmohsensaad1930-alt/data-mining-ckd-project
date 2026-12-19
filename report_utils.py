"""
report_utils.py
Builds the analysis report (PDF and Markdown) that the user can download.
"""
from io import BytesIO
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle


def _table(rows, col_widths=None):
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f4f6")]),
    ]))
    return t


def build_pdf(dataset_name, info, cleaning_log, results=None, notes=None, quality_text=None):
    """Return the PDF as bytes.
    info: dict (overview) | cleaning_log: list of strings
    results: dict with 'table' (DataFrame), 'target', 'problem' | notes: list of strings"""
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title="Analysis report")
    s = getSampleStyleSheet()
    story = [Paragraph("Data Analysis & Machine Learning Report", s["Title"]),
             Paragraph(f"Dataset: {dataset_name}", s["Normal"]), Spacer(1, 12)]

    story.append(Paragraph("1. Dataset overview", s["Heading2"]))
    story.append(_table([["Item", "Value"]] + [[k, str(v)] for k, v in info.items()], [200, 120]))

    story.append(Spacer(1, 12))
    story.append(Paragraph("2. Cleaning steps applied", s["Heading2"]))
    if cleaning_log:
        for i, step in enumerate(cleaning_log, 1):
            story.append(Paragraph(f"{i}. {step}", s["Normal"]))
    else:
        story.append(Paragraph("No cleaning step was applied.", s["Normal"]))

    if quality_text:
        story.append(Spacer(1, 12))
        story.append(Paragraph("3. Data quality", s["Heading2"]))
        for line in quality_text.split("\n"):
            line = line.replace("#", "").replace("**", "").strip()
            if line and not line.startswith("|") and not line.startswith("-|"):
                story.append(Paragraph(line, s["Normal"]))

    if notes:
        story.append(Spacer(1, 12))
        story.append(Paragraph("4. Insights", s["Heading2"]))
        for n in notes:
            story.append(Paragraph("- " + n, s["Normal"]))

    if results is not None:
        story.append(Spacer(1, 12))
        story.append(Paragraph("5. Machine learning results", s["Heading2"]))
        story.append(Paragraph(f"Target: {results['target']} | Problem: {results['problem']} | "
                               f"Train rows: {results['train_size']} | Test rows: {results['test_size']}",
                               s["Normal"]))
        story.append(Spacer(1, 6))
        t = results["table"].drop(columns=["Best params"], errors="ignore").round(3)
        story.append(_table([list(t.columns)] + t.astype(str).values.tolist()))
        if results.get("summary"):
            story.append(Spacer(1, 8))
            for line in results["summary"]:
                story.append(Paragraph(line, s["Normal"]))
    doc.build(story)
    return buf.getvalue()


def build_markdown(dataset_name, info, cleaning_log, results=None, notes=None, quality_text=None):
    lines = ["# Data Analysis & Machine Learning Report", f"Dataset: **{dataset_name}**", "",
             "## Overview"] + [f"- {k}: {v}" for k, v in info.items()]
    lines += ["", "## Cleaning steps"] + ([f"{i}. {s}" for i, s in enumerate(cleaning_log, 1)] or ["None."])
    if quality_text:
        lines += ["", quality_text]
    if notes:
        lines += ["", "## Insights"] + [f"- {n}" for n in notes]
    if results is not None:
        lines += ["", "## Model results", results["table"].drop(columns=["Best params"], errors="ignore").round(3).to_markdown(index=False)]
        lines += [""] + (results.get("summary") or [])
    return "\n".join(lines)
