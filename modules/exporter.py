import html
import io
import zipfile
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from xml.sax.saxutils import escape as xml_escape

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from modules.eda import (
    compute_categorical_summary,
    compute_correlation_matrix,
    compute_descriptive_stats,
)
from modules.loader import generate_data_quality_report, get_dataset_overview
from modules.visualizer import export_figure_to_html, export_figure_to_png


# =========================================================
# 1. CSV & EXCEL DATASET EXPORT
# =========================================================

EXCEL_MAX_ROWS = 1_048_575


def export_dataframe_to_csv(df: pd.DataFrame) -> bytes:
    """Export a DataFrame to UTF-8 (with BOM) CSV bytes so it opens cleanly in Excel."""
    return df.to_csv(index=False).encode("utf-8-sig")


def _prepare_df_for_excel(df: pd.DataFrame) -> pd.DataFrame:
    """Make a safe copy of DataFrame for Excel export (strip timezones, respect row limit)."""
    out = df.copy()
    if len(out) > EXCEL_MAX_ROWS:
        out = out.head(EXCEL_MAX_ROWS)

    for col in out.columns:
        if isinstance(out[col].dtype, pd.DatetimeTZDtype):
            out[col] = out[col].dt.tz_localize(None)
    return out


def export_dataframe_to_excel(
    df: pd.DataFrame,
    sheet_name: str = "Dataset",
    include_summary_sheet: bool = True,
    pipeline_log: Optional[List[str]] = None,
) -> bytes:
    """
    Export a DataFrame to a styled Excel (.xlsx) workbook in memory.
    Optionally includes a 'Summary' sheet with dataset metadata and applied operations.
    """
    safe_df = _prepare_df_for_excel(df)
    clean_sheet = sheet_name[:31] if sheet_name else "Dataset"
    output = io.BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        safe_df.to_excel(writer, index=False, sheet_name=clean_sheet)

        ws_data = writer.sheets[clean_sheet]
        header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF")

        for cell in ws_data[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")

        ws_data.freeze_panes = "A2"

        if include_summary_sheet:
            overview = get_dataset_overview(df)
            quality = generate_data_quality_report(df)
            summary_rows = [
                ("Generated At", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                ("Rows", overview["rows"]),
                ("Columns", overview["columns"]),
                ("Numerical Columns", len(overview["numerical_columns"])),
                ("Categorical Columns", len(overview["categorical_columns"])),
                ("Total Missing Values", overview["total_missing"]),
                ("Missing (%)", f"{overview['missing_pct']}%"),
                ("Duplicate Rows", overview["duplicate_rows"]),
                ("Data Quality Score", f"{quality['quality_score']} / 100"),
                ("Memory Usage (MB)", overview["memory_mb"]),
            ]
            if pipeline_log:
                for idx, entry in enumerate(pipeline_log, start=1):
                    summary_rows.append((f"Step {idx}", entry))

            summary_df = pd.DataFrame(summary_rows, columns=["Metric / Step", "Value"])
            summary_df.to_excel(writer, index=False, sheet_name="Summary")

            ws_sum = writer.sheets["Summary"]
            for cell in ws_sum[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="left", vertical="center")
            ws_sum.column_dimensions["A"].width = 28
            ws_sum.column_dimensions["B"].width = 65
            ws_sum.freeze_panes = "A2"

    output.seek(0)
    return output.getvalue()


# =========================================================
# 2. ANALYSIS REPORT EXPORT (HTML)
# =========================================================

def _df_to_styled_html_table(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df is None or df.empty:
        return "<p class='muted'>No data available for this section.</p>"
    display_df = df.head(max_rows).copy()
    return display_df.to_html(index=False, border=0, classes="report-table", escape=True)


def generate_html_report(
    df: pd.DataFrame,
    dataset_name: str = "Uploaded Dataset",
    dataset_stage: str = "Cleaned Dataset",
    pipeline_log: Optional[List[str]] = None,
) -> bytes:
    """
    Generate a clean, standalone HTML Analysis & Data Quality Report (UTF-8 bytes).
    Works dynamically with any dataset structure.
    """
    overview = get_dataset_overview(df)
    quality = generate_data_quality_report(df)
    num_stats = compute_descriptive_stats(df)
    cat_stats = compute_categorical_summary(df)
    _, corr_pairs = compute_correlation_matrix(df, method="pearson")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    safe_name = html.escape(str(dataset_name))
    safe_stage = html.escape(str(dataset_stage))

    log_items = ""
    if pipeline_log:
        log_items = "".join(f"<li>{html.escape(str(step))}</li>" for step in pipeline_log)
        log_html = f"<ol class='log-list'>{log_items}</ol>"
    else:
        log_html = "<p class='muted'>No cleaning or preprocessing operations were recorded yet.</p>"

    quality_notes = [
        f"Completeness: <strong>{quality['completeness_pct']}%</strong>",
        f"Duplicate Rows: <strong>{quality['duplicate_rows']:,}</strong> ({quality['duplicate_pct']}%)",
        f"Hidden Missing Tokens Detected: <strong>{quality['total_hidden_missing_tokens']:,}</strong>",
        f"All-Null Columns: <strong>{len(quality['all_null_columns'])}</strong>",
        f"Constant Columns: <strong>{len(quality['constant_columns'])}</strong>",
        f"High-Cardinality Categorical Columns (&gt;50 unique): <strong>{len(quality['high_cardinality_columns'])}</strong>",
    ]
    quality_list_html = "".join(f"<li>{item}</li>" for item in quality_notes)

    num_table_html = _df_to_styled_html_table(
        num_stats[["Column", "Count", "Missing", "Mean", "Median", "Mode", "Std", "Min", "Max"]]
        if not num_stats.empty else num_stats,
        max_rows=40,
    )
    cat_table_html = _df_to_styled_html_table(cat_stats, max_rows=30)
    corr_table_html = _df_to_styled_html_table(corr_pairs.head(15), max_rows=15)
    schema_table_html = _df_to_styled_html_table(overview["schema"], max_rows=50)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Data Analysis Report - {safe_name}</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #1f2937; margin: 0; padding: 32px; background: #f8fafc; }}
  .container {{ max-width: 1120px; margin: 0 auto; background: #ffffff; padding: 32px 36px; border-radius: 10px; box-shadow: 0 2px 12px rgba(15,23,42,0.08); }}
  .header {{ border-bottom: 3px solid #1f4e78; padding-bottom: 16px; margin-bottom: 24px; }}
  .header h1 {{ margin: 0 0 6px 0; color: #1f4e78; font-size: 26px; }}
  .meta {{ color: #64748b; font-size: 13px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin: 20px 0 28px 0; }}
  .kpi {{ background: #f1f5f9; border-left: 4px solid #1f4e78; padding: 12px 14px; border-radius: 6px; }}
  .kpi-label {{ font-size: 12px; color: #475569; text-transform: uppercase; letter-spacing: 0.4px; }}
  .kpi-value {{ font-size: 20px; font-weight: 700; color: #0f172a; margin-top: 4px; }}
  h2 {{ color: #1f4e78; font-size: 18px; margin-top: 28px; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; }}
  .report-table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 12.5px; }}
  .report-table th {{ background: #1f4e78; color: #ffffff; text-align: left; padding: 8px 10px; }}
  .report-table td {{ padding: 7px 10px; border-bottom: 1px solid #e2e8f0; }}
  .report-table tr:nth-child(even) {{ background: #f8fafc; }}
  .muted {{ color: #64748b; font-style: italic; }}
  ul, ol {{ padding-left: 20px; line-height: 1.7; }}
  .footer {{ margin-top: 32px; padding-top: 12px; border-top: 1px solid #e2e8f0; font-size: 12px; color: #64748b; text-align: center; }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>Automated Data Analysis &amp; Visualization Report</h1>
    <div class="meta">Dataset: <strong>{safe_name}</strong> &nbsp;|&nbsp; Version: <strong>{safe_stage}</strong> &nbsp;|&nbsp; Generated: {timestamp}</div>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Rows</div><div class="kpi-value">{overview['rows']:,}</div></div>
    <div class="kpi"><div class="kpi-label">Columns</div><div class="kpi-value">{overview['columns']:,}</div></div>
    <div class="kpi"><div class="kpi-label">Missing (%)</div><div class="kpi-value">{overview['missing_pct']}%</div></div>
    <div class="kpi"><div class="kpi-label">Duplicates</div><div class="kpi-value">{overview['duplicate_rows']:,}</div></div>
    <div class="kpi"><div class="kpi-label">Quality Score</div><div class="kpi-value">{quality['quality_score']}/100</div></div>
  </div>

  <h2>1. Automatic Data Quality Summary</h2>
  <ul>{quality_list_html}</ul>

  <h2>2. Dataset Schema &amp; Missing Values</h2>
  {schema_table_html}

  <h2>3. Descriptive Statistical Analysis (Numerical)</h2>
  {num_table_html}

  <h2>4. Categorical Columns Summary (Mode &amp; Cardinality)</h2>
  {cat_table_html}

  <h2>5. Top Feature Correlations (Pearson)</h2>
  {corr_table_html}

  <h2>6. Applied Cleaning &amp; Preprocessing Log</h2>
  {log_html}

  <div class="footer">Generated by Automated Data Analysis &amp; Visualization Platform</div>
</div>
</body>
</html>
"""
    return html_doc.encode("utf-8")


# =========================================================
# 3. PDF REPORT GENERATION (BONUS FEATURE — REPORTLAB)
# =========================================================

def _truncate_text(val: object, max_len: int = 28) -> str:
    text = "" if pd.isna(val) else str(val)
    if len(text) > max_len:
        text = text[: max_len - 3] + "..."
    return xml_escape(text)


def _build_pdf_table(
    df: pd.DataFrame,
    cell_style: ParagraphStyle,
    header_style: ParagraphStyle,
    max_rows: int = 25,
    max_cols: int = 9,
    total_width: float = 26.5 * cm,
) -> Table:
    sub = df.iloc[:max_rows, :max_cols].copy()
    headers = [Paragraph(_truncate_text(c, 22), header_style) for c in sub.columns]
    rows = [headers]

    for _, row in sub.iterrows():
        rows.append([Paragraph(_truncate_text(v, 28), cell_style) for v in row.tolist()])

    col_count = max(len(sub.columns), 1)
    col_widths = [total_width / col_count] * col_count

    tbl = Table(rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E78")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F7FA")]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return tbl


def generate_pdf_report(
    df: pd.DataFrame,
    dataset_name: str = "Uploaded Dataset",
    dataset_stage: str = "Cleaned Dataset",
    pipeline_log: Optional[List[str]] = None,
) -> bytes:
    """
    Bonus Feature: Generate a formatted landscape PDF Analysis & Quality Report
    using ReportLab (works dynamically with any dataset).
    """
    overview = get_dataset_overview(df)
    quality = generate_data_quality_report(df)
    num_stats = compute_descriptive_stats(df)
    cat_stats = compute_categorical_summary(df)
    _, corr_pairs = compute_correlation_matrix(df, method="pearson")

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.4 * cm,
        bottomMargin=1.4 * cm,
        title=f"Data Analysis Report - {dataset_name}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#1F4E78"),
        spaceAfter=4,
    )
    meta_style = ParagraphStyle(
        "ReportMeta",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12,
    )
    h2_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=12.5,
        textColor=colors.HexColor("#1F4E78"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle("BodySmall", parent=styles["Normal"], fontSize=9, leading=13)
    cell_style = ParagraphStyle("CellText", parent=styles["Normal"], fontSize=7.5, leading=9.5)
    header_style = ParagraphStyle(
        "HeaderText",
        parent=styles["Normal"],
        fontSize=8,
        leading=10,
        textColor=colors.white,
    )

    story = []
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    story.append(Paragraph("Automated Data Analysis &amp; Visualization Report", title_style))
    story.append(
        Paragraph(
            f"<b>Dataset:</b> {xml_escape(str(dataset_name))} &nbsp;|&nbsp; "
            f"<b>Version:</b> {xml_escape(str(dataset_stage))} &nbsp;|&nbsp; "
            f"<b>Generated:</b> {timestamp}",
            meta_style,
        )
    )

    # KPI Summary Table
    kpi_df = pd.DataFrame([{
        "Rows": f"{overview['rows']:,}",
        "Columns": f"{overview['columns']:,}",
        "Numerical": len(overview["numerical_columns"]),
        "Categorical": len(overview["categorical_columns"]),
        "Missing (%)": f"{overview['missing_pct']}%",
        "Duplicates": f"{overview['duplicate_rows']:,}",
        "Quality Score": f"{quality['quality_score']}/100",
    }])
    story.append(_build_pdf_table(kpi_df, cell_style, header_style, max_rows=2, max_cols=7))
    story.append(Spacer(1, 8))

    # 1. Data Quality Summary
    story.append(Paragraph("1. Automatic Data Quality Summary", h2_style))
    quality_bullets = [
        f"• Completeness: <b>{quality['completeness_pct']}%</b> | Duplicate rows: <b>{quality['duplicate_rows']:,}</b> ({quality['duplicate_pct']}%)",
        f"• Hidden missing string tokens detected: <b>{quality['total_hidden_missing_tokens']:,}</b>",
        f"• All-null columns: <b>{len(quality['all_null_columns'])}</b> | Constant columns: <b>{len(quality['constant_columns'])}</b> | High-cardinality categoricals (&gt;50 unique): <b>{len(quality['high_cardinality_columns'])}</b>",
    ]
    for b in quality_bullets:
        story.append(Paragraph(b, body_style))

    # 2. Schema Table
    story.append(Paragraph("2. Dataset Schema &amp; Missing Values (Top 30 Columns)", h2_style))
    story.append(_build_pdf_table(overview["schema"], cell_style, header_style, max_rows=30, max_cols=6))

    # 3. Numerical Descriptive Statistics
    story.append(Paragraph("3. Descriptive Statistical Analysis (Numerical Columns)", h2_style))
    if not num_stats.empty:
        num_display = num_stats[["Column", "Count", "Missing", "Mean", "Median", "Mode", "Std", "Min", "Max"]]
        story.append(_build_pdf_table(num_display, cell_style, header_style, max_rows=30, max_cols=9))
    else:
        story.append(Paragraph("No numerical columns available in the current dataset.", body_style))

    # 4. Categorical Summary
    story.append(Paragraph("4. Categorical Columns Summary (Top 25 Columns)", h2_style))
    if not cat_stats.empty:
        story.append(_build_pdf_table(cat_stats, cell_style, header_style, max_rows=25, max_cols=7))
    else:
        story.append(Paragraph("No categorical columns available in the current dataset.", body_style))

    # 5. Top Correlations
    story.append(Paragraph("5. Top Feature Correlations (Pearson)", h2_style))
    if not corr_pairs.empty:
        story.append(_build_pdf_table(corr_pairs, cell_style, header_style, max_rows=15, max_cols=5))
    else:
        story.append(Paragraph("Fewer than 2 non-constant numerical columns available for correlation analysis.", body_style))

    # 6. Applied Pipeline Log
    story.append(Paragraph("6. Applied Cleaning &amp; Preprocessing Operations", h2_style))
    if pipeline_log:
        for idx, step in enumerate(pipeline_log, start=1):
            story.append(Paragraph(f"{idx}. {xml_escape(str(step))}", body_style))
    else:
        story.append(Paragraph("No cleaning or preprocessing operations were recorded yet.", body_style))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# =========================================================
# 4. VISUALIZATIONS BUNDLE EXPORT (ZIP)
# =========================================================

def export_charts_to_zip(
    saved_charts: Dict[str, object],
    include_png: bool = True,
) -> Tuple[bytes, List[str]]:
    """
    Bundle all saved Plotly figures from the session into a single downloadable ZIP file.
    Always includes standalone interactive HTML files, and adds PNG images when kaleido is available.
    Returns (zip_bytes, warnings_list).
    """
    if not saved_charts:
        raise ValueError("No generated charts available to export.")

    buf = io.BytesIO()
    warnings: List[str] = []

    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, (label, fig) in enumerate(saved_charts.items(), start=1):
            safe_base = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(label)).strip("_")
            safe_base = f"{idx:02d}_{safe_base[:50] or 'chart'}"

            html_bytes = export_figure_to_html(fig)
            zf.writestr(f"{safe_base}.html", html_bytes)

            if include_png:
                png_bytes, err = export_figure_to_png(fig)
                if png_bytes:
                    zf.writestr(f"{safe_base}.png", png_bytes)
                elif err:
                    warnings.append(f"PNG skipped for '{label}': {err}")

    buf.seek(0)
    return buf.getvalue(), warnings