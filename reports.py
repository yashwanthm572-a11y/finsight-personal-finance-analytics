"""Account-agnostic PDF and CSV report generation for FinSight."""

from __future__ import annotations

import calendar
import io
import math
from datetime import date
from typing import Any, Mapping
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.graphics.shapes import Drawing, Line, Rect, String

from financial_analytics import (
    category_expense_totals,
    filter_transactions,
    monthly_financial_summary,
)


REPORT_COLUMNS = ["date", "type", "category", "description", "amount"]


def _clean_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    columns = ["date", "type", "category", "amount", "note"]
    if transactions is None or transactions.empty:
        return pd.DataFrame({
            "date": pd.Series(dtype="datetime64[ns]"),
            "type": pd.Series(dtype="object"),
            "category": pd.Series(dtype="object"),
            "amount": pd.Series(dtype="float64"),
            "note": pd.Series(dtype="object"),
        })
    frame = transactions.copy()
    if "note" not in frame.columns:
        frame["note"] = ""
    missing = {"date", "type", "category", "amount"} - set(frame.columns)
    if missing:
        raise ValueError(f"Transactions are missing required columns: {', '.join(sorted(missing))}")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["amount"] = pd.to_numeric(frame["amount"], errors="coerce")
    frame = frame.dropna(subset=["date", "amount"])
    return frame[columns]


def filter_report_transactions(transactions: pd.DataFrame, start_date: date,
                               end_date: date) -> pd.DataFrame:
    """Return transactions within an inclusive report range."""
    if start_date > end_date:
        raise ValueError("Report start date must be on or before the end date.")
    return filter_transactions(_clean_transactions(transactions), start_date, end_date)


def build_filtered_csv(transactions: pd.DataFrame, start_date: date,
                       end_date: date) -> bytes:
    """Create a filtered, privacy-minimized transaction CSV."""
    filtered = filter_report_transactions(transactions, start_date, end_date)
    export = filtered.rename(columns={"note": "description"})
    for column in REPORT_COLUMNS:
        if column not in export:
            export[column] = ""
    export = export[REPORT_COLUMNS].copy()
    if not export.empty:
        export["date"] = pd.to_datetime(export["date"]).dt.strftime("%Y-%m-%d")
        export["description"] = export["description"].fillna("")
    return export.to_csv(index=False, lineterminator="\n").encode("utf-8")


def _money(value: float | None) -> str:
    return "Not available" if value is None else f"INR {value:,.2f}"


def _budget_rows(budgets: Mapping[str, float], expenses: pd.DataFrame,
                 start_date: date, end_date: date,
                 has_transaction_data: bool = True) -> list[list[str]]:
    totals = (expenses.groupby("category").amount.sum().to_dict()
              if not expenses.empty else {})
    rows: list[list[str]] = [["Category", "Allowance for period", "Spent", "Remaining", "Used"]]
    for category, monthly_limit in sorted(budgets.items()):
        monthly_limit = float(monthly_limit or 0)
        allowance = 0.0
        for period in pd.period_range(start_date.strftime("%Y-%m"), end_date.strftime("%Y-%m"), freq="M"):
            month_start = period.start_time.date()
            month_end = period.end_time.date()
            selected_start = max(start_date, month_start)
            selected_end = min(end_date, month_end)
            covered_days = max(0, (selected_end - selected_start).days + 1)
            days_in_month = calendar.monthrange(period.year, period.month)[1]
            allowance += monthly_limit * covered_days / days_in_month
        spent = float(totals.get(category, 0.0))
        if has_transaction_data:
            remaining = allowance - spent
            used = f"{spent / allowance:.1%}" if allowance > 0 else "N/A"
            spent_text, remaining_text = _money(spent), _money(remaining)
        else:
            used, spent_text, remaining_text = "N/A", "Not available", "Not available"
        rows.append([category, _money(allowance), spent_text, remaining_text, used])
    return rows


def _income_expense_chart(summary: pd.DataFrame) -> Drawing:
    width, height = 485, 185
    drawing = Drawing(width, height)
    left, right, top, bottom = 48, width - 14, height - 32, 42
    chart_width, chart_height = right - left, top - bottom
    values = []
    for row in summary.itertuples():
        values.extend([float(row.income), float(row.expenses)])
    max_value = max(values, default=0.0)
    scale_max = max_value * 1.12 if max_value > 0 else 1.0
    drawing.add(Line(left, bottom, right, bottom, strokeColor=colors.HexColor("#CBD5E1")))
    drawing.add(Line(left, bottom, left, top, strokeColor=colors.HexColor("#CBD5E1")))
    for tick in range(4):
        value = scale_max * tick / 3
        y = bottom + chart_height * tick / 3
        drawing.add(Line(left, y, right, y, strokeColor=colors.HexColor("#E8EDF4"), strokeWidth=0.6))
        label = f"{value / 1000:.0f}k" if value >= 1000 else f"{value:.0f}"
        drawing.add(String(left - 8, y - 3, label, textAnchor="end", fontName="Helvetica", fontSize=7,
                           fillColor=colors.HexColor("#526078")))
    count = max(1, len(summary))
    group_width = chart_width / count
    bar_width = min(17, group_width * 0.27)
    label_stride = max(1, math.ceil(count / 14))
    for index, row in enumerate(summary.itertuples()):
        center = left + group_width * (index + 0.5)
        for offset, amount, fill in [
            (-bar_width / 2, float(row.income), colors.HexColor("#12B886")),
            (bar_width / 2, float(row.expenses), colors.HexColor("#FF6B5E")),
        ]:
            bar_height = chart_height * amount / scale_max if amount > 0 else 0
            drawing.add(Rect(center + offset - bar_width / 2, bottom, bar_width, bar_height,
                             fillColor=fill, strokeColor=None))
        month_label = pd.Timestamp(row.month).strftime("%b %y")
        if index % label_stride == 0 or index == count - 1:
            drawing.add(String(center, bottom - 15, month_label, textAnchor="middle", fontName="Helvetica",
                               fontSize=7, fillColor=colors.HexColor("#526078")))
    legend_y = height - 12
    for x, label, fill in [
        (width - 158, "Income", colors.HexColor("#12B886")),
        (width - 80, "Expenses", colors.HexColor("#FF6B5E")),
    ]:
        drawing.add(Rect(x, legend_y - 2, 8, 8, fillColor=fill, strokeColor=None))
        drawing.add(String(x + 12, legend_y, label, fontName="Helvetica", fontSize=8,
                           fillColor=colors.HexColor("#334155")))
    return drawing


def build_pdf_report(
    transactions: pd.DataFrame,
    start_date: date,
    end_date: date,
    budgets: Mapping[str, float] | None = None,
    goals: list[Mapping[str, Any]] | None = None,
    *,
    generated_on: date | None = None,
    budget_source_note: str | None = None,
) -> bytes:
    """Build a formatted PDF report; callers must pass only one user's data."""
    if start_date > end_date:
        raise ValueError("Report start date must be on or before the end date.")
    generated_on = generated_on or date.today()
    budgets = budgets or {}
    filtered = filter_report_transactions(transactions, start_date, end_date)
    income_rows = filtered.loc[filtered.type == "Income"]
    expense_rows = filtered.loc[filtered.type == "Expense"]
    has_transaction_data = not filtered.empty
    income = float(income_rows.amount.sum()) if has_transaction_data else None
    expenses = float(expense_rows.amount.sum()) if has_transaction_data else None
    cash_flow = income - expenses if income is not None and expenses is not None else None
    savings_rate = cash_flow / income if income and cash_flow is not None else None
    summary = monthly_financial_summary(filtered, start_date, end_date)
    categories = category_expense_totals(filtered, start_date, end_date)
    goals_available = goals is not None
    goals = goals or []

    buffer = io.BytesIO()
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=21,
        leading=25, textColor=colors.HexColor("#101B33"), alignment=TA_LEFT, spaceAfter=5,
    ))
    styles.add(ParagraphStyle(
        name="ReportSub", parent=styles["Normal"], fontSize=9, leading=13,
        textColor=colors.HexColor("#64748B"), spaceAfter=10,
    ))
    styles.add(ParagraphStyle(
        name="Section", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12,
        leading=15, textColor=colors.HexColor("#101B33"), spaceBefore=12, spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="Note", parent=styles["Normal"], fontSize=8, leading=11,
        textColor=colors.HexColor("#526078"), spaceBefore=3, spaceAfter=6,
    ))
    page_width, page_height = A4

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#E2E8F0"))
        canvas.line(18 * mm, 15 * mm, page_width - 18 * mm, 15 * mm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(18 * mm, 10 * mm, "FinSight | Personal financial report")
        canvas.drawRightString(page_width - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    frame = Frame(18 * mm, 20 * mm, page_width - 36 * mm, page_height - 38 * mm,
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    document = BaseDocTemplate(buffer, pagesize=A4, title="FinSight Financial Report",
                               author="FinSight", leftMargin=18 * mm, rightMargin=18 * mm,
                               topMargin=18 * mm, bottomMargin=20 * mm)
    document.addPageTemplates([PageTemplate(id="report", frames=frame, onPage=footer)])

    story = [
        Paragraph("FinSight Financial Report", styles["ReportTitle"]),
        Paragraph(
            f"Report period: {start_date:%d %b %Y} to {end_date:%d %b %Y}<br/>"
            f"Generated: {generated_on:%d %b %Y}", styles["ReportSub"]
        ),
    ]
    metrics = [
        ["Income", _money(income), "Expenses", _money(expenses)],
        ["Net cash flow", _money(cash_flow), "Savings rate", f"{savings_rate:.1%}" if savings_rate is not None else "Not available"],
    ]
    metric_table = Table(metrics, colWidths=[31 * mm, 55 * mm, 31 * mm, 55 * mm])
    metric_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F3F6FB")),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#526078")),
        ("TEXTCOLOR", (2, 0), (2, -1), colors.HexColor("#526078")),
        ("TEXTCOLOR", (1, 0), (1, -1), colors.HexColor("#101B33")),
        ("TEXTCOLOR", (3, 0), (3, -1), colors.HexColor("#101B33")),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica-Bold"),
        ("FONTNAME", (3, 0), (3, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LINEBELOW", (0, 0), (-1, -2), 0.4, colors.white),
    ]))
    story.extend([metric_table, Spacer(1, 5 * mm)])

    story.append(Paragraph("Income versus expenses", styles["Section"]))
    if filtered.empty:
        story.append(Paragraph("No transaction data is available for this period.", styles["Note"]))
    else:
        story.append(_income_expense_chart(summary))

    story.append(Paragraph("Expense breakdown by category", styles["Section"]))
    if categories.empty:
        story.append(Paragraph("No expenses were recorded for this period.", styles["Note"]))
    else:
        category_data = [["Category", "Expenses", "Share of expenses"]]
        for row in categories.itertuples():
            amount = float(row.expenses)
            share = amount / expenses if expenses else 0
            category_data.append([escape(str(row.category)), _money(amount), f"{share:.1%}"])
        category_table = Table(
            _paragraph_table_data(category_data),
            colWidths=[80 * mm, 55 * mm, 37 * mm], repeatRows=1,
        )
        category_table.setStyle(_table_style())
        story.append(category_table)

    story.append(Paragraph("Budget usage", styles["Section"]))
    if not budgets:
        story.append(Paragraph("No budget limits are configured; budget usage is unavailable.", styles["Note"]))
    else:
        budget_note = (
            "Monthly report: compares expenses with the full monthly category allowance. "
            "Custom date range: each monthly allowance is prorated by selected calendar days in that month, "
            "then allowances are summed across the range. This avoids comparing partial-month expenses "
            "with a full-month budget."
        )
        if budget_source_note:
            budget_note += " " + budget_source_note
        story.append(Paragraph(budget_note, styles["Note"]))
        budget_data = _budget_rows(
            budgets, expense_rows, start_date, end_date, has_transaction_data
        )
        budget_table = Table(
            _paragraph_table_data(budget_data),
            colWidths=[35 * mm, 39 * mm, 35 * mm, 39 * mm, 24 * mm], repeatRows=1,
        )
        budget_table.setStyle(_table_style())
        story.append(budget_table)

    story.append(Paragraph(f"Financial goals (current snapshot as of {generated_on:%d %b %Y})", styles["Section"]))
    if not goals_available:
        story.append(Paragraph("Goal information could not be loaded for this report.", styles["Note"]))
    elif not goals:
        story.append(Paragraph("No financial goals are recorded as of the report generation date.", styles["Note"]))
    else:
        goal_data = [["Goal", "Target", "Saved", "Progress", "Remaining", "Target date"]]
        for goal in goals:
            target = float(goal.get("target_amount", 0) or 0)
            saved = float(goal.get("current_saved", 0) or 0)
            progress = min(100.0, saved / target * 100) if target > 0 else 0.0
            remaining = max(0.0, target - saved)
            goal_data.append([
                escape(str(goal.get("name", "Goal"))), _money(target), _money(saved), f"{progress:.1f}%",
                _money(remaining), escape(str(goal.get("target_date", "Not set"))),
            ])
        goal_table = Table(
            _paragraph_table_data(goal_data, font_size=7.5),
            colWidths=[40 * mm, 29 * mm, 29 * mm, 20 * mm, 29 * mm, 25 * mm], repeatRows=1,
        )
        goal_table.setStyle(_table_style(font_size=7.5))
        story.append(goal_table)

    if filtered.empty:
        story.append(Spacer(1, 3 * mm))
        story.append(Paragraph("This report contains no transactions for the selected date range.", styles["Note"]))
    document.build(story, canvasmaker=_uncompressed_canvas)
    return buffer.getvalue()


def _table_style(font_size: float = 8) -> TableStyle:
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#101B33")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
        ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#24324B")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D9E1EC")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F7FA")]),
    ])


def _paragraph_table_data(rows: list[list[str]], font_size: float = 8) -> list[list[Paragraph]]:
    header_style = ParagraphStyle(
        "ReportTableHeader", fontName="Helvetica-Bold", fontSize=font_size,
        leading=font_size + 2, textColor=colors.white,
    )
    body_style = ParagraphStyle(
        "ReportTableBody", fontName="Helvetica", fontSize=font_size,
        leading=font_size + 2, textColor=colors.HexColor("#24324B"),
    )
    return [
        [Paragraph(escape(str(cell)), header_style if row_index == 0 else body_style)
         for cell in row]
        for row_index, row in enumerate(rows)
    ]


def _uncompressed_canvas(*args, **kwargs):
    kwargs["pageCompression"] = 0
    return Canvas(*args, **kwargs)
