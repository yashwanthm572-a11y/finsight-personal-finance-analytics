"""Pure, account-agnostic calculations for FinSight's Insights page.

Callers must pass only the authenticated user's transaction rows.
"""

from __future__ import annotations

from datetime import date

import pandas as pd


SUMMARY_COLUMNS = ["month", "income", "expenses", "savings", "savings_rate"]
CATEGORY_TREND_COLUMNS = ["month", "category", "expenses"]


def filter_transactions(df: pd.DataFrame, start_date: date | None = None,
                        end_date: date | None = None) -> pd.DataFrame:
    """Filter rows by inclusive calendar dates while retaining the input columns."""
    if df.empty:
        return df.copy()
    if "date" not in df or "amount" not in df or "type" not in df:
        raise ValueError("Transactions must contain date, amount, and type columns.")
    dates = pd.to_datetime(df["date"], errors="coerce")
    mask = dates.notna()
    if start_date is not None:
        mask &= dates.dt.date >= pd.Timestamp(start_date).date()
    if end_date is not None:
        mask &= dates.dt.date <= pd.Timestamp(end_date).date()
    return df.loc[mask].copy()


def monthly_financial_summary(df: pd.DataFrame, start_date: date | None = None,
                              end_date: date | None = None) -> pd.DataFrame:
    """Return monthly income, expenses, savings, and savings rate.

    When a date range is supplied, every month touched by that range is
    represented, including months with no transactions. Savings rate is NaN
    when income is zero because the percentage is undefined.
    """
    filtered = filter_transactions(df, start_date, end_date)
    if start_date is not None and end_date is not None:
        first_period = pd.Period(pd.Timestamp(start_date), freq="M")
        last_period = pd.Period(pd.Timestamp(end_date), freq="M")
    elif not filtered.empty:
        tx_dates = pd.to_datetime(filtered["date"], errors="coerce").dropna()
        if tx_dates.empty:
            return pd.DataFrame(columns=SUMMARY_COLUMNS)
        first_period = tx_dates.min().to_period("M")
        last_period = tx_dates.max().to_period("M")
    else:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    if first_period > last_period:
        first_period, last_period = last_period, first_period
    months = pd.period_range(first_period, last_period, freq="M")
    if filtered.empty:
        summary = pd.DataFrame({"income": 0.0, "expenses": 0.0}, index=months)
    else:
        dates = pd.to_datetime(filtered["date"], errors="coerce")
        month_key = dates.dt.to_period("M")
        income = filtered.loc[filtered["type"] == "Income"].groupby(month_key).amount.sum()
        expenses = filtered.loc[filtered["type"] == "Expense"].groupby(month_key).amount.sum()
        summary = pd.DataFrame({
            "income": income.reindex(months, fill_value=0.0),
            "expenses": expenses.reindex(months, fill_value=0.0),
        }, index=months)
    summary["savings"] = summary["income"] - summary["expenses"]
    safe_income = summary["income"].where(summary["income"] != 0)
    summary["savings_rate"] = summary["savings"].divide(safe_income)
    summary.index = summary.index.to_timestamp()
    summary.index.name = "month"
    return summary.reset_index()[SUMMARY_COLUMNS]


def category_expense_totals(df: pd.DataFrame, start_date: date | None = None,
                            end_date: date | None = None) -> pd.DataFrame:
    """Return filtered expense totals by category, largest first."""
    filtered = filter_transactions(df, start_date, end_date)
    if filtered.empty:
        return pd.DataFrame({"category": pd.Series(dtype="object"),
                             "expenses": pd.Series(dtype="float64")})
    totals = (filtered.loc[filtered["type"] == "Expense"]
              .groupby("category", as_index=False).amount.sum()
              .rename(columns={"amount": "expenses"}))
    return totals.sort_values("expenses", ascending=False).reset_index(drop=True)


def category_expense_trends(df: pd.DataFrame, start_date: date | None = None,
                            end_date: date | None = None) -> pd.DataFrame:
    """Return monthly expense totals by category for trend charts."""
    filtered = filter_transactions(df, start_date, end_date)
    if filtered.empty:
        return pd.DataFrame({"month": pd.Series(dtype="datetime64[ns]"),
                             "category": pd.Series(dtype="object"),
                             "expenses": pd.Series(dtype="float64")})
    expense_rows = filtered.loc[filtered["type"] == "Expense"].copy()
    if expense_rows.empty:
        return pd.DataFrame({"month": pd.Series(dtype="datetime64[ns]"),
                             "category": pd.Series(dtype="object"),
                             "expenses": pd.Series(dtype="float64")})
    expense_rows["month"] = pd.to_datetime(expense_rows["date"]).dt.to_period("M").dt.to_timestamp()
    return (expense_rows.groupby(["month", "category"], as_index=False).amount.sum()
            .rename(columns={"amount": "expenses"})[CATEGORY_TREND_COLUMNS])
