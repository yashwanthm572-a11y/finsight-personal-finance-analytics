"""Deterministic, user-data-backed answers for FinSight's assistant."""

from __future__ import annotations

import calendar
import re
from datetime import date

import pandas as pd
from forecasting import LINEAR_MODEL, forecast_future, prepare_monthly_expenses


def _money(value: float) -> str:
    return f"₹{value:,.0f}"


def _period_label(period: pd.Period, current: pd.Period) -> str:
    if period == current:
        return f"{period.strftime('%B %Y')} to date (through {date.today():%d %b %Y})"
    return period.strftime("%B %Y")


def _requested_period(question: str, today: date) -> pd.Period:
    current = pd.Period(today, freq="M")
    iso_month = re.search(r"\b(20\d{2})[-/](0?[1-9]|1[0-2])\b", question)
    if iso_month:
        return pd.Period(f"{iso_month.group(1)}-{int(iso_month.group(2)):02d}", freq="M")
    if "last month" in question or "previous month" in question:
        return current - 1
    if "this month" in question or "current month" in question or "so far" in question:
        return current
    for month_num, month_name in enumerate(calendar.month_name):
        if month_name and re.search(rf"\b{month_name.lower()}\b", question):
            year_match = re.search(rf"\b{month_name.lower()}\s+(20\d{{2}})\b", question)
            year = int(year_match.group(1)) if year_match else today.year
            return pd.Period(f"{year}-{month_num:02d}", freq="M")
    return current


def _mentioned_months(question: str, today: date) -> list[pd.Period]:
    found = []
    for month_num, month_name in enumerate(calendar.month_name):
        if not month_name:
            continue
        for match in re.finditer(rf"\b{month_name.lower()}(?:\s+(20\d{{2}}))?\b", question):
            year = int(match.group(1)) if match.group(1) else today.year
            found.append((match.start(), pd.Period(f"{year}-{month_num:02d}", freq="M")))
    return [period for _, period in sorted(found)]


def _normalized_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    required = {"date", "category", "type", "amount"}
    if transactions is None or transactions.empty or not required.issubset(transactions.columns):
        return pd.DataFrame({
            "date": pd.Series(dtype="datetime64[ns]"), "category": pd.Series(dtype="object"),
            "type": pd.Series(dtype="object"), "amount": pd.Series(dtype="float64"),
        })
    data = transactions.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")
    data = data.dropna(subset=["date", "amount"])
    return data[data["type"].isin(["Income", "Expense"]) & (data["amount"] >= 0)]


def fin_reply(
    question: str,
    transactions: pd.DataFrame,
    budgets: dict | None = None,
    goals: list[dict] | None = None,
    *,
    today: date | None = None,
    categories: list[str] | None = None,
) -> str:
    """Answer supported finance questions and name the data period in every answer.

    Callers must provide only the authenticated user's rows. This function has no
    database access and cannot query another account.
    """
    today = today or date.today()
    budgets = budgets or {}
    data = _normalized_transactions(transactions)
    current = pd.Period(today, freq="M")
    q = (question or "").strip().lower()
    compare_words = any(word in q for word in ("compare", "comparison", "versus", " vs ", "difference"))
    period = current if compare_words and ("last month" in q or "previous month" in q) else _requested_period(q, today)
    label = _period_label(period, current)
    in_period = data[data["date"].dt.to_period("M") == period]
    inc = float(in_period.loc[in_period.type == "Income", "amount"].sum())
    exp = float(in_period.loc[in_period.type == "Expense", "amount"].sum())

    if not q:
        return f"Please ask a question. No financial figures were calculated for {label}."
    if re.search(r"\b20\d{2}\b(?![-/]\d{1,2}\b)", q) and not re.search(r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b", q):
        return ("The requested period is a full year; Fin currently answers one calendar month at a time. "
                "No annual figures were inferred.")

    explicit_months = _mentioned_months(q, today)
    if compare_words and (any(word in q for word in ("month", "spend", "expense", "income")) or len(explicit_months) >= 2):
        if len(explicit_months) >= 2:
            previous, period = explicit_months[0], explicit_months[1]
        elif "last month" in q or "previous month" in q:
            previous, period = current - 1, current
        else:
            previous = period - 1
        in_period = data[data["date"].dt.to_period("M") == period]
        previous_rows = data[data["date"].dt.to_period("M") == previous]
        if in_period.empty or previous_rows.empty:
            missing = previous.strftime("%B %Y") if previous_rows.empty else period.strftime("%B %Y")
            return (f"I can’t compare {previous.strftime('%B %Y')} with {period.strftime('%B %Y')}: "
                    f"there is no transaction data recorded for {missing}. No figures were inferred.")
        this_exp = float(in_period.loc[in_period.type == "Expense", "amount"].sum())
        prev_exp = float(previous_rows.loc[previous_rows.type == "Expense", "amount"].sum())
        this_inc = float(in_period.loc[in_period.type == "Income", "amount"].sum())
        prev_inc = float(previous_rows.loc[previous_rows.type == "Income", "amount"].sum())
        return (f"For {previous.strftime('%B %Y')} vs {period.strftime('%B %Y')}: expenses were "
                f"{_money(prev_exp)} vs {_money(this_exp)} (change {_money(this_exp-prev_exp)}); "
                f"income was {_money(prev_inc)} vs {_money(this_inc)} "
                f"(change {_money(this_inc-prev_inc)}). These totals use recorded transactions only.")

    if any(word in q for word in ("goal", "goals", "saved toward", "progress")):
        if goals is None:
            return f"I can’t access your financial goals as of {today:%d %b %Y}, so I can’t report goal progress."
        if not goals:
            return f"You have no financial goals recorded as of {today:%d %b %Y}; no goal progress is available."
        lines = []
        for goal in goals:
            target = float(goal.get("target_amount", 0) or 0)
            saved = float(goal.get("current_saved", 0) or 0)
            pct = min(100.0, saved / target * 100) if target > 0 else 0.0
            remaining = max(0.0, target - saved)
            lines.append(f"**{goal.get('name', 'Goal')}**: {pct:.0f}% complete, {_money(remaining)} remaining (target {goal.get('target_date', 'not set')})")
        return f"Your goal snapshot as of {today:%d %b %Y}:\n\n- " + "\n- ".join(lines)

    if any(word in q for word in ("budget", "limit", "left in", "remaining budget", "budget usage")):
        if not budgets:
            return f"No budgets are configured for {label}, so budget usage and remaining amounts are unavailable."
        requested_category = next((cat for cat in budgets if re.search(rf"\b{re.escape(cat.lower())}\b", q)), None)
        if requested_category:
            limit = float(budgets[requested_category] or 0)
            used = float(in_period.loc[(in_period.type == "Expense") & (in_period.category == requested_category), "amount"].sum())
            if not in_period.empty and not (in_period.type == "Expense").any():
                return f"For {label}, there are no expense transactions to compare with the {requested_category} budget."
            remaining = limit - used
            pct = f"{used / limit:.0%}" if limit > 0 else "not meaningful because the limit is ₹0"
            return (f"For {label}, **{requested_category}** spending is {_money(used)} against a "
                    f"{_money(limit)} budget ({pct}); {_money(max(0, remaining))} remains" +
                    (f", or {_money(-remaining)} over budget." if remaining < 0 else "."))
        total_budget = sum(float(v or 0) for v in budgets.values())
        if in_period.empty:
            return f"No transactions are recorded for {label}; I can’t determine budget usage from this period. Configured budgets total {_money(total_budget)}."
        pct = f"{exp / total_budget:.0%}" if total_budget > 0 else "not meaningful because the total limit is ₹0"
        return f"For {label}, expenses are {_money(exp)} against configured budgets totaling {_money(total_budget)} ({pct} used). Remaining: {_money(max(0, total_budget-exp))}."

    named_category = any(re.search(rf"\b{re.escape(str(cat).lower())}\b", q) for cat in (categories or data.get("category", [])))
    if named_category or (any(word in q for word in ("category", "where", "top", "most", "biggest", "highest")) and any(word in q for word in ("spend", "spent", "expense", "category", "where", "top", "most", "biggest", "highest"))):
        expense_rows = in_period[in_period.type == "Expense"]
        if expense_rows.empty:
            return f"No expense transactions are recorded for {label}, so I can’t identify a leading category."
        totals = expense_rows.groupby("category").amount.sum().sort_values(ascending=False)
        requested_category = next((str(cat) for cat in (categories or expense_rows.category.unique())
                                   if re.search(rf"\b{re.escape(str(cat).lower())}\b", q)), None)
        if requested_category:
            amount = float(totals.get(requested_category, 0))
            if amount <= 0:
                return f"No spending is recorded in **{requested_category}** for {label}."
            share = amount / exp if exp else 0
            return f"For {label}, **{requested_category}** spending is {_money(amount)}, {share:.0%} of recorded expenses."
        top = totals.head(3)
        details = ", ".join(f"**{cat}** ({_money(amount)})" for cat, amount in top.items())
        return f"For {label}, the highest-spending categories are {details}."

    if any(word in q for word in ("saving tip", "save money", "reduce", "cut spending", "suggestion", "how can i save")):
        expense_rows = in_period[in_period.type == "Expense"]
        if expense_rows.empty:
            return f"I don’t have expense data for {label}, so I can’t make a data-based saving suggestion."
        totals = expense_rows.groupby("category").amount.sum().sort_values(ascending=False)
        category = str(totals.index[0])
        amount = float(totals.iloc[0])
        return (f"For {label}, **{category}** is your largest recorded expense category at {_money(amount)}. "
                f"A 10% reduction would save about {_money(amount * .10)} in this period; this is an illustration, not a guarantee.")

    if any(word in q for word in ("forecast", "predict", "next month", "future")):
        history = prepare_monthly_expenses(data, as_of=today)
        if len(history) < 6:
            return (f"I can’t produce an ML expense forecast for the month after the latest completed month: "
                    f"only {len(history)} completed months are available; at least 6 are required. "
                    "No future actual expenses were used.")
        forecast = forecast_future(history, LINEAR_MODEL, horizon=1)
        if forecast.empty:
            return "I can’t produce an expense forecast because there is no completed-month history. No figures were inferred."
        forecast_period = pd.Period(forecast.iloc[0]["month"], freq="M")
        return (f"For {forecast_period.strftime('%B %Y')}, the Linear Regression expense forecast is "
                f"about {_money(float(forecast.iloc[0]['forecast']))}. It uses completed-month history through "
                f"{history.index[-1].strftime('%B %Y')} and recursively generated lag features; it is an estimate, not a guarantee.")

    if any(word in q for word in ("unusual", "anomal", "odd", "strange", "spike")):
        expense_rows = in_period[in_period.type == "Expense"].copy()
        if expense_rows.empty:
            return f"No expense transactions are recorded for {label}, so there is no data to check for unusual spending."
        expense_rows["z"] = expense_rows.groupby("category").amount.transform(
            lambda values: (values - values.mean()) / values.std(ddof=1) if len(values) >= 3 and values.std(ddof=1) > 0
            else pd.Series(float("nan"), index=values.index)
        )
        unusual = expense_rows[expense_rows.z > 2.8].sort_values("z", ascending=False).head(3)
        if unusual.empty:
            categories_with_history = expense_rows.groupby("category").size().ge(3).any()
            if not categories_with_history:
                return f"There are too few same-category expense transactions in {label} to check for unusual spending reliably."
            return f"No expenses exceeded the unusual-spending threshold in {label}."
        details = ", ".join(f"{row.category} {_money(float(row.amount))} on {row.date:%d %b %Y}"
                             for row in unusual.itertuples())
        return f"Potentially unusual expenses in {label}: {details}. This is a statistical flag, not a judgment."

    if any(word in q for word in ("balance", "net", "cash flow", "savings", "saved", "income", "salary", "earn", "expense", "expenses", "spent", "spending", "total")):
        if in_period.empty:
            return f"No transactions are recorded for {label}; income, expenses, and balance are unavailable for this period."
        balance = inc - exp
        if any(word in q for word in ("balance", "net", "cash flow", "savings", "saved")):
            return f"For {label}, recorded income is {_money(inc)}, expenses are {_money(exp)}, and net cash flow (income minus expenses) is {_money(balance)}. This is not a bank balance."
        if any(word in q for word in ("income", "salary", "earn")) and not any(word in q for word in ("expense", "spent", "spending")):
            return f"For {label}, recorded income is {_money(inc)}."
        if any(word in q for word in ("expense", "expenses", "spent", "spending")) and not any(word in q for word in ("income", "salary", "earn")):
            count = int((in_period.type == "Expense").sum())
            return f"For {label}, recorded expenses total {_money(exp)} across {count} expense transactions."
        return f"For {label}, recorded income is {_money(inc)}, expenses are {_money(exp)}, and net cash flow is {_money(balance)}."

    return (f"I couldn’t match that to a supported finance question for {label}, so I won’t guess. "
            "Try asking about income, expenses, net cash flow, a category, budget usage, goals, month comparisons, or saving suggestions.")
