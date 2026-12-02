"""
FinSight - AI-Powered Financial Analytics & Expense Prediction System
Streamlit UI script | ML forecasting | humanoid assistant "Fin"

Run:  pip install -r requirements.txt
      streamlit run app.py
"""
import re
import html as html_lib
import calendar
from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
from database.db import (
    DatabaseError, authenticate_user, get_budgets, get_transactions,
    create_goal, delete_goal, get_goals, get_user_by_id, initialize_database,
    register_user, replace_transactions, save_budgets, save_transaction, update_goal,
)
from financial_analytics import (
    category_expense_totals, category_expense_trends, filter_transactions,
    monthly_financial_summary,
)
from forecasting import (
    BASELINE_MODEL, FOREST_MODEL, LINEAR_MODEL, MODEL_NAMES,
    evaluate_models, forecast_future, prepare_monthly_expenses,
)
from fin_assistant import fin_reply
from reports import build_filtered_csv, build_pdf_report

# ───────────────────────── Config ─────────────────────────
USER_NAME = "Yashwanth"
CATEGORIES = ["Food", "Transport", "Rent", "Shopping", "Bills", "Health", "Fun"]
ICONS = {"Food": "🍜", "Transport": "🚌", "Rent": "🏠", "Shopping": "🛍️", "Bills": "💡",
         "Health": "💊", "Fun": "🎬", "Salary": "💼", "Other income": "✨"}
COLORS = ["#12B886", "#4C6EF5", "#101B33", "#FF6B5E", "#F5B700", "#9775FA", "#22B8CF"]
DEFAULT_BUDGET = {"Food": 8000, "Transport": 3000, "Rent": 12000, "Shopping": 4000,
                  "Bills": 3500, "Health": 2000, "Fun": 2500}
NAV = ["Overview", "Add transaction", "Insights", "Predictions", "Fin assistant", "Budget"]

st.set_page_config(page_title="FinSight", page_icon="💸", layout="wide",
                   initial_sidebar_state="expanded")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;700;800&family=DM+Sans:wght@400;500;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'DM Sans', sans-serif; }
h1, h2, h3, .sora { font-family: 'Sora', sans-serif !important; letter-spacing: -0.02em; }
.stApp { background: #F3F6FB; }
header[data-testid="stHeader"], #MainMenu, footer { display: none; }
.block-container { max-width: 1240px; background: #F3F6FB; min-height: 100vh;
  padding: 1.5rem 2rem 3rem; }
section[data-testid="stSidebar"] { background: #101B33; border-right: 1px solid #20304F; }
section[data-testid="stSidebar"] * { color: #EAF0FB; }
section[data-testid="stSidebar"] [role="radiogroup"] label { border-radius: 10px;
  padding: .65rem .75rem !important; margin: .15rem 0; }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: #12B886; }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
  color: #FFFFFF !important; }
section[data-testid="stSidebar"] [role="radiogroup"] label p { font-weight: 700; }
.block-container, .block-container p, .block-container span,
.block-container label, .block-container h1, .block-container h2,
.block-container h3 { color: #101B33; }
.block-container h1, .block-container h2, .block-container h3 { font-weight: 800; }
.hero { background: linear-gradient(135deg, #101B33 0%, #1B2B52 75%, #164E63 100%);
  color: #fff; border-radius: 16px; padding: 1.5rem; margin-bottom: 1rem;
  box-shadow: 0 10px 24px rgba(16,27,51,.10); }
.hero, .hero * { color: #fff !important; }
.hero small { opacity: .7; font-size: .8rem; }
.hero .big { font-family: 'Sora'; font-size: 2.2rem; font-weight: 800; margin: .1rem 0 .6rem; }
.bar { background: rgba(255,255,255,.18); height: 9px; border-radius: 9px; overflow: hidden; }
.bar > span { display: block; height: 100%; border-radius: 9px; background: #3DDBB0; }
.bar.warn > span { background: #FF6B5E; }
.stat-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: .75rem; margin-bottom: 1rem; }
.stat { background: #fff; border: 1px solid #E4E9F2; border-radius: 14px; padding: 1rem; }
.stat small { color: #6B7794; font-size: .78rem; display: block; margin-bottom: .35rem; }
.stat b { font-family: 'Sora'; font-size: 1.15rem; color: #101B33; }
.pos { color: #0CA678; } .neg { color: #E8590C; }
.card { background: #fff; border: 1px solid #E4E9F2; border-radius: 14px; padding: 1rem; margin-bottom: .8rem; }
.tx { display: flex; align-items: center; gap: .7rem; padding: .5rem 0; border-bottom: 1px solid #EEF1F7; }
.tx:last-child { border-bottom: 0; }
.tx .ic { width: 38px; height: 38px; border-radius: 12px; background: #EEF3FF;
  display: grid; place-items: center; font-size: 1.2rem; }
.tx .meta { flex: 1; line-height: 1.2; } .tx .meta small { color: #8A94AD; }
.tx .amt { font-family: 'Sora'; font-weight: 700; }
.pill { display: inline-block; background: #E6FCF5; color: #087F5B; border-radius: 99px;
  padding: .15rem .6rem; font-size: .75rem; font-weight: 700; }
.pill.bad { background: #FFE8E3; color: #C2410C; }
.bubble { padding: .6rem .85rem; border-radius: 18px; margin: .3rem 0; max-width: 88%; line-height: 1.35; }
.bubble.fin { background: #fff; border-bottom-left-radius: 5px; }
.bubble.me { background: #101B33; color: #fff; margin-left: auto; border-bottom-right-radius: 5px; }
.fin-wrap { display: grid; place-items: center; margin: .2rem 0 .4rem; }
.fin-svg { width: 150px; animation: float 3.2s ease-in-out infinite; }
.fin-svg .eye { transform-box: fill-box; transform-origin: center; animation: blink 4.5s infinite; }
.fin-svg .mouth { transform-box: fill-box; transform-origin: center; }
.fin-svg.talk .mouth { animation: talk .28s 10 alternate; }
.fin-svg .ring { animation: pulse 2.4s ease-in-out infinite; }
@keyframes float { 50% { transform: translateY(-6px); } }
@keyframes blink { 0%,94%,100% { transform: scaleY(1); } 97% { transform: scaleY(.08); } }
@keyframes talk { from { transform: scaleY(.4); } to { transform: scaleY(1.5); } }
@keyframes pulse { 50% { opacity: .35; } }
@media (prefers-reduced-motion: reduce) { .fin-svg, .fin-svg * { animation: none !important; } }
div[data-testid="stForm"] { background: #fff; border-radius: 20px; border: 0; }
.stButton > button, .stFormSubmitButton > button { border-radius: 14px; font-weight: 700; }
div[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #E4E9F2;
  border-radius: 14px; padding: 1rem; }
@media (max-width: 640px) {
  .stat-row { grid-template-columns: 1fr; }
  .block-container { padding: 1rem; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ───────────────────────── Data layer ─────────────────────────
def inr(x: float) -> str:
    return f"₹{x:,.0f}"


def html(s: str) -> str:
    """Strip indentation so markdown never treats HTML as a code block."""
    return "".join(line.strip() for line in s.splitlines())


@st.cache_data
def make_data(seed: int = 7) -> pd.DataFrame:
    """Synthetic 12-month transaction history so the demo works instantly."""
    rng = np.random.default_rng(seed)
    end = pd.Timestamp.today().normalize()
    start = (end - pd.DateOffset(months=12)).replace(day=1)
    rows = []
    for d in pd.date_range(start, end):
        k = (d.year - start.year) * 12 + d.month - start.month
        g = 1 + 0.012 * k  # gentle inflation / lifestyle creep
        if d.day == 1:
            rows.append((d, "Salary", "Income", 45000.0, "Monthly salary"))
            rows.append((d, "Rent", "Expense", 12000.0, "House rent"))
        if d.day == 5:
            rows.append((d, "Bills", "Expense", float(rng.integers(2800, 3600)), "Electricity & internet"))
        if rng.random() < 0.85:
            rows.append((d, "Food", "Expense", max(60, rng.normal(260, 90) * g), "Meals & groceries"))
        if rng.random() < 0.50:
            rows.append((d, "Transport", "Expense", max(30, rng.normal(140, 60) * g), "Bus / fuel"))
        if rng.random() < 0.12:
            rows.append((d, "Shopping", "Expense", float(rng.lognormal(7.2, 0.5)) * g, "Online order"))
        if rng.random() < 0.05:
            rows.append((d, "Health", "Expense", max(100, rng.normal(700, 300)), "Pharmacy / clinic"))
        if rng.random() < 0.15:
            rows.append((d, "Fun", "Expense", max(100, rng.normal(600, 250)) * g, "Movies & outings"))
    df = pd.DataFrame(rows, columns=["date", "category", "type", "amount", "note"])
    spikes = df[df.type == "Expense"].sample(3, random_state=seed).index
    df.loc[spikes, "amount"] *= 4  # planted anomalies for the detector to find
    df["amount"] = df["amount"].round(0)
    return df.sort_values("date").reset_index(drop=True)


def expenses(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.type == "Expense"]


def this_month(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.date.dt.to_period("M") == pd.Period(date.today(), "M")]


def monthly_totals(df: pd.DataFrame) -> pd.Series:
    e = expenses(df)
    return e.groupby(e.date.dt.to_period("M")).amount.sum()


# ───────────────────────── ML layer ─────────────────────────
def forecast_total(df: pd.DataFrame, horizon: int = 4):
    """Linear-trend forecast on completed months. Returns (history, forecast, std, slope)."""
    s = monthly_totals(df)
    hist = s[s.index < pd.Period(date.today(), "M")]
    if hist.empty:
        end = pd.Period(date.today(), "M") - 1
        hist = pd.Series(0.0, index=pd.period_range(end=end, periods=3, freq="M"))
    X = np.arange(len(hist)).reshape(-1, 1)
    model = LinearRegression().fit(X, hist.values)
    sd = float((hist.values - model.predict(X)).std())
    fx = np.arange(len(hist), len(hist) + horizon).reshape(-1, 1)
    pred = pd.Series(model.predict(fx), index=[hist.index[-1] + i + 1 for i in range(horizon)])
    return hist, pred, sd, float(model.coef_[0])


def forecast_by_category(df: pd.DataFrame) -> pd.Series:
    """Next-month forecast per category (index 1 = month after the current one)."""
    e = expenses(df)
    cur = pd.Period(date.today(), "M")
    out = {}
    for cat in CATEGORIES:
        s = e[e.category == cat].groupby(e.date.dt.to_period("M")).amount.sum()
        s = s[s.index < cur]
        if len(s) < 3:
            out[cat] = float(s.mean()) if len(s) else 0.0
            continue
        m = LinearRegression().fit(np.arange(len(s)).reshape(-1, 1), s.values)
        out[cat] = max(0.0, float(m.predict([[len(s) + 1]])[0]))
    return pd.Series(out)


def find_anomalies(df: pd.DataFrame, z: float = 2.8) -> pd.DataFrame:
    """Per-category z-score outlier detection on expenses."""
    e = expenses(df).copy()
    g = e.groupby("category").amount
    e["z"] = (e.amount - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    return e[e.z > z].sort_values("z", ascending=False)


# ───────────────────────── UI helpers ─────────────────────────
def style_fig(fig, h=260):
    fig.update_layout(height=h, margin=dict(l=4, r=4, t=10, b=4), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family="DM Sans", color="#101B33"),
                      legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E7ECF5")
    return fig


def avatar(talking: bool = False) -> str:
    cls = "talk" if talking else ""
    return html(f"""
    <div class="fin-wrap"><svg class="fin-svg {cls}" viewBox="0 0 200 200" xmlns="http://www.w3.org/2000/svg">
      <circle class="ring" cx="100" cy="100" r="94" fill="none" stroke="#3DDBB0" stroke-width="2" stroke-dasharray="4 8"/>
      <line x1="100" y1="22" x2="100" y2="42" stroke="#101B33" stroke-width="5" stroke-linecap="round"/>
      <circle cx="100" cy="18" r="8" fill="#FF6B5E"/>
      <rect x="40" y="42" width="120" height="104" rx="38" fill="#101B33"/>
      <rect x="52" y="58" width="96" height="62" rx="28" fill="#1B2B52"/>
      <ellipse class="eye" cx="78" cy="88" rx="11" ry="13" fill="#3DDBB0"/>
      <ellipse class="eye" cx="122" cy="88" rx="11" ry="13" fill="#3DDBB0"/>
      <rect class="mouth" x="86" y="106" width="28" height="7" rx="3.5" fill="#3DDBB0"/>
      <circle cx="62" cy="108" r="6" fill="#FF6B5E" opacity=".55"/>
      <circle cx="138" cy="108" r="6" fill="#FF6B5E" opacity=".55"/>
      <rect x="70" y="150" width="60" height="34" rx="14" fill="#12B886"/>
      <text x="100" y="173" text-anchor="middle" font-family="Sora" font-weight="800" font-size="15" fill="#fff">₹</text>
    </svg></div>""")


def tx_list(rows: pd.DataFrame):
    items = ""
    for _, r in rows.iterrows():
        sign, cls = ("+", "pos") if r.type == "Income" else ("−", "")
        note = html_lib.escape(str(r.note or r.category), quote=True)
        category = html_lib.escape(str(r.category), quote=True)
        items += (f'<div class="tx"><div class="ic">{ICONS.get(r.category, "💸")}</div>'
                  f'<div class="meta"><b>{note}</b><br><small>{category} · {r.date:%d %b}</small></div>'
                  f'<div class="amt {cls}">{sign}{inr(r.amount)}</div></div>')
    st.markdown(html(f'<div class="card">{items}</div>'), unsafe_allow_html=True)


# ───────────────────────── Fin (humanoid assistant) ─────────────────────────
# ───────────────────────── Pages ─────────────────────────
def page_home(df, budgets):
    st.markdown("## Financial overview")
    st.caption(f"Welcome back, {USER_NAME}")
    if df.empty:
        st.info("No transactions yet. Add a transaction to populate your overview and forecasts.")
        return
    cm = this_month(df)
    spent = expenses(cm).amount.sum()
    income = cm[cm.type == "Income"].amount.sum()
    total_b = sum(budgets.values())
    pct = min(spent / total_b, 1.0)
    warn = "warn" if spent > total_b else ""
    _, pred, _, _ = forecast_total(df)
    st.markdown(html(f"""
    <div class="hero"><small>Spent in {date.today():%B %Y}</small>
    <div class="big">{inr(spent)}</div>
    <div class="bar {warn}"><span style="width:{pct * 100:.0f}%"></span></div>
    <small>{inr(max(total_b - spent, 0))} left of {inr(total_b)} budget</small></div>
    <div class="stat-row">
      <div class="stat"><small>Income</small><b class="pos">{inr(income)}</b></div>
      <div class="stat"><small>Saved so far</small><b>{inr(income - spent)}</b></div>
      <div class="stat"><small>Next month forecast</small><b>{inr(pred.iloc[1])}</b></div>
    </div>"""), unsafe_allow_html=True)

    chart_col, activity_col = st.columns([1.15, 1], gap="medium")
    with chart_col:
        by_cat = expenses(cm).groupby("category").amount.sum().reset_index()
        if not by_cat.empty:
            fig = px.pie(by_cat, names="category", values="amount", hole=0.62,
                         color_discrete_sequence=COLORS)
            fig.update_traces(textinfo="none")
            with st.container(border=True):
                st.markdown("**Where your money went**")
                st.plotly_chart(style_fig(fig, 260), width="stretch",
                                config={"displayModeBar": False},
                                alt="Current-month expenses grouped by category")
        else:
            st.info("No expenses have been recorded this month yet.")
    with activity_col:
        with st.container(border=True):
            st.markdown("**Recent activity**")
            if df.empty:
                st.info("Add a transaction to see recent activity here.")
            else:
                tx_list(df.sort_values("date", ascending=False).head(6))


def page_add(df, budgets):
    user_id = st.session_state.auth_user["id"]
    st.markdown("## Add transaction")
    with st.form(f"add_{user_id}", clear_on_submit=True):
        kind = st.radio("Type", ["Expense", "Income"], horizontal=True)
        amount = st.number_input("Amount (₹)", min_value=0.0, step=50.0)
        cat = st.selectbox("Category", CATEGORIES + ["Salary", "Other income"])
        d = st.date_input("Date", value=date.today(), max_value=date.today())
        note = st.text_input("Note", placeholder="e.g. Lunch with friends")
        ok = st.form_submit_button("Save transaction", width="stretch", type="primary")
    if ok:
        if amount <= 0:
            st.warning("Enter an amount greater than 0.")
            return
        try:
            save_transaction({"date": pd.Timestamp(d), "category": cat, "type": kind,
                              "amount": float(amount), "note": note}, user_id=user_id)
            st.session_state.df = transactions_frame(get_transactions(user_id=user_id))
        except DatabaseError as exc:
            st.error(f"Could not save transaction: {exc}")
            return
        st.toast(f"Saved {inr(amount)} · {cat}", icon="✅")
        if kind == "Expense" and cat in budgets:
            used = expenses(this_month(st.session_state.df))
            used = used[used.category == cat].amount.sum()
            if used > budgets[cat]:
                st.error(f"{cat} is now {inr(used - budgets[cat])} over its monthly limit.")


def page_insights(df, budgets):
    user_id = st.session_state.auth_user["id"]
    st.markdown("## Insights")
    available_dates = pd.to_datetime(df["date"], errors="coerce").dropna() if not df.empty else pd.Series(dtype="datetime64[ns]")
    today = date.today()
    default_range = ((available_dates.min().date(), available_dates.max().date())
                     if not available_dates.empty else (today.replace(day=1), today))
    selected_range = st.date_input("Date range", value=default_range,
                                   key=f"insights_range_{user_id}")
    if isinstance(selected_range, (tuple, list)):
        start_date = selected_range[0] if selected_range else default_range[0]
        end_date = selected_range[-1] if len(selected_range) > 1 else start_date
    else:
        start_date = end_date = selected_range
    if start_date > end_date:
        start_date, end_date = end_date, start_date

    filtered = filter_transactions(df, start_date, end_date)
    st.caption(f"Analytics from {start_date:%d %b %Y} to {end_date:%d %b %Y}")
    if filtered.empty:
        st.info("No transactions were recorded in this date range. Choose another range or add transactions.")
        return
    e = expenses(filtered).copy()
    income_total = filtered.loc[filtered["type"] == "Income", "amount"].sum()
    expense_total = e["amount"].sum()
    savings_total = income_total - expense_total
    savings_rate = savings_total / income_total if income_total else None
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Income", inr(income_total))
    m2.metric("Expenses", inr(expense_total))
    m3.metric("Savings", inr(savings_total))
    m4.metric("Savings rate", f"{savings_rate:.1%}" if savings_rate is not None else "—")

    st.markdown("**Monthly financial performance**")
    summary = monthly_financial_summary(filtered, start_date, end_date)
    performance = go.Figure()
    performance.add_bar(x=summary["month"], y=summary["income"], name="Income",
                        marker_color="#12B886")
    performance.add_bar(x=summary["month"], y=summary["expenses"], name="Expenses",
                        marker_color="#FF6B5E")
    performance.add_scatter(x=summary["month"], y=summary["savings"], name="Savings",
                            mode="lines+markers", line=dict(color="#4C6EF5", width=3))
    performance.update_layout(barmode="group", yaxis_title="Amount", xaxis_title="Month")
    st.plotly_chart(
        style_fig(performance, 320), width="stretch", config={"displayModeBar": False},
        alt="Monthly income, expenses, and net savings for the selected date range",
    )

    rate_fig = px.line(summary, x="month", y="savings_rate", markers=True,
                       color_discrete_sequence=["#9775FA"])
    rate_fig.update_yaxes(tickformat=".0%", title="Savings rate")
    st.markdown("**Monthly savings rate**")
    st.plotly_chart(
        style_fig(rate_fig, 240), width="stretch", config={"displayModeBar": False},
        alt="Monthly savings rate for the selected date range",
    )

    st.markdown("**Monthly income, expenses, and savings**")
    visible_summary = summary.copy()
    visible_summary["month"] = visible_summary["month"].dt.strftime("%b %Y")
    visible_summary["savings_rate"] = visible_summary["savings_rate"].map(
        lambda value: f"{value:.1%}" if pd.notna(value) else "—"
    )
    st.dataframe(visible_summary, hide_index=True, width="stretch")

    category_totals = category_expense_totals(filtered)
    st.markdown("**Expense by category**")
    if category_totals.empty:
        st.info("No expenses in this date range.")
    else:
        cat_col, trend_col = st.columns(2, gap="medium")
        with cat_col:
            fig = px.bar(category_totals, x="category", y="expenses",
                         color_discrete_sequence=["#12B886"])
            st.plotly_chart(
                style_fig(fig, 280), width="stretch", config={"displayModeBar": False},
                alt="Expense totals by category in the selected date range",
            )
        with trend_col:
            st.markdown("**Category expense trends**")
            trends = category_expense_trends(filtered)
            fig = px.area(trends, x="month", y="expenses", color="category",
                          color_discrete_sequence=COLORS)
            st.plotly_chart(
                style_fig(fig, 280), width="stretch", config={"displayModeBar": False},
                alt="Monthly expense trends split by category",
            )

    st.markdown("**Monthly spending**")
    e["month"] = e.date.dt.to_period("M").dt.to_timestamp()
    m = e.groupby("month").amount.sum().reset_index()
    fig = px.bar(m, x="month", y="amount", color_discrete_sequence=["#101B33"])
    st.plotly_chart(
        style_fig(fig), width="stretch", config={"displayModeBar": False},
        alt="Monthly spending totals in the selected date range",
    )

    st.markdown("**Category mix over time**")
    c = e.groupby(["month", "category"]).amount.sum().reset_index()
    fig = px.area(c, x="month", y="amount", color="category", color_discrete_sequence=COLORS)
    st.plotly_chart(
        style_fig(fig, 280), width="stretch", config={"displayModeBar": False},
        alt="Monthly expense category mix over time",
    )

    st.markdown("**Which weekday costs you most?**")
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    w = e.assign(day=e.date.dt.day_name()).groupby("day").amount.sum().reindex(order).reset_index()
    fig = px.bar(w, x="day", y="amount", color_discrete_sequence=["#12B886"])
    st.plotly_chart(
        style_fig(fig, 220), width="stretch", config={"displayModeBar": False},
        alt="Recorded expenses grouped by weekday",
    )

    st.markdown("**Unusual transactions** <span class='pill bad'>anomaly detector</span>", unsafe_allow_html=True)
    a = find_anomalies(filtered).head(5)
    if a.empty:
        st.info("No unusual spending found.")
    else:
        st.dataframe(a[["date", "category", "amount", "z"]].rename(columns={"z": "z-score"})
                     .assign(date=lambda x: x.date.dt.strftime("%d %b %Y"), **{"z-score": lambda x: x["z-score"].round(1)}),
                     hide_index=True, width="stretch")


def page_predict(df, budgets):
    st.markdown("## Expense predictions")
    user_id = st.session_state.auth_user["id"]
    if df.empty:
        st.info("Add transactions to see model evaluation, forecasts, and What-if savings estimates.")
        return
    history = prepare_monthly_expenses(df)
    comparison = evaluate_models(history)

    if history.empty:
        st.info("No completed-month expense history is available for forecasting.")
    elif comparison["status"] == "evaluated":
        metrics = comparison["metrics"]
        best_model = comparison["best_model"]
        best_row = metrics.loc[metrics["Model"] == best_model].iloc[0]
        st.success(
            f"Best holdout model: {best_model} | MAE {inr(best_row['MAE'])} | "
            f"RMSE {inr(best_row['RMSE'])}. Selection uses lowest MAE, with RMSE as the tie-breaker."
        )
        st.markdown("**Model evaluation**")
        display_metrics = metrics.rename(columns={"R2": "R-squared"}).copy()
        display_metrics["R-squared"] = display_metrics["R-squared"].map(
            lambda value: f"{value:.3f}" if pd.notna(value) else "N/A"
        )
        st.dataframe(
            display_metrics, hide_index=True, width="stretch",
            alt="Holdout MAE, RMSE, and R-squared for the three forecasting models",
        )

        valid_metrics = metrics.dropna(subset=["MAE", "RMSE"])
        if not valid_metrics.empty:
            error_chart = px.bar(
                valid_metrics.melt(
                    id_vars="Model", value_vars=["MAE", "RMSE"],
                    var_name="Metric", value_name="Error",
                ),
                x="Model", y="Error", color="Metric", barmode="group",
                color_discrete_sequence=["#4C6EF5", "#FF6B5E"],
            )
            st.markdown("**Model error comparison (lower is better)**")
            st.plotly_chart(
                style_fig(error_chart, 280), width="stretch",
                config={"displayModeBar": False},
                alt="MAE and RMSE comparison across the evaluated models",
            )

        actual_predicted = comparison["actual_vs_predicted"]
        actual_chart = go.Figure()
        actual_chart.add_scatter(
            x=actual_predicted["month"], y=actual_predicted["Actual"],
            name="Actual", mode="lines+markers", line=dict(color="#101B33", width=3),
        )
        model_colors = {
            BASELINE_MODEL: "#9775FA", LINEAR_MODEL: "#12B886", FOREST_MODEL: "#FF6B5E"
        }
        for model_name in MODEL_NAMES:
            actual_chart.add_scatter(
                x=actual_predicted["month"], y=actual_predicted[model_name],
                name=model_name, mode="lines+markers",
                line=dict(color=model_colors[model_name], dash="dash"),
            )
        actual_chart.update_layout(xaxis_title="Holdout month", yaxis_title="Expense")
        st.markdown("**Actual vs predicted expenses**")
        st.plotly_chart(
            style_fig(actual_chart, 320), width="stretch",
            config={"displayModeBar": False},
            alt="Actual and predicted expenses for each month in the chronological holdout",
        )
    else:
        st.info(comparison["reason"])
        if len(history):
            st.caption(
                "Model scores and a best-model label are withheld until there is enough history. "
                "A last-month baseline forecast is still available below."
            )

    if not history.empty:
        if comparison["status"] == "evaluated":
            model_options = comparison["metrics"].dropna(subset=["MAE", "RMSE"])["Model"].tolist()
        else:
            model_options = [BASELINE_MODEL]
        if not model_options:
            model_options = [BASELINE_MODEL]
        default_model = comparison["best_model"] or BASELINE_MODEL
        if default_model not in model_options:
            default_model = model_options[0]
        selected_model = st.selectbox(
            "Forecast model", model_options, index=model_options.index(default_model),
            key=f"future_model_{user_id}",
        )
        horizon = st.slider(
            "Future months", min_value=1, max_value=12, value=3,
            key=f"future_horizon_{user_id}",
        )
        try:
            future = forecast_future(history, selected_model, horizon)
            future_chart = go.Figure()
            future_chart.add_scatter(
                x=history.index[-12:].to_timestamp(), y=history.iloc[-12:].values,
                name="Completed-month actuals", mode="lines+markers",
                line=dict(color="#101B33", width=3),
            )
            future_chart.add_scatter(
                x=future["month"], y=future["forecast"],
                name=f"{selected_model} forecast", mode="lines+markers",
                line=dict(color="#12B886", width=3, dash="dash"),
            )
            future_chart.update_layout(xaxis_title="Month", yaxis_title="Expense")
            st.markdown("**Future monthly expense forecast**")
            st.plotly_chart(
                style_fig(future_chart, 300), width="stretch",
                config={"displayModeBar": False},
                alt="Recent completed-month expenses followed by recursive future forecasts",
            )
            st.caption(
                "Each future prediction is fed into the next month's lag features. "
                "No future actual expenses are used."
            )
        except Exception as exc:
            st.warning(f"A forecast is unavailable for this history: {exc}")

    st.info(
        "Forecasts use completed monthly expenses. Missing months between recorded expense months "
        "are treated as zero, so incomplete transaction imports can affect results. Short holdouts "
        "can make scores unstable, and unexpected spending changes are not predictable."
    )

    st.markdown("**Next month by category**")
    f = forecast_by_category(df)
    fc = f.reset_index()
    fc.columns = ["category", "forecast"]
    fig = px.bar(fc.sort_values("forecast"), x="forecast", y="category", orientation="h",
                 color_discrete_sequence=["#4C6EF5"])
    st.plotly_chart(
        style_fig(fig, 260), width="stretch", config={"displayModeBar": False},
        alt="Next-month expenses forecast by category",
    )

    st.markdown("**What-if simulator**")
    flex = [c for c in CATEGORIES if c not in ("Rent", "Bills")]
    cat = st.selectbox("Reduce spending on", flex, key=f"whatif_category_{user_id}")
    cut = st.slider("Cut by (%)", 0, 50, 15, key=f"whatif_cut_{user_id}")
    saved = f[cat] * cut / 100
    st.markdown(html(f"""<div class="card">Cutting <b>{cat}</b> by {cut}% saves
    <b class="pos">{inr(saved)}</b> per month, or <b class="pos">{inr(saved * 12)}</b> a year.</div>"""),
                unsafe_allow_html=True)


def page_fin(df, budgets):
    user_id = st.session_state.auth_user["id"]
    chat_key = f"fin_chat_{user_id}"
    try:
        goals = get_goals(user_id=user_id)
    except DatabaseError as exc:
        st.error(f"Could not load your financial goals: {exc}")
        goals = None
    st.markdown("## Fin assistant")
    st.caption("Fin uses rule-based answers from your account data. Each answer names its date or month period.")
    st.session_state.setdefault(chat_key, [("fin", f"Hi {USER_NAME}! Ask me about income, expenses, budgets, goals, categories, or month comparisons.")])
    q = None
    st.markdown(avatar(talking=True), unsafe_allow_html=True)
    chips = ["Income and expenses this month", "Highest spending category", "Food spending this month",
             "Budget usage this month", "Goal progress", "Compare spending with last month", "Saving suggestion"]
    for start in range(0, len(chips), 3):
        cols = st.columns(3, gap="small", wrap=True)
        for col, label in zip(cols, chips[start:start + 3]):
            if col.button(label, key=f"chip_{label}", width="stretch"):
                q = label
    with st.form(f"fin_chat_form_{user_id}", clear_on_submit=True):
        typed = st.text_input("Ask Fin", placeholder="How much did I spend on Food in October 2026?", label_visibility="collapsed")
        sent = st.form_submit_button("Send", width="stretch", type="primary")
    q = q or (typed if sent and typed.strip() else None)
    if q:
        st.session_state[chat_key].append(("me", q))
        st.session_state[chat_key].append(("fin", fin_reply(q, df, budgets, goals, categories=CATEGORIES)))
    for who, msg in st.session_state[chat_key][-12:]:
        text = html_lib.escape(msg)
        text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
        text = re.sub(r"(?<!\*)\*(?!\*)(.+?)\*", r"<i>\1</i>", text)
        bubble = "".join(f"<div>{p.lstrip('- ')}</div>" for p in text.split("\n") if p.strip())
        st.markdown(f'<div class="bubble {who}">{bubble}</div>', unsafe_allow_html=True)


def render_goal_manager(user_id):
    st.markdown("### Financial goals")
    with st.form(f"create_goal_{user_id}", clear_on_submit=True):
        name = st.text_input("Goal name", max_chars=80, key=f"new_goal_name_{user_id}")
        target = st.number_input("Target amount (₹)", min_value=0.01, value=50000.0,
                                 step=1000.0, key=f"new_goal_target_{user_id}")
        saved = st.number_input("Already saved (₹)", min_value=0.0, value=0.0,
                                step=500.0, key=f"new_goal_saved_{user_id}")
        target_date = st.date_input("Target date", value=date.today(),
                                    key=f"new_goal_date_{user_id}")
        submitted = st.form_submit_button("Create goal", type="primary", width="stretch")
    if submitted:
        try:
            create_goal(user_id, name, target, saved, target_date)
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
        except DatabaseError as exc:
            st.error(f"Could not create goal: {exc}")

    try:
        goals = get_goals(user_id)
    except DatabaseError as exc:
        st.error(f"Could not load your goals: {exc}")
        return
    if not goals:
        st.info("You have no financial goals yet. Create one above to track your progress.")
        return

    for goal in goals:
        with st.expander(f"{goal['name']} · target {goal['target_date']}"):
            target_amount = float(goal["target_amount"])
            current_saved = float(goal["current_saved"])
            progress = current_saved / target_amount if target_amount else 0.0
            st.progress(min(max(progress, 0.0), 1.0))
            st.caption(
                f"{progress:.1%} complete · {inr(current_saved)} saved · "
                f"{inr(max(target_amount - current_saved, 0.0))} remaining of {inr(target_amount)}"
            )
            with st.form(f"edit_goal_{user_id}_{goal['id']}"):
                updated_name = st.text_input(
                    "Goal name", value=goal["name"], max_chars=80,
                    key=f"edit_goal_name_{user_id}_{goal['id']}",
                )
                updated_target = st.number_input(
                    "Target amount (₹)", min_value=0.01, value=target_amount,
                    step=1000.0, key=f"edit_goal_target_{user_id}_{goal['id']}",
                )
                updated_saved = st.number_input(
                    "Already saved (₹)", min_value=0.0, value=current_saved,
                    step=500.0, key=f"edit_goal_saved_{user_id}_{goal['id']}",
                )
                updated_date = st.date_input(
                    "Target date", value=date.fromisoformat(goal["target_date"]),
                    key=f"edit_goal_date_{user_id}_{goal['id']}",
                )
                update_submitted = st.form_submit_button("Save changes")
            if update_submitted:
                try:
                    update_goal(goal["id"], user_id, {
                        "name": updated_name,
                        "target_amount": updated_target,
                        "current_saved": updated_saved,
                        "target_date": updated_date,
                    })
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
                except DatabaseError as exc:
                    st.error(f"Could not update goal: {exc}")
            confirm_key = f"confirm_delete_goal_{user_id}_{goal['id']}"
            if st.button("Delete goal", key=f"delete_goal_{user_id}_{goal['id']}"):
                st.session_state[confirm_key] = True
            if st.session_state.get(confirm_key):
                st.warning(f"Delete the goal ‘{goal['name']}’? This cannot be undone.")
                confirm_col, cancel_col = st.columns(2)
                if confirm_col.button("Confirm delete", key=f"confirm_delete_goal_button_{user_id}_{goal['id']}"):
                    try:
                        delete_goal(goal["id"], user_id)
                        st.session_state.pop(confirm_key, None)
                        st.rerun()
                    except DatabaseError as exc:
                        st.error(f"Could not delete goal: {exc}")
                if cancel_col.button("Cancel", key=f"cancel_delete_goal_{user_id}_{goal['id']}"):
                    st.session_state.pop(confirm_key, None)
                    st.rerun()


def page_budget(df, budgets):
    user_id = st.session_state.auth_user["id"]
    st.markdown("## Budget & export")
    cm = expenses(this_month(df))
    st.markdown("**Monthly category limits**")
    budget_inputs = {}
    with st.form(f"budget_form_{user_id}"):
        budget_cols = st.columns(2, gap="medium", wrap=True)
        for index, cat in enumerate(CATEGORIES):
            with budget_cols[index % 2]:
                budget_inputs[cat] = st.number_input(
                    f"{ICONS[cat]} {cat} limit (₹)", 0, 200000, int(budgets[cat]), 500,
                    key=f"b_{user_id}_{cat}",
                )
        save_limits = st.form_submit_button(
            "Save budget limits", width="stretch", type="primary",
            key=f"save_budgets_{user_id}",
        )
    if save_limits:
        try:
            save_budgets(budget_inputs, user_id=user_id)
            budgets = budget_inputs
            st.session_state.budgets = budget_inputs
            st.toast("Budget limits saved.", icon="✅")
        except DatabaseError as exc:
            st.error(f"Could not save budgets: {exc}")
    for cat in CATEGORIES:
        used = cm[cm.category == cat].amount.sum()
        limit = float(budgets[cat])
        if limit > 0:
            ratio = used / limit
            st.progress(min(ratio, 1.0), text=f"{inr(used)} used · {ratio:.0%} of limit")
        else:
            st.caption(f"{cat}: {inr(used)} spent · no monthly limit set")
    st.divider()
    render_goal_manager(user_id)
    st.divider()
    st.markdown("### Reports & export")
    period_mode = st.radio(
        "Report period", ["Monthly", "Custom date range"], horizontal=True,
        key=f"report_period_mode_{user_id}",
    )
    today = date.today()
    if period_mode == "Monthly":
        selected_month = st.date_input(
            "Report month", value=today, key=f"report_month_{user_id}"
        )
        report_start = selected_month.replace(day=1)
        report_end = selected_month.replace(
            day=calendar.monthrange(selected_month.year, selected_month.month)[1]
        )
        st.caption(f"Monthly budget comparison uses the full category allowance for {selected_month:%B %Y}.")
    else:
        default_dates = (today.replace(day=1), today)
        selected_dates = st.date_input(
            "Report date range", value=default_dates, key=f"report_range_{user_id}"
        )
        if isinstance(selected_dates, (tuple, list)):
            report_start = selected_dates[0] if selected_dates else default_dates[0]
            report_end = selected_dates[-1] if len(selected_dates) > 1 else report_start
        else:
            report_start = report_end = selected_dates
        if report_start > report_end:
            report_start, report_end = report_end, report_start
        st.caption(
            "For a custom range, each monthly budget is prorated by the selected calendar days "
            "within that month. The PDF includes this methodology."
        )

    try:
        report_goals = get_goals(user_id=user_id)
    except DatabaseError as exc:
        st.error(f"Could not load goals for the report: {exc}")
        report_goals = None
    try:
        saved_budgets = get_budgets(user_id=user_id)
        missing_custom_limits = set(budgets) - set(saved_budgets)
        budget_note = (
            "FinSight default category limits are used where no custom limit is saved."
            if missing_custom_limits else "The report uses your saved category limits."
        )
    except DatabaseError as exc:
        st.error(f"Could not verify saved budget limits: {exc}")
        budget_note = "The report uses the category limits currently loaded in this session."

    try:
        pdf_data = build_pdf_report(
            df, report_start, report_end, budgets, report_goals,
            budget_source_note=budget_note,
        )
        csv_data = build_filtered_csv(df, report_start, report_end)
        report_name = f"finsight_report_{report_start:%Y%m%d}_{report_end:%Y%m%d}"
        pdf_col, csv_col = st.columns(2, vertical_alignment="bottom")
        with pdf_col:
            st.download_button(
                "Download financial report (PDF)", pdf_data, f"{report_name}.pdf",
                "application/pdf", width="stretch", key=f"report_pdf_{user_id}",
            )
        with csv_col:
            st.download_button(
                "Download filtered transactions (CSV)", csv_data, f"{report_name}_transactions.csv",
                "text/csv", width="stretch", key=f"report_csv_{user_id}",
            )
    except (ValueError, DatabaseError) as exc:
        st.error(f"Could not generate the selected report: {exc}")

    st.divider()
    st.markdown("**Data**")
    st.download_button("Download transactions (CSV)", df.to_csv(index=False).encode(), "finsight_transactions.csv",
                       "text/csv", width="stretch")
    up = st.file_uploader("Import CSV (date, category, type, amount, note)", type="csv", key=f"csv_{user_id}")
    if up is not None:
        try:
            new = pd.read_csv(up, parse_dates=["date"])
            required_columns = {"date", "category", "type", "amount", "note"}
            if not required_columns <= set(new.columns):
                raise ValueError("CSV is missing one or more required columns.")
            replace_key = f"confirm_replace_{user_id}"
            if st.button("Replace my data with this file", width="stretch", key=f"replace_request_{user_id}"):
                st.session_state[replace_key] = True
            if st.session_state.get(replace_key):
                st.warning("This will replace all of your current transactions with the uploaded CSV.")
                confirm_col, cancel_col = st.columns(2)
                if confirm_col.button("Confirm replacement", width="stretch", key=f"replace_confirm_{user_id}"):
                    try:
                        replace_transactions(new.to_dict("records"), user_id=user_id)
                        st.session_state.pop(replace_key, None)
                        st.session_state.df = transactions_frame(get_transactions(user_id=user_id))
                        st.rerun()
                    except DatabaseError as exc:
                        st.error(f"Could not import transactions: {exc}")
                if cancel_col.button("Cancel", width="stretch", key=f"replace_cancel_{user_id}"):
                    st.session_state.pop(replace_key, None)
                    st.rerun()
        except Exception:
            st.error("That file doesn't match the expected columns: date, category, type, amount, note.")
    reset_key = f"confirm_reset_{user_id}"
    if st.button("Reset to demo data", width="stretch", key=f"reset_request_{user_id}"):
        st.session_state[reset_key] = True
    if st.session_state.get(reset_key):
        st.warning("This will replace all of your current transactions with the demo dataset.")
        confirm_col, cancel_col = st.columns(2)
        if confirm_col.button("Confirm reset", width="stretch", key=f"reset_confirm_{user_id}"):
            try:
                demo = make_data()
                replace_transactions(demo.to_dict("records"), user_id=user_id)
                st.session_state.pop(reset_key, None)
                st.session_state.df = transactions_frame(get_transactions(user_id=user_id))
                st.rerun()
            except DatabaseError as exc:
                st.error(f"Could not reset demo data: {exc}")
        if cancel_col.button("Cancel", width="stretch", key=f"reset_cancel_{user_id}"):
            st.session_state.pop(reset_key, None)
            st.rerun()


# ───────────────────────── Router ─────────────────────────
def transactions_frame(rows):
    """Adapt persisted rows to the same five-column frame used by the UI."""
    frame = pd.DataFrame(rows, columns=["id", "date", "category", "type", "amount", "note"])
    if frame.empty:
        return pd.DataFrame({
            "date": pd.Series(dtype="datetime64[ns]"),
            "category": pd.Series(dtype="object"),
            "type": pd.Series(dtype="object"),
            "amount": pd.Series(dtype="float64"),
            "note": pd.Series(dtype="object"),
        })
    frame["date"] = pd.to_datetime(frame["date"])
    return frame[["date", "category", "type", "amount", "note"]]


def render_auth_page():
    st.markdown("## FinSight")
    st.caption("Sign in to your personal finance workspace")
    login_tab, register_tab = st.tabs(["Log in", "Create account"])

    with login_tab:
        with st.form("login_form", clear_on_submit=True):
            email = st.text_input("Email", key="login_email")
            password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Log in", type="primary", width="stretch")
        if submitted:
            try:
                user = authenticate_user(email, password)
                if user:
                    st.session_state.auth_user = user
                    st.session_state.pop("auth_notice", None)
                    st.rerun()
                st.error("Email or password is incorrect.")
            except DatabaseError:
                st.error("Login is temporarily unavailable. Please try again.")

    with register_tab:
        with st.form("register_form", clear_on_submit=True):
            name = st.text_input("Name", max_chars=80, key="register_name")
            email = st.text_input("Email", key="register_email")
            password = st.text_input("Password (10 to 256 characters)", type="password",
                                     max_chars=256, key="register_password")
            confirm = st.text_input("Confirm password", type="password", max_chars=256,
                                    key="register_confirm")
            st.caption("The first account on this installation will receive the existing local demo data.")
            submitted = st.form_submit_button("Create account", type="primary", width="stretch")
        if submitted:
            if password != confirm:
                st.error("The passwords do not match.")
            else:
                try:
                    user = register_user(name, email, password)
                    st.session_state.auth_user = {
                        "id": user["id"], "display_name": user["display_name"], "email": user["email"]
                    }
                    if user["claimed_legacy_data"]:
                        st.session_state.auth_notice = (
                            "Your account now owns the existing local transactions and budgets."
                        )
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
                except DatabaseError:
                    st.error("Registration is temporarily unavailable. Please try again.")


try:
    initialize_database()
except DatabaseError as exc:
    st.error(f"FinSight could not open its database: {exc}")
    st.stop()

active_user = st.session_state.get("auth_user")
if active_user:
    try:
        active_user = get_user_by_id(active_user.get("id", ""))
    except DatabaseError:
        active_user = None
    if active_user is None:
        st.session_state.pop("auth_user", None)

if not st.session_state.get("auth_user"):
    render_auth_page()
    st.stop()

active_user = st.session_state.auth_user
user_id = active_user["id"]
USER_NAME = active_user["display_name"]
notice = st.session_state.pop("auth_notice", None)
if notice:
    st.success(notice)

try:
    st.session_state.df = transactions_frame(get_transactions(user_id=user_id))
    st.session_state.budgets = {**DEFAULT_BUDGET, **get_budgets(user_id=user_id)}
except DatabaseError as exc:
    st.error(f"Could not load your finance data: {exc}")
    st.stop()

df, budgets = st.session_state.df, st.session_state.budgets

with st.sidebar:
    st.markdown("## FinSight")
    st.caption("Personal finance workspace")
    st.caption(f"Signed in as {active_user['display_name']}")
    if st.button("Log out", width="stretch", key="logout"):
        for key in list(st.session_state.keys()):
            if (key in {
                "auth_user", "auth_notice", "df", "budgets", "chat", "login_email",
                "login_password", "register_name", "register_email", "register_password",
                "register_confirm",
            } or key.startswith((
                "b_", "csv_", "add_", "fin_chat_form_", "fin_chat_",
                "confirm_delete_goal_", "confirm_replace_", "confirm_reset_",
            ))):
                st.session_state.pop(key, None)
        st.rerun()
    page = st.radio("Workspace", NAV, key="nav", label_visibility="collapsed")

{"Overview": page_home, "Add transaction": page_add, "Insights": page_insights,
 "Predictions": page_predict, "Fin assistant": page_fin, "Budget": page_budget}[page](df, budgets)
