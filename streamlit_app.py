"""Ops & Churn Dashboards: Power BI work rebuilt in Streamlit + Plotly."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import callcentre as cc
import churn as ch

ROOT = Path(__file__).parent
CALL_XLSX = ROOT / "01 Call-Center-Dataset.xlsx"
CHURN_XLSX = ROOT / "02 Churn-Dataset.xlsx"

st.set_page_config(page_title="Ops & Churn Dashboards", layout="wide")


@st.cache_data
def calls():
    return cc.load_calls(str(CALL_XLSX))


@st.cache_data
def churn_df():
    return ch.load_churn(str(CHURN_XLSX))


@st.cache_resource
def model_bundle():
    return ch.train_model(churn_df())


@st.cache_resource
def comparison():
    return ch.compare_models(churn_df())


@st.cache_resource
def scorer(use_tickets: bool):
    return ch.final_model(churn_df(), use_tickets=use_tickets)


def call_centre_page():
    df = calls()
    st.header("Call centre")
    st.caption("Source: 01 Call-Center-Dataset.xlsx (5,000 calls, 1 Jan - 31 Mar 2021).")
    with st.sidebar:
        agents = st.multiselect("Agent", sorted(df["agent"].unique()), default=sorted(df["agent"].unique()))
        topics = st.multiselect("Topic", sorted(df["topic"].unique()), default=sorted(df["topic"].unique()))
        d0, d1 = df["date"].min().date(), df["date"].max().date()
        rng = st.date_input("Date range", (d0, d1), min_value=d0, max_value=d1)
    if len(rng) != 2:
        st.info("Pick an end date.")
        return
    f = df[df["agent"].isin(agents) & df["topic"].isin(topics)
           & df["date"].between(pd.Timestamp(rng[0]), pd.Timestamp(rng[1]))]
    if f.empty:
        st.warning("No calls match the filters.")
        return
    k = cc.kpis(f)
    c = st.columns(5)
    c[0].metric("Calls", f"{k['calls']:,}")
    c[1].metric("Answer rate", f"{k['answer_rate']:.1%}")
    c[2].metric("Avg speed of answer", f"{k['avg_speed']:.0f} s")
    c[3].metric("Avg satisfaction (1-5)", f"{k['avg_satisfaction']:.2f}")
    c[4].metric("Resolution rate", f"{k['resolution_rate']:.1%}")
    t1, t2, t3, t4 = st.tabs(["Agents & topics", "Trend", "Staffing", "Erlang C planner"])
    with t1:
        a, b = st.columns(2)
        ag = cc.by_group(f, "agent")
        a.plotly_chart(px.bar(ag.sort_values("calls"), x="calls", y="agent", orientation="h", title="Calls per agent"), use_container_width=True)
        b.plotly_chart(px.bar(ag, x="agent", y="avg_satisfaction", title="Avg satisfaction per agent", range_y=[1, 5]), use_container_width=True)
        tp = cc.by_group(f, "topic")
        a.plotly_chart(px.bar(tp, x="topic", y="answer_rate", title="Answer rate per topic", range_y=[0, 1]), use_container_width=True)
        b.plotly_chart(px.bar(tp, x="topic", y="avg_speed", title="Avg speed of answer (s) per topic"), use_container_width=True)
        st.dataframe(ag.round(3), hide_index=True)
    with t2:
        m = cc.by_group(f.assign(day=f["date"].dt.date), "day")
        st.plotly_chart(px.line(m, x="day", y="calls", title="Calls per day"), use_container_width=True)
        st.plotly_chart(px.line(cc.by_group(f, "month"), x="month", y="answer_rate", markers=True, title="Answer rate by month", range_y=[0, 1]), use_container_width=True)
    with t3:
        hm = cc.volume_heatmap(f)
        st.plotly_chart(px.imshow(hm, aspect="auto", labels=dict(x="Hour", y="Day", color="Calls"), title="Call volume by weekday and hour"), use_container_width=True)
        si = cc.staffing_insight(f)
        msg = f"Busiest hour: **{si['busiest_hour']}:00**. Busiest day: **{si['busiest_day']}**."
        if si["worst_hour"] is not None:
            msg += f" Highest abandonment: **{si['worst_hour']}:00** ({si['worst_hour_abandon']:.1%} unanswered)."
        st.info(msg + " Schedule extra agents ahead of these slots.")
        hr = cc.by_group(f, "hour")
        st.plotly_chart(px.bar(hr, x="hour", y="calls", color="answer_rate", title="Calls and answer rate by hour"), use_container_width=True)
    with t4:
        erlang_tab(f)


def erlang_tab(f):
    st.subheader("Agents needed per hour (Erlang C)")
    st.caption("Arrivals = observed average calls per hour of day in the filtered data; handle time = average talk "
               "time of answered calls (no after-call work in the data, so raise it with the override). "
               "Erlang C assumes no abandonment and no retrials, so it is a planning estimate, not a guarantee.")
    a, b, c, d = st.columns(4)
    sl = a.slider("Service level target", 0.5, 0.99, 0.80, 0.01)
    thr = b.slider("...answered within (s)", 5, 120, 20, 5)
    shr = c.slider("Shrinkage (breaks, leave)", 0.0, 0.5, 0.30, 0.05)
    scale = d.slider("Volume multiplier", 0.5, 20.0, 1.0, 0.5)
    obs_aht = float(f.loc[f["answered"], "talk_seconds"].mean())
    aht = st.slider("Average handle time (s)", 60, 900, int(round(obs_aht)), 10)
    occ = st.slider("Max occupancy", 0.5, 1.0, 0.85, 0.05)
    plan = cc.staffing_plan(f, sl, thr, shr, scale, float(aht), occ)
    peak = plan.loc[plan["rostered"].idxmax()]
    m = st.columns(3)
    m[0].metric("Peak agents on the phones", int(peak["agents"]))
    m[1].metric("Peak rostered (with shrinkage)", int(peak["rostered"]))
    m[2].metric("Peak hour", f"{int(peak['hour'])}:00")
    st.plotly_chart(px.bar(plan, x="hour", y=["agents", "rostered"], barmode="group",
                           title="Agents required per hour of day"), use_container_width=True)
    show = plan.rename(columns={"calls_per_hour": "calls/hour", "aht_s": "AHT (s)"}).round(3)
    st.dataframe(show, hide_index=True)
    if scale == 1.0 and peak["load"] < 1:
        st.info(f"At the observed volume the offered load is only {peak['load']:.2f} erlangs, so 1-2 agents already meet "
                f"the target. The ~19% of unanswered calls in this dataset are therefore not explained by raw capacity "
                f"under Erlang C; look at scheduling/adherence or treat the data as synthetic. Use the volume multiplier "
                f"to plan for a bigger operation.")


def churn_page():
    df = churn_df()
    st.header("Customer churn")
    st.caption("Source: 02 Churn-Dataset.xlsx (7,043 telecom customers; IBM Telco churn sample plus two ticket columns).")
    with st.sidebar:
        con = st.multiselect("Contract", sorted(df["Contract"].unique()), default=sorted(df["Contract"].unique()))
        net = st.multiselect("Internet service", sorted(df["InternetService"].unique()), default=sorted(df["InternetService"].unique()))
        lo, hi = int(df["tenure"].min()), int(df["tenure"].max())
        ten = st.slider("Tenure (months)", lo, hi, (lo, hi))
    f = df[df["Contract"].isin(con) & df["InternetService"].isin(net) & df["tenure"].between(*ten)]
    if f.empty:
        st.warning("No customers match the filters.")
        return
    k = ch.kpis(f)
    c = st.columns(4)
    c[0].metric("Customers", f"{k['customers']:,}")
    c[1].metric("Churn rate", f"{k['churn_rate']:.1%}")
    c[2].metric("Monthly revenue lost to churn", f"${k['monthly_revenue_lost']:,.0f}")
    c[3].metric("Share of monthly revenue", f"{k['monthly_revenue_lost'] / k['monthly_revenue_total']:.1%}")
    t1, t2, t3 = st.tabs(["Analysis", "Model audit", "Retention economics"])
    with t1:
        a, b = st.columns(2)
        for col, lab, tgt in [("Contract", "contract", a), ("tenure_band", "tenure band", b),
                              ("InternetService", "internet service", a), ("PaymentMethod", "payment method", b)]:
            g = ch.churn_by(f, col)
            tgt.plotly_chart(px.bar(g, x=col, y="churn_rate", title=f"Churn rate by {lab}", range_y=[0, 1]), use_container_width=True)
        sc = ch.service_churn(f)
        st.plotly_chart(px.bar(sc, x="service", y="churn_rate", color="has_service", barmode="group", title="Churn rate by add-on service"), use_container_width=True)
        st.plotly_chart(px.bar(ch.churn_by(f, "Contract"), x="Contract", y="monthly_lost", title="Monthly revenue lost ($) by contract"), use_container_width=True)
    with t2:
        model_tab(df, f)
    with t3:
        retention_tab(df, f)


def model_tab(df, f):
    cmp_ = comparison()
    tbl = cmp_["table"]
    st.subheader("Is the AUC of 0.93 real?")
    st.warning("Most of it comes from one column. `numTechTickets` lifts held-out AUC from about 0.84 to about 0.93. "
               "Churn rate is 20% with 0 tech tickets but 66-100% with 1+, and `numAdminTickets` carries no signal. "
               "These two columns are not in the original IBM Telco data (added in the course file), and tickets may be "
               "logged as a consequence of leaving (target leakage) or be synthetic. The app scores customers "
               "WITHOUT ticket columns by default.")
    st.plotly_chart(px.bar(ch.ticket_audit(df), x="numTechTickets", y="churn_rate", range_y=[0, 1],
                           title="Churn rate by number of tech tickets"), use_container_width=True)
    st.subheader("Model comparison (held-out 20%, 1,409 customers)")
    st.dataframe(tbl.round(4), hide_index=True)
    st.caption("Calibrated = isotonic regression fitted on a separate slice of the training data. Brier: lower is better. "
               "mean_pred vs actual_rate shows calibration-in-the-large: the class-weighted logistic over-predicts "
               "churn by ~15 points until calibrated.")
    names = st.multiselect("Reliability plot models", list(cmp_["probs"]),
                           default=["logistic | no tickets | raw", "logistic | no tickets | calibrated",
                                    "gradient boosting | no tickets | raw"])
    fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect", line=dict(dash="dash", color="grey")))
    for n in names:
        r = ch.reliability(cmp_["y_test"], cmp_["probs"][n])
        fig.add_trace(go.Scatter(x=r["predicted"], y=r["observed"], mode="lines+markers", name=n))
    fig.update_layout(title="Reliability: predicted vs observed churn rate (up to 10 quantile bins)",
                      xaxis_title="Mean predicted probability", yaxis_title="Observed churn rate")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Gradient boosting gives no real gain over logistic regression without tickets (AUC 0.84 either way): "
               "the signal is mostly contract type and tenure.")


def retention_tab(df, f):
    st.subheader("Who is worth a retention call?")
    use_t = st.checkbox("Include ticket columns (suspected leakage)", value=False)
    sc = scorer(use_t)
    st.caption(f"Scores: gradient boosting, 5-fold out-of-fold probabilities (out-of-fold AUC {sc['oof_auc']:.3f}, "
               f"{'with' if use_t else 'without'} ticket columns).")
    c = st.columns(5)
    margin = c[0].slider("Gross margin", 0.1, 0.9, 0.4, 0.05)
    horizon = c[1].slider("CLV horizon (months)", 6, 60, 24, 6)
    save = c[2].slider("Save rate per call", 0.05, 0.8, 0.30, 0.05)
    cost = c[3].slider("Cost per call ($)", 1.0, 50.0, 6.0, 1.0)
    budget = c[4].slider("Call budget ($)", 0, 20000, 3000, 250)
    st.caption("EV per customer = P(churn) x CLV x save rate - call cost, with CLV = monthly charge x margin x horizon. "
               "The save rate is an ASSUMED uplift (extra share of would-be churners a call keeps); this dataset has no "
               "campaign/control group, so it cannot be measured here. Calls go to the highest EV first while EV > 0 and the budget lasts.")
    rv = ch.retention_value(df, sc["oof_prob"], margin, horizon, save, cost, budget)
    rv = rv[rv["customerID"].isin(f["customerID"])]
    sel = rv[rv["call"]]
    m = st.columns(3)
    m[0].metric("Customers to call", f"{len(sel):,}")
    m[1].metric("Spend", f"${len(sel) * cost:,.0f}")
    m[2].metric("Expected net value", f"${sel['expected_value'].sum():,.0f}")
    st.dataframe(rv.head(50).round(3), hide_index=True)
    st.download_button("Download call list (CSV)", sel.to_csv(index=False), "retention_call_list.csv", "text/csv")
    st.plotly_chart(px.bar(sc["importance"].head(10).iloc[::-1], x="auc_drop", y="feature", orientation="h",
                           title="Permutation importance (AUC drop on held-out 20%)"), use_container_width=True)
    st.subheader("Why is this customer at risk?")
    cid = st.selectbox("Customer", list(rv["customerID"].head(50)))
    ex = ch.customer_explanation(df, cid, use_t)
    st.plotly_chart(px.bar(ex.iloc[::-1], x="log_odds_contribution", y="feature", orientation="h",
                           title=f"{cid}: log-odds contribution vs average customer (logistic model)"),
                    use_container_width=True)


page = st.sidebar.radio("Dashboard", ["Call centre", "Customer churn"])
(call_centre_page if page == "Call centre" else churn_page)()
