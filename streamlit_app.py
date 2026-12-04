"""Ops & Churn Dashboards: Power BI work rebuilt in Streamlit + Plotly."""
from pathlib import Path

import pandas as pd
import plotly.express as px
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
    t1, t2, t3 = st.tabs(["Agents & topics", "Trend", "Staffing"])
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


def churn_page():
    df = churn_df()
    st.header("Customer churn")
    st.caption("Source: 02 Churn-Dataset.xlsx (7,043 telecom customers, Telco-style data).")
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
    t1, t2 = st.tabs(["Analysis", "Model & call list"])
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
        mb = model_bundle()
        m = mb["metrics"]
        st.caption(f"Logistic regression (class-weighted), trained on 80% of all customers; metrics below are on the "
                   f"held-out 20% ({m['n_test']:,} customers, {m['base_rate']:.1%} churners) at a 0.5 threshold. Not affected by the sidebar filters.")
        c = st.columns(3)
        c[0].metric("Held-out ROC AUC", f"{m['auc']:.3f}")
        c[1].metric("Precision", f"{m['precision']:.3f}")
        c[2].metric("Recall", f"{m['recall']:.3f}")
        d = mb["drivers"].head(12).iloc[::-1]
        st.plotly_chart(px.bar(d, x="coef", y="feature", orientation="h", title="Top drivers (standardised logistic coefficients; positive = more churn)"), use_container_width=True)
        st.subheader("Customers to call first")
        st.caption("Currently retained customers ranked by churn probability x monthly charge. Probabilities are 5-fold out-of-fold predictions.")
        cl = ch.call_list(df, mb["oof_prob"])
        cl = cl[cl["customerID"].isin(f["customerID"])]
        n = st.slider("Rows", 10, 200, 25)
        st.dataframe(cl.head(n).round(3), hide_index=True)
        st.download_button("Download full ranked list (CSV)", cl.to_csv(index=False), "customers_to_call_first.csv", "text/csv")


page = st.sidebar.radio("Dashboard", ["Call centre", "Customer churn"])
(call_centre_page if page == "Call centre" else churn_page)()
