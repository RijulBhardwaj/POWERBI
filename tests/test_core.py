import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import pytest
from streamlit.testing.v1 import AppTest

import callcentre as cc
import churn as ch

ROOT = Path(__file__).parent.parent
CALLS = cc.load_calls(str(ROOT / "01 Call-Center-Dataset.xlsx"))
CHURN = ch.load_churn(str(ROOT / "02 Churn-Dataset.xlsx"))


def test_call_kpis():
    k = cc.kpis(CALLS)
    assert k["calls"] == 5000 and abs(k["answer_rate"] - 4054 / 5000) < 1e-9
    assert 1 <= k["avg_satisfaction"] <= 5 and k["avg_speed"] > 0


def test_staffing():
    s = cc.staffing_insight(CALLS)
    assert s["busiest_day"] in cc.DAYS and 0 <= s["busiest_hour"] < 24
    assert cc.volume_heatmap(CALLS).values.sum() == 5000


def test_churn_kpis():
    k = ch.kpis(CHURN)
    assert k["customers"] == 7043 and k["churned"] == 1869


def test_model_and_call_list():
    mb = ch.train_model(CHURN)
    assert mb["metrics"]["auc"] > 0.75
    cl = ch.call_list(CHURN, mb["oof_prob"])
    assert len(cl) == 5174 and cl["expected_monthly_loss"].is_monotonic_decreasing


def test_erlang_c_known_values():
    # A = 20 erlangs, N = 25 agents -> P(wait) ~ 0.209 (textbook Erlang C)
    assert abs(cc.erlang_c_wait_prob(25, 20) - 0.2091) < 1e-3
    assert cc.erlang_c_wait_prob(10, 12) == 1.0
    # service level rises with agents, bounded 0..1
    sls = [cc.service_level(n, 360, 300, 20) for n in range(31, 40)]
    assert sls == sorted(sls) and 0 <= sls[0] <= sls[-1] <= 1
    assert cc.service_level(30, 360, 300, 20) == 0.0  # load 30 erlangs, 30 agents: unstable


def test_agents_needed_meets_target_and_shrinkage():
    r = cc.agents_needed(360, 300, 0.8, 20, shrinkage=0.3)
    assert r["service_level"] >= 0.8 and r["rostered"] >= r["agents"] > r["load"]
    assert cc.service_level(r["agents"] - 1, 360, 300, 20) < 0.8
    assert cc.agents_needed(0, 300)["agents"] == 0


def test_staffing_plan_from_data():
    p = cc.staffing_plan(CALLS, 0.8, 20, 0.3)
    assert len(p) == CALLS["hour"].nunique() and (p["agents"] >= 1).all()
    big = cc.staffing_plan(CALLS, 0.8, 20, 0.3, volume_scale=20)
    assert big["agents"].max() > p["agents"].max()


def test_ticket_leakage_audit():
    t = ch.ticket_audit(CHURN).set_index("numTechTickets")["churn_rate"]
    assert t.loc[0] < 0.25 and t.loc[1] > 0.6


def test_compare_models_and_calibration():
    r = ch.compare_models(CHURN)
    t = r["table"].set_index("model")
    assert t.loc["logistic | with tickets | raw", "auc"] > t.loc["logistic | no tickets | raw", "auc"] + 0.05
    # calibration fixes the class-weight bias and improves Brier
    assert t.loc["logistic | no tickets | calibrated", "brier"] < t.loc["logistic | no tickets | raw", "brier"]
    rel = ch.reliability(r["y_test"], r["probs"]["logistic | no tickets | calibrated"])
    assert 5 <= len(rel) <= 10 and rel["predicted"].between(0, 1).all()


def test_retention_value_budget_and_ev():
    f = ch.final_model(CHURN)
    assert 0.8 < f["oof_auc"] < 0.9 and len(f["importance"]) == len(f["cols"])
    rv = ch.retention_value(CHURN, f["oof_prob"], 0.4, 24, 0.3, 6.0, budget=600)
    assert rv["call"].sum() <= 100 and rv["expected_value"].is_monotonic_decreasing
    assert (rv.loc[rv["call"], "expected_value"] > 0).all()
    row = rv.iloc[0]
    assert abs(row["expected_value"] - (row["churn_prob"] * row["MonthlyCharges"] * 0.4 * 24 * 0.3 - 6.0)) < 1e-9
    assert ch.retention_value(CHURN, f["oof_prob"], save_rate=0.0)["call"].sum() == 0  # no uplift, no calls


def test_customer_explanation():
    ex = ch.customer_explanation(CHURN, CHURN["customerID"].iloc[0])
    assert len(ex) == 6 and ex["log_odds_contribution"].abs().is_monotonic_decreasing
    with pytest.raises(KeyError):
        ch.customer_explanation(CHURN, "nope")


@pytest.mark.parametrize("page", ["Call centre", "Customer churn"])
def test_app_smoke(page):
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=180).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception
