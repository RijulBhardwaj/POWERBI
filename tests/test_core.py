import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import pytest
from streamlit.testing.v1 import AppTest
import callcentre as cc, churn as ch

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


@pytest.mark.parametrize("page", ["Call centre", "Customer churn"])
def test_app_smoke(page):
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception
