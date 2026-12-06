# Ops & Churn Dashboards

**Live app:** [https://rijulbhardwaj-powerbi-streamlit-app-ccr-89469e25-qxfhkm-fnfwrt.streamlit.app/](https://rijulbhardwaj-powerbi-streamlit-app-ccr-89469e25-qxfhkm-fnfwrt.streamlit.app/)

[![ci](https://github.com/RijulBhardwaj/powerbi/actions/workflows/ci.yml/badge.svg?branch=ccr-89469e25-qxfhkm)](https://github.com/RijulBhardwaj/powerbi/actions/workflows/ci.yml)
[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/powerbi&branch=ccr-89469e25-qxfhkm&mainModule=streamlit_app.py)

Call-centre and customer-churn dashboards, originally built in Power BI (PwC Switzerland data-visualisation course), rebuilt as an interactive Streamlit app that opens in any browser, no Power BI needed.

**For:** ops/CX managers and retention teams who want answer-rate, satisfaction and staffing views, plus a prioritised list of customers at risk.

### Screenshots

<img src="docs/screenshots/callcentre_trend.png" width="49%" alt="Call centre: trend view">
<img src="docs/screenshots/erlang.png" width="49%" alt="Call centre: Erlang C staffing planner">
<img src="docs/screenshots/churn.png" width="49%" alt="Churn: model, drivers and retention economics">

## Quick start

```bash
pip install -r requirements-dev.txt
streamlit run streamlit_app.py
python -m pytest -q
```

Python 3.13. Or deploy it in one tap with the button above.

## Features
- **Call centre:** calls, answer rate, avg speed of answer, avg satisfaction (answered calls), resolution rate; per agent / topic / day / month; weekday x hour volume heatmap with busiest hour/day and the hour with the highest abandonment. Filters: agent, topic, date range.
- **Churn:** churn rate and monthly revenue lost; churn by contract, tenure band, internet service, payment method and add-on services. Filters: contract, internet service, tenure.
- **Churn model:** class-weighted logistic regression, held-out ROC AUC / precision / recall, top drivers, and a "customers to call first" list (currently retained customers ranked by churn probability x monthly charge) with CSV download.

## Who it's for / business value
A retention or CX ops manager with a fixed call budget and a small team. The app answers two questions: whom to call (expected net value per call, budget-constrained) and how many agents each hour needs for a service-level target (Erlang C).

## What is new in v2
- **Erlang C planner** (Call centre tab): agents per hour of day from observed arrivals and handle time; sliders for service level, answer threshold, shrinkage, occupancy cap, volume multiplier, AHT override.
- **Retention economics**: EV = P(churn) x CLV x save rate - call cost (CLV = monthly charge x margin x horizon); budget-constrained call list; CSV export. Save rate is an assumed uplift, not measured (no control group in the data).
- **Model audit**: ticket leakage check, logistic vs gradient boosting, isotonic calibration, reliability plot, permutation importance, per-customer drivers.

## Metrics before -> after (held-out 20% = 1,409 customers, seed 42)
| Model | AUC | Brier |
|---|---|---|
| v1 logistic with ticket columns | 0.928 | 0.113 (mean predicted churn 36% vs 26.5% actual) |
| logistic with tickets, calibrated | 0.929 | 0.095 |
| gradient boosting with tickets | 0.931 | 0.093 |
| logistic, no tickets | 0.839 | 0.169 raw / 0.139 calibrated |
| gradient boosting, no tickets (default scorer) | 0.841 | 0.137 |
`numTechTickets` accounts for ~0.09 AUC; churn is 20% with 0 tech tickets and 66-100% with 1+. numAdminTickets has no signal. The ticket columns are not in the original IBM data; they may be synthetic or logged as a consequence of leaving, so the honest AUC is about 0.84. Default scoring excludes them (toggle in the app).

## Metrics (v1, measured here)
Model: stratified 80/20 split of the 7,043 customers (seed 42), metrics on the 1,409 held-out customers at threshold 0.5: **AUC 0.929, precision 0.631, recall 0.874** (26.5% base churn rate). The call list uses 5-fold out-of-fold probabilities. Caveat: `numTechTickets` is a very strong predictor, which may reflect the dataset being partly synthetic; treat the AUC as dataset-specific, not as a production expectation.
Call centre (all 5,000 calls): answer rate 81.1%, avg speed of answer 67.5 s, avg satisfaction 3.40/5, busiest hour 13:00, busiest day Monday.

## Data and licence
`01 Call-Center-Dataset.xlsx` (5,000 calls, Jan-Mar 2021) and `02 Churn-Dataset.xlsx` (7,043 customers) matches the IBM Telco customer churn sample (IBM Cognos Analytics sample data, widely mirrored; third-party mirrors state CC BY 4.0 but no IBM licence text was found) plus two added ticket columns. The call-centre file has no stated source. Confirm redistribution rights before reusing them. Revenue lost is the monthly charge of customers flagged `Churn = Yes`.

## Original Power BI files
[Call Center Solution.pbix](Call%20Center%20Solution.pbix) | [Customer Churn and Risk Analysis.pbix](Customer%20Churn%20and%20Risk%20Analysis.pbix) | [pwctask1.pbix](pwctask1.pbix) | [pwctask2.pbix](pwctask2.pbix) | [pwctask3.pbix](pwctask3.pbix) | [pwctask4.pbix](pwctask4.pbix). Open with Power BI Desktop. See [POWERBI.md](POWERBI.md).

## Limitations
Single 3-month call window; no call timestamps beyond start hour; unanswered calls have no speed/satisfaction; Erlang C ignores abandonment and retrials, and the observed load is under 0.5 erlang, so use the volume multiplier for realistic planning; save rate is an assumption; churn data has no campaign history so uplift cannot be estimated.

## Run locally
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
python -m pytest
ruff check .
```

## Deploy

[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/powerbi&branch=ccr-89469e25-qxfhkm&mainModule=streamlit_app.py)

share.streamlit.io: repository `RijulBhardwaj/powerbi`, branch `ccr-89469e25-qxfhkm`, main file `streamlit_app.py`, Python 3.13. Secrets: none. The app sets `OMP_NUM_THREADS=1` in code to avoid OpenMP hangs on shared hosts.

## Tests

`python -m pytest -q` and `ruff check .`: 13 tests (metrics, Erlang C, churn model and economics, AppTest smoke tests).
