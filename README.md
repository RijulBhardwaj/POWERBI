# Ops & Churn Dashboards

**Live app:** [https://rijulbhardwaj-powerbi-streamlit-app-ccr-89469e25-qxfhkm-fnfwrt.streamlit.app/](https://rijulbhardwaj-powerbi-streamlit-app-ccr-89469e25-qxfhkm-fnfwrt.streamlit.app/)

[![ci](https://github.com/RijulBhardwaj/powerbi/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RijulBhardwaj/powerbi/actions/workflows/ci.yml)
[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/powerbi&branch=main&mainModule=streamlit_app.py)

Call-centre and customer-churn dashboards, originally built in Power BI as coursework for a PwC Switzerland data-visualisation course, and rebuilt as an interactive Streamlit app that opens in any browser with no Power BI needed. The original `.pbix` reports are kept alongside.

## Screenshots

<img src="docs/screenshots/callcentre_trend.png" width="49%" alt="Call centre: trend view">
<img src="docs/screenshots/erlang.png" width="49%" alt="Call centre: Erlang C staffing planner">
<img src="docs/screenshots/churn.png" width="49%" alt="Churn: model, drivers and retention economics">

## Features

- **Call centre:** calls, answer rate, average speed of answer, average satisfaction (answered calls) and resolution rate, per agent, topic, day and month; a weekday x hour volume heatmap with the busiest hour and day and the hour with the highest abandonment. Filters: agent, topic, date range.
- **Erlang C planner:** agents needed per hour of day from observed arrivals and handle time, with sliders for service level, answer threshold, shrinkage, occupancy cap, volume multiplier and AHT override.
- **Churn:** churn rate and monthly revenue lost; churn by contract, tenure band, internet service, payment method and add-on services. Filters: contract, internet service, tenure.
- **Churn model:** class-weighted logistic regression with held-out ROC AUC, precision and recall, top drivers and per-customer explanations.
- **Model audit:** ticket leakage check, logistic versus gradient boosting, isotonic calibration, reliability plot and permutation importance.
- **Retention economics:** EV = P(churn) x CLV x save rate - call cost (CLV = monthly charge x margin x horizon), a budget-constrained "customers to call first" list and CSV download. The save rate is an assumed uplift, not measured (no control group in the data).

## Use cases

- **Retention or CX ops manager** with a fixed call budget: decide whom to call, ranked by expected net value per call.
- **Call-centre team lead:** work out how many agents each hour needs for a service-level target (Erlang C) and find the busiest and highest-abandonment hours.
- **Analyst or student:** compare a Power BI build with a code-based rebuild, and see how to audit a churn model for leakage.

## Quick start

```bash
pip install -r requirements-dev.txt
streamlit run streamlit_app.py
python -m pytest -q
```

Python 3.13. `requirements.txt` is enough to run the app; the dev file adds the test tools. Or deploy it in one tap with the button above.

## Architecture

```mermaid
flowchart LR
  X1["01 Call-Center-Dataset.xlsx"] --> CC["callcentre.py: KPIs, heatmap, Erlang C"]
  X2["02 Churn-Dataset.xlsx"] --> CH["churn.py: KPIs, models, retention value"]
  CC --> APP["streamlit_app.py"]
  CH --> APP
```

`streamlit_app.py` is the UI; `callcentre.py` and `churn.py` hold the data loading, KPIs and models.

## Metrics

### Model audit: before and after

Held-out 20% (1,409 customers), seed 42.

| Model | AUC | Brier |
|---|---|---|
| v1 logistic with ticket columns | 0.928 | 0.113 (mean predicted churn 36% vs 26.5% actual) |
| logistic with tickets, calibrated | 0.929 | 0.095 |
| gradient boosting with tickets | 0.931 | 0.093 |
| logistic, no tickets | 0.839 | 0.169 raw / 0.139 calibrated |
| gradient boosting, no tickets (default scorer) | 0.841 | 0.137 |

`numTechTickets` accounts for ~0.09 AUC; churn is 20% with 0 tech tickets and 66-100% with 1+. numAdminTickets has no signal. The ticket columns are not in the original IBM data; they may be synthetic or logged as a consequence of leaving, so the honest AUC is about 0.84. Default scoring excludes them (toggle in the app).

### Baseline churn model and call-centre KPIs

Model: stratified 80/20 split of the 7,043 customers (seed 42), metrics on the 1,409 held-out customers at threshold 0.5: **AUC 0.929, precision 0.631, recall 0.874** (26.5% base churn rate). The call list uses 5-fold out-of-fold probabilities. Caveat: `numTechTickets` is a very strong predictor, which may reflect the dataset being partly synthetic; treat the AUC as dataset-specific, not as a production expectation.

Call centre (all 5,000 calls): answer rate 81.1%, avg speed of answer 67.5 s, avg satisfaction 3.40/5, busiest hour 13:00, busiest day Monday.

## Data and licence

`01 Call-Center-Dataset.xlsx` (5,000 calls, Jan-Mar 2021) and `02 Churn-Dataset.xlsx` (7,043 customers) matches the IBM Telco customer churn sample (IBM Cognos Analytics sample data, widely mirrored; third-party mirrors state CC BY 4.0 but no IBM licence text was found) plus two added ticket columns. The call-centre file has no stated source. Confirm redistribution rights before reusing them. Revenue lost is the monthly charge of customers flagged `Churn = Yes`.

## Limitations

Single 3-month call window; no call timestamps beyond start hour; unanswered calls have no speed/satisfaction; Erlang C ignores abandonment and retrials, and the observed load is under 0.5 erlang, so use the volume multiplier for realistic planning; save rate is an assumption; churn data has no campaign history so uplift cannot be estimated.

## Original Power BI files

Open with Power BI Desktop: [Call Center Solution.pbix](Call%20Center%20Solution.pbix) | [Customer Churn and Risk Analysis.pbix](Customer%20Churn%20and%20Risk%20Analysis.pbix) | [pwctask1.pbix](pwctask1.pbix) | [pwctask2.pbix](pwctask2.pbix) | [pwctask3.pbix](pwctask3.pbix) | [pwctask4.pbix](pwctask4.pbix).

## Tests and deployment

```bash
python -m pytest -q
ruff check .
```

13 tests cover metrics, Erlang C, the churn model and economics, and AppTest smoke tests.

[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/powerbi&branch=main&mainModule=streamlit_app.py)

share.streamlit.io: repository `RijulBhardwaj/powerbi`, branch `main`, main file `streamlit_app.py`, Python 3.13. Secrets: none. The app sets `OMP_NUM_THREADS=1` in code to avoid OpenMP hangs on shared hosts.

## Project structure

```text
streamlit_app.py      Streamlit UI (call centre and churn pages)
callcentre.py         Call-centre loading, KPIs, heatmap, Erlang C staffing
churn.py              Churn loading, KPIs, models, audit, retention value
tests/                pytest suite
docs/                 Screenshots and DECISIONS.md
*.xlsx                Source datasets
*.pbix                Original Power BI reports
```

<!-- ai-profile:start -->
## Author

Built by **Rijul Bhardwaj**, AI Engineer at Accion Labs (Bengaluru, India).

[Portfolio](https://personal-website.rijul-ec21.workers.dev/) · [GitHub](https://github.com/RijulBhardwaj) · [LinkedIn](https://www.linkedin.com/in/rijul-bhardwaj-22206629a)

To cite this project, use **Cite this repository** on the GitHub page (from `CITATION.cff`).
<!-- ai-profile:end -->
