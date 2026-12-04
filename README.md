# Ops & Churn Dashboards

Call-centre and customer-churn dashboards, originally built in Power BI (PwC Switzerland data-visualisation course), rebuilt as an interactive Streamlit app that opens in any browser, no Power BI needed.

**For:** ops/CX managers and retention teams who want answer-rate, satisfaction and staffing views, plus a prioritised list of customers at risk.

## Features
- **Call centre:** calls, answer rate, avg speed of answer, avg satisfaction (answered calls), resolution rate; per agent / topic / day / month; weekday x hour volume heatmap with busiest hour/day and the hour with the highest abandonment. Filters: agent, topic, date range.
- **Churn:** churn rate and monthly revenue lost; churn by contract, tenure band, internet service, payment method and add-on services. Filters: contract, internet service, tenure.
- **Churn model:** class-weighted logistic regression, held-out ROC AUC / precision / recall, top drivers, and a "customers to call first" list (currently retained customers ranked by churn probability x monthly charge) with CSV download.

## Metrics (measured here)
Model: stratified 80/20 split of the 7,043 customers (seed 42), metrics on the 1,409 held-out customers at threshold 0.5: **AUC 0.929, precision 0.631, recall 0.874** (26.5% base churn rate). The call list uses 5-fold out-of-fold probabilities. Caveat: `numTechTickets` is a very strong predictor, which may reflect the dataset being partly synthetic; treat the AUC as dataset-specific, not as a production expectation.
Call centre (all 5,000 calls): answer rate 81.1%, avg speed of answer 67.5 s, avg satisfaction 3.40/5, busiest hour 13:00, busiest day Monday.

## Data and licence
`01 Call-Center-Dataset.xlsx` (5,000 calls, Jan-Mar 2021) and `02 Churn-Dataset.xlsx` (7,043 customers, Telco-customer-churn style with two added ticket columns) came with the course material. No licence or source statement was included in the repo; confirm redistribution rights before reusing them. Revenue lost is the monthly charge of customers flagged `Churn = Yes`.

## Original Power BI files
[Call Center Solution.pbix](Call%20Center%20Solution.pbix) | [Customer Churn and Risk Analysis.pbix](Customer%20Churn%20and%20Risk%20Analysis.pbix) | [pwctask1.pbix](pwctask1.pbix) | [pwctask2.pbix](pwctask2.pbix) | [pwctask3.pbix](pwctask3.pbix) | [pwctask4.pbix](pwctask4.pbix). Open with Power BI Desktop. See [POWERBI.md](POWERBI.md).

## Limitations
Single 3-month call window; no call timestamps beyond start hour; unanswered calls have no speed/satisfaction; the model is a simple baseline with no calibration or cost-based threshold.

## Run locally
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
python -m pytest
```

## Deploy
share.streamlit.io, main file `streamlit_app.py`.
