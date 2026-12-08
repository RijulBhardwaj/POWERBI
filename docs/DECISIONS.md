# Decisions (v2 upgrade)

## Research (searched 2026-12)
- Telco churn data is the IBM Cognos Analytics sample (7,043 customers, 21 columns, 5,174/1,869 split), mirrored on Kaggle; third-party mirrors state CC BY 4.0 but no IBM licence text was found: https://huggingface.co/datasets/scikit-learn/churn-prediction/blob/main/README.md , https://data.mendeley.com/datasets/phsxg9ssrf , audit of the benchmark: https://arxiv.org/pdf/2610.00118
- Erlang C is the standard WFM planning method; free calculators (Call Centre Helper, Westbay, vendor lead-gen tools) all give similar numbers; known limits: no abandonment/retrials: https://www.callcentrehelper.com/tools/erlang-calculator , https://www.callcentrehelper.com/an-introduction-to-erlang-calculations-79806.htm
- Retention targeting should rank by net value = uplift x CLV - cost, not raw churn risk; calibrate probabilities (isotonic/Platt) before profit decisions: https://arxiv.org/pdf/2611.12942 , https://p-shekhar.github.io/notebooks/lectures/03_industry_applications/04_customer_retention_and_churn_interventions.html , https://arxiv.org/html/2310.07047v2
- Persona: retention/CX ops manager at a small telco who has a call budget and a few agents and must decide whom to call and how many agents to roster per hour.

## Table (E = elephant/long memory, G = goldfish/fresh eyes)
| Item | E | G | Verdict |
|---|---|---|---|
| Call-centre KPIs, charts | Works, tested | Clear | KEEP |
| Churn analysis charts | Works | Clear | KEEP |
| Logistic model + AUC 0.93 | Driven by numTechTickets (AUC 0.84 without); misleading headline | Looks too good | IMPROVE (leakage audit, default without tickets) |
| Call list = prob x charge | No cost, no uplift | "Why this order?" | IMPROVE -> EV with sliders and budget |
| Erlang C staffing | Data: ~0.4 erlang/hour, 8 agents; needs volume multiplier | High value for ops | ADD |
| Calibration / reliability | Class-weighted LR over-predicts by ~15 pts | Probabilities unusable as money | ADD |
| GB vs logistic, permutation importance, per-customer drivers | GB adds nothing without tickets; HGB with OMP threads hung on 4 cores -> OMP=1 | Explains the list | ADD |
| SHAP | Extra dependency, heavy for 1 GB deploy | - | CUT (permutation + logistic contributions instead) |
| True uplift model | No treatment/control data in file | - | CUT; save rate is an explicit assumption |
