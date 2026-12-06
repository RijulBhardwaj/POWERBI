"""Churn data prep, KPIs and a simple logistic-regression model (held-out evaluation)."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # small data; avoids OpenMP oversubscription on shared hosts
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["tenure", "MonthlyCharges", "numAdminTickets", "numTechTickets", "SeniorCitizen"]
CAT = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
       "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
       "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
TICKETS = ['numAdminTickets', 'numTechTickets']
TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12m", "13-24m", "25-48m", "49-72m"]


def load_churn(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["churned"] = df["Churn"].eq("Yes").astype(int)
    df["tenure_band"] = pd.cut(df["tenure"], TENURE_BINS, labels=TENURE_LABELS).astype(str)
    return df


def kpis(df: pd.DataFrame) -> dict:
    ch = df[df["churned"] == 1]
    return {
        "customers": len(df),
        "churn_rate": df["churned"].mean() if len(df) else float("nan"),
        "churned": len(ch),
        "monthly_revenue_lost": float(ch["MonthlyCharges"].sum()),
        "monthly_revenue_total": float(df["MonthlyCharges"].sum()),
        "avg_tenure": df["tenure"].mean(),
    }


def churn_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    g = df.groupby(col).agg(customers=("churned", "size"), churn_rate=("churned", "mean"),
                            monthly_lost=("MonthlyCharges", lambda s: s[df.loc[s.index, "churned"] == 1].sum()))
    return g.reset_index()


def service_churn(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in SERVICES:
        for v in ("Yes", "No"):
            sub = df[df[s] == v]
            if len(sub):
                rows.append({"service": s, "has_service": v, "customers": len(sub), "churn_rate": sub["churned"].mean()})
    return pd.DataFrame(rows)


def _pipeline() -> Pipeline:
    pre = ColumnTransformer([("num", StandardScaler(), NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])


def train_model(df: pd.DataFrame, seed: int = 42) -> dict:
    """80/20 stratified split. Metrics are on the held-out 20% at threshold 0.5.
    Scores for the call list are 5-fold out-of-fold probabilities (no customer is scored by a model that saw it)."""
    X, y = df[NUM + CAT], df["churned"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    model = _pipeline().fit(Xtr, ytr)
    p = model.predict_proba(Xte)[:, 1]
    pred = (p >= 0.5).astype(int)
    metrics = {"auc": roc_auc_score(yte, p), "precision": precision_score(yte, pred),
               "recall": recall_score(yte, pred), "n_test": len(yte), "base_rate": float(yte.mean())}
    names = model.named_steps["pre"].get_feature_names_out()
    coefs = model.named_steps["clf"].coef_[0]
    drivers = (pd.DataFrame({"feature": [n.split("__", 1)[1] for n in names], "coef": coefs})
               .assign(abs_coef=lambda d: d["coef"].abs()).sort_values("abs_coef", ascending=False)
               .drop(columns="abs_coef").reset_index(drop=True))
    oof = cross_val_predict(_pipeline(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                            method="predict_proba")[:, 1]
    return {"model": model, "metrics": metrics, "drivers": drivers, "oof_prob": pd.Series(oof, index=df.index)}


def call_list(df: pd.DataFrame, prob: pd.Series) -> pd.DataFrame:
    """Currently-retained customers ranked by expected monthly revenue at risk (prob x MonthlyCharges)."""
    act = df[df["churned"] == 0].copy()
    act["churn_prob"] = prob.loc[act.index]
    act["expected_monthly_loss"] = act["churn_prob"] * act["MonthlyCharges"]
    cols = ["customerID", "churn_prob", "MonthlyCharges", "expected_monthly_loss", "Contract", "tenure",
            "InternetService", "PaymentMethod", "numAdminTickets", "numTechTickets"]
    return act.sort_values("expected_monthly_loss", ascending=False)[cols].reset_index(drop=True)


# ---------------- v2: leakage audit, model comparison, calibration, explanations ----------------
def _features(use_tickets: bool) -> tuple[list[str], list[str]]:
    return ([c for c in NUM if use_tickets or c not in TICKETS], CAT)


def _make(kind: str, use_tickets: bool) -> Pipeline:
    num, cat = _features(use_tickets)
    if kind == "logistic":
        pre = ColumnTransformer([("num", StandardScaler(), num),
                                 ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    else:
        pre = ColumnTransformer([("num", "passthrough", num),
                                 ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
        clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=42)
    return Pipeline([("pre", pre), ("clf", clf)])


def ticket_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Churn rate by number of tech tickets (the suspicious feature)."""
    return df.groupby("numTechTickets").agg(customers=("churned", "size"), churn_rate=("churned", "mean")).reset_index()


def compare_models(df: pd.DataFrame, seed: int = 42) -> dict:
    """Stratified 80/20 split. Each variant: logistic or gradient boosting, with/without ticket columns.
    Probabilities are calibrated variants too: the GB model is isotonic-calibrated on a held-out slice of
    the training set (so the test set stays untouched). Returns metrics, test probabilities and curves."""
    y = df["churned"]
    tr, te = train_test_split(df.index, test_size=0.2, stratify=y, random_state=seed)
    tr_fit, tr_cal = train_test_split(tr, test_size=0.25, stratify=y.loc[tr], random_state=seed)
    rows, probs = [], {}
    for kind, tickets in [("logistic", True), ("logistic", False), ("gradient boosting", False), ("gradient boosting", True)]:
        num, cat = _features(tickets)
        cols = num + cat
        k = "logistic" if kind == "logistic" else "gb"
        m = _make(k, tickets).fit(df.loc[tr_fit, cols], y.loc[tr_fit])
        raw = m.predict_proba(df.loc[te, cols])[:, 1]
        variants = {"raw": raw}
        # isotonic recalibration fitted on the calibration slice only
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
            m.predict_proba(df.loc[tr_cal, cols])[:, 1], y.loc[tr_cal])
        variants["calibrated"] = iso.predict(raw)
        for cal, p in variants.items():
            name = f"{kind} | {'with' if tickets else 'no'} tickets | {cal}"
            rows.append({"model": name, "auc": roc_auc_score(y.loc[te], p), "brier": brier_score_loss(y.loc[te], p),
                         "mean_pred": float(np.mean(p)), "actual_rate": float(y.loc[te].mean())})
            probs[name] = p
    return {"table": pd.DataFrame(rows), "probs": probs, "y_test": y.loc[te].to_numpy(), "test_index": te}


def reliability(y_true, p, bins: int = 10) -> pd.DataFrame:
    frac, mean = calibration_curve(y_true, p, n_bins=bins, strategy="quantile")
    return pd.DataFrame({"predicted": mean, "observed": frac})


def final_model(df: pd.DataFrame, use_tickets: bool = False, kind: str = "gb", seed: int = 42) -> dict:
    """Production-style model for scoring: 5-fold out-of-fold probabilities (honest per-customer scores),
    a fit on all data for permutation importance computed on a held-out 20%."""
    num, cat = _features(use_tickets)
    cols = num + cat
    X, y = df[cols], df["churned"]
    oof = cross_val_predict(_make(kind, use_tickets), X, y,
                            cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    m = _make(kind, use_tickets).fit(Xtr, ytr)
    pi = permutation_importance(m, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=seed)
    imp = pd.DataFrame({"feature": cols, "auc_drop": pi.importances_mean}).sort_values("auc_drop", ascending=False)
    return {"oof_prob": pd.Series(oof, index=df.index), "importance": imp.reset_index(drop=True),
            "oof_auc": roc_auc_score(y, oof), "model": m, "cols": cols}


def customer_explanation(df: pd.DataFrame, customer_id: str, use_tickets: bool = False, top: int = 6) -> pd.DataFrame:
    """Per-customer drivers from a logistic model fitted on all data: coefficient x standardised value
    (log-odds contribution relative to an average customer). Positive pushes toward churn."""
    num, cat = _features(use_tickets)
    m = _make("logistic", use_tickets).fit(df[num + cat], df["churned"])
    row = df[df["customerID"] == customer_id]
    if row.empty:
        raise KeyError(customer_id)
    pre, clf = m.named_steps["pre"], m.named_steps["clf"]
    x = pre.transform(row[num + cat])
    x = x.toarray() if hasattr(x, "toarray") else x
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    base = pre.transform(df[num + cat])
    base = base.toarray() if hasattr(base, "toarray") else base
    contrib = clf.coef_[0] * (x[0] - base.mean(axis=0))
    out = pd.DataFrame({"feature": names, "log_odds_contribution": contrib})
    out = out.reindex(out["log_odds_contribution"].abs().sort_values(ascending=False).index)
    return out.head(top).reset_index(drop=True)


# ---------------- retention economics ----------------
def retention_value(df: pd.DataFrame, prob: pd.Series, margin: float = 0.4, horizon_months: float = 24,
                    save_rate: float = 0.3, cost_per_call: float = 6.0, budget: float | None = None) -> pd.DataFrame:
    """Expected net value of one retention call per currently-retained customer:
        EV = P(churn) x CLV x save_rate - cost,   CLV = MonthlyCharges x margin x horizon_months.
    save_rate is the ASSUMED incremental share of would-be churners a call saves (an uplift assumption, not
    estimated from data: the dataset has no campaign/control group). Calls are taken in descending EV while
    EV > 0 and the budget (cost_per_call x calls) allows."""
    act = df[df["churned"] == 0].copy()
    act["churn_prob"] = prob.loc[act.index]
    act["clv"] = act["MonthlyCharges"] * margin * horizon_months
    act["expected_value"] = act["churn_prob"] * act["clv"] * save_rate - cost_per_call
    act = act.sort_values("expected_value", ascending=False).reset_index(drop=True)
    act["call"] = act["expected_value"] > 0
    if budget is not None:
        act["call"] &= (np.arange(len(act)) + 1) * cost_per_call <= budget
    cols = ["customerID", "churn_prob", "MonthlyCharges", "clv", "expected_value", "call", "Contract", "tenure",
            "InternetService", "PaymentMethod"]
    return act[cols]
