"""Churn data prep, KPIs and a simple logistic-regression model (held-out evaluation)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import cross_val_predict, train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["tenure", "MonthlyCharges", "numAdminTickets", "numTechTickets", "SeniorCitizen"]
CAT = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
       "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
       "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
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
