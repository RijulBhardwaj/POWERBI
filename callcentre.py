"""Call-centre data loading and KPIs (mirrors the 'Call Center Solution' Power BI report)."""
from __future__ import annotations

import numpy as np
import pandas as pd

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _to_seconds(v) -> float:
    if pd.isna(v):
        return float("nan")
    if hasattr(v, "hour"):
        return v.hour * 3600 + v.minute * 60 + v.second
    return float("nan")


def load_calls(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    df = df.rename(columns={"Call Id": "call_id", "Agent": "agent", "Topic": "topic",
                            "Answered (Y/N)": "answered", "Resolved": "resolved",
                            "Speed of answer in seconds": "speed", "Satisfaction rating": "satisfaction"})
    df["date"] = pd.to_datetime(df["Date"])
    df["hour"] = df["Time"].map(lambda t: t.hour)
    df["weekday"] = pd.Categorical(df["date"].dt.day_name(), categories=DAYS, ordered=True)
    df["month"] = df["date"].dt.to_period("M").astype(str)
    df["answered"] = df["answered"].eq("Y")
    df["resolved"] = df["resolved"].eq("Y")
    df["talk_seconds"] = df["AvgTalkDuration"].map(_to_seconds)
    return df.drop(columns=["Date", "Time", "AvgTalkDuration"])


def kpis(df: pd.DataFrame) -> dict:
    n = len(df)
    ans = df[df["answered"]]
    return {
        "calls": n,
        "answer_rate": df["answered"].mean() if n else float("nan"),
        "abandoned": int((~df["answered"]).sum()),
        "avg_speed": ans["speed"].mean(),
        "avg_satisfaction": ans["satisfaction"].mean(),
        "resolution_rate": df["resolved"].mean() if n else float("nan"),
        "avg_talk_seconds": ans["talk_seconds"].mean(),
    }


def by_group(df: pd.DataFrame, col: str) -> pd.DataFrame:
    g = df.groupby(col, observed=True)
    out = g.agg(calls=("call_id", "count"), answer_rate=("answered", "mean"),
                resolution_rate=("resolved", "mean"), avg_speed=("speed", "mean"),
                avg_satisfaction=("satisfaction", "mean"), avg_talk_seconds=("talk_seconds", "mean"))
    return out.reset_index()


def volume_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    return df.pivot_table(index="weekday", columns="hour", values="call_id", aggfunc="count",
                          fill_value=0, observed=False)


def staffing_insight(df: pd.DataFrame) -> dict:
    """Busiest hour/day and the hour with the worst abandonment (min 30 calls)."""
    hrs = by_group(df, "hour")
    days = by_group(df, "weekday")
    big = hrs[hrs["calls"] >= 30]
    worst = big.loc[(1 - big["answer_rate"]).idxmax()] if len(big) else None
    return {
        "busiest_hour": int(hrs.loc[hrs["calls"].idxmax(), "hour"]),
        "busiest_day": str(days.loc[days["calls"].idxmax(), "weekday"]),
        "worst_hour": None if worst is None else int(worst["hour"]),
        "worst_hour_abandon": None if worst is None else float(1 - worst["answer_rate"]),
    }


# ---------------- Erlang C staffing ----------------
def erlang_c_wait_prob(agents: int, load: float) -> float:
    """P(a call has to wait) for `agents` servers and offered load in erlangs (Erlang C)."""
    if agents <= load:
        return 1.0
    b = 1.0  # Erlang B via the stable recurrence
    for k in range(1, agents + 1):
        b = load * b / (k + load * b)
    return b / (1 - (load / agents) * (1 - b))


def service_level(agents: int, calls_per_hour: float, aht: float, threshold: float) -> float:
    """Share of calls answered within `threshold` seconds (Erlang C, no abandonment)."""
    load = calls_per_hour * aht / 3600
    if agents <= load:
        return 0.0
    pw = erlang_c_wait_prob(agents, load)
    return float(1 - pw * np.exp(-(agents - load) * threshold / aht))


def agents_needed(calls_per_hour: float, aht: float, target_sl: float = 0.8, threshold: float = 20,
                  shrinkage: float = 0.0, max_occupancy: float = 1.0) -> dict:
    """Smallest agent count meeting the service-level target (and occupancy cap), plus rostered heads
    after grossing up for shrinkage (breaks, leave, training)."""
    if calls_per_hour <= 0:
        return {"agents": 0, "rostered": 0, "service_level": 1.0, "occupancy": 0.0, "load": 0.0}
    load = calls_per_hour * aht / 3600
    n = max(1, int(np.floor(load)) + 1)
    while service_level(n, calls_per_hour, aht, threshold) < target_sl or load / n > max_occupancy:
        n += 1
    return {"agents": n, "rostered": int(np.ceil(n / (1 - shrinkage))),
            "service_level": service_level(n, calls_per_hour, aht, threshold),
            "occupancy": load / n, "load": load}


def hourly_arrivals(df: pd.DataFrame) -> pd.DataFrame:
    """Observed average calls per hour for each hour of day (all calls arrive, answered or not) and
    the average handle time (talk seconds of answered calls; the data has no after-call work)."""
    days = max(df["date"].nunique(), 1)
    g = df.groupby("hour").agg(calls=("call_id", "count"))
    g["calls_per_hour"] = g["calls"] / days
    return g.reset_index()


def staffing_plan(df: pd.DataFrame, target_sl: float, threshold: float, shrinkage: float,
                  volume_scale: float = 1.0, aht: float | None = None, max_occupancy: float = 1.0) -> pd.DataFrame:
    aht = aht if aht is not None else float(df.loc[df["answered"], "talk_seconds"].mean())
    rows = []
    for r in hourly_arrivals(df).itertuples():
        res = agents_needed(r.calls_per_hour * volume_scale, aht, target_sl, threshold, shrinkage, max_occupancy)
        rows.append({"hour": r.hour, "calls_per_hour": r.calls_per_hour * volume_scale, "aht_s": aht, **res})
    return pd.DataFrame(rows)
