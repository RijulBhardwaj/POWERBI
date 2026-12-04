"""Call-centre data loading and KPIs (mirrors the 'Call Center Solution' Power BI report)."""
from __future__ import annotations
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
