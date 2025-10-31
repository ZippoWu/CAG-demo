# tools/basic_tools.py
from __future__ import annotations
from typing import Any, Dict, Optional, List
import os
import pandas as pd
import numpy as np

# Helpers
def _ensure_df(obj):
    # accepts either a DataFrame or {'df': DataFrame}
    if isinstance(obj, dict) and 'df' in obj:
        return obj['df']
    return obj

# --- Tools ---
def LoadCSV(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def SaveCSV(df, path: str) -> Dict[str, Any]:
    df = _ensure_df(df)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return {"path": path, "rows": int(getattr(df, "shape", (0,))[0])}

def Join(left, right, on: str, how: str = "inner"):
    left_df = _ensure_df(left)
    right_df = _ensure_df(right)
    return left_df.merge(right_df, on=on, how=how)

def DetectSchema(train_like) -> Dict[str, Any]:
    df = _ensure_df(train_like)
    cols = list(df.columns)
    time_col = None
    # heuristic: prefer column names containing these tokens
    candidates = [c for c in cols if any(tok in c.lower() for tok in ["date", "time", "ds"])]
    if candidates:
        time_col = candidates[0]
    else:
        # try datetime dtype
        for c in cols:
            if np.issubdtype(df[c].dtype, np.datetime64):
                time_col = c
                break
    if time_col is None and cols:
        # fallback: first column
        time_col = cols[0]
    target_candidates = [c for c in cols if c.lower() in ["y","target","sales","value"]]
    return {
        "columns": cols,
        "time_col": time_col,
        "target_candidates": target_candidates or cols[-1:],
        "n_rows": int(df.shape[0])
    }

def FE_Generic(df, time_col: Optional[str] = None):
    df = _ensure_df(df).copy()
    if time_col and time_col in df.columns:
        try:
            df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
            df["month"] = df[time_col].dt.month
            df["dayofweek"] = df[time_col].dt.dayofweek
        except Exception:
            pass
    # Fill simple NA
    for c in df.select_dtypes(include=[np.number]).columns:
        df[c] = df[c].fillna(df[c].median())
    return df

def SplitTime(df, time_col: str, test_size: int = 16):
    df = _ensure_df(df).copy()
    df = df.sort_values(time_col)
    if test_size <= 0 or test_size >= len(df):
        return {"train": df.iloc[:0], "test": df}
    return {"train": df.iloc[:-test_size], "test": df.iloc[-test_size:]}

def TrainMedianBaseline(df, target_column: str):
    df = _ensure_df(df)
    med = float(df[target_column].median())
    return {"median": med}

def Forecast(df, model: str = "average", target_column: str = "sales", horizon: int = 16, time_col: Optional[str] = None):
    df = _ensure_df(df)
    # naive forecasting
    if target_column not in df.columns:
        raise ValueError(f"target_column '{target_column}' not in dataframe")
    if model == "median":
        val = float(df[target_column].median())
    elif model == "last":
        val = float(df[target_column].iloc[-1])
    else:
        val = float(df[target_column].mean())

    if time_col and time_col in df.columns:
        ts = pd.to_datetime(df[time_col])
        last_t = ts.max()
        freq = pd.infer_freq(ts.sort_values())
        # fallback to daily
        try:
            future_idx = pd.date_range(last_t, periods=horizon+1, freq=freq)[1:]
        except Exception:
            future_idx = pd.date_range(last_t, periods=horizon+1, freq="D")[1:]
        out = pd.DataFrame({time_col: future_idx, target_column: [val]*horizon})
    else:
        out = pd.DataFrame({target_column: [val]*horizon})

    summary = f"Forecasted {horizon} steps using {model} value={val:.4f}"
    return {"df": out, "summary": summary}

def Summarize(df) -> str:
    df = _ensure_df(df)
    return str(df.describe(include='all'))
