
# tools/basic_tools.py — Train→Predict 泛化版（层级均值回退）
from __future__ import annotations
from typing import Any, Dict, Optional
import os
import numpy as np
import pandas as pd

# ---------------- Helpers ----------------
def _ensure_df(obj):
    if isinstance(obj, dict) and 'df' in obj:
        return obj['df']
    return obj

def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s)

# ---------------- Core Tools ----------------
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
    """仅基于 train-like DataFrame 识别 schema（列名/数值列/类别列/时间列/目标候选）"""
    df = _ensure_df(train_like)
    cols = list(df.columns)

    # time col
    time_col = None
    for name in cols:
        low = str(name).lower()
        if any(tok in low for tok in ["date", "time", "ds"]):
            time_col = name
            break
    if time_col is None:
        for c in cols:
            if pd.api.types.is_datetime64_any_dtype(df[c]):
                time_col = c
                break

    numeric_cols = [c for c in cols if _is_numeric(df[c])]
    categorical_cols = [c for c in cols if c not in numeric_cols]

    preferred = ["sales", "target", "y", "value", "price", "label"]
    target_candidates = [c for c in numeric_cols if str(c).lower() in preferred]
    if not target_candidates and numeric_cols:
        target_candidates = [numeric_cols[-1]]

    return {
        "columns": cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "time_col": time_col,
        "target_candidates": target_candidates,
    }

def FE_Generic(df, schema: Optional[Dict[str, Any]] = None, time_col: Optional[str] = None):
    """轻量特征：解析时间列→添加 month/dayofweek；数值列中位数填充"""
    df = _ensure_df(df).copy()
    tcol = time_col or (schema.get("time_col") if isinstance(schema, dict) else None)
    if tcol and tcol in df.columns:
        try:
            df[tcol] = pd.to_datetime(df[tcol], errors="coerce")
            df["month"] = df[tcol].dt.month
            df["dayofweek"] = df[tcol].dt.dayofweek
        except Exception:
            pass
    for c in df.columns:
        if _is_numeric(df[c]):
            df[c] = df[c].fillna(df[c].median())
    return df

def SplitTime(df, time_col: str, test_size: int = 16):
    """按时间顺序划分：返回 {'train': df[:-test_size], 'test': df[-test_size:]}"""
    df = _ensure_df(df).copy()
    if time_col in df.columns:
        try:
            df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
        except Exception:
            pass
        df = df.sort_values(time_col)
    if test_size <= 0 or test_size >= len(df):
        return {"train": df.iloc[:0], "test": df}
    return {"train": df.iloc[:-test_size], "test": df.iloc[-test_size:]}

# ---------------- Baseline（兼容保留） ----------------
def TrainMedianBaseline(df, target_column: str):
    d = _ensure_df(df)
    if target_column not in d.columns:
        raise ValueError(f"TrainMedianBaseline: target_column '{target_column}' not in dataframe")
    return {"median": float(d[target_column].median())}

# ---------------- Generic Model: 层级分组均值 + 回退 ----------------
def _ensure_dayofweek(df: pd.DataFrame, schema: Dict[str, Any]) -> pd.DataFrame:
    if "dayofweek" not in df.columns:
        tcol = schema.get("time_col")
        if tcol and tcol in df.columns:
            try:
                df[tcol] = pd.to_datetime(df[tcol], errors="coerce")
                df["dayofweek"] = df[tcol].dt.dayofweek
            except Exception:
                pass
    return df

def TrainGenericModel(df, schema: Dict[str, Any], target_column: Optional[str] = None) -> Dict[str, Any]:
    """仅用 TRAIN 学模型：分组均值 + 层级回退（store_nbr, family, dayofweek → store_nbr, family → store_nbr → family → global）"""
    d = _ensure_df(df).copy()
    if target_column is None:
        cand = (schema.get("target_candidates") or [None])[0]
        if cand is None:
            nums = [c for c in schema.get("numeric_cols", []) if c in d.columns]
            if not nums:
                raise ValueError("No numeric target column detectable.")
            target_column = nums[-1]
        else:
            target_column = cand
    if target_column not in d.columns:
        raise ValueError(f"TrainGenericModel: target_column '{target_column}' not in train dataframe.")

    d = _ensure_dayofweek(d, schema)
    global_mean = float(d[target_column].mean())

    def build_tbl(keys):
        keys = [k for k in keys if k in d.columns]
        if not keys:
            return None
        g = d.groupby(keys, as_index=False)[target_column].mean()
        g = g.rename(columns={target_column: "mean"})
        return {"keys": keys, "table": g}

    tables = []
    for keys in [
        ["store_nbr", "family", "dayofweek"],
        ["store_nbr", "family"],
        ["store_nbr"],
        ["family"],
    ]:
        t = build_tbl(keys)
        if t is not None:
            tables.append(t)

    model = {
        "type": "hier_mean",
        "target_column": target_column,
        "global_mean": global_mean,
        "tables": tables,
    }
    return {"model": model, "summary": f"Hier-mean model; global_mean={global_mean:.4f}; levels={len(tables)}"}

def PredictGeneric(df, model: Dict[str, Any], schema: Dict[str, Any], target_column: Optional[str] = None):
    """在 TEST 上推理，输出严格两列：id, sales。 层级匹配：(store_nbr,family,dayofweek) → (store_nbr,family) → (store_nbr) → (family) → global_mean"""
    dt = _ensure_df(df).copy()
    m = model if (isinstance(model, dict) and "model" not in model) else model.get("model")
    if m is None:
        m = model

    tgt = target_column or m.get("target_column", "sales")
    if "id" not in dt.columns:
        raise ValueError("PredictGeneric: test dataframe must contain an 'id' column.")

    dt = _ensure_dayofweek(dt, schema)
    pred = pd.Series(np.nan, index=dt.index, dtype="float64")

    # 逐级匹配
    remaining_idx = pred.index
    for level in (m.get("tables") or []):
        keys = [k for k in level["keys"] if k in dt.columns]
        if not keys:
            continue
        tbl = level["table"]
        merged = dt.loc[remaining_idx].merge(tbl, on=keys, how="left")
        fillmask = merged["mean"].notna()
        pred.loc[remaining_idx[fillmask]] = merged.loc[fillmask, "mean"].astype(float).values
        # 更新剩余未填充索引
        remaining_idx = pred[pred.isna()].index
        if len(remaining_idx) == 0:
            break

    pred = pred.fillna(m.get("global_mean", 0.0)).astype(float)
    out = pd.DataFrame({"id": dt["id"].values, "sales": pred.values})
    return out[["id", "sales"]]

# ---------------- Fallback Time-series Forecast ----------------
def Forecast(df, model: str = "average", target_column: Optional[str] = None, horizon: int = 16, time_col: Optional[str] = None):
    """非 Kaggle 场景兜底：时间序列平均预测（保持兼容）"""
    d = _ensure_df(df)
    if target_column is None:
        nums = [c for c in d.columns if _is_numeric(d[c])]
        if not nums:
            raise ValueError("No numeric columns for Forecast()" )
        target_column = nums[-1]
    if target_column not in d.columns:
        raise ValueError(f"target_column '{target_column}' not in dataframe" )

    if model == "median":
        val = float(d[target_column].median())
    elif model == "last":
        val = float(d[target_column].iloc[-1])
    else:
        val = float(d[target_column].mean())

    if time_col and time_col in d.columns:
        ts = pd.to_datetime(d[time_col])
        last_t = ts.max()
        future_idx = pd.date_range(last_t, periods=horizon+1, freq="D")[1:]
        out = pd.DataFrame({time_col: future_idx, target_column: [val]*horizon})
    else:
        out = pd.DataFrame({target_column: [val]*horizon})
    summary = f"Forecasted {horizon} steps using {model} value={val:.3f}"
    return {"df": out, "summary": summary}

def Summarize(df) -> str:
    d = _ensure_df(df)
    return str(d.describe(include="all"))
