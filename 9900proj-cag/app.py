# -*- coding: utf-8 -*-
# app.py — Final version (Overall average + full predictions preview & download)
from __future__ import annotations
import os, sys
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st

# ---- Streamlit config ----
st.set_page_config(page_title="ReWOO 多智能体（最终版：平均与完整预测展示）", layout="wide")

# ---- Paths ----
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = DATA_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---- Import tools ----
if str(ROOT_DIR / "rewoo_app") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "rewoo_app"))

try:
    from rewoo_app.tools.generic_tools import (
        LoadCSV, SaveCSV, Join, DetectSchema, FE_Generic,
        SplitTime, TrainMedianBaseline, Forecast, Summarize
    )
except Exception as e:
    st.error("无法导入 rewoo_app.tools.generic_tools，请确认项目结构与依赖。")
    st.exception(e)
    st.stop()

TOOL = {
    "LoadCSV": LoadCSV,
    "SaveCSV": SaveCSV,
    "Join": Join,
    "DetectSchema": DetectSchema,
    "FE_Generic": FE_Generic,
    "SplitTime": SplitTime,
    "TrainMedianBaseline": TrainMedianBaseline,
    "Forecast": Forecast,
    "Summarize": Summarize,
}

# ---- Helpers ----
def coerce_to_df(x):
    try:
        if isinstance(x, pd.DataFrame):
            return x
        if isinstance(x, str):
            p = Path(x)
            if p.exists():
                return pd.read_csv(p)
        if isinstance(x, dict):
            for k in ("df","data","dataset","train","valid","test","future","predictions"):
                if k in x:
                    cand = coerce_to_df(x[k])
                    if isinstance(cand, pd.DataFrame):
                        return cand
    except Exception:
        pass
    return None

def first_nonempty_df(*objs):
    for o in objs:
        d = coerce_to_df(o)
        if isinstance(d, pd.DataFrame) and not d.empty:
            return d
    for o in objs:
        d = coerce_to_df(o)
        if isinstance(d, pd.DataFrame):
            return d
    return None

def infer_freq(dates: pd.Series) -> str:
    try:
        freq = pd.infer_freq(pd.to_datetime(dates, errors="coerce").sort_values().dropna().unique())
        return freq or "D"
    except Exception:
        return "D"

def build_future_df(hist_df: pd.DataFrame, time_col: str, key_cols: list[str], horizon: int) -> pd.DataFrame:
    if hist_df is None or not isinstance(hist_df, pd.DataFrame) or hist_df.empty:
        return pd.DataFrame()
    df = hist_df.copy()
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.dropna(subset=[time_col])
    if df.empty:
        return pd.DataFrame()
    freq = infer_freq(df[time_col])
    if key_cols and all(k in df.columns for k in key_cols):
        last_ts = df.groupby(key_cols)[time_col].max().reset_index().rename(columns={time_col: "last_ts"})
        rows = []
        for _, row in last_ts.iterrows():
            start = row["last_ts"]
            rng = pd.date_range(start=start, periods=int(horizon)+1, freq=freq)[1:]
            base = {k: row[k] for k in key_cols}
            rows.append(pd.DataFrame({**base, time_col: rng}))
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    else:
        start = df[time_col].max()
        rng = pd.date_range(start=start, periods=int(horizon)+1, freq=freq)[1:]
        return pd.DataFrame({time_col: rng})

def resolve_env_path(env: dict, ref: str):
    if not (isinstance(ref, str) and ref.startswith("#E")):
        return ref
    parts = ref.split(".")
    cur = env.get(parts[0])
    for p in parts[1:]:
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        elif hasattr(cur, p):
            cur = getattr(cur, p)
        else:
            return None
    return cur

def pick_latest_split(env: dict):
    for k in sorted(env.keys(), reverse=True):
        v = env[k]
        if isinstance(v, dict) and any(key in v for key in ("train","valid","test","future")):
            return v
    return None

# ---- Runtime ----
class ReWoorRuntime:
    def __init__(self, tools: dict[str, callable], logger=None):
        self.tools = tools
        self.env = {}
        self.logger = logger or (lambda *a, **k: None)

    def _resolve(self, v):
        if isinstance(v, str) and v.startswith("#E"):
            return resolve_env_path(self.env, v)
        return v

    def run_plan(self, plan: dict):
        steps = plan.get("steps", [])
        artifacts = []
        for i, step in enumerate(steps, 1):
            tool = step["tool"]
            raw_args = step.get("args", {})
            fn = self.tools.get(tool)
            if not fn:
                raise KeyError(f"Tool not found: {tool}")
            args = {k: self._resolve(v) for k, v in raw_args.items()}
            if "time_column" in args and "time_col" not in args:
                args["time_col"] = args.pop("time_column")
            if "data" in args and "df" not in args:
                args["df"] = args["data"]
            if "dataset" in args and "df" not in args:
                args["df"] = args["dataset"]
            if "df" in args:
                df_c = coerce_to_df(args["df"])
                if df_c is None and "#E1" in self.env:
                    df_c = coerce_to_df(self.env.get("#E1"))
                args["df"] = df_c

            schema = self.env.get("#E2") if isinstance(self.env.get("#E2"), dict) else None
            split_obj = pick_latest_split(self.env)

            if tool == "FE_Generic" and schema:
                args.setdefault("time_col", schema.get("time_col"))
                args.setdefault("key_cols", schema.get("key_cols"))
                args.setdefault("target_col", schema.get("target_col"))

            if tool == "SplitTime":
                if schema and "time_col" not in args:
                    args["time_col"] = schema.get("time_col")

            if tool == "TrainMedianBaseline":
                if "train_df" not in args and split_obj and "train" in split_obj:
                    args["train_df"] = split_obj["train"]
                if "valid_df" not in args and split_obj and ("valid" in split_obj or "test" in split_obj):
                    args["valid_df"] = split_obj.get("valid", split_obj.get("test"))
                if schema:
                    args.setdefault("key_cols", schema.get("key_cols"))
                    args.setdefault("target_col", schema.get("target_col"))

            if tool == "Forecast":
                _h = raw_args.get("horizon", 16)
                args.pop("horizon", None)
                fut = args.get("future_df", None)
                fut_df = coerce_to_df(fut) if fut is not None else None
                if fut_df is None or (isinstance(fut_df, pd.DataFrame) and fut_df.empty):
                    time_col = (schema or {}).get("time_col") or "date"
                    key_cols = (schema or {}).get("key_cols") or []
                    hist = first_nonempty_df(self.env.get("#E3"), self.env.get("#E1"))
                    fut_df = build_future_df(hist, time_col, key_cols, int(_h))
                    args["future_df"] = fut_df
                else:
                    args["future_df"] = fut_df
                id_cols = None
                if schema:
                    id_cols = schema.get("id_cols") or schema.get("key_cols")
                if id_cols is None:
                    id_cols = []
                tcol = (schema or {}).get("time_col") or "date"
                if tcol not in id_cols:
                    id_cols = list(dict.fromkeys(list(id_cols) + [tcol]))
                args.setdefault("id_cols", id_cols)

            self.logger(f"[RUN] {i} → {tool}({list(args.keys())})")
            result = fn(**args) if isinstance(args, dict) else fn(args)
            self.env[f"#E{i}"] = result

            if tool == "DetectSchema" and isinstance(self.env.get(f"#E{i}"), dict):
                sc = dict(self.env.get(f"#E{i}"))
                try:
                    raw_df = coerce_to_df(self.env.get("#E1"))
                    fe_df = coerce_to_df(self.env.get("#E3"))
                    cols = set(raw_df.columns) if isinstance(raw_df, pd.DataFrame) else (set(fe_df.columns) if isinstance(fe_df, pd.DataFrame) else set())
                    if {"store_nbr","family"}.issubset(cols):
                        sc["key_cols"] = ["store_nbr","family"]
                    elif "store_nbr" in cols and "family" not in cols:
                        sc["key_cols"] = ["store_nbr"]
                    tcol = sc.get("time_col") or "date"
                    kcols = sc.get("key_cols") or []
                    sc["id_cols"] = list(dict.fromkeys(list(kcols) + [tcol]))
                    self.env[f"#E{i}"] = sc
                except Exception:
                    pass

            if tool == "Forecast":
                out = self.env.get(f"#E{i}")
                fut_df_local = args.get("future_df") if isinstance(args.get("future_df"), pd.DataFrame) else None
                sc = schema or {}
                id_cols = sc.get("id_cols") or (sc.get("key_cols") or [])
                tcol = sc.get("time_col") or "date"
                if tcol not in id_cols:
                    id_cols = list(dict.fromkeys(list(id_cols) + [tcol]))
                try:
                    if isinstance(out, dict):
                        picked = None
                        for k in ("pred","preds","predictions","df","forecast"):
                            if k in out:
                                picked = out[k]
                                break
                        if picked is not None:
                            if hasattr(picked, "shape") and not isinstance(picked, pd.DataFrame):
                                ser = pd.Series(picked).reset_index(drop=True).rename("prediction")
                                if isinstance(fut_df_local, pd.DataFrame) and len(fut_df_local) == len(ser):
                                    view_cols = [c for c in id_cols if c in fut_df_local.columns]
                                    self.env[f"#E{i}"] = pd.concat([fut_df_local.reset_index(drop=True)[view_cols], ser], axis=1)
                                else:
                                    self.env[f"#E{i}"] = ser.to_frame()
                            elif isinstance(picked, pd.DataFrame):
                                df_out = picked.copy()
                                if isinstance(fut_df_local, pd.DataFrame):
                                    for c in id_cols:
                                        if c not in df_out.columns and c in fut_df_local.columns and len(fut_df_local)==len(df_out):
                                            df_out[c] = fut_df_local[c].values
                                if "prediction" not in df_out.columns:
                                    num_cols = [c for c in df_out.columns if pd.api.types.is_numeric_dtype(df_out[c])]
                                    if len(num_cols)==1:
                                        df_out = df_out.rename(columns={num_cols[0]:"prediction"})
                                self.env[f"#E{i}"] = df_out
                    elif hasattr(out, "shape") and not isinstance(out, pd.DataFrame):
                        ser = pd.Series(out).reset_index(drop=True).rename("prediction")
                        if isinstance(fut_df_local, pd.DataFrame) and len(fut_df_local) == len(ser):
                            view_cols = [c for c in id_cols if c in fut_df_local.columns]
                            self.env[f"#E{i}"] = pd.concat([fut_df_local.reset_index(drop=True)[view_cols], ser], axis=1)
                        else:
                            self.env[f"#E{i}"] = ser.to_frame()
                except Exception:
                    pass

            if tool == "SaveCSV" and isinstance(result, str) and os.path.exists(result):
                artifacts.append(result)

        return {"artifacts": artifacts, "env": self.env}

# ---- Streamlit UI ----
st.title("🤖 ReWOO 多智能体（平均与完整预测展示版）")
st.write(f"数据目录：`{DATA_DIR}`")

user_task = st.text_area("请输入任务描述：", "预测未来销售额，并输出总体平均值与完整预测")
run = st.button("🚀 运行")

if run:
    plan = {
        "steps": [
            {"id": "load", "tool": "LoadCSV", "args": {"path": str(DATA_DIR)}},
            {"id": "schema", "tool": "DetectSchema", "args": {"train_like": "#E1"}},
            {"id": "fe", "tool": "FE_Generic", "args": {"df": "#E1"}},
            {"id": "split", "tool": "SplitTime", "args": {"df": "#E3", "time_column": "date", "horizon": 16}},
            {"id": "train", "tool": "TrainMedianBaseline", "args": {"train_df": "#E4.train"}},
            {"id": "forecast", "tool": "Forecast", "args": {"model_bundle": "#E5", "horizon": 16}},
            {"id": "save", "tool": "SaveCSV", "args": {"df": "#E6", "path": str(OUTPUT_DIR / "predictions.csv")}},
        ]
    }

    runtime = ReWoorRuntime(TOOL, logger=lambda msg: st.text(msg))
    try:
        result = runtime.run_plan(plan)
        st.success("✅ 执行完成")

        # ---- Overall average prediction ----
        try:
            pred_obj = runtime.env.get("#E7") if "#E7" in runtime.env else runtime.env.get("#E6")
            pred_df = first_nonempty_df(pred_obj, runtime.env.get("#E6"), runtime.env.get("#E6.df"), runtime.env.get("#E6.predictions"))
            if isinstance(pred_df, pd.DataFrame) and "prediction" in pred_df.columns:
                avg_val = float(pred_df["prediction"].mean())
                st.subheader("📊 平均销量预测（Overall Average）")
                st.metric(label="average(prediction)", value=avg_val)
                out_avg = OUTPUT_DIR / "average_prediction.csv"
                pd.DataFrame([{"avg_prediction": avg_val}]).to_csv(out_avg, index=False)
                with open(out_avg, "rb") as fh:
                    st.download_button("⬇️ 下载平均值 CSV", fh.read(), file_name="average_prediction.csv")
            else:
                st.warning("未找到 'prediction' 列，无法计算平均值。")
        except Exception as e:
            st.warning(f"平均值计算失败：{e}")

        # ---- Full predictions table & download ----
        try:
            pred_path = OUTPUT_DIR / "predictions.csv"
            if pred_path.exists():
                dfp = pd.read_csv(pred_path)
                st.subheader("📈 全部预测结果（预览前 20 行）")
                st.dataframe(dfp.head(20), use_container_width=True)
                with open(pred_path, "rb") as fh:
                    st.download_button("⬇️ 下载全部预测结果 CSV", fh.read(), file_name="predictions.csv")
            else:
                st.warning("未找到 predictions.csv 文件。")
        except Exception as e:
            st.warning(f"完整预测展示失败：{e}")

    except Exception as e:
        st.error(f"执行出错：{e}")
        st.exception(e)
