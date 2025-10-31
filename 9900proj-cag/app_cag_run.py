
# app_cag_run.py — Unified CN/EN + Classic/LLM + Pretty Logs
# Language switch moved to top-right globe dropdown (no sidebar control).
import os
import re
import random
import pandas as pd
import streamlit as st

from executor_tools import build_runtime, TOOL_REGISTRY

st.set_page_config(page_title="CAG Forecast · Unified (CN/EN)", page_icon="🧠", layout="centered")

# ---------------- Top Bar: Title (left) + Language Dropdown (right) ----------------
left, right = st.columns([0.78, 0.22], gap="small")
with left:
    st.markdown("## 🧠 CAG Forecast — Classic & LLM")
with right:
    # Keep selection in session state for consistent re-renders
    if "LANG" not in st.session_state:
        st.session_state["LANG"] = "中文 (CN)"
    lang = st.selectbox(" ", ["中文 (CN)", "English (EN)"], index=0 if st.session_state["LANG"].startswith("中文") else 1, label_visibility="collapsed")
    st.session_state["LANG"] = lang

TXT = {
    "CN": {
        "subtitle": "训练用完整 train.csv；预测用完整 test.csv；仅随机展示 100 行；可下载 submission.csv。",
        "mode_label": "选择运行模式",
        "mode_classic": "Classic Planner",
        "mode_llm": "LLM Planner（OpenAI）",
        "btn_run": "🚀 运行当前模式",
        "running_classic": "🕒 正在运行 Classic Planner …",
        "running_llm": "🕒 正在运行 LLM Planner …（需已配置 OPENAI_API_KEY）",
        "finished_classic": "✅ 完成！（Classic）",
        "finished_llm": "✅ 完成！（LLM）",
        "log_title": "🗒️ 运行日志（{mode}）",
        "no_logs": "暂无日志输出。",
        "tools_title": "🔧 工具调用",
        "preview_title": "📈 预测样例展示（随机 100 行）",
        "avg_metric": "平均预测销量（全量）",
        "download": "📥 下载完整 submission.csv",
        "not_found": "❌ 未找到 data/outputs/submission.csv",
        "tip_llm": "提示：请先设置 OPENAI_API_KEY（以及可选 OPENAI_MODEL）。",
        "tip_classic": "Classic 模式不需要外部 API。",
        "details": "展开参数详情",
        "subtitle_pad": "",
    },
    "EN": {
        "subtitle": "Training uses full train.csv; inference uses full test.csv; UI shows a random 100-row preview; full submission.csv is downloadable.",
        "mode_label": "Choose run mode",
        "mode_classic": "Classic Planner",
        "mode_llm": "LLM Planner (OpenAI)",
        "btn_run": "🚀 Run Selected Mode",
        "running_classic": "🕒 Running Classic Planner …",
        "running_llm": "🕒 Running LLM Planner … (OPENAI_API_KEY required)",
        "finished_classic": "✅ Finished! (Classic)",
        "finished_llm": "✅ Finished! (LLM)",
        "log_title": "🗒️ Run Logs ({mode})",
        "no_logs": "No logs yet.",
        "tools_title": "🔧 Tool Calls",
        "preview_title": "📈 Forecast Preview (random 100 rows)",
        "avg_metric": "Avg Predicted Sales (full)",
        "download": "📥 Download submission.csv",
        "not_found": "❌ data/outputs/submission.csv not found.",
        "tip_llm": "Tip: set OPENAI_API_KEY (and optional OPENAI_MODEL).",
        "tip_classic": "Classic mode does not require external APIs.",
        "details": "Show full arguments",
        "subtitle_pad": "",
    },
}

L = TXT["CN"] if st.session_state["LANG"].startswith("中文") else TXT["EN"]
st.caption(L["subtitle"] + L["subtitle_pad"])

DATA_DIR = "data"
OUTPUT_PATH = os.path.join(DATA_DIR, "outputs", "submission.csv")

# ---------------- Pretty & Compact Log Renderer ----------------
DF_PATTERN = re.compile(r"\[\s*\d+\s*rows\s*x\s*\d+\s*columns\s*\]")
def compact_args(s: str, max_len: int = 240) -> str:
    if not s: return ""
    ss = " ".join(s.split())
    ss = DF_PATTERN.sub(lambda m: m.group(0), ss)
    return ss if len(ss) <= max_len else (ss[:max_len] + " …")

def classify_logs(raw_lines):
    tool_calls, statuses = [], []
    for line in raw_lines:
        s = (line or "").strip()
        if ("→" in s and "(" in s and ")" in s) or s.startswith("[LLM→Tool]") or s.startswith("[LLM->Tool]"):
            tool_calls.append(s)
        else:
            statuses.append(s)
    return tool_calls, statuses

def render_logs(logs, mode_name: str):
    st.markdown(f"### {L['log_title'].format(mode=mode_name)}")
    if not logs:
        st.info(L["no_logs"])
        return

    tool_calls, others = classify_logs(logs)

    if others:
        with st.container(border=True):
            for s in others:
                low = s.lower()
                if "running" in low or "正在运行" in s:
                    st.markdown(f"🕒 **{s}**")
                elif "finish" in low or "success" in low or "完成" in s:
                    st.markdown(f"✅ **{s}**")
                elif "error" in low or "failed" in low or "错误" in s:
                    st.markdown(f"❌ **{s}**")
                elif s:
                    st.markdown(f"• {s}")

    if tool_calls:
        st.markdown(f"#### {L['tools_title']}")
        for idx, s in enumerate(tool_calls, 1):
            pretty = s.replace("[LLM→Tool] ", "").replace("[LLM->Tool] ", "")
            segment = pretty.split("→")[-1].strip() if "→" in pretty else pretty
            name, args = segment, ""
            if "(" in segment and segment.endswith(")"):
                name = segment.split("(", 1)[0]
                args = segment[len(name)+1:-1]

            with st.container(border=True):
                st.markdown(f"**{idx}. {name}**")
                short = compact_args(args)
                if short:
                    st.code(short, language="python")
                    if len(short) < len(args):
                        with st.expander(L["details"]):
                            st.code(args, language="python")

# ---------------- Helpers ----------------
def tidy_dataframe_for_display(df: pd.DataFrame, order=None, head_rows=100) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    if order:
        exist = [c for c in order if c in df.columns]
        rest = [c for c in df.columns if c not in exist]
        df = df[exist + rest]
    return df.head(min(len(df), head_rows))

def show_submission_preview():
    if os.path.exists(OUTPUT_PATH):
        df = pd.read_csv(OUTPUT_PATH)
        st.markdown(f"### {L['preview_title']}")
        sample = df.sample(n=min(100, len(df)), random_state=random.randint(0, 1_000_000))
        sample = tidy_dataframe_for_display(sample, order=["id", "sales"], head_rows=100)
        st.dataframe(sample, use_container_width=True, hide_index=True)
        if "sales" in df.columns:
            st.metric(L["avg_metric"], f"{df['sales'].mean():,.2f}")
        st.download_button(L["download"], df.to_csv(index=False).encode("utf-8"),
                           file_name="submission.csv", mime="text/csv")
    else:
        st.error(L["not_found"])

# ---------------- Mode Switch ----------------
mode = st.radio(L["mode_label"], [L["mode_classic"], L["mode_llm"]], horizontal=True)

run = st.button(L["btn_run"])
logs = []

def log_fn(*args, **kwargs):
    logs.append(" ".join(map(str, args)))

if run:
    if mode == L["mode_classic"]:
        from planner_cag import PlannerCAG
        st.info(L["running_classic"])
        rt = build_runtime("cag", logger=log_fn)
        plan = PlannerCAG().plan("Generic tabular forecasting (train→predict)")
        _ = rt.run(plan)
        st.success(L["finished_classic"])
        render_logs(logs, "Classic")
        show_submission_preview()
    else:
        from planner_cag_llm import PlannerCAGLLM
        st.info(L["running_llm"])
        planner = PlannerCAGLLM(TOOL_REGISTRY, logger=log_fn, model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
        _ = planner.run("Forecast sales with train→predict pipeline and save submission to data/outputs/submission.csv")
        st.success(L["finished_llm"])
        render_logs(logs, "LLM")
        show_submission_preview()

st.markdown("---")
if mode == L["mode_llm"]:
    st.caption(L["tip_llm"])
else:
    st.caption(L["tip_classic"])
