
# i18n_cag.py — simple i18n helper for Streamlit (CN/EN)
import streamlit as st

# ---- language storage ----
if "lang" not in st.session_state:
    st.session_state["lang"] = "zh"  # default: Chinese

# ---- dictionaries ----
LANG = {
    "zh": {
        "sidebar.lang": "🌐 界面语言 Language",
        "lang.zh": "中文 (CN)",
        "lang.en": "English (EN)",

        "title.dataset_selector": "CAG 数据集选择器",
        "input.folder": "输入数据集目录：",
        "btn.scan": "扫描该目录下的 CSV",
        "msg.found_csvs": "在此目录中发现 {n} 个 CSV：{path}",
        "tbl.filename": "文件名",

        "section.llm": "🤖 LLM Planner",
        "llm.enable": "启用 LLM（需要 API Key）",
        "llm.model": "模型",

        "btn.save_cfg": "💾 保存为 dataset_config.json",
        "btn.send_to_cag": "发送到 CAG",

        "section.results": "📊 结果",
        "section.plan": "🧾 计划（Plan）",
        "section.summ": "📄 数据概览（Summaries）",
        "section.outputs": "🧾 输出（Outputs）",
        "section.logs": "🪵 日志（Logs）",

        "card.submission_head": "submission.csv（前 20 行）",
        "card.pred_mean": "预测值均值",
        "btn.download_sub": "⬇️ 下载 submission.csv",
        "toast.saved": "已保存到：{path}",
    },
    "en": {
        "sidebar.lang": "🌐 Language / 界面语言",
        "lang.zh": "中文 (CN)",
        "lang.en": "English (EN)",

        "title.dataset_selector": "CAG Dataset Selector",
        "input.folder": "Enter dataset folder path:",
        "btn.scan": "Scan CSVs in this folder",
        "msg.found_csvs": "Found {n} CSV files in: {path}",
        "tbl.filename": "filename",

        "section.llm": "🤖 LLM Planner",
        "llm.enable": "Enable LLM (API Key required)",
        "llm.model": "Model",

        "btn.save_cfg": "💾 Save as dataset_config.json",
        "btn.send_to_cag": "Send to CAG",

        "section.results": "📊 Results",
        "section.plan": "🧾 Plan",
        "section.summ": "📄 Summaries",
        "section.outputs": "🧾 Outputs",
        "section.logs": "🪵 Logs",

        "card.submission_head": "submission.csv (first 20 rows)",
        "card.pred_mean": "Mean prediction",
        "btn.download_sub": "⬇️ Download submission.csv",
        "toast.saved": "Saved to: {path}",
    },
}

def init_sidebar_language(default: str = "zh") -> None:
    """Render a language select in sidebar and update session_state['lang']"""
    lang = st.session_state.get("lang") or default
    label = t("sidebar.lang")
    options = [t("lang.zh"), t("lang.en")]
    index = 0 if lang == "zh" else 1
    chosen = st.sidebar.selectbox(label, options, index=index)
    st.session_state["lang"] = "zh" if "中文" in chosen else "en"

def t(key: str, **kw) -> str:
    """Translate a key with fallback and optional .format(**kw)."""
    lang = st.session_state.get("lang", "zh")
    value = LANG.get(lang, {}).get(key,
            LANG["en"].get(key, LANG["zh"].get(key, key)))
    try:
        return value.format(**kw) if kw else value
    except Exception:
        return value
