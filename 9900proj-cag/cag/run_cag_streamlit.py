# run_cag_streamlit.py
import os, io
import streamlit as st
from planner_cag import PlannerCAG
from executor_tools import build_runtime

st.set_page_config(page_title="CAG Runner", layout="centered")
st.title("🧭 CAG Runner (Minimal)")

st.write("上传一个 CSV（包含 time/sales 字段更佳），或使用内置 demo 数据。")

uploaded = st.file_uploader("上传 CSV 文件（可选）", type=["csv"])
horizon = st.number_input("Forecast horizon", min_value=1, max_value=365, value=16, step=1)
model = st.selectbox("Model", ["average", "median", "last"], index=0)
run_btn = st.button("Run CAG")

if run_btn:
    os.makedirs("data", exist_ok=True)
    os.makedirs("data/outputs", exist_ok=True)
    data_path = "data/train.csv"
    if uploaded is not None:
        with open(data_path, "wb") as f:
            f.write(uploaded.read())
    elif not os.path.exists(data_path):
        import pandas as pd
        df = pd.DataFrame({
            "date": pd.date_range("2023-01-01", periods=30, freq="D"),
            "sales": [i % 7 + 10 for i in range(30)]
        })
        df.to_csv(data_path, index=False)

    # build plan and patch dynamic args
    planner = PlannerCAG()
    plan = planner.plan("UI run")
    # update horizon/model in plan
    for stp in plan["steps"]:
        if stp["id"] == "forecast":
            stp["args"]["horizon"] = int(horizon)
            stp["args"]["model"] = model

    rt = build_runtime("cag", logger=lambda *a, **k: st.text(" ".join(map(str,a))))
    res = rt.run(plan)
    st.success("完成！")
    st.json({"artifacts": res.get("artifacts"), "metrics": res.get("metrics")})
    st.write("Report:", res.get("report"))
    # Show output preview if exists
    out_path = "data/outputs/submission.csv"
    if os.path.exists(out_path):
        import pandas as pd
        st.write("📄 submission.csv 预览：")
        st.dataframe(pd.read_csv(out_path).head())
