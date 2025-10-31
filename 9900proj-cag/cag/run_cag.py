# run_cag.py
import os
from planner_cag import PlannerCAG
from executor_tools import build_runtime

def main():
    # Ensure demo paths exist
    os.makedirs("data", exist_ok=True)
    os.makedirs("data/outputs", exist_ok=True)
    # If no train.csv, create a tiny demo file
    demo_csv = "data/train.csv"
    if not os.path.exists(demo_csv):
        import pandas as pd
        df = pd.DataFrame({
            "date": pd.date_range("2023-01-01", periods=30, freq="D"),
            "sales": [i % 7 + 10 for i in range(30)]
        })
        df.to_csv(demo_csv, index=False)

    desc = "Demo: simple baseline forecast to submission.csv"
    plan = PlannerCAG().plan(desc)
    rt = build_runtime("cag", logger=lambda *a, **k: print(*a))
    res = rt.run(plan)
    print("Artifacts:", res.get("artifacts"))
    print("Metrics:", res.get("metrics"))
    print("Report:", res.get("report"))

if __name__ == "__main__":
    main()
