# planner_cag.py
from typing import Dict, Any

ALLOWED_TOOLS = {"LoadCSV","SaveCSV","Join","DetectSchema","FE_Generic","SplitTime","TrainMedianBaseline","Forecast","Summarize"}

class PlannerCAG:
    def __init__(self, use_llm: bool=False, llm_generate_fn=None):
        self.use_llm = use_llm
        self.llm_generate_fn = llm_generate_fn

    def plan(self, task_desc: str) -> Dict[str, Any]:
        raw = self._fallback_plan(task_desc)
        return self._sanitize(raw)

    def _fallback_plan(self, task_desc: str) -> Dict[str, Any]:
        steps = [
            {"id":"loadcsv", "tool":"LoadCSV", "args":{"path":"data/train.csv"}},
            {"id":"detectschema", "tool":"DetectSchema", "args":{"train_like":"#loadcsv"}},
            {"id":"fe", "tool":"FE_Generic", "args":{"df":"#loadcsv","time_col":"#detectschema.time_col"}},
            {"id":"forecast", "tool":"Forecast", "args":{"df":"#fe","model":"average","target_column":"sales","horizon":16,"time_col":"#detectschema.time_col"}},
            {"id":"savecsv", "tool":"SaveCSV", "args":{"df":"#forecast","path":"data/outputs/submission.csv"}},
        ]
        expect = {
            "artifacts": ["data/outputs/submission.csv"],
            "metrics": {"rows": "#forecast.df.shape.0"},
            "report": "#forecast.summary",
        }
        return {"steps": steps, "expect": expect, "graph": "cag"}

    def _sanitize(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        out = {"steps": [], "expect": raw.get("expect"), "graph": "cag"}
        seen = set()
        for st in raw.get("steps", []):
            tool = st.get("tool")
            sid = st.get("id")
            if not sid or sid in seen:
                raise ValueError(f"Duplicate or empty step id: {sid}")
            if tool not in ALLOWED_TOOLS:
                raise ValueError(f"Disallowed tool: {tool}")
            out["steps"].append({"id": sid, "tool": tool, "args": st.get("args", {})})
            seen.add(sid)
        return out
