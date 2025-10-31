
# planner_cag.py (generic train→predict plan)
from typing import Dict, Any

ALLOWED_TOOLS = {
    "LoadCSV","SaveCSV","Join","DetectSchema","FE_Generic",
    "SplitTime","TrainMedianBaseline","Forecast","Summarize",
    "TrainGenericModel","PredictGeneric"
}

class PlannerCAG:
    def __init__(self, use_llm: bool=False, llm_generate_fn=None):
        self.use_llm = use_llm
        self.llm_generate_fn = llm_generate_fn

    def plan(self, task_desc: str) -> Dict[str, Any]:
        raw = self._plan_generic_tabular(task_desc)
        return self._sanitize(raw)

    def _plan_generic_tabular(self, task_desc: str) -> Dict[str, Any]:
        steps = [
            # TRAIN
            {"id":"load_train", "tool":"LoadCSV", "args":{"path":"data/train.csv"}},
            {"id":"schema", "tool":"DetectSchema", "args":{"train_like":"#load_train"}},
            {"id":"fe_train", "tool":"FE_Generic", "args":{"df":"#load_train","schema":"#schema","time_col":"#schema.time_col"}},
            {"id":"train_model", "tool":"TrainGenericModel", "args":{"df":"#fe_train","schema":"#schema","target_column":"#schema.target_candidates.0"}},
            # TEST
            {"id":"load_test", "tool":"LoadCSV", "args":{"path":"data/test.csv"}},
            {"id":"fe_test", "tool":"FE_Generic", "args":{"df":"#load_test","schema":"#schema","time_col":"#schema.time_col"}},
            {"id":"predict", "tool":"PredictGeneric", "args":{"df":"#fe_test","model":"#train_model","schema":"#schema","target_column":"#schema.target_candidates.0"}},
            {"id":"savecsv", "tool":"SaveCSV", "args":{"df":"#predict","path":"data/outputs/submission.csv"}},
        ]
        expect = {
            "artifacts": ["data/outputs/submission.csv"],
            "metrics": {"rows": "#predict.shape.0"},
            "report": "OK",
        }
        return {"steps": steps, "expect": expect, "graph": "cag"}

    def _sanitize(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        out = {"steps": [], "expect": raw.get("expect"), "graph": "cag"}
        seen = set()
        for st in raw.get("steps", []):
            sid = st.get("id")
            tool = st.get("tool")
            if not sid or sid in seen:
                raise ValueError(f"Duplicate or empty step id: {sid}")
            if tool not in ALLOWED_TOOLS:
                raise ValueError(f"Disallowed tool: {tool}")
            out["steps"].append({"id": sid, "tool": tool, "args": st.get("args", {})})
            seen.add(sid)
        return out
