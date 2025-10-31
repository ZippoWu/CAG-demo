
# planner_cag_llm.py — LLM Planner using Chat Completions function calling (fixed tool schema)
from __future__ import annotations
import json
from typing import Any, Dict, List, Callable
from backend.llm_openai import LLMClient

class PlannerCAGLLM:
    """
    LLM decides which tool to call next and with what arguments.
    We execute locally and feed results back via chat tool messages.
    This version enforces CSV paths under data/ (data/train.csv, data/test.csv).
    """
    def __init__(self, tool_registry: Dict[str, Callable], logger=print, model: str = None):
        self.TOOL = tool_registry
        self.logger = logger
        self.llm = LLMClient(model=model)
        self.store: Dict[str, Any] = {}  # in-memory handles

        # Tool schemas (Chat Completions expects {"type":"function","function":{...}})
        self.tool_specs = [
            {
                "type": "function",
                "function": {
                    "name": "LoadCSV",
                    "description": "Load a CSV file from path and return a handle key.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "DetectSchema",
                    "description": "Detect schema from a dataframe handle.",
                    "parameters": {
                        "type": "object",
                        "properties": {"train_like": {"type": "string"}},
                        "required": ["train_like"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "FE_Generic",
                    "description": "Light feature engineering (adds month/dayofweek).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "df": {"type": "string"},
                            "schema": {"type": "string"},
                            "time_col": {"type": "string"}
                        },
                        "required": ["df"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "TrainGenericModel",
                    "description": "Train hierarchical-mean model on TRAIN dataframe.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "df": {"type": "string"},
                            "schema": {"type": "string"},
                            "target_column": {"type": "string"}
                        },
                        "required": ["df","schema"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "PredictGeneric",
                    "description": "Predict on TEST dataframe. Return Kaggle-style submission (id,sales).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "df": {"type": "string"},
                            "model": {"type": "string"},
                            "schema": {"type": "string"},
                            "target_column": {"type": "string"}
                        },
                        "required": ["df","model","schema"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "SaveCSV",
                    "description": "Save dataframe to a CSV path.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "df": {"type": "string"},
                            "path": {"type": "string"}
                        },
                        "required": ["df","path"]
                    }
                }
            }
        ]

    # ---------- in-memory store ----------
    def _put(self, obj) -> str:
        key = f"obj_{len(self.store)}"
        self.store[key] = obj
        return key

    def _get(self, key: str):
        return self.store[key]

    # ---------- local tool execution ----------
    def _call_local_tool(self, name: str, args: Dict[str, Any]) -> str:
        fn = self.TOOL[name]
        materialized = {}
        for k, v in args.items():
            if isinstance(v, str) and v.startswith("obj_") and v in self.store:
                materialized[k] = self._get(v)
            else:
                materialized[k] = v

        out = fn(**materialized) if isinstance(materialized, dict) else fn(materialized)
        handle = self._put(out)
        summary = {"handle": handle}
        try:
            if hasattr(out, "shape"):
                summary["shape"] = getattr(out, "shape", None)
        except Exception:
            pass
        if isinstance(out, dict) and "path" in out:
            summary["saved"] = out["path"]
        return json.dumps(summary, ensure_ascii=False)

    def run(self, goal: str, output_path: str = "data/outputs/submission.csv"):
        sys_prompt = (
            "You must solve the task by calling the provided tools ONLY. "
            "All CSV files are under the 'data/' directory. Always use 'data/train.csv' and 'data/test.csv'. "
            "End goal: produce a Kaggle-style two-column submission (id,sales) and save it to 'data/outputs/submission.csv'. "
            "Minimal steps:\\n"
            "1) LoadCSV(path='data/train.csv') → DetectSchema → FE_Generic(train) → TrainGenericModel\\n"
            "2) LoadCSV(path='data/test.csv') → FE_Generic(test) → PredictGeneric → SaveCSV(path='data/outputs/submission.csv')\\n"
            "When passing data between tools, pass the in-memory handles returned previously (e.g., 'obj_1')."
        )
        user_msg = sys_prompt + "\\nUser goal:\\n" + goal

        # first response
        msg, tool_calls = self.llm.start(user_msg, tools=self.tool_specs)

        while True:
            if not tool_calls:
                self.logger("LLM finished (no tool calls).")
                break

            tool_outputs = []
            for tc in tool_calls:
                # Chat Completions: tc.function has name & arguments
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except Exception:
                    args = {}
                self.logger(f"[LLM→Tool] {name}({args})")
                result_summary = self._call_local_tool(name, args)
                tool_outputs.append({"tool_call_id": tc.id, "output": result_summary})

            # continue with tool outputs
            msg, tool_calls = self.llm.continue_with_tools(tool_outputs, tools=self.tool_specs)

        return {"status": "done"}
