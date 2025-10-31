# backend/agents/cag_agent.py
from typing import Any, Dict, Optional
from planner_cag import PlannerCAG
from backend.runtime.cag_runtime import CAGRuntime
from executor_tools import TOOL_REGISTRY

class CAGAgent:
    def __init__(self, logger=print):
        self.planner = PlannerCAG(use_llm=False)
        self.runtime = CAGRuntime(TOOL_REGISTRY, logger=logger, max_retries=0)
        logger("✅ CAGAgent 初始化完成")

    def run(self, problem_description: str) -> Dict[str, Any]:
        plan = self.planner.plan(problem_description)
        return self.runtime.run(plan)
