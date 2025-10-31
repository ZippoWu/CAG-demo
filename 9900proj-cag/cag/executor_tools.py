# executor_tools.py (CAG-only, self-contained)
from typing import Dict, Callable
from backend.runtime.cag_runtime import CAGRuntime
# import tool implementations
from tools.basic_tools import (
    LoadCSV, SaveCSV, Join, DetectSchema, FE_Generic,
    SplitTime, TrainMedianBaseline, Forecast, Summarize
)

TOOL_REGISTRY: Dict[str, Callable] = {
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

def build_runtime(kind: str = "cag", logger=print):
    # Only CAG provided now
    return CAGRuntime(TOOL_REGISTRY, logger=logger)
