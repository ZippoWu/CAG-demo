
# executor_tools.py — register tools, keep existing basic tools, add aux tools
from __future__ import annotations
from typing import Dict, Callable

# import existing basic tools from your project
from tools.basic_tools import (
    LoadCSV,
    SaveCSV,
    Join,
    DetectSchema,
    FE_Generic,
    TrainGenericModel,
    PredictGeneric,
)

# import our new aux tools
try:
    from tools.aux_tools import LoadAuxCSV, MergeAux, ListAuxCandidates
except Exception as e:
    # allow file not present yet; user may add later
    def _missing(*args, **kwargs):
        raise ImportError("tools.aux_tools not available. Please place tools/aux_tools.py")
    LoadAuxCSV = MergeAux = ListAuxCandidates = _missing

# unified TOOL_REGISTRY
TOOL_REGISTRY: Dict[str, Callable] = {
    "LoadCSV": LoadCSV,
    "SaveCSV": SaveCSV,
    "Join": Join,
    "DetectSchema": DetectSchema,
    "FE_Generic": FE_Generic,
    "TrainGenericModel": TrainGenericModel,
    "PredictGeneric": PredictGeneric,
    # aux
    "LoadAuxCSV": LoadAuxCSV,
    "MergeAux": MergeAux,
    "ListAuxCandidates": ListAuxCandidates,
}

def build_runtime(mode: str = "cag", logger=print):
    """
    Minimal runtime shim to call tools directly in Classic mode within Streamlit.
    For your existing planner-based runtime, keep using it; this function is here
    so importing executor_tools does not break.
    """
    class _RT:
        def run(self, plan):
            logger("[Runtime] plan execution is delegated elsewhere in this setup.")
            return {"ok": True}
    return _RT()
