# backend/runtime/cag_runtime.py
from typing import Any, Dict, Callable
import traceback

class CAGRuntime:
    def __init__(self, tool_registry: Dict[str, Callable], logger=print, max_retries:int=0):
        self.tools = tool_registry
        self.log = logger
        self.max_retries = max_retries

    def _resolve(self, obj, ctx):
        if isinstance(obj, dict):
            return {k: self._resolve(v, ctx) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._resolve(v, ctx) for v in obj]
        if isinstance(obj, str) and obj.startswith("#"):
            return self._fetch_ref(obj[1:], ctx)
        return obj

    def _fetch_ref(self, ref: str, ctx: Dict[str, Any]):
        parts = ref.split(".")
        cur = ctx.get(parts[0])
        for p in parts[1:]:
            if p.isdigit() and isinstance(cur, (list, tuple)):
                cur = cur[int(p)]
            elif p == "shape" and hasattr(cur, "shape"):
                cur = cur.shape
            elif isinstance(cur, dict):
                cur = cur.get(p)
            else:
                cur = getattr(cur, p, None)
        return cur

    def _run_once(self, plan: Dict[str, Any]) -> Dict[str, Any]:
        ctx: Dict[str, Any] = {}
        for step in plan.get("steps", []):
            sid, tool = step["id"], step["tool"]
            fn = self.tools.get(tool)
            if fn is None: raise KeyError(f"Tool not found: {tool}")
            args = self._resolve(step.get("args", {}), ctx)
            self.log(f"[CAG] {sid} → {tool}({args})")
            try:
                out = fn(**args) if isinstance(args, dict) else fn(args)
            except Exception as e:
                self.log(f"[CAG][ERROR] step={sid} tool={tool} error={e}\n{traceback.format_exc()}")
                raise
            ctx[sid] = out

        expect = plan.get("expect", {}) or {}
        result = {
            "artifacts": expect.get("artifacts", []),
            "metrics": self._resolve(expect.get("metrics"), ctx),
            "report": self._resolve(expect.get("report"), ctx),
            "context": ctx,
        }
        return result

    def run(self, plan: Dict[str, Any]) -> Dict[str, Any]:
        # no complex retry by default; can extend if needed
        return self._run_once(plan)
