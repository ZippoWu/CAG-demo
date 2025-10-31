
# backend/llm_openai.py  — Chat Completions (function calling) implementation
from __future__ import annotations
import os
from typing import Any, Dict, List, Optional
from openai import OpenAI

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

class LLMClient:
    """
    Lightweight wrapper over Chat Completions function-calling.
    Workflow:
      - start(prompt, tools) -> returns (assistant_message, tool_calls)
      - continue_with_tools(tool_outputs) -> returns (assistant_message, tool_calls)
    Internal message history is tracked in self.messages.
    """
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.model = model or DEFAULT_MODEL
        self.messages: List[Dict[str, Any]] = []

    def start(self, prompt: str, tools: Optional[List[Dict[str, Any]]] = None):
        self.messages = [
            {"role": "system", "content": "You are a careful planner that uses tools to complete data tasks."},
            {"role": "user", "content": prompt},
        ]
        kwargs: Dict[str, Any] = {"model": self.model, "messages": self.messages}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        resp = self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        self.messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": msg.tool_calls})
        return msg, (msg.tool_calls or [])

    def continue_with_tools(self, tool_outputs: List[Dict[str, str]], tools: Optional[List[Dict[str, Any]]] = None):
        # Append tool results as tool messages
        for out in tool_outputs:
            self.messages.append({
                "role": "tool",
                "tool_call_id": out["tool_call_id"],
                "content": out["output"],
            })
        kwargs: Dict[str, Any] = {"model": self.model, "messages": self.messages}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        resp = self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        self.messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": msg.tool_calls})
        return msg, (msg.tool_calls or [])
