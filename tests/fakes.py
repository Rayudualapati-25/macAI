"""Stand-ins for the model and the tool servers, shared by the tests."""
from __future__ import annotations

from agents import AGENTS
from core.executor import ToolDefinition
from core.model_manager import InferenceResult
from core.model_router import ComplexityAnalysis, RoutedResponse, RoutingDecision


def reply(content="", tool=None, arguments=None, model="test-model", seconds=0.5):
    calls = [{"function": {"name": tool, "arguments": arguments or {}}}] if tool else []
    decision = RoutingDecision(
        tier="main", configured_model=model, selected_model=model, fallback_used=False,
        complexity=ComplexityAnalysis(score=0.5, prompt_chars=1), context=1, max_tokens=1, temperature=0.0, think=False,
    )
    message = {"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})}
    return RoutedResponse(
        decision,
        InferenceResult(
            model=model, content=content, tool_calls=calls, raw_message=message, wall_seconds=seconds,
            decode_tokens_per_sec=20.0,
        ),
    )


class FakeBridge:
    opened: list = []
    closed: list = []

    def __init__(self, server_names, call_timeout):
        self.server_names = server_names

    def __enter__(self):
        FakeBridge.opened.append(tuple(self.server_names))
        return self

    def __exit__(self, *exc):
        FakeBridge.closed.append(tuple(self.server_names))

    def register_into(self, dispatcher):
        names = set().union(*(a.tools for a in AGENTS.values())) - {"safe_math", "current_time", "system_snapshot"}
        for name in names:
            dispatcher.register(ToolDefinition(
                name=name, description=name, parameters={"type": "object", "properties": {}},
                handler=lambda args, n=name: {"ran": n},
            ))
