"""Decides whether an agent may use a tool: allowed, ask a person first, or refused.

A tool that is missing from config/permissions.json is refused, so new tools start locked.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from core.telemetry import project_root
from security.approvals import ApprovalRequest, ApprovalStore

ALLOW, ASK = "allow", "ask"

Ask = Callable[[ApprovalRequest], bool]
OnEvent = Callable[[str, dict[str, Any]], None]
Hook = Callable[[str, dict[str, Any]], tuple[bool, str]]


def load_tool_levels(path: Path | None = None) -> dict[str, str]:
    path = path or (project_root() / "config" / "permissions.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"{path} is missing, so no tool can be used.") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object.")
    lists = {level: data.get(level, []) for level in (ALLOW, ASK)}
    for level, tools in lists.items():
        if not isinstance(tools, list) or not all(isinstance(t, str) and t for t in tools):
            raise ValueError(f"'{level}' in {path.name} must be a list of tool names.")
    both = sorted(set(lists[ALLOW]) & set(lists[ASK]))
    if both:
        raise ValueError(f"Listed under both 'allow' and 'ask' in {path.name}: {both}")
    return {tool: level for level, tools in lists.items() for tool in tools}


class PermissionEngine:
    """One engine per run. `ask` answers directly; otherwise `wait_seconds` waits for the dashboard or CLI."""

    def __init__(
        self,
        *,
        levels: Mapping[str, str] | None = None,
        store: ApprovalStore | None = None,
        ask: Ask | None = None,
        wait_seconds: float = 0.0,
        poll_seconds: float = 0.5,
        should_stop: Callable[[], bool] = lambda: False,
        on_event: OnEvent = lambda kind, data: None,
        run_id: str = "",
    ):
        self.levels = dict(levels) if levels is not None else load_tool_levels()
        self.store = store or ApprovalStore()
        self.ask = ask
        self.wait_seconds = wait_seconds
        self.poll_seconds = poll_seconds
        self.should_stop = should_stop
        self.on_event = on_event
        self.run_id = run_id

    def hook(self, agent: str, allowed_tools: frozenset[str] | None) -> Hook:
        return lambda tool, arguments: self.check(agent, allowed_tools, tool, arguments)

    def check(
        self, agent: str, allowed_tools: frozenset[str] | None, tool: str, arguments: dict[str, Any]
    ) -> tuple[bool, str]:
        """allowed_tools=None means the agent has no list of its own; the policy file still applies."""
        allowed, reason = self._decide(agent, allowed_tools, tool, arguments)
        self.store.log(
            agent=agent, tool=tool, arguments=arguments, allowed=allowed, reason=reason, run_id=self.run_id
        )
        self.on_event("tool", {"agent": agent, "tool": tool, "allowed": allowed, "reason": reason})
        return allowed, reason

    def _decide(
        self, agent: str, allowed_tools: frozenset[str] | None, tool: str, arguments: dict[str, Any]
    ) -> tuple[bool, str]:
        if allowed_tools is not None and tool not in allowed_tools:
            return False, f"The {agent} agent is not allowed to use '{tool}'."
        level = self.levels.get(tool)
        if level == ALLOW:
            return True, "allowed by policy"
        if level != ASK:
            return False, f"'{tool}' has no entry in config/permissions.json."
        return self._ask_person(agent, tool, arguments)

    def _ask_person(self, agent: str, tool: str, arguments: dict[str, Any]) -> tuple[bool, str]:
        if self.ask is None and self.wait_seconds <= 0:
            return False, f"'{tool}' needs a person's approval, and nobody is available to ask in this run."
        request = self.store.create(
            agent=agent, tool=tool, arguments=arguments, wait_seconds=self.wait_seconds, run_id=self.run_id
        )
        if self.ask is not None:
            status = self.store.record_answer(request.id, approved=self.ask(request)).status
        else:
            self.on_event("approval_needed", request.to_dict())
            status = self._wait(request)
        reasons = {"approved": "approved by you", "denied": f"You refused '{tool}'."}
        return status == "approved", reasons.get(status, f"No answer in time to the request to use '{tool}'.")

    def _wait(self, request: ApprovalRequest) -> str:
        deadline = time.monotonic() + self.wait_seconds
        while time.monotonic() < deadline and not self.should_stop():
            status = self.store.get(request.id).status
            if status != "pending":
                return status
            time.sleep(self.poll_seconds)
        return self.store.close(request.id).status
