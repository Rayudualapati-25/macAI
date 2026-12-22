"""Phase 2 — Goal Decomposition & Structured Step Planner (zero third-party frameworks).

Breaks complex objectives into a validated DAG of executable steps (`PlanStep`) with
expected outputs, suggested tools, dependencies, and verification hints.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from core.model_manager import extract_json
from core.model_router import Completer, TaskRequest


@dataclass
class PlanStep:
    id: str
    title: str
    instruction: str
    expected_output: str
    suggested_tools: list[str] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
    verification_hint: str = ""
    status: str = "pending"
    agent: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExecutionPlan:
    goal: str
    summary: str
    steps: list[PlanStep]
    assumptions: list[str] = field(default_factory=list)
    model_used: str = ""
    fallback_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["steps"] = [s.to_dict() for s in self.steps]
        return data

    def ordered_steps(self) -> list[PlanStep]:
        """Return steps in dependency-respecting topological order."""
        by_id = {s.id: s for s in self.steps}
        in_degree = {s.id: 0 for s in self.steps}
        dependents: dict[str, list[str]] = {s.id: [] for s in self.steps}

        for step in self.steps:
            for dep in step.depends_on:
                if dep in by_id and dep != step.id:
                    in_degree[step.id] += 1
                    dependents[dep].append(step.id)

        ready = [s.id for s in self.steps if in_degree[s.id] == 0]
        ordered: list[PlanStep] = []
        seen: set[str] = set()

        while ready:
            curr = ready.pop(0)
            if curr in seen:
                continue
            seen.add(curr)
            ordered.append(by_id[curr])
            for nxt in dependents[curr]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    ready.append(nxt)

        # Append any leftover steps if a model emitted a cycle
        for step in self.steps:
            if step.id not in seen:
                ordered.append(step)
        return ordered


PLANNER_SYSTEM_PROMPT = (
    "You are the Lead Planner inside a local Apple Silicon AI operating system.\n"
    "Decompose the user's goal into the minimum number of clear, concrete, verifiable steps.\n"
    "Rules:\n"
    "1. Return ONLY valid JSON matching the requested schema.\n"
    "2. Keep simple goals to 1-2 steps; reserve 3-6 steps for genuinely multi-stage work.\n"
    "3. Reference ONLY tools from the provided available_tools list (or leave suggested_tools empty).\n"
    "4. Every step must specify a concrete expected_output and verification_hint.\n"
    "5. Dependencies in depends_on must refer strictly to earlier step IDs (no cycles)."
)


def _as_list(value: Any) -> list[Any]:
    """Models sometimes write a single text where a list was asked for."""
    if isinstance(value, str):
        return [value]
    return value if isinstance(value, list) else []


class Planner:
    def __init__(self, router: Completer):
        self.router = router

    def create_plan(
        self,
        goal: str,
        *,
        available_tools: list[dict[str, Any]] | None = None,
        context_notes: str = "",
        max_steps: int = 6,
        force_tier: str | None = None,
        explicit_model: str | None = None,
    ) -> ExecutionPlan:
        if not goal or not goal.strip():
            raise ValueError("Goal must be a non-empty string.")
        max_steps = max(1, min(int(max_steps), 10))
        tool_summaries = self._summarize_tools(available_tools or [])

        user_prompt = (
            f"Goal:\n{goal.strip()}\n\n"
            f"Maximum steps: {max_steps}\n"
            f"Available tools: {json.dumps(tool_summaries)}\n"
        )
        if context_notes.strip():
            user_prompt += f"\nRelevant context:\n{context_notes.strip()[:3000]}\n"

        user_prompt += (
            "\nReturn ONLY a JSON object with this exact structure:\n"
            "{\n"
            '  "summary": "one-sentence plan overview",\n'
            '  "assumptions": ["short assumption"],\n'
            '  "steps": [\n'
            "    {\n"
            '      "id": "step-1",\n'
            '      "title": "short imperative title",\n'
            '      "instruction": "exact action to perform",\n'
            '      "expected_output": "what concrete artifact or answer this step produces",\n'
            '      "suggested_tools": ["tool_name"],\n'
            '      "depends_on": [],\n'
            '      "verification_hint": "how to check this step succeeded"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        routed = self.router.complete(
            TaskRequest(
                prompt=user_prompt,
                system_prompt=PLANNER_SYSTEM_PROMPT,
                task_type="planning",
                force_tier=force_tier,
                explicit_model=explicit_model,
                response_format="json",
                require_thinking=False,
            )
        )
        valid_tool_names = {t["name"] for t in tool_summaries}
        return self._parse_plan(
            goal=goal.strip(),
            raw_text=routed.result.content,
            model_used=routed.result.model,
            valid_tool_names=valid_tool_names,
            max_steps=max_steps,
        )

    def revise_plan(
        self,
        plan: ExecutionPlan,
        *,
        failed_step_id: str,
        failure_reason: str,
        available_tools: list[dict[str, Any]] | None = None,
        force_tier: str | None = None,
        explicit_model: str | None = None,
    ) -> ExecutionPlan:
        """Ask the Planner to repair remaining steps after a failed step or verification miss."""
        completed = [s for s in plan.steps if s.status == "completed"]
        remaining = [s for s in plan.steps if s.status != "completed"]
        tool_summaries = self._summarize_tools(available_tools or [])

        prompt = (
            f"Original goal:\n{plan.goal}\n\n"
            f"Completed steps (do NOT repeat):\n{json.dumps([s.to_dict() for s in completed], indent=2)}\n\n"
            f"Failed step '{failed_step_id}': {failure_reason}\n\n"
            f"Previously remaining steps:\n{json.dumps([s.to_dict() for s in remaining], indent=2)}\n\n"
            f"Available tools: {json.dumps(tool_summaries)}\n\n"
            "Return ONLY valid JSON with keys 'summary', 'assumptions', and 'steps' containing ONLY the revised remaining steps."
        )
        routed = self.router.complete(
            TaskRequest(
                prompt=prompt,
                system_prompt=PLANNER_SYSTEM_PROMPT,
                task_type="planning",
                force_tier=force_tier,
                explicit_model=explicit_model,
                response_format="json",
                require_thinking=False,
            )
        )
        valid_tool_names = {t["name"] for t in tool_summaries}
        revised = self._parse_plan(
            goal=plan.goal,
            raw_text=routed.result.content,
            model_used=routed.result.model,
            valid_tool_names=valid_tool_names,
            max_steps=max(1, len(remaining) + 1),
        )
        # Preserve already completed steps ahead of revised steps
        existing_ids = {s.id for s in completed}
        reindexed: list[PlanStep] = []
        counter = len(completed) + 1
        id_map: dict[str, str] = {}
        for step in revised.steps:
            new_id = step.id if step.id not in existing_ids else f"step-{counter}"
            id_map[step.id] = new_id
            existing_ids.add(new_id)
            counter += 1
            reindexed.append(
                PlanStep(
                    id=new_id,
                    title=step.title,
                    instruction=step.instruction,
                    expected_output=step.expected_output,
                    suggested_tools=step.suggested_tools,
                    depends_on=[id_map.get(d, d) for d in step.depends_on if d in existing_ids and d != new_id],
                    verification_hint=step.verification_hint,
                    status="pending",
                )
            )
        return ExecutionPlan(
            goal=plan.goal,
            summary=revised.summary,
            steps=[*completed, *reindexed],
            assumptions=revised.assumptions or plan.assumptions,
            model_used=revised.model_used,
            fallback_used=revised.fallback_used,
        )

    @staticmethod
    def _summarize_tools(available_tools: list[dict[str, Any]]) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for item in available_tools:
            if "function" in item and isinstance(item["function"], dict):
                fn = item["function"]
                out.append({"name": str(fn.get("name", "")), "description": str(fn.get("description", ""))[:160]})
            elif "name" in item:
                out.append({"name": str(item["name"]), "description": str(item.get("description", ""))[:160]})
        return [t for t in out if t["name"]]

    @staticmethod
    def _parse_plan(
        *,
        goal: str,
        raw_text: str,
        model_used: str,
        valid_tool_names: set[str],
        max_steps: int,
    ) -> ExecutionPlan:
        try:
            parsed = extract_json(raw_text)
        except ValueError:
            return ExecutionPlan(
                goal=goal,
                summary="Single-step fallback plan (planner output was not valid JSON).",
                steps=[
                    PlanStep(
                        id="step-1",
                        title="Execute goal directly",
                        instruction=goal,
                        expected_output="Direct, verified answer fulfilling the goal.",
                        suggested_tools=sorted(valid_tool_names)[:3],
                        depends_on=[],
                        verification_hint="Check that all parts of the goal are accurately addressed.",
                    )
                ],
                assumptions=["Fell back to direct single-step execution."],
                model_used=model_used,
                fallback_used=True,
            )

        if not isinstance(parsed, dict) or not isinstance(parsed.get("steps"), list) or not parsed["steps"]:
            return ExecutionPlan(
                goal=goal,
                summary="Single-step fallback plan (empty steps list).",
                steps=[
                    PlanStep(
                        id="step-1",
                        title="Execute goal directly",
                        instruction=goal,
                        expected_output="Direct, verified answer fulfilling the goal.",
                        suggested_tools=[],
                        depends_on=[],
                        verification_hint="Confirm completeness and grounding.",
                    )
                ],
                assumptions=["Planner returned no structured steps."],
                model_used=model_used,
                fallback_used=True,
            )

        steps: list[PlanStep] = []
        seen_ids: set[str] = set()
        for idx, raw_step in enumerate(parsed["steps"][:max_steps], start=1):
            if not isinstance(raw_step, dict):
                continue
            sid = str(raw_step.get("id") or f"step-{idx}").strip() or f"step-{idx}"
            if sid in seen_ids:
                sid = f"step-{idx}"
            raw_tools = _as_list(raw_step.get("suggested_tools"))
            suggested = [
                str(t).strip()
                for t in raw_tools
                if isinstance(t, str) and (not valid_tool_names or t.strip() in valid_tool_names)
            ]
            raw_deps = _as_list(raw_step.get("depends_on"))
            # Only allow references to strictly earlier step IDs to guarantee an acyclic DAG
            deps = [str(d).strip() for d in raw_deps if isinstance(d, str) and d.strip() in seen_ids]
            seen_ids.add(sid)
            steps.append(
                PlanStep(
                    id=sid,
                    title=str(raw_step.get("title") or f"Step {idx}").strip()[:120],
                    instruction=str(raw_step.get("instruction") or goal).strip(),
                    expected_output=str(raw_step.get("expected_output") or "Completed step output").strip(),
                    suggested_tools=suggested,
                    depends_on=deps,
                    verification_hint=str(raw_step.get("verification_hint") or "Verify accuracy and grounding.").strip(),
                    agent=str(raw_step.get("agent") or "").strip(),
                )
            )

        if not steps:
            return ExecutionPlan(
                goal=goal,
                summary="Single-step fallback plan (no valid step objects).",
                steps=[
                    PlanStep(
                        id="step-1",
                        title="Execute goal directly",
                        instruction=goal,
                        expected_output="Direct answer fulfilling the goal.",
                    )
                ],
                model_used=model_used,
                fallback_used=True,
            )

        assumptions = [str(a).strip() for a in _as_list(parsed.get("assumptions")) if str(a).strip()][:6]
        return ExecutionPlan(
            goal=goal,
            summary=str(parsed.get("summary") or f"Plan with {len(steps)} step(s).").strip(),
            steps=steps,
            assumptions=assumptions,
            model_used=model_used,
            fallback_used=False,
        )
