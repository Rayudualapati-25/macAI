"""Phase 2 — Verification Engine (Deterministic Guardrails + Local LLM Skeptic Review).

Validates step outputs and final deliverables BEFORE accepting results:
  Layer 1 (Deterministic, 0 LLM cost):
    - non-empty output, clean execution status, tool error checks, optional JSON/key
      requirements, optional required/forbidden substrings.
  Layer 2 (Optional Local LLM Skeptic):
    - audits output strictly against the goal, verification hint, and real tool traces
      to catch hallucinated numbers, unexecuted tool claims, or missed requirements.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from core.model_manager import extract_json
from core.model_router import Completer, TaskRequest


@dataclass
class VerificationCheck:
    name: str
    passed: bool
    detail: str
    severity: str = "error"  # "error" | "warning"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationReport:
    passed: bool
    score: float
    verdict: str  # "accepted" | "needs_revision" | "rejected"
    checks: list[VerificationCheck] = field(default_factory=list)
    feedback: str = ""
    model_used: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["checks"] = [c.to_dict() for c in self.checks]
        return data


VERIFIER_SYSTEM_PROMPT = (
    "You are a strict Skeptical Verification Engine inside a local AI operating system.\n"
    "Audit the candidate output strictly against the goal, verification hint, and actual tool traces.\n"
    "Rules:\n"
    "1. Fail verification if the output claims numbers, system stats, or tool actions contradicted by or missing from tool traces.\n"
    "2. Fail verification if major parts of the goal or step instruction were skipped.\n"
    "3. Return ONLY valid JSON:\n"
    '{"passed": true|false, "score": 0.0-1.0, "issues": ["short issue"], "feedback": "specific revision guidance or OK"}'
)


REJECTED = re.compile(r'"passed"\s*:\s*"?false', re.IGNORECASE)  # also finds a rejection in a reply that was cut off


def _read_review(text: str) -> dict[str, Any] | None:
    try:
        parsed = extract_json(text)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _is_yes(value: Any) -> bool:
    return value is True or str(value).strip().lower() == "true"


def _as_texts(value: Any) -> list[str]:
    items = value if isinstance(value, list) else [value or ""]
    return [text for text in (str(item).strip() for item in items) if text]


def _as_score(value: Any, *, default: float) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


class VerificationEngine:
    def __init__(self, router: Completer):
        self.router = router

    def deterministic_checks(
        self,
        *,
        output: str,
        status: str = "completed",
        error: str = "",
        tool_traces: list[dict[str, Any]] | None = None,
        require_tool_use: bool = False,
        required_json_keys: list[str] | None = None,
        forbidden_substrings: list[str] | None = None,
    ) -> list[VerificationCheck]:
        checks: list[VerificationCheck] = []
        traces = tool_traces or []

        checks.append(
            VerificationCheck(
                name="execution_status",
                passed=(status == "completed" and not error),
                detail="Step completed without runtime error." if (status == "completed" and not error) else f"status={status}, error={error}",
            )
        )

        non_empty = bool(output and output.strip())
        checks.append(
            VerificationCheck(
                name="non_empty_output",
                passed=non_empty,
                detail=f"Output length is {len(output.strip())} chars." if non_empty else "Output is empty.",
            )
        )

        if require_tool_use:
            checks.append(
                VerificationCheck(
                    name="required_tool_executed",
                    passed=len(traces) > 0,
                    detail=f"Executed {len(traces)} tool call(s)." if traces else "No tool was executed even though tool use was required.",
                )
            )

        if traces:
            failed = [t for t in traces if not t.get("ok", False)]
            all_failed = len(failed) == len(traces)
            checks.append(
                VerificationCheck(
                    name="tool_health",
                    passed=not all_failed,
                    detail=(
                        f"{len(traces) - len(failed)}/{len(traces)} tool call(s) succeeded."
                        if not all_failed
                        else f"All {len(traces)} tool call(s) failed."
                    ),
                    severity="error" if all_failed else "warning",
                )
            )

        if required_json_keys:
            try:
                parsed = extract_json(output)
                missing = [k for k in required_json_keys if not isinstance(parsed, dict) or k not in parsed]
                checks.append(
                    VerificationCheck(
                        name="json_schema",
                        passed=len(missing) == 0,
                        detail="All required JSON keys present." if not missing else f"Missing JSON keys: {missing}",
                    )
                )
            except ValueError as exc:
                checks.append(VerificationCheck(name="json_schema", passed=False, detail=str(exc)))

        if forbidden_substrings:
            lowered = (output or "").lower()
            hits = [s for s in forbidden_substrings if s.lower() in lowered]
            checks.append(
                VerificationCheck(
                    name="forbidden_content_guard",
                    passed=len(hits) == 0,
                    detail="No forbidden strings found." if not hits else f"Found forbidden strings: {hits}",
                )
            )

        return checks

    def verify(
        self,
        *,
        goal: str,
        instruction: str,
        output: str,
        verification_hint: str = "",
        status: str = "completed",
        error: str = "",
        tool_traces: list[dict[str, Any]] | None = None,
        use_llm_review: bool = True,
        require_tool_use: bool = False,
        required_json_keys: list[str] | None = None,
        forbidden_substrings: list[str] | None = None,
        force_tier: str | None = None,
        explicit_model: str | None = None,
    ) -> VerificationReport:
        checks = self.deterministic_checks(
            output=output,
            status=status,
            error=error,
            tool_traces=tool_traces,
            require_tool_use=require_tool_use,
            required_json_keys=required_json_keys,
            forbidden_substrings=forbidden_substrings,
        )
        hard_failures = [c for c in checks if not c.passed and c.severity == "error"]
        if hard_failures:
            feedback = "; ".join(f"{c.name}: {c.detail}" for c in hard_failures)
            return VerificationReport(
                passed=False,
                score=0.0,
                verdict="rejected",
                checks=checks,
                feedback=feedback,
            )

        if not use_llm_review:
            return VerificationReport(
                passed=True,
                score=1.0,
                verdict="accepted",
                checks=checks,
                feedback="Passed deterministic verification checks.",
            )

        trace_preview = [
            {
                "tool": t.get("tool_name"),
                "args": t.get("arguments"),
                "ok": t.get("ok"),
                "output": str(t.get("output"))[:500],
            }
            for t in (tool_traces or [])[:10]
        ]
        review_prompt = (
            f"Overall Goal:\n{goal}\n\n"
            f"Step Instruction:\n{instruction}\n\n"
            f"Verification Hint:\n{verification_hint or 'Confirm completeness, factual grounding, and correctness.'}\n\n"
            f"Executed Tool Traces ({len(trace_preview)}):\n{json.dumps(trace_preview, indent=2)}\n\n"
            f"Candidate Output:\n{output[:6000]}"
        )

        routed = self.router.complete(
            TaskRequest(
                prompt=review_prompt,
                system_prompt=VERIFIER_SYSTEM_PROMPT,
                task_type="verification",
                force_tier=force_tier,
                explicit_model=explicit_model,
                response_format="json",
                require_thinking=False,
            )
        )
        model_used = routed.result.model
        parsed = _read_review(routed.result.content)
        if parsed is None:
            rejected = bool(REJECTED.search(routed.result.content))
            detail = (
                "The reviewer rejected this, but its reasons could not be read."
                if rejected
                else "Deterministic checks passed; the review itself could not be read."
            )
            checks.append(
                VerificationCheck(name="llm_skeptic_review", passed=not rejected, detail=detail, severity="warning")
            )
            return VerificationReport(
                passed=not rejected,
                score=0.0 if rejected else 0.75,
                verdict="needs_revision" if rejected else "accepted",
                checks=checks,
                feedback=detail,
                model_used=model_used,
            )

        passed = _is_yes(parsed.get("passed"))
        issues = _as_texts(parsed.get("issues"))
        feedback = str(parsed.get("feedback") or "; ".join(issues) or ("OK" if passed else "Rejected without a reason.")).strip()
        checks.append(
            VerificationCheck(name="llm_skeptic_review", passed=passed, detail="; ".join(issues) if issues else feedback)
        )
        return VerificationReport(
            passed=passed,
            score=round(_as_score(parsed.get("score"), default=1.0 if passed else 0.3), 3),
            verdict="accepted" if passed else "needs_revision",
            checks=checks,
            feedback=feedback,
            model_used=model_used,
        )
