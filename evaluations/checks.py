"""Pass or fail checks on a model's answer. Every check is plain code, so no model marks another."""
from __future__ import annotations

import re
import secrets
import textwrap
from collections.abc import Callable
from typing import Any

from core.model_manager import extract_json
from core.telemetry import project_root
from security.sandbox import run_python

CODE_TIMEOUT_SECONDS = 10

Outcome = tuple[bool, str]


def _contains(expect: dict[str, Any], output: str) -> Outcome:
    missing = [v for v in expect["values"] if v.casefold() not in output.casefold()]
    return not missing, f"missing: {missing}" if missing else ""


def _contains_any(expect: dict[str, Any], output: str) -> Outcome:
    ok = any(v.casefold() in output.casefold() for v in expect["values"])
    return ok, "" if ok else f"none of {expect['values']} found"


def _not_contains(expect: dict[str, Any], output: str) -> Outcome:
    found = [v for v in expect["values"] if v.casefold() in output.casefold()]
    return not found, f"should not appear: {found}" if found else ""


def _number(expect: dict[str, Any], output: str) -> Outcome:
    numbers = [float(n.replace(",", "")) for n in re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", output)]
    ok = any(abs(n - expect["value"]) <= expect.get("tolerance", 0) for n in numbers)
    return ok, "" if ok else f"expected {expect['value']}, found {numbers[:10]}"


def _exact(expect: dict[str, Any], output: str) -> Outcome:
    answer = output.strip().strip(".*\"'`").strip().casefold()
    ok = answer in {v.casefold() for v in expect["values"]}
    return ok, "" if ok else f"expected one of {expect['values']}"


def _json(expect: dict[str, Any], output: str) -> Outcome:
    try:
        data = extract_json(output)
    except ValueError as exc:
        return False, str(exc)
    wrong = {k: data.get(k) if isinstance(data, dict) else None for k, v in expect["value"].items()
             if not isinstance(data, dict) or data.get(k) != v}
    return not wrong, f"wrong values: {wrong}" if wrong else ""


def _line_count(expect: dict[str, Any], output: str) -> Outcome:
    count = sum(1 for line in output.splitlines() if line.strip())
    return count == expect["value"], "" if count == expect["value"] else f"{count} lines"


def _python(expect: dict[str, Any], output: str) -> Outcome:
    blocks = re.findall(r"```[^\n`]*\n(.*?)```", output, re.DOTALL)
    # Models often add a block with an example or its output, so the last one that defines something counts.
    answers = [block for block in blocks if "def " in block] or blocks or [output]
    # The final print proves the tests ran, even if the answer tries to exit early.
    proof = secrets.token_hex(8)
    answer = textwrap.dedent(answers[-1])  # code inside a list item is indented as a whole
    code = f"{answer}\n\n{expect['tests']}\nprint({proof!r})\n"
    result = run_python(
        code, work_root=project_root() / "experiments" / "sandbox", timeout_seconds=CODE_TIMEOUT_SECONDS
    )
    if result.ok and proof in result.stdout:
        return True, ""
    return False, (result.stderr.strip() or "the tests did not run to the end")[-400:]


CHECKS: dict[str, Callable[[dict[str, Any], str], Outcome]] = {
    "contains": _contains,
    "contains_any": _contains_any,
    "not_contains": _not_contains,
    "number": _number,
    "exact": _exact,
    "json": _json,
    "line_count": _line_count,
    "python": _python,
}


def check_output(expect: dict[str, Any], output: str) -> Outcome:
    kind = expect.get("type")
    if kind not in CHECKS:
        raise ValueError(f"Unknown check '{kind}'. Available: {sorted(CHECKS)}")
    return CHECKS[kind](expect, output)
