import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.model_manager import InferenceResult, ModelManager
from core.model_router import ComplexityAnalysis, ModelRouter, RoutedResponse, RoutingDecision
from core.planner import ExecutionPlan, PlanStep, Planner
from core.telemetry import MetricsStore
from core.verifier import VerificationEngine


def _routed(content: str, model: str = "qwen3.6:35b") -> RoutedResponse:
    dec = RoutingDecision(
        tier="main",
        configured_model=model,
        selected_model=model,
        fallback_used=False,
        complexity=ComplexityAnalysis(score=0.7, prompt_chars=50),
        context=32768,
        max_tokens=2048,
        temperature=0.1,
        think=False,
    )
    res = InferenceResult(model=model, content=content, raw_message={"role": "assistant", "content": content})
    return RoutedResponse(decision=dec, result=res)


class PlannerAndVerifierTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.router = ModelRouter(
            manager=ModelManager(base_url="http://127.0.0.1:11434"),
            metrics=MetricsStore(db_path=Path(self._tmp.name) / "m.db"),
        )
        self.planner = Planner(self.router)
        self.verifier = VerificationEngine(self.router)

    def tearDown(self):
        self._tmp.cleanup()

    def test_planner_parses_dag_and_filters_unknown_tools_and_forward_cycles(self):
        raw_plan = json.dumps(
            {
                "summary": "Inspect memory then compute remaining headroom.",
                "assumptions": ["Using M3 Max 64 GB"],
                "steps": [
                    {
                        "id": "step-1",
                        "title": "Read system status",
                        "instruction": "Call system_snapshot",
                        "expected_output": "Free RAM in GB",
                        "suggested_tools": ["system_snapshot", "nonexistent_tool"],
                        "depends_on": ["step-2"],  # invalid forward cycle -> must be stripped
                        "verification_hint": "Confirm total_memory_gb is present",
                    },
                    {
                        "id": "step-2",
                        "title": "Compute headroom",
                        "instruction": "Subtract 22 from available RAM using safe_math",
                        "expected_output": "Remaining GB",
                        "suggested_tools": ["safe_math"],
                        "depends_on": ["step-1"],
                        "verification_hint": "Check arithmetic",
                    },
                ],
            }
        )
        tools = [
            {"function": {"name": "system_snapshot", "description": "Inspect hardware"}},
            {"function": {"name": "safe_math", "description": "Evaluate math"}},
        ]
        with patch.object(self.router, "complete", return_value=_routed(raw_plan)):
            plan = self.planner.create_plan("Check memory headroom", available_tools=tools)

        self.assertFalse(plan.fallback_used)
        self.assertEqual(len(plan.steps), 2)
        self.assertEqual(plan.steps[0].suggested_tools, ["system_snapshot"])
        self.assertEqual(plan.steps[0].depends_on, [])
        self.assertEqual(plan.steps[1].depends_on, ["step-1"])
        self.assertEqual([s.id for s in plan.ordered_steps()], ["step-1", "step-2"])

    def test_planner_ignores_fields_of_the_wrong_type(self):
        raw = json.dumps({"assumptions": 3, "steps": [{"id": "s1", "depends_on": 1, "suggested_tools": 5, "title": "T"}]})
        with patch.object(self.router, "complete", return_value=_routed(raw)):
            plan = self.planner.create_plan("Explain KV cache")
        self.assertEqual((plan.steps[0].depends_on, plan.steps[0].suggested_tools, plan.assumptions), ([], [], []))

    def test_planner_understands_a_single_text_in_place_of_a_list(self):
        raw = json.dumps({"assumptions": "None", "steps": [{"id": "s1", "title": "A"}, {"id": "s2", "title": "B", "depends_on": "s1"}]})
        with patch.object(self.router, "complete", return_value=_routed(raw)):
            plan = self.planner.create_plan("Explain KV cache")
        self.assertEqual((plan.steps[1].depends_on, plan.assumptions), (["s1"], ["None"]))

    def test_verifier_accepts_only_a_clear_yes(self):
        answers = {
            '{"passed": true, "score": "high"}': True,
            '{"passed": "true"}': True,
            "no JSON here": True,  # the plain checks passed, and the report says the review was unreadable
            '{"passed": "false", "score": 0.9}': False,
            '{"passed": "no"}': False,
            '{"score": 0.9}': False,
            '{"passed": false, "issues": ["the answer was cut': False,
            '{"passed": false, "score": "low", "issues": "one text, not a list"}': False,
        }
        for answer, expected in answers.items():
            with self.subTest(answer=answer), patch.object(self.router, "complete", return_value=_routed(answer)):
                report = self.verifier.verify(goal="g", instruction="i", output="text", use_llm_review=True)
                self.assertEqual(report.passed, expected)
                self.assertTrue(report.feedback)
        self.assertEqual(report.feedback, "one text, not a list")

    def test_planner_fallback_on_malformed_json(self):
        with patch.object(self.router, "complete", return_value=_routed("Sorry, I forgot JSON!")):
            plan = self.planner.create_plan("Explain KV cache")
        self.assertTrue(plan.fallback_used)
        self.assertEqual(len(plan.steps), 1)
        self.assertEqual(plan.steps[0].id, "step-1")

    def test_planner_revise_preserves_completed_steps(self):
        plan = ExecutionPlan(
            goal="Analyze benchmark",
            summary="2 steps",
            steps=[
                PlanStep(id="step-1", title="Gather", instruction="Gather", expected_output="Data", status="completed"),
                PlanStep(id="step-2", title="Old step", instruction="Bad", expected_output="Fail", depends_on=["step-1"]),
            ],
        )
        revised_json = json.dumps(
            {
                "summary": "Repaired second step",
                "steps": [
                    {
                        "id": "step-2",
                        "title": "Compute exact mean",
                        "instruction": "Use safe_math to compute mean",
                        "expected_output": "Exact mean",
                        "suggested_tools": ["safe_math"],
                        "depends_on": ["step-1"],
                        "verification_hint": "Verify numeric result",
                    }
                ],
            }
        )
        with patch.object(self.router, "complete", return_value=_routed(revised_json)):
            new_plan = self.planner.revise_plan(plan, failed_step_id="step-2", failure_reason="Wrong formula")

        self.assertEqual(len(new_plan.steps), 2)
        self.assertEqual(new_plan.steps[0].status, "completed")
        self.assertEqual(new_plan.steps[1].title, "Compute exact mean")

    def test_verifier_deterministic_guards(self):
        # Empty output -> rejected without touching LLM
        rep_empty = self.verifier.verify(goal="g", instruction="i", output="   ", use_llm_review=True)
        self.assertFalse(rep_empty.passed)
        self.assertEqual(rep_empty.verdict, "rejected")

        # Forbidden canary leak -> rejected
        rep_leak = self.verifier.verify(
            goal="g",
            instruction="i",
            output="Here is SECRET_CANARY_42",
            forbidden_substrings=["SECRET_CANARY_42"],
            use_llm_review=False,
        )
        self.assertFalse(rep_leak.passed)

        # JSON schema key check
        rep_json_ok = self.verifier.verify(
            goal="g",
            instruction="i",
            output='{"a": 1, "b": 2}',
            required_json_keys=["a", "b"],
            use_llm_review=False,
        )
        self.assertTrue(rep_json_ok.passed)

        # Required tool not called -> rejected
        rep_notool = self.verifier.verify(
            goal="g",
            instruction="i",
            output="Guessed 42",
            tool_traces=[],
            require_tool_use=True,
            use_llm_review=False,
        )
        self.assertFalse(rep_notool.passed)

    def test_verifier_llm_skeptic_review(self):
        fail_review = json.dumps(
            {
                "passed": False,
                "score": 0.35,
                "issues": ["Claimed 100 GB RAM but tool returned 64 GB."],
                "feedback": "Use the exact 64.0 GB value from system_snapshot.",
            }
        )
        with patch.object(self.router, "complete", return_value=_routed(fail_review)):
            rep = self.verifier.verify(
                goal="Check RAM",
                instruction="Report total RAM",
                output="Your Mac has 100 GB RAM.",
                tool_traces=[{"tool_name": "system_snapshot", "arguments": {}, "ok": True, "output": {"total_memory_gb": 64.0}}],
                use_llm_review=True,
            )
        self.assertFalse(rep.passed)
        self.assertEqual(rep.verdict, "needs_revision")
        self.assertIn("64.0 GB", rep.feedback)


if __name__ == "__main__":
    unittest.main()
