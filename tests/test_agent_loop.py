import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from core import cli
from core.executor import (
    UNTRUSTED_RESULT_NOTE,
    AgentEngine,
    ExecutionBudget,
    ExecutionEngine,
    ToolDefinition,
    ToolDispatcher,
    create_builtin_dispatcher,
    safe_eval_math,
)
from core.model_manager import InferenceResult, ModelManager
from core.model_router import ComplexityAnalysis, ModelRouter, RoutedResponse, RoutingDecision
from core.planner import PlanStep
from core.telemetry import MetricsStore
from tests.fakes import reply


def _routed_msg(content: str = "", tool_calls: list | None = None, model: str = "qwen3.6:35b") -> RoutedResponse:
    calls = tool_calls or []
    raw_msg = {"role": "assistant", "content": content}
    if calls:
        raw_msg["tool_calls"] = calls
    dec = RoutingDecision(
        tier="main",
        configured_model=model,
        selected_model=model,
        fallback_used=False,
        complexity=ComplexityAnalysis(score=0.75, prompt_chars=80),
        context=32768,
        max_tokens=2048,
        temperature=0.1,
        think=False,
    )
    res = InferenceResult(model=model, content=content, tool_calls=calls, raw_message=raw_msg, wall_seconds=0.05)
    return RoutedResponse(decision=dec, result=res)


def _plan(*titles: str) -> RoutedResponse:
    steps = [{"id": f"step-{i}", "title": t, "instruction": "do it", "expected_output": "x"} for i, t in enumerate(titles, 1)]
    return reply(json.dumps({"summary": "s", "steps": steps}))


class AgentLoopTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.router = ModelRouter(
            manager=ModelManager(base_url="http://127.0.0.1:11434"),
            metrics=MetricsStore(db_path=self.root / "metrics.db"),
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_safe_eval_math_and_injection_defense(self):
        self.assertEqual(safe_eval_math("mean([10, 20, 30])"), 20.0)
        self.assertEqual(safe_eval_math("sqrt(144) + 64 - 22.0"), 54.0)
        for unsafe in (
            "__import__('os').system('echo pwn')",
            "open('/etc/passwd').read()",
            "2 ** 999999",
            "().__class__.__base__",
        ):
            with self.assertRaises(ValueError):
                safe_eval_math(unsafe)

    def test_tool_dispatcher_permission_hook_and_validation(self):
        dispatcher = create_builtin_dispatcher(
            permission_hook=lambda name, _args: (False, "blocked by policy") if name == "system_snapshot" else (True, "ok")
        )
        ok_trace = dispatcher.invoke("safe_math", {"expression": "10 + 5"})
        self.assertTrue(ok_trace.ok)
        self.assertEqual(ok_trace.output["result"], 15.0)

        denied = dispatcher.invoke("system_snapshot", {})
        self.assertFalse(denied.ok)
        self.assertIn("Permission denied", denied.error)

        missing_arg = dispatcher.invoke("safe_math", {})
        self.assertFalse(missing_arg.ok)
        self.assertIn("Missing required argument", missing_arg.error)

    def test_execution_engine_multi_round_tool_calling(self):
        dispatcher = create_builtin_dispatcher()
        executor = ExecutionEngine(self.router, dispatcher=dispatcher)
        step = PlanStep(
            id="step-1",
            title="Compute average",
            instruction="Use safe_math to compute mean([12, 24, 36]).",
            expected_output="Exact mean",
            suggested_tools=["safe_math"],
        )
        responses = [
            _routed_msg(tool_calls=[{"function": {"name": "safe_math", "arguments": {"expression": "mean([12, 24, 36])"}}}]),
            _routed_msg(content="The exact mean is 24.0."),
        ]
        with patch.object(self.router, "complete", side_effect=responses):
            res = executor.execute_step(step, goal="Compute mean")

        self.assertEqual(res.status, "completed")
        self.assertEqual(res.rounds, 2)
        self.assertEqual(len(res.tool_traces), 1)
        self.assertTrue(res.tool_traces[0].ok)
        self.assertEqual(res.tool_traces[0].output["result"], 24.0)
        self.assertIn("24.0", res.output)

    def test_execution_engine_aborts_repeated_identical_failing_tool(self):
        dispatcher = ToolDispatcher()
        dispatcher.register(
            ToolDefinition(
                name="flaky",
                description="Always fails",
                parameters={"type": "object", "properties": {}},
                handler=lambda _a: (_ for _ in ()).throw(RuntimeError("permanent failure")),
            )
        )
        executor = ExecutionEngine(self.router, dispatcher=dispatcher, budget=ExecutionBudget(max_rounds_per_step=5))
        step = PlanStep(id="step-1", title="Test", instruction="Call flaky", expected_output="Done")
        repeat_call = _routed_msg(tool_calls=[{"function": {"name": "flaky", "arguments": {}}}])
        with patch.object(self.router, "complete", side_effect=[repeat_call, repeat_call, repeat_call]):
            res = executor.execute_step(step, goal="Test failure loop")

        self.assertEqual(res.status, "failed")
        self.assertEqual(res.rounds, 2)
        self.assertIn("repeated failing tool call", res.error)

    def test_full_agent_engine_plan_execute_verify_with_retry_and_trace(self):
        plan_json = json.dumps(
            {
                "summary": "Compute memory headroom accurately.",
                "steps": [
                    {
                        "id": "step-1",
                        "title": "Calculate remaining RAM",
                        "instruction": "Compute 64 - 29.2 using safe_math",
                        "expected_output": "34.8 GB",
                        "suggested_tools": ["safe_math"],
                        "depends_on": [],
                        "verification_hint": "Must match tool output 34.8",
                    }
                ],
            }
        )
        # Sequence:
        # 1. Planner -> plan_json
        # 2. Attempt 1 execute -> wrong guess without tool
        # 3. Attempt 1 verifier -> needs_revision
        # 4. Attempt 2 execute round 1 -> calls safe_math("64 - 29.2")
        # 5. Attempt 2 execute round 2 -> grounded answer "34.8 GB remaining."
        # 6. Attempt 2 verifier -> accepted!
        sequence = [
            _routed_msg(content=plan_json),
            _routed_msg(content="Roughly 30 GB remaining."),
            _routed_msg(
                content=json.dumps(
                    {
                        "passed": False,
                        "score": 0.2,
                        "issues": ["Did not call safe_math; arithmetic is wrong."],
                        "feedback": "Call safe_math for 64 - 29.2 and report the exact result.",
                    }
                )
            ),
            _routed_msg(tool_calls=[{"function": {"name": "safe_math", "arguments": {"expression": "64 - 29.2"}}}]),
            _routed_msg(content="There are 34.8 GB of unified memory remaining."),
            _routed_msg(content=json.dumps({"passed": True, "score": 0.98, "issues": [], "feedback": "Exact match."})),
        ]

        with patch.dict("os.environ", {"PERSONAL_AI_ROOT": str(self.root)}):
            with patch.object(self.router, "complete", side_effect=sequence):
                engine = AgentEngine(router=self.router)
                report = engine.run(
                    "Calculate remaining unified memory after loading 29.2 GB of models on 64 GB RAM",
                    max_step_retries=1,
                    use_llm_verify=True,
                    save_trace=True,
                )

        self.assertEqual(report.status, "completed")
        self.assertEqual(report.step_records[0].attempts, 2)
        self.assertTrue(report.final_verification.passed)
        self.assertIn("34.8", report.final_answer)
        self.assertIsNotNone(report.trace_path)
        self.assertTrue(Path(report.trace_path).is_file())
        saved = json.loads(Path(report.trace_path).read_text(encoding="utf-8"))
        self.assertEqual(saved["status"], "completed")

    def _run_engine(self, replies, *, memory=None, max_step_retries=0, **options):
        with patch.dict("os.environ", {"PERSONAL_AI_ROOT": str(self.root)}):
            with patch.object(self.router, "complete", side_effect=replies):
                engine = AgentEngine(router=self.router, memory=memory)
                return engine.run("Do it", max_step_retries=max_step_retries, **options)

    def test_a_failed_run_says_why_and_keeps_the_rejected_text(self):
        rejected = json.dumps({"passed": False, "score": 0.1, "issues": [], "feedback": "It was not\nsaved."})
        report = self._run_engine([_plan("Write it"), reply("My sentence."), reply(rejected)])
        self.assertEqual(report.status, "failed")
        self.assertIn("**Write it:** It was not saved.", report.final_answer)
        self.assertIn("My sentence.", report.final_answer)

    def test_a_partly_finished_run_names_what_is_missing(self):
        replies = [_plan("First", "Second"), reply("one"), reply(""), reply("Only one.")]
        report = self._run_engine(replies, use_llm_verify=False)
        self.assertEqual(report.status, "partial")
        self.assertTrue(report.final_answer.startswith("Only one."))
        self.assertIn("**Second:**", report.final_answer)
        self.assertNotIn("**First:**", report.final_answer)

    def test_work_is_kept_when_the_check_cannot_run(self):
        report = self._run_engine([_plan("Write it"), reply("My sentence."), RuntimeError("model gone")])
        self.assertEqual((report.status, report.step_records[0].attempts), ("failed", 1))
        self.assertIn("My sentence.", report.final_answer)
        self.assertIn("model gone", report.final_answer)
        self.assertTrue(Path(report.trace_path).is_file())

    def test_a_check_that_cannot_run_does_not_repeat_the_step(self):
        report = self._run_engine([_plan("Send"), reply("sent"), RuntimeError("gone")], max_step_retries=3)
        self.assertEqual(report.step_records[0].attempts, 1)

    def test_a_draft_is_kept_when_the_second_try_gives_nothing(self):
        rejected = json.dumps({"passed": False, "feedback": "Too short."})
        for second in (RuntimeError("model gone"), reply("")):
            with self.subTest(second=second):
                report = self._run_engine([_plan("Write it"), reply("My draft."), reply(rejected), second], max_step_retries=1)
                self.assertEqual((report.status, report.step_records[0].attempts), ("failed", 2))
                for text in ("My draft.", "Too short."):
                    self.assertIn(text, report.final_answer)

    def test_step_results_are_kept_when_they_cannot_be_combined(self):
        for summary, reason in ((RuntimeError("model gone"), "model gone"), (reply(" "), "empty")):
            with self.subTest(reason=reason):
                replies = [_plan("First", "Second"), reply("one"), reply("two"), summary]
                report = self._run_engine(replies, use_llm_verify=False)
                self.assertEqual(report.status, "partial")
                for text in ("one", "two", reason):
                    self.assertIn(text, report.final_answer)

    def test_a_rejected_whole_answer_says_why(self):
        rejected = json.dumps({"passed": False, "feedback": "The total is missing."})
        good = json.dumps({"passed": True, "feedback": "OK"})
        replies = [_plan("First", "Second"), reply("one"), reply(good), reply("two"), reply(good), reply("Both."), reply(rejected)]
        report = self._run_engine(replies)
        self.assertEqual(report.status, "partial")
        self.assertTrue(report.final_answer.startswith("Both."))
        self.assertIn("The total is missing.", report.final_answer)

    def test_memory_problems_are_reported_and_do_not_stop_the_run(self):
        def broken(*_args, **_kwargs):
            raise RuntimeError("database is locked")

        memory = SimpleNamespace(build_context_for_goal=broken, episodic=SimpleNamespace(record_episode=broken))
        with redirect_stderr(io.StringIO()) as shown:
            report = self._run_engine([_plan("Say hi"), reply("hi")], memory=memory, use_llm_verify=False)
        self.assertEqual((report.status, report.final_answer), ("completed", "hi"))
        self.assertEqual(shown.getvalue().count("database is locked"), 2)

    def test_cli_tools_command(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["tools"])
        self.assertEqual(rc, 0)
        names = {t["name"] for t in json.loads(buf.getvalue())}
        self.assertEqual(names, {"safe_math", "current_time", "system_snapshot"})


class StepPromptTest(unittest.TestCase):
    def messages_for(self, **step):
        seen = []

        def complete(request, **_options):
            seen.append(json.loads(json.dumps(request.messages)))
            return reply(tool="current_time") if len(seen) == 1 else reply("done")

        engine = ExecutionEngine(SimpleNamespace(complete=complete))
        engine.execute_step(PlanStep(id="s", title="t", instruction="i", expected_output="o", **step), goal="g")
        return seen

    def test_tools_are_never_described_as_unnecessary(self):
        self.assertNotIn("Suggested", self.messages_for()[0][1]["content"])
        self.assertIn("safe_math", self.messages_for(suggested_tools=["safe_math"])[0][1]["content"])

    def test_tool_results_are_marked_as_data(self):
        result = self.messages_for()[1][-1]
        self.assertEqual(result["role"], "tool")
        self.assertIn(UNTRUSTED_RESULT_NOTE, result["content"])


if __name__ == "__main__":
    unittest.main()
