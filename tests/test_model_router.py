import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.model_manager import InferenceResult, ModelManager
from core.model_router import ModelRouter, TaskRequest
from core.telemetry import HardwareSnapshot, MetricsStore

HEALTHY_HW = HardwareSnapshot(
    os="Darwin 27.2.1",
    chip="Apple M3 Max",
    total_memory_gb=64.0,
    estimated_available_memory_gb=32.0,
    disk_free_gib=200.0,
    disk_total_gib=926.0,
    memory_pressure_high=False,
)

PRESSURED_HW = HardwareSnapshot(
    os="Darwin 27.2.1",
    chip="Apple M3 Max",
    total_memory_gb=64.0,
    estimated_available_memory_gb=4.2,
    disk_free_gib=200.0,
    disk_total_gib=926.0,
    memory_pressure_high=True,
)

ALL_MODELS = ["qwen3.6:35b", "qwen3.5:9b", "qwen3-embedding:0.6b"]


class ModelRouterTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.metrics = MetricsStore(db_path=Path(self._tmp.name) / "metrics.db")
        self.manager = ModelManager(base_url="http://127.0.0.1:11434")
        self.router = ModelRouter(manager=self.manager, metrics=self.metrics)

    def tearDown(self):
        self._tmp.cleanup()

    def test_simple_prompt_routes_to_fast_9b(self):
        dec = self.router.route(
            TaskRequest(prompt="Classify this file name into a short tag: lecture_notes.pdf"),
            installed_models=ALL_MODELS,
            loaded_models=[],
            hardware=HEALTHY_HW,
        )
        self.assertEqual(dec.tier, "fast")
        self.assertEqual(dec.selected_model, "qwen3.5:9b")
        self.assertFalse(dec.fallback_used)
        self.assertLess(dec.complexity.score, 0.45)

    def test_complex_research_prompt_routes_to_main_35b(self):
        dec = self.router.route(
            TaskRequest(
                prompt=(
                    "Design a falsifiable ablation experiment to benchmark KV cache quantization "
                    "and synthesize the architectural trade-offs for our local MCP server pipeline."
                )
            ),
            installed_models=ALL_MODELS,
            loaded_models=[],
            hardware=HEALTHY_HW,
        )
        self.assertEqual(dec.tier, "main")
        self.assertEqual(dec.selected_model, "qwen3.6:35b")
        self.assertTrue(dec.think)
        self.assertGreaterEqual(dec.complexity.score, 0.45)

    def test_a_chat_model_never_replaces_a_missing_embedding_model(self):
        dec = self.router.route(
            TaskRequest(prompt="x", task_type="embed"), installed_models=["qwen3:14b"], loaded_models=[], hardware=HEALTHY_HW
        )
        self.assertEqual(dec.selected_model, "qwen3-embedding:0.6b")

    def test_embed_task_routes_to_embedding_model(self):
        dec = self.router.route(
            TaskRequest(prompt="vectorize this abstract", task_type="embed"),
            installed_models=ALL_MODELS,
            loaded_models=[],
            hardware=HEALTHY_HW,
        )
        self.assertEqual(dec.tier, "embed")
        self.assertEqual(dec.selected_model, "qwen3-embedding:0.6b")

    def test_fallback_to_cached_model_when_primary_missing(self):
        dec = self.router.route(
            TaskRequest(prompt="Architect a distributed benchmark suite", task_type="architecture"),
            installed_models=["qwen3:14b", "llama3.2:3b"],
            loaded_models=[],
            hardware=HEALTHY_HW,
        )
        self.assertEqual(dec.tier, "main")
        self.assertEqual(dec.configured_model, "qwen3.6:35b")
        self.assertEqual(dec.selected_model, "qwen3:14b")
        self.assertTrue(dec.fallback_used)

    def test_memory_pressure_keeps_warm_fast_model(self):
        # Moderate main prompt (score ~0.64) under high memory pressure with fast loaded
        dec = self.router.route(
            TaskRequest(prompt="Design and compare two sorting implementations in Python with benchmarks."),
            installed_models=ALL_MODELS,
            loaded_models=["qwen3.5:9b"],
            hardware=PRESSURED_HW,
        )
        self.assertEqual(dec.tier, "fast")
        self.assertTrue(any("memory_pressure_guard" in r for r in dec.reasons))

    def _complete(self, *results, **request):
        with patch.object(self.router, "route", side_effect=self._route), patch.object(
            self.manager, "chat", side_effect=results
        ) as chat:
            return self.router.complete(TaskRequest(prompt="Sum?", force_tier="main", **request)), chat

    def _route(self, req):
        return ModelRouter.route(self.router, req, installed_models=ALL_MODELS, loaded_models=[], hardware=HEALTHY_HW)

    def test_an_answer_left_in_the_thinking_is_asked_for_again(self):
        lost = InferenceResult(model="m", content=" ", thinking="34.8", wall_seconds=2.0)
        response, chat = self._complete(lost, InferenceResult(model="m", content="34.8", wall_seconds=1.0))
        self.assertEqual((response.result.content, response.result.wall_seconds), ("34.8", 3.0))
        self.assertEqual([call.kwargs["think"] for call in chat.call_args_list], [True, False])
        self.assertEqual(len(self.metrics.recent()), 2)

    def test_tool_calls_and_replies_without_thinking_are_not_repeated(self):
        call = InferenceResult(model="m", content="", tool_calls=[{"function": {"name": "f"}}])
        self.assertEqual(self._complete(call)[1].call_count, 1)
        self.assertEqual(self._complete(InferenceResult(model="m", content=""), require_thinking=False)[1].call_count, 1)

    def test_complete_logs_success_and_failure_to_sqlite(self):
        fake = InferenceResult(
            model="qwen3.5:9b",
            content="Done",
            wall_seconds=0.4,
            prompt_tokens=15,
            output_tokens=20,
            decode_tokens_per_sec=80.0,
        )
        with patch.object(self.router, "route", return_value=self.router.route(
            TaskRequest(prompt="tag this note", task_type="tag"),
            installed_models=ALL_MODELS,
            loaded_models=[],
            hardware=HEALTHY_HW,
        )):
            with patch.object(self.manager, "chat", return_value=fake):
                routed = self.router.complete(TaskRequest(prompt="tag this note", task_type="tag"))
                self.assertEqual(routed.result.content, "Done")

            with patch.object(self.manager, "chat", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    self.router.complete(TaskRequest(prompt="tag this note", task_type="tag"))

        rows = self.metrics.recent(limit=10)
        self.assertEqual(len(rows), 2)
        self.assertFalse(rows[0]["success"])
        self.assertIn("boom", rows[0]["error"])
        self.assertTrue(rows[1]["success"])
        summary = self.metrics.summary_by_model()
        self.assertEqual(summary[0]["calls"], 2)
        self.assertEqual(summary[0]["successes"], 1)


if __name__ == "__main__":
    unittest.main()
