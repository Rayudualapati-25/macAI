import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents import AGENTS
from core.model_manager import ModelManager
from core.model_router import ModelRouter
from core.orchestrator import DEFAULT_AGENT, Orchestrator, RunStopped
from core.telemetry import MetricsStore
from mcp_hub.registry.tool_registry import MCPToolRegistry
from security.approvals import ApprovalStore
from security.permissions import load_tool_levels
from tests.fakes import FakeBridge, reply


def plan(*tasks):
    return reply(json.dumps({"summary": "s", "steps": [
        {"id": f"step-{i}", "title": t["agent"], "instruction": "do it", "expected_output": "x", **t}
        for i, t in enumerate(tasks, 1)
    ]}))


class OrchestratorTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        levels = load_tool_levels()
        env = patch.dict(os.environ, {"PERSONAL_AI_ROOT": str(self.root)})
        env.start()
        self.addCleanup(env.stop)
        FakeBridge.opened, FakeBridge.closed = [], []
        self.store = ApprovalStore(self.root / "security.db")
        self.router = ModelRouter(manager=ModelManager(), metrics=MetricsStore(self.root / "m.db"))
        self.events = []
        self.options = {"levels": levels, "store": self.store, "bridge_factory": FakeBridge,
                        "on_event": lambda kind, data: self.events.append((kind, data))}

    def run_goal(self, replies, *, run=None, **options):
        self.requests = []

        def complete(request, **kwargs):
            self.requests.append(request)
            return next(self.replies)

        self.replies = iter(replies)
        with patch.object(self.router, "complete", side_effect=complete):
            return Orchestrator(self.router, **{**self.options, **options}).run("Do the thing", review=False, **(run or {}))

    def test_tasks_go_to_their_agents_with_only_their_tools(self):
        report = self.run_goal([
            plan({"agent": "research"}, {"agent": "coding", "depends_on": ["step-1"]}),
            reply("papers found"), reply("code written"), reply("all done"),
        ])
        self.assertEqual(report.status, "completed")
        self.assertEqual(report.final_answer, "all done")
        research, coding = self.requests[1], self.requests[2]
        self.assertEqual({t["function"]["name"] for t in research.tools}, set(AGENTS["research"].tools))
        self.assertEqual({t["function"]["name"] for t in coding.tools}, set(AGENTS["coding"].tools))
        self.assertIn("papers found", coding.prompt)
        self.assertEqual(sorted(FakeBridge.opened), sorted(FakeBridge.closed))

    def test_a_task_only_sees_the_results_it_depends_on(self):
        self.run_goal([
            plan({"agent": "research"}, {"agent": "system"}, {"agent": "reviewer", "depends_on": ["step-2"]}),
            reply("FIRST"), reply("SECOND"), reply("third"), reply("end"),
        ])
        self.assertIn("SECOND", self.requests[3].prompt)
        self.assertNotIn("FIRST", self.requests[3].prompt)

    def test_unknown_agent_names_fall_back(self):
        self.run_goal([plan({"agent": "Research Agent"}, {"agent": "wizard"}), reply("a"), reply("b"), reply("c")])
        planned = dict(self.events)["planned"]["steps"]
        self.assertEqual([s["agent"] for s in planned], ["research", DEFAULT_AGENT])

    def test_unreadable_plan_becomes_one_task(self):
        report = self.run_goal([reply("no json here"), reply("answer")])
        self.assertEqual(report.final_answer, "answer")
        self.assertEqual(report.plan.steps[0].agent, DEFAULT_AGENT)

    def test_choosing_an_agent_skips_delegation(self):
        report = self.run_goal([reply("answer")], run={"agent": "coding"})
        self.assertEqual((report.final_answer, report.plan.steps[0].agent), ("answer", "coding"))
        with self.assertRaises(ValueError):
            self.run_goal([], run={"agent": "wizard"})

    def test_a_task_is_not_started_when_what_it_needs_failed(self):
        report = self.run_goal([
            plan({"agent": "research"}, {"agent": "coding", "depends_on": ["step-1"]}), reply(""), reply(""),
        ])
        self.assertEqual(report.status, "failed")
        self.assertIn("did not finish", report.step_records[1].result.error)
        self.assertEqual(len(self.requests), 3)

    def test_risky_tool_is_refused_without_a_person_and_runs_with_approval(self):
        replies = lambda: [reply(tool="write_file", arguments={"rel_path": "knowledge/a.md"}), reply("ok")]
        refused = self.run_goal(replies(), run={"agent": "coding", "retries": 0})
        self.assertFalse(refused.step_records[0].result.tool_traces[0].ok)
        approved = self.run_goal(replies(), run={"agent": "coding"}, ask=lambda request: True)
        self.assertEqual(approved.step_records[0].result.tool_traces[0].output, {"ran": "write_file"})

    def test_tool_of_another_agent_is_refused(self):
        report = self.run_goal([reply(tool="write_file"), reply("ok")], run={"agent": "reviewer", "retries": 0},
                               ask=lambda request: True)
        self.assertFalse(report.step_records[0].result.tool_traces[0].ok)

    def test_stopping_a_run(self):
        with self.assertRaises(RunStopped):
            self.run_goal([reply("x")], run={"agent": "coding"}, should_stop=lambda: True)
        self.assertEqual(sorted(FakeBridge.opened), sorted(FakeBridge.closed))

    def test_a_stop_request_is_noticed_between_two_model_calls(self):
        replies = [reply(tool="read_file"), reply(tool="read_file"), reply("never reached")]
        with self.assertRaises(RunStopped):
            self.run_goal(replies, run={"agent": "coding"}, should_stop=lambda: len(self.requests) >= 1)
        self.assertEqual(len(self.requests), 1)

    def test_tools_that_cannot_start_fail_the_task_not_the_program(self):
        def broken(**kwargs):
            raise RuntimeError("server crashed")

        report = self.run_goal([], run={"agent": "coding"}, bridge_factory=broken)
        self.assertEqual(report.status, "failed")
        self.assertIn("server crashed", report.step_records[0].result.error)

    def test_run_id_and_events(self):
        report = self.run_goal([reply("answer")], run={"agent": "general", "run_id": "run-x"})
        self.assertEqual(report.run_id, "run-x")
        self.assertEqual([kind for kind, _ in self.events], ["planned", "step_started", "step_finished"])
        self.assertTrue((self.root / "monitoring" / "runs" / "run-x.json").is_file())

    def test_empty_goal_is_rejected(self):
        with self.assertRaises(ValueError):
            Orchestrator(self.router, **self.options).run("  ")


class ProfilesTest(unittest.TestCase):
    def test_every_tool_an_agent_lists_exists_and_is_classified(self):
        import asyncio
        import importlib

        levels = load_tool_levels()
        registry = MCPToolRegistry()
        for profile in AGENTS.values():
            provided = {"safe_math", "current_time", "system_snapshot"}
            for name in profile.servers:
                registry.get_server(name)
                server = importlib.import_module(f"mcp_hub.servers.{name}")._build_server()
                provided |= {tool.name for tool in asyncio.run(server.list_tools())}
            with self.subTest(agent=profile.name):
                self.assertEqual(profile.tools - provided, set())
                self.assertEqual(profile.tools - levels.keys(), set())

    def test_the_general_agent_can_save_a_file_after_asking(self):
        self.assertIn("write_file", AGENTS["general"].tools)
        self.assertEqual(load_tool_levels()["write_file"], "ask")

    def test_the_reviewer_cannot_change_anything(self):
        levels = load_tool_levels()
        self.assertEqual({levels[t] for t in AGENTS["reviewer"].tools}, {"allow"})


if __name__ == "__main__":
    unittest.main()
