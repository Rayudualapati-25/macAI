import io
import os
import socket
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agents.literature import LiteratureReport
from api.jobs import APPROVAL_WAIT_SECONDS, JOBS
from api.runs import RunContext
from api.server import HOST, serve
from core.orchestrator import RunStopped


class JobsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, {"PERSONAL_AI_ROOT": tmp.name})
        env.start()
        self.addCleanup(env.stop)
        (Path(tmp.name) / "note.md").write_text("The note", encoding="utf-8")
        self.events = []
        self.stop = False

    def start(self, kind, **params):
        context = RunContext(
            run_id="run-1", params=params, on_event=lambda kind, data: self.events.append((kind, data)),
            should_stop=lambda: self.stop,
        )
        return JOBS[kind](context)

    def assert_can_be_stopped(self, should_stop):
        self.assertFalse(should_stop())
        self.stop = True
        self.assertTrue(should_stop())

    def test_a_goal_waits_for_approvals_given_on_the_page(self):
        report = SimpleNamespace(status="partial", final_answer="half")
        with patch("api.jobs.Orchestrator") as team, patch("api.jobs.MemoryEngine"):
            team.return_value.run.return_value = report
            result = self.start("goal", goal="G", agent=None, review=True)
        self.assertEqual(result, {"status": "partial", "text": "half"})
        self.assertEqual(team.call_args.kwargs["approval_wait_seconds"], APPROVAL_WAIT_SECONDS)
        self.assertEqual(team.return_value.run.call_args.kwargs["run_id"], "run-1")
        team.call_args.kwargs["on_event"]("planned", {})
        self.assertEqual(self.events, [("planned", {})])
        self.assert_can_be_stopped(team.call_args.kwargs["should_stop"])

    def test_a_report_with_problems_counts_as_partly_done(self):
        for problems, status in (((), "completed"), (("Unknown key",), "partial")):
            report = LiteratureReport(not problems, "note.md", "note.bib", (), problems)
            with self.subTest(status=status), patch("api.jobs.write_literature_report", return_value=report):
                result = self.start("literature", topic="T", papers=3, sort="recent")
                self.assertEqual(result, {"status": status, "text": "The note", "files": ["note.md", "note.bib"]})

    def test_a_literature_report_stops_before_its_next_model_call(self):
        self.stop = True

        def write(_topic, *, router, **_options):
            router.complete(None)

        with patch("api.jobs.write_literature_report", write), patch("api.jobs.ModelRouter") as router:
            with self.assertRaises(RunStopped):
                self.start("literature", topic="T", papers=3, sort="recent")
        router.return_value.complete.assert_not_called()

    def test_an_evaluation_reports_each_case(self):
        def run_suite(_router, *, on_progress, should_stop, **_options):
            on_progress(1, 2, {"case_id": "a", "passed": True})
            self.assert_can_be_stopped(should_stop)
            return {"id": "e1", "model": "m", "passed": 1, "total": 2}

        with patch("api.jobs.run_suite", run_suite):
            result = self.start("evaluation", model=None, trials=1, think=None)
        self.assertEqual((result["evaluation_id"], result["text"]), ("e1", "m passed 1 of 2 cases."))
        self.assertEqual(self.events, [("case", {"done": 1, "total": 2, "id": "a", "passed": True})])

    def test_the_brief_is_shown(self):
        outcome = SimpleNamespace(ok=True, data={"rel_path": "note.md"})
        with patch("api.jobs.execute_workflow", return_value=outcome) as workflow:
            self.assertEqual(self.start("brief"), {"status": "completed", "text": "The note"})
        workflow.assert_called_once_with("daily_brief")


class ServerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, {"PERSONAL_AI_ROOT": tmp.name})
        env.start()
        self.addCleanup(env.stop)

    def test_a_second_start_on_the_same_port_is_explained(self):
        with socket.create_server((HOST, 0)) as taken, self.assertRaisesRegex(RuntimeError, "--port"):
            serve(taken.getsockname()[1], open_browser=False)

    def test_only_one_dashboard_can_be_open(self):
        def second_start(sockets):
            with self.assertRaisesRegex(RuntimeError, "already open"):
                serve(0)

        with patch("api.server.uvicorn.Server") as server, patch("api.server.webbrowser.open"), redirect_stdout(io.StringIO()):
            server.return_value.run.side_effect = second_start
            self.assertEqual([serve(0), serve(0)], [0, 0])
        self.assertEqual(server.return_value.run.call_count, 2)

    def test_the_link_holds_a_new_token_and_only_this_mac_can_connect(self):
        links = []
        for _ in range(2):
            shown = io.StringIO()
            with patch("api.server.uvicorn.Server") as server, patch("api.server.webbrowser.open") as opened:
                server.return_value.run.side_effect = lambda sockets: self.assertEqual(sockets[0].getsockname()[0], HOST)
                with redirect_stdout(shown):
                    self.assertEqual(serve(0), 0)
            links.append(opened.call_args.args[0])
            self.assertIn(links[-1], shown.getvalue())
        self.assertNotEqual(*links)
        self.assertRegex(links[0], r"^http://127\.0\.0\.1:\d+/#token=[\w-]{40,}$")


if __name__ == "__main__":
    unittest.main()
