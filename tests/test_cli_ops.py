import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from core import cli
from core.cli_ops import terminal_prompt
from core.orchestrator import Orchestrator
from security.approvals import ApprovalRequest, ApprovalStore
from tests.fakes import FakeBridge, reply

REQUEST = ApprovalRequest(1, "r", "coding", "write_file", '{\n  "rel_path": "a.md"\n}', "pending", "now", 0.0)


class CliTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "config").mkdir()
        source = Path(__file__).resolve().parent.parent / "config"
        for name in ("models.json", "permissions.json"):
            (self.root / "config" / name).write_text((source / name).read_text("utf-8"), encoding="utf-8")
        env = patch.dict(os.environ, {"PERSONAL_AI_ROOT": tmp.name})
        env.start()
        self.addCleanup(env.stop)

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_agents_lists_the_team_and_what_needs_approval(self):
        code, out, _ = self.run_cli("agents")
        self.assertEqual(code, 0)
        for name in ("general", "research", "coding", "experiment", "system", "reviewer"):
            self.assertIn(name, out)
        self.assertIn("write_file (asks first)", out)

    def test_approvals_can_be_listed_and_answered(self):
        store = ApprovalStore()
        request = store.create(agent="coding", tool="write_file", arguments={"rel_path": "a.md"}, wait_seconds=60)
        self.assertIn("write_file", self.run_cli("approvals")[1])
        self.assertEqual(self.run_cli("approvals", "deny", str(request.id))[0], 0)
        self.assertEqual(store.get(request.id).status, "denied")
        code, _, err = self.run_cli("approvals", "approve", str(request.id))
        self.assertEqual(code, 1)
        self.assertIn("no longer open", err)
        self.assertEqual(self.run_cli("approvals", "approve", "999")[0], 1)

    def test_orchestrate_prints_the_answer(self):
        team = partial(Orchestrator, bridge_factory=FakeBridge)
        with (
            patch("core.model_router.ModelRouter.complete", side_effect=[reply("The answer is 4.")]),
            patch("core.cli_ops.Orchestrator", team),
        ):
            code, out, _ = self.run_cli("orchestrate", "What is 2+2?", "--agent", "general", "--no-review", "--no-memory")
        self.assertEqual(code, 0, out)
        self.assertIn("The answer is 4.", out)

    def test_run_follows_the_permission_policy(self):
        (self.root / "config" / "permissions.json").write_text('{"allow": [], "ask": []}', encoding="utf-8")
        replies = [reply('{"steps": [{"id": "s1", "title": "t", "instruction": "i"}]}'), reply(tool="current_time"), reply("done")]
        with patch("core.model_router.ModelRouter.complete", side_effect=replies):
            self.run_cli("run", "time?", "--no-llm-verify", "--retries", "0")
        self.assertFalse(ApprovalStore().audit_log()[0]["allowed"])

    def test_eval_commands_on_an_empty_store(self):
        self.assertEqual(self.run_cli("eval", "list")[0], 0)
        self.assertEqual(self.run_cli("eval", "show", "nope")[0], 1)

    def test_literature_reports_where_it_saved(self):
        report = SimpleNamespace(ok=True, rel_path="knowledge/notes/x.md", bib_path="knowledge/notes/x.bib", problems=())
        with patch("core.cli_ops.write_literature_report", return_value=report) as write:
            code, out, _ = self.run_cli("literature", "graphs", "--papers", "5")
        self.assertEqual((code, write.call_args.args[0], write.call_args.kwargs["max_papers"]), (0, "graphs", 5))
        self.assertIn("knowledge/notes/x.md", out)


class TerminalPromptTest(unittest.TestCase):
    def ask(self, answer):
        with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", side_effect=[answer]):
            err = io.StringIO()
            with redirect_stderr(err):
                ask = terminal_prompt()
                result = ask(REQUEST)
        return result, err.getvalue()

    def test_only_a_clear_yes_approves(self):
        self.assertTrue(self.ask("y")[0])
        self.assertTrue(self.ask(" YES ")[0])
        for answer in ("", "n", "yep", "approve"):
            self.assertFalse(self.ask(answer)[0])

    def test_shows_what_will_happen(self):
        shown = self.ask("n")[1]
        self.assertIn("write_file", shown)
        self.assertIn('"rel_path": "a.md"', shown)

    def test_closed_input_means_no(self):
        self.assertFalse(self.ask(EOFError())[0])

    def test_no_terminal_means_no_prompt(self):
        with patch("sys.stdin.isatty", return_value=False):
            self.assertIsNone(terminal_prompt())


if __name__ == "__main__":
    unittest.main()
