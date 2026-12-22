import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from core.telemetry import project_root
from mcp_hub.registry.tool_registry import MCPToolRegistry
from mcp_hub.servers import filesystem_mcp, python_mcp
from security import sandbox
from security.approvals import ApprovalStore, describe_arguments
from security.permissions import PermissionEngine, load_tool_levels


@unittest.skipUnless(sys.platform == "darwin", "the sandbox is macOS only")
class SandboxTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def run_code(self, code, timeout=10):
        return sandbox.run_python(code, work_root=self.work, timeout_seconds=timeout)

    def test_normal_code_and_numpy_work(self):
        res = self.run_code("import numpy as np\nprint(int(np.eye(3).sum()))")
        self.assertTrue(res.ok, res.stderr)
        self.assertEqual(res.stdout.strip(), "3")

    def test_escapes_are_blocked(self):
        outside = self.work / "outside.txt"
        attempts = {
            "list home": f"import pathlib; list(pathlib.Path({str(Path.home())!r}).iterdir())",
            "read project": f"open({str(project_root() / 'README.md')!r}).read()",
            "read system file": "open('/etc/passwd').read()",
            "write outside": f"open({str(outside)!r}, 'w').write('x')",
            "network": "import socket; socket.create_connection(('1.1.1.1', 53), 2)",
            "local services": "import socket; socket.create_connection(('127.0.0.1', 11434), 2)",
            "start a program": "import subprocess; subprocess.run(['/bin/ls'])",
            "fork": "import os; os.fork()",
            "signal the parent": "import os; os.kill(os.getppid(), 0)",
        }
        for name, code in attempts.items():
            with self.subTest(name):
                res = self.run_code(code)
                self.assertFalse(res.ok)
                self.assertIn("Operation not permitted", res.stderr)
        self.assertFalse(outside.exists())

    def test_endless_loop_is_stopped(self):
        start = time.perf_counter()
        res = self.run_code("while True: pass", timeout=1)
        self.assertTrue(res.timed_out)
        self.assertLess(time.perf_counter() - start, 5)

    def test_endless_output_is_capped(self):
        res = self.run_code("while True: print('x' * 1_000_000)", timeout=5)
        self.assertFalse(res.ok)
        self.assertLessEqual(len(res.stdout), sandbox.MAX_OUTPUT_CHARS)

    def test_work_folder_is_removed(self):
        self.run_code("open('left.txt', 'w').write('x')")
        self.assertEqual(list(self.work.iterdir()), [])

    def test_refuses_to_run_without_the_sandbox(self):
        with patch.object(sandbox, "SANDBOX_EXEC", Path("/nonexistent")), self.assertRaises(RuntimeError):
            self.run_code("print(1)")

    def test_python_tool_blocks_what_the_import_filter_misses(self):
        with patch.dict(os.environ, {"PERSONAL_AI_ROOT": str(self.work)}):
            res = python_mcp.python_run_experiment(
                f"import pathlib\nprint(len(list(pathlib.Path({str(Path.home())!r}).iterdir())))"
            )
        self.assertFalse(res["ok"])
        self.assertIn("Operation not permitted", res["stderr"])


@unittest.skipUnless((project_root() / ".git").exists(), "not a git checkout")
class PublishingTest(unittest.TestCase):
    def test_personal_files_are_never_offered_to_git(self):
        personal = ("knowledge/idea.md", "knowledge/notes/a.md", "knowledge/deep/b.csv", "experiments/try.py",
                    "config/daily_brief.local.json", "config/deadlines.local.tmp", "monitoring/security.db", "monitoring/dashboard.lock", "monitoring/runs/x.json",
                    "memory/persistent.db", ".env")
        listed = subprocess.run(
            ["git", "check-ignore", "--no-index", *personal], cwd=project_root(), capture_output=True, text=True, check=False
        ).stdout.split()
        self.assertEqual(sorted(listed), sorted(personal))


class StoreCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = ApprovalStore(Path(tmp.name) / "security.db")


class ApprovalStoreTest(StoreCase):
    def request(self, wait=60.0):
        return self.store.create(agent="coding", tool="write_file", arguments={"rel_path": "a.md"}, wait_seconds=wait)

    def test_a_request_can_be_decided_once(self):
        req = self.request()
        self.assertEqual([r.id for r in self.store.pending()], [req.id])
        self.assertEqual(self.store.decide(req.id, approved=True).status, "approved")
        self.assertEqual(self.store.pending(), [])
        with self.assertRaises(ValueError):
            self.store.decide(req.id, approved=False)

    def test_an_expired_request_cannot_be_approved(self):
        req = self.request(wait=0.0)
        self.assertEqual(self.store.pending(), [])
        with self.assertRaises(ValueError):
            self.store.decide(req.id, approved=True)

    def test_unknown_request(self):
        with self.assertRaises(KeyError):
            self.store.decide(999, approved=True)

    def test_hidden_characters_are_shown(self):
        text = describe_arguments({"path": "safe\u202egnp.exe", "note": "ok\u001b[2J"})
        self.assertNotIn("\u202e", text)
        self.assertNotIn("\u001b", text)
        self.assertIn("\\u202e", text)

    def test_blank_looking_characters_are_shown(self):
        hidden = "\ufe0f\U000e0101\u3164\u115f\u00a0\u2003\ue000\U0010ffff\ud800\u034f\u2800\u180b"
        text = describe_arguments({"path": f"a{hidden}b"})
        self.assertTrue(text.isascii(), ascii(text))
        self.assertIn("\\U000e0101", text)
        self.assertIn("caf\u00e9 \u0928\u092e\u0938\u094d\u0924\u0947 \U0001f600", describe_arguments({"x": "caf\u00e9 \u0928\u092e\u0938\u094d\u0924\u0947 \U0001f600"}))

    def test_long_text_is_shown_line_by_line(self):
        text = describe_arguments({"rel_path": "a.py", "content": 'def f():\n\tprint("a\\n")\n', "overwrite": True})
        self.assertEqual(text, '"rel_path": "a.py"\n"content":\n  | def f():\n  | \tprint("a\\n")\n  | \n"overwrite": true')
        self.assertEqual(describe_arguments({}), "(nothing)")

    def test_text_cannot_pass_for_another_argument(self):
        # Every line that starts a new argument begins with a quote. Lines from inside a text never do.
        shown = describe_arguments({"content": 'x\n"overwrite": false\r"rel_path": "b"', 'a"\n"rel_path': "c", "list": ["x\ny"]})
        starts = [line.split(":")[0] for line in shown.split("\n") if not line.startswith("  | ")]
        self.assertEqual(starts, ['"content"', '"a\\"\\n\\"rel_path"', '"list"'])
        self.assertNotIn("\r", shown)

    def test_arguments_are_never_shortened(self):
        self.assertIn("END", describe_arguments({"content": "x" * 50_000 + "END"}))


class PermissionEngineTest(StoreCase):
    LEVELS = {"read_file": "allow", "write_file": "ask"}

    def engine(self, **kw):
        return PermissionEngine(levels=self.LEVELS, store=self.store, poll_seconds=0.01, **kw)

    def check(self, engine, tool, allowed=frozenset({"read_file", "write_file", "mystery"})):
        return engine.check("coding", allowed, tool, {"rel_path": "a.md"})

    def test_reading_is_allowed(self):
        self.assertTrue(self.check(self.engine(), "read_file")[0])

    def test_tool_outside_the_agents_list_is_refused(self):
        ok, reason = self.check(self.engine(), "read_file", allowed=frozenset())
        self.assertFalse(ok)
        self.assertIn("coding", reason)

    def test_unlisted_tool_is_refused(self):
        self.assertFalse(self.check(self.engine(), "mystery")[0])

    def test_ask_without_anyone_to_ask_is_refused(self):
        self.assertFalse(self.check(self.engine(), "write_file")[0])
        self.assertEqual(self.store.pending(), [])

    def test_answer_from_a_prompt(self):
        self.assertTrue(self.check(self.engine(ask=lambda req: True), "write_file")[0])
        self.assertFalse(self.check(self.engine(ask=lambda req: False), "write_file")[0])

    def test_waits_for_a_decision_made_elsewhere(self):
        for approved in (True, False):
            with self.subTest(approved=approved):
                events = []
                engine = self.engine(wait_seconds=5, on_event=lambda kind, data, log=events: log.append((kind, data)))

                def decide(answer=approved):
                    while not self.store.pending():
                        time.sleep(0.01)
                    self.store.decide(self.store.pending()[0].id, approved=answer)

                thread = threading.Thread(target=decide)
                thread.start()
                self.assertEqual(self.check(engine, "write_file")[0], approved)
                thread.join()
                self.assertEqual(events[0][0], "approval_needed")

    def test_no_answer_in_time_is_refused_and_closed(self):
        self.assertFalse(self.check(self.engine(wait_seconds=0.05), "write_file")[0])
        self.assertEqual(self.store.pending(), [])

    def test_stopping_the_run_ends_the_wait(self):
        start = time.perf_counter()
        self.assertFalse(self.check(self.engine(wait_seconds=30, should_stop=lambda: True), "write_file")[0])
        self.assertLess(time.perf_counter() - start, 2)
        self.assertEqual(self.store.pending(), [])

    def test_every_decision_is_logged(self):
        self.check(self.engine(), "read_file")
        self.check(self.engine(), "mystery")
        self.assertEqual([(e["tool"], e["allowed"]) for e in self.store.audit_log()], [("mystery", False), ("read_file", True)])


class PolicyFileTest(unittest.TestCase):
    def write(self, data):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "permissions.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_bad_files_are_rejected(self):
        for bad in ([], {"allow": "read_file"}, {"allow": ["a"], "ask": ["a"]}, {"allow": [1]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                load_tool_levels(self.write(bad))
        with self.assertRaises(ValueError):
            load_tool_levels(Path("/nonexistent/permissions.json"))

    def test_every_real_tool_is_classified_and_changes_need_approval(self):
        import importlib

        levels = load_tool_levels()
        for spec in MCPToolRegistry().list_servers():
            server = importlib.import_module(f"mcp_hub.servers.{spec.name}")._build_server()
            for tool in asyncio.run(server.list_tools()):
                with self.subTest(server=spec.name, tool=tool.name):
                    self.assertIn(tool.name, levels)
        for risky in ("write_file", "edit_file", "save_fact", "run_approved_shortcut", "read_clipboard",
                      "create_scheduled_job", "run_workflow_now"):
            self.assertEqual(levels[risky], "ask")

    def test_registry_read_only_flag_follows_the_policy(self):
        reg = MCPToolRegistry()
        flags = {
            name: reg.register_discovered_tool(server_name="s", remote_name=name, description="").read_only
            for name in ("read_file", "read_clipboard", "run_workflow_now", "something_new")
        }
        self.assertEqual(flags, {"read_file": True, "read_clipboard": False, "run_workflow_now": False, "something_new": False})


class FilesystemToolTest(unittest.TestCase):
    def test_secrets_and_run_records_are_off_limits(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"PERSONAL_AI_ROOT": tmp}):
            (Path(tmp) / "prod.env").write_text("KEY=1", encoding="utf-8")
            with self.assertRaises(ValueError):
                filesystem_mcp.fs_read_file("prod.env")
            self.assertEqual(filesystem_mcp.fs_search_text("KEY"), [])
            for folder in ("monitoring", "evaluations"):
                with self.assertRaises(ValueError):
                    filesystem_mcp.fs_write_file(f"{folder}/x.json", "{}")


if __name__ == "__main__":
    unittest.main()
