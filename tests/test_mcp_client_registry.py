import io
import json
import os
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from core import cli
from core.executor import ToolDispatcher
from mcp_hub.client.mcp_client import SyncMCPBridge, _normalize_mcp_result
from mcp_hub.registry.tool_registry import MCPToolRegistry

ROOT = Path(__file__).resolve().parent.parent


class MCPClientAndRegistryTest(unittest.TestCase):
    def test_registry_loads_all_enabled_servers_and_scripts_exist(self):
        reg = MCPToolRegistry()
        servers = reg.list_servers(only_enabled=True)
        names = {s.name for s in servers}
        self.assertEqual(
            names,
            {
                "filesystem_mcp",
                "terminal_mcp",
                "python_mcp",
                "research_mcp",
                "macos_mcp",
                "memory_mcp",
                "scheduler_mcp",
                "git_mcp",
                "document_mcp",
                "browser_mcp",
                "hardware_mcp",
                "experiment_mcp",
            },
        )
        for spec in servers:
            self.assertTrue(Path(spec.args[0]).is_file(), f"Missing script for {spec.name}: {spec.args}")

    def test_registry_collision_handling_readonly_flags_and_dispatcher_bridge(self):
        reg = MCPToolRegistry()
        e1 = reg.register_discovered_tool(
            server_name="filesystem_mcp",
            remote_name="read_file",
            description="Read file",
            input_schema={"type": "object", "properties": {"rel_path": {"type": "string"}}, "required": ["rel_path"]},
        )
        e2 = reg.register_discovered_tool(
            server_name="filesystem_mcp",
            remote_name="write_file",
            description="Write file",
            input_schema={"type": "object", "properties": {"rel_path": {"type": "string"}}, "required": ["rel_path"]},
        )
        # Duplicate tool name from another server must disambiguate cleanly
        e3 = reg.register_discovered_tool(
            server_name="research_mcp",
            remote_name="read_file",
            description="Research reader",
        )
        self.assertTrue(e1.read_only)
        self.assertFalse(e2.read_only)
        self.assertEqual(e3.exposed_name, "research_mcp__read_file")

        # Bridge directly into Phase 2 ToolDispatcher with a permission hook!
        calls = []
        dispatcher = ToolDispatcher(
            permission_hook=lambda name, _args: (False, "writes require approval") if name == "write_file" else (True, "ok")
        )
        attached = reg.attach_to_dispatcher(dispatcher, lambda name, args: (calls.append((name, args)) or {"ok": True, "tool": name}))
        self.assertEqual(attached, 3)

        ok_trace = dispatcher.invoke("read_file", {"rel_path": "README.md"})
        self.assertTrue(ok_trace.ok)
        self.assertEqual(calls[0], ("read_file", {"rel_path": "README.md"}))

        blocked_trace = dispatcher.invoke("write_file", {"rel_path": "knowledge/a.md"})
        self.assertFalse(blocked_trace.ok)
        self.assertIn("writes require approval", blocked_trace.error)

    def test_normalize_mcp_result_variants(self):
        self.assertEqual(_normalize_mcp_result({"structuredContent": {"x": 42}, "isError": False}), {"x": 42})
        self.assertEqual(
            _normalize_mcp_result({"content": [{"type": "text", "text": '{"mean": 20}'}], "isError": False}),
            {"mean": 20},
        )
        self.assertEqual(
            _normalize_mcp_result({"content": [{"type": "text", "text": "plain text"}], "isError": False}),
            "plain text",
        )
        err = _normalize_mcp_result({"content": [{"type": "text", "text": "boom"}], "isError": True})
        self.assertIn("error", err)

    def test_cli_mcp_servers_command(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["mcp-servers"])
        self.assertEqual(rc, 0)
        servers = json.loads(buf.getvalue())
        self.assertEqual(len(servers), len(MCPToolRegistry().list_servers()))

    def test_a_server_that_hangs_at_startup_is_stopped(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_file, script = Path(tmp, "pid"), Path(tmp, "server.py")
            script.write_text(
                f"import os, pathlib, time\npathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\ntime.sleep(60)\n"
            )
            registry = MCPToolRegistry()
            registry.get_server("filesystem_mcp").args = [str(script)]
            with patch("mcp_hub.client.mcp_client.OPEN_TIMEOUT_SECONDS", 1.0), self.assertRaises(TimeoutError):
                SyncMCPBridge(registry=registry, server_names=["filesystem_mcp"]).__enter__()
            pid, deadline = int(pid_file.read_text()), time.monotonic() + 3
            with self.assertRaises(ProcessLookupError):
                while time.monotonic() < deadline:
                    os.kill(pid, 0)
                    time.sleep(0.05)

    def test_a_failed_tool_call_is_reported_as_failed(self):
        with SyncMCPBridge(server_names=["filesystem_mcp"]) as bridge:
            dispatcher = ToolDispatcher()
            bridge.register_into(dispatcher)
            trace = dispatcher.invoke("read_file", {"rel_path": "does/not/exist.md"})
        self.assertFalse(trace.ok)
        self.assertIn("does/not/exist.md", trace.error)


if __name__ == "__main__":
    unittest.main()
