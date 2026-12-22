import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.model_manager import LoadedModel
from mcp_hub.client.mcp_client import SyncMCPBridge
from mcp_hub.registry.tool_registry import MCPToolRegistry
from mcp_hub.servers import browser_mcp, document_mcp, git_mcp, hardware_mcp, terminal_mcp


class BridgeTest(unittest.TestCase):
    def test_opens_calls_and_closes_without_errors(self):
        with SyncMCPBridge(server_names=["filesystem_mcp"]) as bridge:
            listing = bridge.call_tool("list_directory", {"subpath": "config", "max_depth": 1})
        self.assertIn("config/models.json", str(listing))

    def test_a_server_that_cannot_start_gives_an_error(self):
        registry = MCPToolRegistry()
        registry.get_server("filesystem_mcp").args = ["/nonexistent/server.py"]
        with self.assertRaises(Exception), SyncMCPBridge(registry=registry, server_names=["filesystem_mcp"]):
            pass


class TempRootCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for folder in ("config", "knowledge"):
            (self.root / folder).mkdir()
        env = patch.dict(os.environ, {"PERSONAL_AI_ROOT": str(self.root)})
        env.start()
        self.addCleanup(env.stop)


class GitServerTest(TempRootCase):
    def setUp(self):
        super().setUp()
        repo = self.root / "work" / "demo"
        repo.mkdir(parents=True)
        (self.root / "config" / "daily_brief.local.json").write_text(
            f'{{"project_dirs": ["{self.root / "work"}"]}}', encoding="utf-8"
        )
        run = lambda *a: subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=repo, check=True, capture_output=True
        )
        run("init", "-q")
        (repo / "a.txt").write_text("one\n")
        run("add", ".")
        run("commit", "-qm", "first")
        (repo / "a.txt").write_text("two\n")
        self.repo = repo

    def configure(self, key, value):
        subprocess.run(["git", "config", key, value], cwd=self.repo, check=True)

    def test_reads_status_log_and_diff(self):
        self.assertEqual(git_mcp.repositories(), {"work/demo": self.repo})
        self.assertIn("a.txt", git_mcp.git_status("work/demo"))
        self.assertIn("first", git_mcp.git_log("work/demo"))
        self.assertIn("+two", git_mcp.git_diff("work/demo", "a.txt"))

    def test_unknown_repository_and_options_are_refused(self):
        with self.assertRaises(ValueError):
            git_mcp.git_status("../elsewhere")
        # A path that looks like an option is treated as a path.
        self.assertEqual(git_mcp.git_diff("work/demo", "--output=/tmp/x"), "")

    def test_repository_settings_cannot_run_programs(self):
        marker = self.root / "ran"
        command = f"touch '{marker}'; cat"
        for key in ("diff.external", "core.fsmonitor", "filter.x.clean", "filter.y.process", "hook.z.command"):
            self.configure(key, command)
        self.configure("hook.z.event", "post-index-change")
        (self.repo / ".gitattributes").write_text("a.txt filter=x\nb.txt filter=y\n")
        (self.repo / "b.txt").write_text("new\n")
        self.assertIn("+two", git_mcp.git_diff("work/demo"))
        self.assertIn("a.txt", git_mcp.git_status("work/demo"))
        with patch.object(terminal_mcp, "project_root", return_value=self.repo):
            for name in ("git_status", "git_diff_stat", "git_log", "git_branch"):
                self.assertTrue(terminal_mcp.terminal_run(name)["ok"], name)
        self.assertFalse(marker.exists())

    def test_large_file_storage_does_not_stop_the_check(self):
        self.configure("filter.lfs.clean", "git-lfs clean -- %f")
        self.configure("filter.lfs.process", "git-lfs filter-process")
        self.configure("filter.lfs.required", "true")
        (self.repo / ".gitattributes").write_text("*.txt filter=lfs\n")
        self.assertIn("a.txt", git_mcp.git_status("work/demo"))

    def test_repository_settings_cannot_point_at_another_folder(self):
        other = self.root / "other"
        other.mkdir()
        (other / "a.txt").write_text("someone else's text\n")
        self.configure("core.worktree", str(other))
        self.assertNotIn("someone else", git_mcp.git_diff("work/demo"))


class DocumentServerTest(TempRootCase):
    def test_reads_in_parts_and_stays_inside_knowledge(self):
        (self.root / "knowledge" / "a.md").write_text("abcdefghij", encoding="utf-8")
        self.assertEqual([d["path"] for d in document_mcp.list_documents()], ["a.md"])
        part = document_mcp.read_document("a.md", start=2, max_chars=3)
        self.assertEqual((part["text"], part["next_start"]), ("cde", 5))
        self.assertIsNone(document_mcp.read_document("a.md", start=5)["next_start"])
        with self.assertRaises(ValueError):
            document_mcp.read_document("../config/x.md")

    def test_csv_summary(self):
        (self.root / "knowledge" / "r.csv").write_text("model,acc\na,0.5\nb,0.7\nb,\n", encoding="utf-8")
        summary = document_mcp.summarize_csv("r.csv")
        self.assertEqual(summary["rows"], 3)
        self.assertAlmostEqual(summary["columns"]["acc"]["mean"], 0.6)
        self.assertEqual(summary["columns"]["acc"]["missing"], 1)
        self.assertEqual(summary["columns"]["model"]["most_common"][0], ["b", 2])

    def test_csv_with_gaps_and_repeated_names(self):
        (self.root / "knowledge" / "r.csv").write_text("acc,acc,loss\n1,5,NaN\n3,7,inf\n,9,2\nn/a,9,4\n", encoding="utf-8")
        columns = document_mcp.summarize_csv("r.csv")["columns"]
        self.assertEqual(list(columns), ["acc", "acc (2)", "loss"])
        self.assertEqual((columns["acc"]["mean"], columns["acc"]["missing"]), (2.0, 2))
        self.assertEqual((columns["loss"]["mean"], columns["loss"]["missing"], columns["loss"]["infinite"]), (3.0, 1, 1))

    def test_latex_is_compiled_as_untrusted_input(self):
        (self.root / "knowledge" / "p.tex").write_text("x", encoding="utf-8")
        done = subprocess.CompletedProcess([], 0, "", "")
        with patch.object(document_mcp, "find_binary", return_value="/bin/tectonic"), patch.object(
            document_mcp.subprocess, "run", return_value=done
        ) as run:
            document_mcp.compile_latex("p.tex")
        self.assertIn("--untrusted", run.call_args.args[0])

    @unittest.skipUnless(sys.platform == "darwin", "the sandbox is macOS only")
    def test_latex_can_read_only_its_own_folder(self):
        folder = self.root / "knowledge" / "paper"
        folder.mkdir()
        (folder / "p.tex").write_text("x", encoding="utf-8")
        (folder / "part.tex").write_text("own part\n", encoding="utf-8")
        (self.root / "secret.txt").write_text("secret\n", encoding="utf-8")
        # Stands in for the compiler: tries to copy a file from its own folder and one from outside.
        compiler = folder / "compiler"
        compiler.write_text(
            '#!/bin/sh\nread -r a < "$3/part.tex" && echo "$a" > "$3/inside.txt"\n'
            'read -r b < "$3/../../secret.txt" && echo "$b" > "$3/stolen.txt"\n'
            f'echo x > "{self.root}/escaped.txt"\n/bin/ls > "$3/started.txt" && echo x > "$3/program_ran.txt"\n',
            encoding="utf-8",
        )
        compiler.chmod(0o755)
        with patch.object(document_mcp, "find_binary", return_value=str(compiler)):
            document_mcp.compile_latex("paper/p.tex")
        self.assertEqual((folder / "inside.txt").read_text(), "own part\n")
        for forbidden in (folder / "stolen.txt", self.root / "escaped.txt", folder / "program_ran.txt"):
            self.assertFalse(forbidden.exists(), forbidden.name)


class BrowserServerTest(unittest.TestCase):
    def resolve_to(self, address):
        family = socket.AF_INET6 if ":" in address else socket.AF_INET
        return patch.object(
            browser_mcp.socket, "getaddrinfo", return_value=[(family, socket.SOCK_STREAM, 6, "", (address, 443))]
        )

    def test_private_addresses_are_refused(self):
        for address in ("127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "100.64.0.1", "0.0.0.0",
                        "224.0.0.1", "::1", "fe80::1", "fd00::1", "::ffff:127.0.0.1"):
            with self.subTest(address=address), self.resolve_to(address), self.assertRaises(ValueError):
                browser_mcp.public_address("example.org", 443)
        with self.resolve_to("93.184.215.14"):
            self.assertEqual(browser_mcp.public_address("example.org", 443), "93.184.215.14")

    def test_only_plain_https_addresses(self):
        for url in ("http://example.org", "file:///etc/passwd", "https://user:pw@example.org", "https://", "nonsense",
                    "https://example.org:8443/", "https://ex\u0430mple.org/"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                browser_mcp.fetch_page(url)

    def follow(self, location):
        hops = []

        def fake_get(url):
            hops.append(url)
            return browser_mcp.Response(302, {"location": location}, b"")

        with patch.object(browser_mcp, "_get", side_effect=fake_get), self.assertRaises(ValueError) as caught:
            browser_mcp.fetch_page("https://example.org")
        return hops, str(caught.exception)

    def test_a_page_cannot_send_the_visitor_to_another_site(self):
        hops, message = self.follow("https://other.example/x")
        self.assertEqual(hops, ["https://example.org"])
        self.assertIn("https://other.example/x", message)

    def test_moves_within_a_site_are_followed_a_few_times(self):
        for location in ("/next", "https://www.example.org/"):
            with self.subTest(location=location):
                self.assertEqual(len(self.follow(location)[0]), browser_mcp.MAX_REDIRECTS + 1)

    def test_page_text_without_scripts(self):
        html = b"<html><head><title>Hi</title><script>bad()</script></head><body><h1>A</h1><p>B &amp; C</p></body></html>"
        response = browser_mcp.Response(200, {"content-type": "text/html; charset=utf-8"}, html)
        with patch.object(browser_mcp, "_get", return_value=response):
            page = browser_mcp.fetch_page("https://example.org")
        self.assertEqual((page["title"], page["text"]), ("Hi", "A\nB & C"))

    def test_binary_files_are_refused(self):
        response = browser_mcp.Response(200, {"content-type": "application/zip"}, b"PK")
        with patch.object(browser_mcp, "_get", return_value=response), self.assertRaises(ValueError):
            browser_mcp.fetch_page("https://example.org")


class HardwareServerTest(unittest.TestCase):
    def test_top_processes_are_sorted_by_memory(self):
        output = "  1  1024 /sbin/launchd\n 22 20480 /Applications/My App.app/Contents/MacOS/My App\n"
        with patch.object(hardware_mcp.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, output, "")):
            top = hardware_mcp.list_top_memory_processes(1)
        self.assertEqual(top, [{"pid": 22, "name": "My App", "memory_mb": 20.0}])

    def test_only_loaded_models_can_be_unloaded(self):
        manager = "mcp_hub.servers.hardware_mcp.ModelManager"
        with patch(f"{manager}.running_models", return_value=[LoadedModel(name="a:1b", size_vram_gb=1.0)]), patch(f"{manager}.unload") as unload:
            with self.assertRaises(ValueError):
                hardware_mcp.unload_model("b:1b")
            unload.assert_not_called()
            hardware_mcp.unload_model("a:1b")
            unload.assert_called_once_with("a:1b")


if __name__ == "__main__":
    unittest.main()
