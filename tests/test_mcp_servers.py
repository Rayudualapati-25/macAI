import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mcp_hub.servers import filesystem_mcp, macos_mcp, python_mcp, research_mcp, terminal_mcp

SAMPLE_ARXIV = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2601.00123v1</id>
    <published>2026-01-15T00:00:00Z</published>
    <title>Unified Memory MoE Scheduling on Apple Silicon</title>
    <summary>We optimize sparse MoE scheduling for M-series unified memory.</summary>
    <author><name>Grace Hopper</name></author>
    <category term="cs.DC"/>
    <link title="pdf" href="https://arxiv.org/pdf/2601.00123v1" type="application/pdf"/>
  </entry>
</feed>
"""


class NativeMCPServersTest(unittest.TestCase):
    def test_filesystem_mcp_read_search_write_edit_and_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "core").mkdir()
            (root / "core" / "secret.py").write_text("x = 1\n", encoding="utf-8")
            (root / "knowledge").mkdir()
            (root / "knowledge" / "intro.md").write_text("# Intro\nApple Silicon MCP\n", encoding="utf-8")

            with patch.dict("os.environ", {"PERSONAL_AI_ROOT": str(root)}):
                listing = filesystem_mcp.fs_list_dir("", max_depth=2)
                self.assertIn("knowledge/intro.md", listing)

                excerpt = filesystem_mcp.fs_read_file("knowledge/intro.md", 1, 2)
                self.assertIn("2: Apple Silicon MCP", excerpt["content"])

                hits = filesystem_mcp.fs_search_text("apple silicon")
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0]["line"], 2)

                written = filesystem_mcp.fs_write_file("knowledge/new.md", "hello world\n")
                self.assertEqual(written["path"], "knowledge/new.md")

                edited = filesystem_mcp.fs_edit_file("knowledge/new.md", "world", "M3 Max")
                self.assertEqual(edited["replacements"], 1)
                self.assertIn("M3 Max", (root / "knowledge" / "new.md").read_text(encoding="utf-8"))

                # Must block writing outside permitted workspaces (e.g. core/)
                with self.assertRaises(ValueError):
                    filesystem_mcp.fs_write_file("core/hack.py", "print(1)", overwrite=True)
                # Must block path traversal
                with self.assertRaises(ValueError):
                    filesystem_mcp.fs_read_file("../etc/passwd")

    def test_search_does_not_follow_links_out_of_the_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, outside = Path(tmp, "project"), Path(tmp, "outside.txt")
            (root / "knowledge").mkdir(parents=True)
            outside.write_text("private words", encoding="utf-8")
            (root / "knowledge" / "link.txt").symlink_to(outside)
            (root / "knowledge" / "own.txt").write_text("private words", encoding="utf-8")
            with patch.dict("os.environ", {"PERSONAL_AI_ROOT": str(root)}):
                hits = filesystem_mcp.fs_search_text("private words")
        self.assertEqual([h["path"] for h in hits], ["knowledge/own.txt"])

    def test_terminal_mcp_allowlist(self):
        allowed = terminal_mcp.terminal_allowed_commands()
        names = {c["name"] for c in allowed}
        self.assertIn("ollama_list", names)
        self.assertIn("uptime", names)

        res = terminal_mcp.terminal_run("uptime")
        self.assertTrue(res["ok"])
        self.assertTrue(len(res["stdout"]) > 0)

        with self.assertRaises(ValueError):
            terminal_mcp.terminal_run("rm_rf_root")

    def test_python_mcp_sandbox_execution_and_ast_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict("os.environ", {"PERSONAL_AI_ROOT": tmp}):
                ok = python_mcp.python_run_experiment("import math, statistics\nprint(statistics.mean([10, 20, 30]), math.sqrt(16))")
                self.assertTrue(ok["ok"], ok)
                self.assertFalse(ok["blocked"])
                self.assertIn("20", ok["stdout"])
                self.assertIn("4.0", ok["stdout"])

                for bad_code in (
                    "import subprocess\nsubprocess.run(['ls'])",
                    "import os\nos.system('whoami')",
                    "open('/etc/passwd').read()",
                    "eval('1+1')",
                    "x = ().__class__.__subclasses__()",
                ):
                    blocked = python_mcp.python_run_experiment(bad_code)
                    self.assertFalse(blocked["ok"])
                    self.assertTrue(blocked["blocked"], bad_code)

    def test_research_mcp_arxiv_bibtex_and_notes(self):
        papers = research_mcp.parse_arxiv_atom(SAMPLE_ARXIV)
        self.assertEqual(len(papers), 1)
        self.assertEqual(papers[0]["cite_key"], "hopper2026unified")
        self.assertEqual(papers[0]["url"], "https://arxiv.org/abs/2601.00123v1")

        bib = research_mcp.research_build_bibtex(
            cite_key="hopper2026unified",
            title="Unified Memory MoE",
            authors=["Grace Hopper"],
            year="2026",
            url="https://arxiv.org/abs/2601.00123v1",
        )
        self.assertIn("@article{hopper2026unified,", bib)
        self.assertIn("Grace Hopper", bib)

        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict("os.environ", {"PERSONAL_AI_ROOT": tmp}):
                note = research_mcp.research_save_note(
                    slug="MoE Unified",
                    title="MoE Unified",
                    summary="Summary text.",
                    key_findings=["Lower latency"],
                    citations=["hopper2026unified"],
                )
                self.assertEqual(note["rel_path"], "knowledge/notes/moe-unified.md")
                saved = (Path(tmp) / note["rel_path"]).read_text(encoding="utf-8")
                self.assertIn("Lower latency", saved)

    def test_every_paper_gets_a_usable_key(self):
        def key(author, title):
            feed = SAMPLE_ARXIV.replace("Grace Hopper", author).replace("Unified Memory MoE Scheduling on Apple Silicon", title)
            return research_mcp.parse_arxiv_atom(feed)[0]["cite_key"]

        self.assertEqual(key("Jos\u00e9 M\u00fcller", "\u00c9tude"), "muller2026etude")
        self.assertEqual(key("\u674e\u660e", "\u6df1\u5ea6"), "anon2026paper")
        self.assertEqual(key("Jan Wo\u0142k", "Stra\u00dfe"), "wolk2026strasse")
        self.assertEqual(key("A \u00d8deg\u00e6rd", "\u0110i\u1ec1u"), "odegaerd2026dieu")

    def test_outside_searches_have_a_limited_size_and_shape(self):
        with patch.object(research_mcp, "_http_get", side_effect=AssertionError("nothing may be sent")):
            for doi in ("not-a-doi", "10.1/", "10.1234/two words", "10.1234/" + "x" * 500, "private/notes"):
                with self.subTest(doi=doi[:20]), self.assertRaises(ValueError):
                    research_mcp.research_lookup_doi(doi)
            with self.assertRaises(ValueError):
                research_mcp.research_search_arxiv("word " * 200)

    @unittest.skipUnless(sys.platform == "darwin", "needs osascript")
    def test_notification_text_is_never_run_as_a_script(self):
        # The same call without the banner, so running the tests does not disturb anyone.
        silent = "on run argv\nreturn item 1 of argv\nend run"
        with tempfile.TemporaryDirectory() as tmp, patch.object(macos_mcp, "NOTIFY_SCRIPT", silent):
            marker = Path(tmp) / "ran"
            result = macos_mcp.macos_notify("-e", f'property x : (do shell script "touch {marker}")')
            self.assertFalse(marker.exists())
        self.assertTrue(result["ok"], result)

    def test_macos_mcp_status_and_allowlists(self):
        status = macos_mcp.macos_system_status()
        self.assertIn("hardware", status)
        self.assertIn("binaries", status)
        self.assertIn("allowlist", status)

        with self.assertRaises(ValueError):
            macos_mcp.macos_open_app("NotAnApprovedAppXYZ")
        with self.assertRaises(ValueError):
            macos_mcp.macos_run_shortcut("NotAnApprovedShortcutXYZ")


if __name__ == "__main__":
    unittest.main()
