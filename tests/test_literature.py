import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from agents.literature import write_literature_report
from core.model_manager import OllamaUnavailableError
from core.text import plain_line, without_links
from mcp_hub.servers.research_mcp import research_build_bibtex
from tests.fakes import reply


def paper(key, title="A title", **extra):
    return {
        "arxiv_id": "2601.1", "cite_key": key, "title": title, "authors": ["Ada Lovelace"], "year": "2026",
        "published": "2026-01-01", "abstract": f"Abstract of {title}", "url": "https://arxiv.org/abs/2601.1", **extra,
    }


class FakeRouter:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, request):
        self.prompts.append(request.prompt)
        answer = self.replies[len(self.prompts) - 1]
        if isinstance(answer, Exception):
            raise answer
        return reply(answer)


class LiteratureTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict("os.environ", {"PERSONAL_AI_ROOT": tmp.name})
        env.start()
        self.addCleanup(env.stop)

    def write(self, *replies, papers=None, **options):
        self.router = FakeRouter(*replies)
        found = [paper("a2026one", "First"), paper("b2026two", "Second")] if papers is None else papers
        return write_literature_report(
            "graph nets", router=self.router, search=lambda query, **kw: found, today=date(2026, 12, 22), **options
        )

    def test_report_and_references_are_saved(self):
        report = self.write("Both help [a2026one]. One is faster [a2026one, b2026two].")
        self.assertTrue(report.ok)
        self.assertEqual(report.cited, ("a2026one", "b2026two"))
        note = (self.root / report.rel_path).read_text("utf-8")
        self.assertIn("Both help [a2026one]", note)
        self.assertIn("https://arxiv.org/abs/2601.1", note)
        self.assertIn("abstracts", note)
        bib = (self.root / report.bib_path).read_text("utf-8")
        self.assertEqual(bib.count("@article{"), 2)
        self.assertEqual(report.rel_path, "knowledge/notes/literature-graph-nets-2026-12-22.md")

    def test_invented_reference_is_sent_back_once(self):
        report = self.write("Great [zzz2020fake].", "Fixed [a2026one].")
        self.assertTrue(report.ok)
        self.assertIn("zzz2020fake", self.router.prompts[1])
        self.assertNotIn("zzz2020fake", (self.root / report.rel_path).read_text("utf-8"))

    def test_invented_reference_that_stays_is_marked(self):
        report = self.write("Great [zzz2020fake].", "Still [zzz2020fake] and [a2026one].")
        self.assertFalse(report.ok)
        self.assertIn("zzz2020fake", " ".join(report.problems))
        self.assertIn("## Problems", (self.root / report.rel_path).read_text("utf-8"))

    def test_every_style_of_invented_reference_is_noticed(self):
        for fake in ("[Smith et al., 2023]", "[fake2023net](https://x.test)", "[fake 2023]", "[a2026one; Lee, 2020]", "[12]",
                     "[1, 2]", "[1\u20133]", "[4-6]", "[arXiv:2305.11111]", "[Smith et al.]"):
            with self.subTest(fake=fake):
                report = self.write(f"True [a2026one]. False {fake}.", f"True [a2026one]. False {fake}.")
                self.assertFalse(report.ok)
                self.assertEqual(report.cited, ("a2026one",))

    def test_a_place_inside_a_paper_and_plain_brackets_are_fine(self):
        report = self.write("Good [a2026one, Sec. 3] and [b2026two; a2026one]. Values lie in [0, 1] [sic].")
        self.assertEqual((report.ok, report.problems), (True, ()))
        self.assertEqual(report.cited, ("a2026one", "b2026two"))

    def test_text_without_references_is_not_accepted(self):
        report = self.write("No sources.", "Still none.")
        self.assertFalse(report.ok)
        self.assertIn("no paper", report.problems[0])

    def test_papers_with_the_same_key_get_different_keys(self):
        report = self.write("x [a2026onea] y [a2026oneb]", papers=[paper("a2026one", "P"), paper("a2026one", "Q")])
        self.assertTrue(report.ok)
        self.assertEqual(report.cited, ("a2026onea", "a2026oneb"))

    def test_links_and_html_from_abstracts_do_not_reach_the_note(self):
        report = self.write('Good [a2026one]. ![x](https://evil.test/?q=1) [click](https://evil.test) <img src="//evil.test">')
        note = (self.root / report.rel_path).read_text("utf-8")
        self.assertNotIn("evil.test/", note)
        self.assertNotIn("(https://evil.test", note)
        self.assertNotRegex(note, r"(?<!\\)<img")

    def test_no_form_of_image_or_link_survives(self):
        for hidden in ("![p][r]\n\n[r]: https://evil.test/x?d=1", "![r]\n\n  [r]: <https://evil.test/x>", "<https://evil.test/x>",
                       "![a](https://evil.test/(x))", "[![a](https://evil.test/x)](https://evil.test/y)", "see https://evil.test/x",
                       "[go [now]](shortcuts://run?name=X)", "[a [b] c](//evil.test/x)", "- [r]: //evil.test/x", "1. [r]: //evil.test/x"):
            with self.subTest(hidden=hidden):
                cleaned = without_links(f"Good [a2026one].\n\n{hidden}\n\nEnd.")
                self.assertNotRegex(cleaned, r"(?<!\\)!\[|https?://|(?<!\\)<|\]\(|(?m:^[\s>*+\-\d.)]*\[[^\]]+\]:)")
                self.assertIn("Good [a2026one].", cleaned)
                self.assertIn("End.", cleaned)

    def test_text_that_is_already_escaped_stays_harmless(self):
        # An even number of backslashes before a bracket would make it active again.
        for text in (r"\<img src=//evil.test/x>", r"\\<img src=//evil.test/x>", r"!\[a\](//evil.test/x)"):
            for clean in (plain_line, without_links):
                with self.subTest(text=text, clean=clean.__name__):
                    self.assertNotRegex(clean(text), r"(?<!\\)(?:\\\\)*<img|(?<!\\)(?:\\\\)*\]\(")

    def test_nothing_found_and_empty_topic(self):
        with self.assertRaises(ValueError):
            self.write(papers=[])
        with self.assertRaises(ValueError):
            write_literature_report("  ", router=FakeRouter())

    def test_model_offline_is_an_error_not_an_empty_note(self):
        with self.assertRaises(OllamaUnavailableError):
            self.write(OllamaUnavailableError("offline"))
        self.assertFalse((self.root / "knowledge").exists())


class BibtexTest(unittest.TestCase):
    def build(self, title):
        return research_build_bibtex("k", title, ["A B"], "2026", url="https://x.test/a%20b_c")

    def test_special_characters_do_not_break_latex(self):
        bib = self.build("R&D: 50% better #1")
        self.assertIn(r"R\&D: 50\% better \#1", bib)
        self.assertIn("https://x.test/a%20b_c", bib)

    def test_math_in_titles_is_kept_and_stray_braces_are_dropped(self):
        self.assertIn(r"$\mathcal{O}(n)$ attention", self.build(r"$\mathcal{O}(n)$ attention"))
        bib = self.build("Broken { title")
        self.assertEqual(bib.count("{"), bib.count("}"))


if __name__ == "__main__":
    unittest.main()
