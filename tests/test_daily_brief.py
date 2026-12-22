import io
import json
import os
import ssl
import subprocess
import tempfile
import unittest
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from automation.daily_brief.activity import collect_activity
from automation.daily_brief.config import BriefConfig, Topic, load_config
from automation.daily_brief.deadlines import add_deadline, remove_deadline, upcoming_deadlines
from automation.daily_brief.papers import collect_papers
from automation.daily_brief.runner import run_daily_brief
from automation.daily_brief.store import BriefStore
from core.cli import main
from core.errors import NotFoundError
from mcp_hub.servers.research_mcp import _http_get, build_arxiv_query

TODAY = date(2026, 12, 22)


def paper(pid="2612.00001v1", title="A Paper", published="2026-12-21T10:00:00Z"):
    return {"arxiv_id": pid, "title": title, "published": published, "authors": ["Ada Lovelace"],
            "abstract": "We study things.", "cite_key": "lovelace2026a", "year": "2026", "url": "", "pdf_url": ""}


def config(**kw):
    base = {"topics": (Topic("Weather", 'ti:"weather forecasting"'),), "project_dirs": (), "papers_per_topic": 3,
            "max_paper_age_days": 14, "deadline_window_days": 21}
    return BriefConfig(**{**base, **kw})


class TempRootCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "config").mkdir()
        (self.root / "knowledge").mkdir()
        env = patch.dict(os.environ, {"PERSONAL_AI_ROOT": str(self.root)})
        env.start()
        self.addCleanup(env.stop)
        self.store = BriefStore(self.root / "brief.db")


class QueryTest(unittest.TestCase):
    def test_plain_words_must_all_match(self):
        self.assertEqual(build_arxiv_query("local LLM and agents"), "all:local AND all:LLM AND all:agents")

    def test_fielded_query_is_untouched(self):
        self.assertEqual(build_arxiv_query('ti:"weather forecasting" AND cat:cs.LG'), 'ti:"weather forecasting" AND cat:cs.LG')

    def test_empty_query_rejected(self):
        with self.assertRaises(ValueError):
            build_arxiv_query("  ")


class ConfigTest(TempRootCase):
    def write(self, name, data):
        (self.root / "config" / name).write_text(json.dumps(data), encoding="utf-8")

    def test_local_file_overrides_shared_defaults(self):
        self.write("daily_brief.json", {"topics": [{"name": "A", "query": "a"}], "papers_per_topic": 3})
        self.write("daily_brief.local.json", {"project_dirs": ["~/Work"]})
        cfg = load_config()
        self.assertEqual(cfg.topics[0].name, "A")
        self.assertEqual(cfg.project_dirs, (Path.home() / "Work",))

    def test_bad_values_fail_clearly(self):
        for bad in ({"topics": [{"name": "A"}]}, {"papers_per_topic": 0}, {"papers_per_topic": "x"}, {"topics": "A"}, []):
            with self.subTest(bad=bad):
                self.write("daily_brief.json", bad)
                with self.assertRaises(ValueError):
                    load_config()


class PapersTest(TempRootCase):
    def collect(self, results, day=TODAY, **kw):
        return collect_papers(config(**kw), self.store, day, search=lambda *a, **k: results, sleep=lambda s: None)

    def test_paper_shown_yesterday_is_not_repeated_even_as_new_version(self):
        self.store.mark_shown(["2612.00001"], TODAY - timedelta(days=1))
        found, warnings = self.collect([paper("2612.00001v2"), paper("2612.00002v1", "New")])
        self.assertEqual([p.title for p in found], ["New"])
        self.assertEqual(warnings, [])

    def test_rerun_same_day_keeps_todays_papers(self):
        self.store.mark_shown(["2612.00001"], TODAY)
        self.assertEqual(len(self.collect([paper()])[0]), 1)

    def test_old_papers_dropped(self):
        self.assertEqual(self.collect([paper(published="2026-01-01T00:00:00Z")])[0], [])

    def test_same_paper_in_two_topics_listed_once(self):
        found, _ = self.collect([paper()], topics=(Topic("A", "a"), Topic("B", "b")))
        self.assertEqual(len(found), 1)

    def test_network_failure_retried_then_reported(self):
        calls = []

        def fail(*a, **k):
            calls.append(1)
            raise urllib.error.URLError("offline")

        found, warnings = collect_papers(config(), self.store, TODAY, search=fail, sleep=lambda s: None)
        self.assertEqual(found, [])
        self.assertEqual(len(calls), 3)
        self.assertIn("Weather", warnings[0])


    def failing_calls(self, error):
        calls = []

        def fail(*a, **k):
            calls.append(1)
            raise error

        topics = (Topic("A", "a"), Topic("B", "b"))
        collect_papers(config(topics=topics), self.store, TODAY, search=fail, sleep=lambda s: None)
        return len(calls)

    def test_only_first_topic_waits_for_network(self):
        self.assertEqual(self.failing_calls(urllib.error.URLError("offline")), 4)

    def test_certificate_errors_are_not_retried(self):
        self.assertEqual(self.failing_calls(urllib.error.URLError(ssl.SSLCertVerificationError("bad"))), 2)


class HttpTest(unittest.TestCase):
    def test_requests_verify_against_bundled_certificates(self):
        with patch("mcp_hub.servers.research_mcp.urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = b"ok"
            self.assertEqual(_http_get("https://example.org"), "ok")
        context = urlopen.call_args.kwargs["context"]
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(context.get_ca_certs())


class ActivityTest(TempRootCase):
    def git(self, repo, *args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo, check=True, capture_output=True)

    def test_reports_commits_uncommitted_work_and_plain_folders(self):
        work = self.root / "work"
        repo, plain, quiet = work / "repo", work / "plain", work / "quiet"
        for d in (repo, plain, quiet):
            d.mkdir(parents=True)
        self.git(repo, "init", "-q")
        (repo / "a.txt").write_text("a")
        self.git(repo, "add", ".")
        self.git(repo, "commit", "-qm", "add a")
        (repo / "b.txt").write_text("b")
        (plain / "notes.md").write_text("n")
        old = quiet / "old.md"
        old.write_text("o")
        os.utime(old, (0, 0))
        found, warnings = collect_activity((work,), datetime.now() - timedelta(days=1))
        by_name = {a.name: a for a in found}
        self.assertEqual(by_name["repo"].commits, ("add a",))
        self.assertEqual(by_name["repo"].uncommitted, 1)
        self.assertEqual(by_name["plain"].changed_files, ("notes.md",))
        self.assertNotIn("quiet", by_name)
        self.assertEqual(warnings, [])

    def test_missing_folder_is_reported(self):
        _, warnings = collect_activity((self.root / "nope",), datetime.now())
        self.assertIn("nope", warnings[0])


class DeadlinesTest(TempRootCase):
    def test_add_and_window(self):
        add_deadline("Paper due", "2026-12-24", today=TODAY)
        add_deadline("Far away", "2027-06-01", today=TODAY)
        found = upcoming_deadlines(TODAY, 21)
        self.assertEqual([(d.title, d.days_left(TODAY)) for d in found], [("Paper due", 2)])

    def test_the_same_deadline_is_kept_once_and_can_be_removed(self):
        for title in ("Paper due", "Paper  due", "Other"):
            add_deadline(title, "2026-12-24", today=TODAY)
        self.assertEqual([d.title for d in upcoming_deadlines(TODAY, 21)], ["Paper due", "Other"])
        self.assertEqual(remove_deadline(" paper due", "2026-12-24").title, "Paper due")
        self.assertEqual([d.title for d in upcoming_deadlines(TODAY, 21)], ["Other"])
        for title, due in (("Paper due", "2026-12-24"), ("Other", "2026-12-25"), ("Other", "someday")):
            with self.subTest(title=title, due=due), self.assertRaises(NotFoundError):
                remove_deadline(title, due)

    def test_the_exact_title_is_removed_first(self):
        for title in ("Exam", "exam"):
            add_deadline(title, "2026-12-24", today=TODAY)
        self.assertEqual(remove_deadline("exam", "2026-12-24").title, "exam")
        self.assertEqual([d.title for d in upcoming_deadlines(TODAY, 21)], ["Exam"])

    def test_a_title_typed_into_the_file_can_be_removed(self):
        path = self.root / "config" / "deadlines.local.json"
        path.write_text('[{"title": "Thesis  draft ", "due": "2026-12-24"}]', encoding="utf-8")
        remove_deadline("Thesis draft", "2026-12-24")
        self.assertEqual(upcoming_deadlines(TODAY, 21), [])

    def test_changes_at_the_same_time_are_all_kept(self):
        with ThreadPoolExecutor(20) as pool:
            list(pool.map(lambda n: add_deadline(f"Deadline {n}", "2026-12-24", today=TODAY), range(20)))
        self.assertEqual(len(upcoming_deadlines(TODAY, 21)), 20)

    def test_from_the_terminal(self):
        with redirect_stdout(io.StringIO()) as shown:
            self.assertEqual(main(["brief", "--add-deadline", "Paper", "2099-01-01"]), 0)
            self.assertEqual(main(["brief", "--remove-deadline", "Paper", "2099-01-01"]), 0)
        self.assertEqual(shown.getvalue(), "Added: Paper, due 2099-01-01\nRemoved: Paper, due 2099-01-01\n")
        with redirect_stderr(io.StringIO()) as problem:
            self.assertEqual(main(["brief", "--remove-deadline", "Paper", "2099-01-01"]), 1)
        self.assertIn("no deadline", problem.getvalue())

    def test_invalid_rejected(self):
        for title, due in (("", "2026-12-24"), ("x", "24/12/2026"), ("x", "2026-12-01")):
            with self.subTest(due=due), self.assertRaises(ValueError):
                add_deadline(title, due, today=TODAY)


class RunnerTest(TempRootCase):
    def run_brief(self, results=None, *, search=None, summarize=lambda papers: ("", ""), day=TODAY):
        return run_daily_brief(
            config=config(), store=self.store, now=datetime(day.year, day.month, day.day, 8),
            search=search or (lambda *a, **k: results), summarize=summarize, sleep=lambda s: None)

    def test_writes_note_with_all_sections(self):
        add_deadline("Paper due", "2026-12-24", today=TODAY)
        res = self.run_brief([paper(title="Sharp Images")], summarize=lambda p: ("Digest text", "qwen"))
        text = (self.root / res.rel_path).read_text(encoding="utf-8")
        for expected in ("Paper due", "in 2 days", "[Sharp Images](https://arxiv.org/abs/2612.00001)", "Digest text", "qwen"):
            self.assertIn(expected, text)
        self.assertTrue(res.ok)

    def test_next_day_does_not_repeat_and_rerun_is_stable(self):
        first = self.run_brief([paper()])
        self.assertEqual(self.run_brief([paper()]).papers, first.papers)
        self.assertEqual(self.run_brief([paper()], day=TODAY + timedelta(days=1)).papers, 0)

    def test_total_search_failure_is_not_ok_and_is_visible(self):
        def fail(*a, **k):
            raise urllib.error.URLError("offline")

        res = self.run_brief(search=fail)
        self.assertFalse(res.ok)
        self.assertIn("offline", (self.root / res.rel_path).read_text(encoding="utf-8"))

    def test_model_failure_still_produces_brief(self):
        def broken(papers):
            raise RuntimeError("no model")

        res = self.run_brief([paper()], summarize=broken)
        self.assertTrue(res.ok)
        self.assertIn("no model", (self.root / res.rel_path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
