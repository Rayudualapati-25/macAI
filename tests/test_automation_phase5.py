import io
import json
import plistlib
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from automation.events import EventRule, FileEventWatcher
from automation.scheduler import TaskScheduler
from automation.workflows import execute_workflow, list_workflows, workflow_hardware_guard
from core import cli
from core.model_manager import LoadedModel, OllamaRequestError
from core.telemetry import HardwareSnapshot


class AutomationPhase5Test(unittest.TestCase):
    def test_file_event_watcher_detects_create_modify_delete_and_dispatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            watch_dir = root / "knowledge"
            watch_dir.mkdir()
            state_file = root / "fs_state.json"

            triggered = []
            watcher = FileEventWatcher(watch_dir=watch_dir, state_path=state_file)
            watcher.add_rule(
                EventRule(
                    name="md_rule",
                    glob_pattern="*.md",
                    kinds=("created", "modified", "deleted"),
                    handler=lambda evs: triggered.append([(e.kind, e.rel_path) for e in evs]) or len(evs),
                )
            )

            # Create
            f = watch_dir / "paper.md"
            f.write_text("v1\n", encoding="utf-8")
            r1 = watcher.scan_and_dispatch()
            self.assertEqual(r1["events"][0]["kind"], "created")
            self.assertEqual(triggered[-1], [("created", "paper.md")])

            # No changes -> zero events
            r2 = watcher.scan_and_dispatch()
            self.assertEqual(r2["events"], [])

            # Modify (change size)
            f.write_text("v1 + more research findings\n", encoding="utf-8")
            r3 = watcher.scan_and_dispatch()
            self.assertEqual(r3["events"][0]["kind"], "modified")

            # Delete
            f.unlink()
            r4 = watcher.scan_and_dispatch()
            self.assertEqual(r4["events"][0]["kind"], "deleted")

    def test_scheduler_seed_render_plists_run_and_memory_pressure_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "knowledge").mkdir()
            (root / "knowledge" / "a.md").write_text("M3 Max automation note\n", encoding="utf-8")

            with patch.dict("os.environ", {"PERSONAL_AI_ROOT": str(root)}):
                sched = TaskScheduler(
                    db_path=root / "scheduler.db",
                    plist_dir=root / "launchd",
                    launch_agents_dir=root / "fake_agents",
                )
                jobs = sched.seed_default_jobs()
                self.assertEqual(len(jobs), 3)

                rendered = sched.render_plists()
                self.assertEqual(len(rendered), 3)
                for p in rendered:
                    with open(p, "rb") as fh:
                        plist_data = plistlib.load(fh)
                    self.assertTrue(plist_data["Label"].startswith("com.personalai."))
                    self.assertIn("ProgramArguments", plist_data)

                # Invalid trigger must raise
                with self.assertRaises(ValueError):
                    sched.upsert_job(
                        job_id="bad",
                        workflow="hardware_guard",
                        trigger_type="interval",
                        trigger_config={"seconds": 5},
                    )

                # Run knowledge_watcher now (offline FTS5)
                sched.upsert_job(
                    job_id="knowledge_watcher",
                    workflow="ingest_knowledge",
                    trigger_type="watch_path",
                    trigger_config={"paths": [str(root / "knowledge")]},
                    params={"use_embeddings": False, "notify": False},
                )
                run_res = sched.run_job_now("knowledge_watcher")
                self.assertTrue(run_res["ok"], run_res)
                self.assertFalse(run_res["skipped"])

                # A job marked skip_under_memory_pressure is skipped cleanly
                sched.upsert_job(
                    job_id="morning_research_brief",
                    workflow="daily_research_brief",
                    trigger_type="calendar",
                    trigger_config={"hour": 8, "minute": 0},
                    skip_under_memory_pressure=True,
                )
                pressured = HardwareSnapshot(
                    os="Darwin",
                    chip="Apple M3 Max",
                    total_memory_gb=64.0,
                    estimated_available_memory_gb=3.0,
                    disk_free_gib=200.0,
                    disk_total_gib=926.0,
                    memory_pressure_high=True,
                )
                with patch("automation.scheduler.capture_hardware_snapshot", return_value=pressured):
                    skip_res = sched.run_job_now("morning_research_brief")
                self.assertTrue(skip_res["ok"])
                self.assertTrue(skip_res["skipped"])

                history = sched.recent_runs(limit=10)
                self.assertEqual(len(history), 2)
                self.assertTrue(history[0]["skipped"])

    def test_hardware_guard_unloads_heavy_model_but_keeps_embeddings(self):
        pressured = HardwareSnapshot(
            os="Darwin",
            chip="Apple M3 Max",
            total_memory_gb=64.0,
            estimated_available_memory_gb=4.0,
            disk_free_gib=200.0,
            disk_total_gib=926.0,
            memory_pressure_high=True,
        )
        loaded = [
            LoadedModel(name="qwen3.6:35b", size_vram_gb=22.0),
            LoadedModel(name="qwen3-embedding:0.6b", size_vram_gb=0.6),
        ]
        unloaded_calls = []
        with patch("automation.workflows.capture_hardware_snapshot", return_value=pressured):
            with patch("core.model_manager.ModelManager.running_models", return_value=loaded):
                with patch("core.model_manager.ModelManager.unload", side_effect=lambda m: unloaded_calls.append(m) or {}):
                    res = workflow_hardware_guard({"auto_unload": True, "notify": False})
        self.assertTrue(res.ok)
        self.assertEqual(unloaded_calls, ["qwen3.6:35b"])

    def test_daily_research_brief_workflow_mocked(self):
        fake_papers = [
            {
                "arxiv_id": "2602.00010",
                "cite_key": "turing2026local",
                "title": "Local Agentic Scheduling",
                "authors": ["Alan Turing"],
                "year": "2026",
                "abstract": "Efficient local task orchestration on Apple Silicon.",
                "url": "https://arxiv.org/abs/2602.00010",
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "knowledge").mkdir()
            with patch.dict("os.environ", {"PERSONAL_AI_ROOT": str(root)}):
                with patch("automation.workflows.research_search_arxiv", return_value=fake_papers):
                    res = execute_workflow(
                        "daily_research_brief",
                        {"topic": "Local Agentic Scheduling", "skip_llm": True, "notify": False},
                    )
            self.assertTrue(res.ok)
            self.assertEqual(res.data["papers"], 1)
            self.assertTrue((root / res.data["note"]["rel_path"]).is_file())

    def test_a_missing_model_does_not_stop_the_workflows(self):
        refused = OllamaRequestError("model 'x' not found")
        paper = {"cite_key": "a2026b", "title": "T", "year": "2026", "abstract": "A", "url": "https://arxiv.org/abs/1", "authors": []}
        pressured = HardwareSnapshot(
            os="Darwin", chip="M", total_memory_gb=64.0, estimated_available_memory_gb=4.0,
            disk_free_gib=200.0, disk_total_gib=926.0, memory_pressure_high=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            environment = {"PERSONAL_AI_ROOT": tmp, "OLLAMA_HOST_URL": "http://127.0.0.1:9"}
            (Path(tmp) / "knowledge").mkdir()
            with patch.dict("os.environ", environment), patch(
                "automation.workflows.research_search_arxiv", return_value=[paper]
            ), patch("automation.workflows.ModelRouter") as router, patch(
                "automation.workflows.capture_hardware_snapshot", return_value=pressured
            ), patch("core.model_manager.ModelManager.running_models", return_value=[LoadedModel("x", 9.0)]), patch(
                "core.model_manager.ModelManager.unload", side_effect=refused
            ):
                router.return_value.complete.side_effect = refused
                brief = execute_workflow("daily_research_brief", {"topic": "t"})
                guard = workflow_hardware_guard({})
        self.assertIn("not found", brief.summary)
        # The daily brief uses daily-brief-<date>.md, and this workflow must not replace it.
        self.assertNotIn("/daily-brief-", brief.data["note"]["rel_path"])
        self.assertIn("not found", guard.summary)
        self.assertNotIn("healthy", guard.summary)

    def test_the_hardware_guard_names_the_real_problem(self):
        slow = OllamaRequestError("The model did not answer within 5 seconds.")
        with patch("core.model_manager.ModelManager.running_models", side_effect=slow):
            guard = workflow_hardware_guard({})
        self.assertFalse(guard.ok)
        self.assertIn("did not answer within 5 seconds", guard.summary)
        self.assertNotIn("unloaded", guard.summary)

    def test_cli_automate_workflows_and_hardware_guard(self):
        self.assertGreaterEqual(len(list_workflows()), 5)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["automate", "workflows"])
        self.assertEqual(rc, 0)
        names = {w["name"] for w in json.loads(buf.getvalue())}
        self.assertIn("ingest_knowledge", names)
        self.assertIn("hardware_guard", names)


if __name__ == "__main__":
    unittest.main()
