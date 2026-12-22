import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from core import cli
from core.telemetry import MetricsStore, capture_hardware_snapshot

ROOT = Path(__file__).resolve().parent.parent


class TelemetryAndCLITest(unittest.TestCase):
    def test_no_top_level_mcp_package_shadowing(self):
        self.assertFalse((ROOT / "mcp").exists(), "Top-level mcp/ would shadow the official mcp Python SDK.")
        self.assertTrue((ROOT / "mcp_hub").is_dir())

    def test_models_config_matches_three_model_spec(self):
        cfg = json.loads((ROOT / "config" / "models.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["tiers"]["main"]["model"], "qwen3.6:35b")
        self.assertEqual(cfg["tiers"]["fast"]["model"], "qwen3.5:9b")
        self.assertEqual(cfg["tiers"]["embed"]["model"], "qwen3-embedding:0.6b")

    def test_failed_calls_do_not_lower_the_average_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MetricsStore(db_path=Path(tmp) / "m.db")
            for seconds, success in ((4.0, True), (0.0, False)):
                store.record(
                    task_type="auto", complexity_score=0.2, chosen_tier="fast", chosen_model="m", fallback_used=False,
                    prompt_chars=1, context_window=1, wall_seconds=seconds, success=success,
                )
            row = store.summary_by_model()[0]
        self.assertEqual((row["calls"], row["successes"], row["avg_wall_seconds"]), (2, 1, 4.0))

    def test_network_problems_are_shown_as_one_line(self):
        shown = io.StringIO()
        with patch("core.cli.ModelManager.list_models", side_effect=OSError("network is down")), redirect_stderr(shown):
            self.assertEqual(cli.main(["models"]), 1)
        self.assertEqual(shown.getvalue(), "Error: network is down\n")

    def test_hardware_snapshot_returns_valid_values(self):
        snap = capture_hardware_snapshot()
        self.assertGreater(snap.disk_free_gib, 0)
        self.assertTrue(len(snap.chip) > 0)

    def test_cli_route_and_history_commands(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["route", "Classify this sentence into one word"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["tier"], "fast")
        self.assertEqual(data["configured_model"], "qwen3.5:9b")

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = cli.main(["route", "Design a falsifiable benchmark and prove memory complexity bounds", "--tools"])
        self.assertEqual(rc2, 0)
        data2 = json.loads(buf2.getvalue())
        self.assertEqual(data2["tier"], "main")
        self.assertEqual(data2["configured_model"], "qwen3.6:35b")

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "m.db"
            store = MetricsStore(db_path=db)
            store.record(
                task_type="auto",
                complexity_score=0.2,
                chosen_tier="fast",
                chosen_model="qwen3.5:9b",
                fallback_used=False,
                prompt_chars=42,
                context_window=16384,
                wall_seconds=0.25,
                decode_tokens_per_sec=95.0,
            )
            with patch("core.cli.MetricsStore", return_value=store):
                buf3 = io.StringIO()
                with redirect_stdout(buf3):
                    rc3 = cli.main(["history", "--limit", "5"])
                self.assertEqual(rc3, 0)
                hist = json.loads(buf3.getvalue())
                self.assertEqual(len(hist["recent"]), 1)
                self.assertEqual(hist["summary"][0]["avg_decode_tok_s"], 95.0)


if __name__ == "__main__":
    unittest.main()
