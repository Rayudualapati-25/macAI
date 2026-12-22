"""Runs the JavaScript tests of the dashboard, if Node is installed."""
import shutil
import subprocess
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent / "dashboard.test.mjs"


@unittest.skipUnless(shutil.which("node"), "Node is not installed")
class DashboardTest(unittest.TestCase):
    def test_javascript(self):
        done = subprocess.run(["node", "--test", str(TESTS)], capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


if __name__ == "__main__":
    unittest.main()
