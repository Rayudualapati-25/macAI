import io
import os
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.app import create_app
from api.guard import RateLimiter
from api.runs import RunManager, RunStore
from evaluations.store import EvaluationStore
from security.approvals import ApprovalStore

ROOT = Path(__file__).resolve().parent.parent
TOKEN = "test-token"
HEADERS = {"X-Personal-AI-Token": TOKEN}


def wait_for(check, seconds=5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError("Timed out")


class ApiCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "config").mkdir()
        for name in ("models.json", "permissions.json"):
            (self.root / "config" / name).write_text((ROOT / "config" / name).read_text("utf-8"), encoding="utf-8")
        env = patch.dict(os.environ, {"PERSONAL_AI_ROOT": tmp.name, "OLLAMA_HOST_URL": "http://127.0.0.1:9"})
        env.start()
        self.addCleanup(env.stop)
        self.release = threading.Event()
        self.jobs = {"goal": self.goal_job, "brief": lambda context: {"status": "completed", "text": "brief"},
                     "literature": self.broken_job, "evaluation": self.crashing_job}
        self.client = self.open_client()

    def open_client(self):
        client = TestClient(create_app(token=TOKEN, jobs=self.jobs), base_url="http://127.0.0.1:8765",
                            headers=HEADERS, raise_server_exceptions=False)
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        self.addCleanup(self.release.set)
        return client

    def goal_job(self, context):
        context.on_event("planned", {"steps": [{"id": "step-1", "title": "T", "agent": "general"}]})
        while context.params["goal"] == "wait" and not self.release.is_set():
            if context.should_stop():
                raise InterruptedError("stopped")
            time.sleep(0.01)
        return {"status": "completed", "text": f"did {context.params['goal']}"}

    def broken_job(self, context):
        raise RuntimeError("Cannot reach local Ollama")

    def crashing_job(self, context):
        raise TypeError("secret internals")

    def get(self, path, status=200):
        response = self.client.get(path)
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    def post(self, path, body, status=200):
        response = self.client.post(path, json=body)
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    def finished(self, run_id):
        return wait_for(lambda: (run := self.get(f"/api/runs/{run_id}")["data"])["status"] not in ("queued", "running") and run)


class GuardTest(ApiCase):
    def test_every_api_route_needs_the_token(self):
        paths = [p for p in self.client.app.openapi()["paths"] if p.startswith("/api")]
        self.assertGreater(len(paths), 10)
        for path in paths:
            for headers in ({"X-Personal-AI-Token": ""}, {"X-Personal-AI-Token": "wrong"}, {"X-Personal-AI-Token": "ü".encode()}):
                with self.subTest(path=path, headers=headers):
                    self.assertEqual(self.client.get(path, headers=headers).status_code, 401)
        self.assertEqual(self.client.post("/api/runs", json={}, headers={"X-Personal-AI-Token": "wrong"}).status_code, 401)

    def test_the_page_opens_without_the_token_and_does_not_contain_it(self):
        response = self.client.get("/", headers={"X-Personal-AI-Token": ""})
        self.assertEqual(response.status_code, 200)
        self.assertNotIn(TOKEN, response.text)

    def test_other_host_names_are_refused(self):
        for host in ("evil.test", "evil.test:8765", "127.0.0.1.evil.test", ""):
            with self.subTest(host=host):
                self.assertEqual(self.client.get("/", headers={"Host": host}).status_code, 400)
        self.assertEqual(self.client.get("/", headers={"Host": "localhost:8765"}).status_code, 200)

    def test_security_headers(self):
        for path in ("/", "/api/agents", "/static/app.js"):
            headers = self.client.get(path).headers
            with self.subTest(path=path):
                self.assertIn("default-src 'none'", headers["content-security-policy"])
                self.assertIn("frame-ancestors 'none'", headers["content-security-policy"])
                self.assertNotIn("unsafe", headers["content-security-policy"])
                self.assertEqual(headers["x-content-type-options"], "nosniff")
                self.assertEqual(headers["cache-control"], "no-store")

    def test_large_bodies_are_refused(self):
        self.assertEqual(self.client.post("/api/runs", content=b"x" * 200_000).status_code, 413)
        self.assertEqual(self.client.post("/api/runs", content=iter([b"x"])).status_code, 413)

    def test_no_api_documentation_is_served(self):
        for path in ("/docs", "/redoc", "/openapi.json"):
            self.assertEqual(self.client.get(path).status_code, 404)

    def test_rate_limit(self):
        limiter = RateLimiter(per_minute=2)
        self.assertEqual([limiter.allow(now=t) for t in (0, 1, 2, 61.5)], [True, True, False, True])

    def test_other_websites_cannot_use_up_the_limit_of_the_page(self):
        from_elsewhere = {"X-Personal-AI-Token": "", "Sec-Fetch-Site": "cross-site"}
        with patch("api.guard.REQUESTS_PER_MINUTE", 3):
            client = self.open_client()
            answers = [client.get("/static/icon.svg", headers=from_elsewhere).status_code for _ in range(4)]
            self.assertEqual(answers, [200, 200, 200, 429])
            self.assertEqual(client.get("/", headers={"X-Personal-AI-Token": ""}).status_code, 200)

    def test_too_many_requests_are_answered_with_429(self):
        with patch.object(RateLimiter, "allow", return_value=False):
            self.assertEqual(self.client.get("/api/agents").status_code, 429)

    def test_unexpected_errors_do_not_leak_details(self):
        with patch("api.routes.ApprovalStore", side_effect=TypeError("secret internals")):
            response = self.client.get("/api/approvals")
        self.assertEqual(response.status_code, 500)
        self.assertFalse(response.json()["success"])
        self.assertNotIn("secret", response.text)


class RunsTest(ApiCase):
    def test_a_goal_runs_and_its_result_is_kept(self):
        run = self.post("/api/runs", {"kind": "goal", "goal": "  say hi "})["data"]
        done = self.finished(run["id"])
        self.assertEqual((done["status"], done["result"]["text"]), ("completed", "did say hi"))
        self.assertEqual(done["events"][0]["kind"], "planned")
        listed = self.get("/api/runs")["data"]
        self.assertEqual((listed[0]["id"], listed[0]["title"]), (run["id"], "say hi"))

    def test_known_errors_are_shown_and_unknown_ones_are_not(self):
        run = self.finished(self.post("/api/runs", {"kind": "literature", "topic": "x"})["data"]["id"])
        self.assertEqual((run["status"], run["error"]), ("failed", "Cannot reach local Ollama"))
        with redirect_stderr(io.StringIO()):
            run = self.finished(self.post("/api/runs", {"kind": "evaluation"})["data"]["id"])
        self.assertEqual(run["status"], "failed")
        self.assertNotIn("secret", run["error"])

    def test_stopping_a_running_and_a_waiting_run(self):
        first = self.post("/api/runs", {"kind": "goal", "goal": "wait"})["data"]["id"]
        second = self.post("/api/runs", {"kind": "goal", "goal": "later"})["data"]["id"]
        wait_for(lambda: self.get(f"/api/runs/{first}")["data"]["status"] == "running")
        self.assertEqual(self.post(f"/api/runs/{second}/stop", {})["data"]["status"], "stopped")
        self.assertTrue(self.post(f"/api/runs/{first}/stop", {})["data"]["stopping"])
        self.assertEqual(self.finished(first)["status"], "stopped")
        self.assertEqual(self.get(f"/api/runs/{second}")["data"]["events"], [])
        self.post(f"/api/runs/{first}/stop", {}, status=400)

    def test_bad_requests(self):
        for body in ({}, {"kind": "goal"}, {"kind": "goal", "goal": "   "}, {"kind": "goal", "goal": "x" * 5000},
                     {"kind": "goal", "goal": "x", "agent": "wizard"}, {"kind": "shell", "goal": "x"},
                     {"kind": "literature", "topic": "x", "papers": 99}, {"kind": "evaluation", "trials": 0},
                     {"kind": "goal", "goal": "x", "surprise": 1}):
            with self.subTest(body=str(body)[:60]):
                answer = self.post("/api/runs", body, status=422)
                self.assertTrue(answer["error"])
        self.get("/api/runs/nope", status=404)

    def test_the_queue_is_limited(self):
        for _ in range(11):
            self.client.post("/api/runs", json={"kind": "goal", "goal": "wait"})
        self.assertIn("waiting", self.post("/api/runs", {"kind": "goal", "goal": "wait"}, status=400)["error"])

    def test_after_a_crash_dead_runs_are_marked_and_their_requests_closed(self):
        store, approvals = RunStore(), ApprovalStore()
        dead = store.create("goal", "t", {"goal": "x"})["id"]
        for run_id in (dead, "started-in-a-terminal"):
            approvals.create(agent="coding", tool="write_file", arguments={}, wait_seconds=60, run_id=run_id)
        self.open_client()
        self.assertEqual(store.get(dead)["status"], "interrupted")
        self.assertEqual([request.run_id for request in approvals.pending()], ["started-in-a-terminal"])

    def test_closing_starts_nothing_new_and_says_what_was_cut_off(self):
        started = []

        def job(context):
            started.append(context.params["name"])
            wait_for(context.should_stop)
            raise InterruptedError

        for stopped_by_user, expected in ((False, "interrupted"), (True, "stopped")):
            with self.subTest(expected=expected):
                manager = RunManager(RunStore(self.root / f"{expected}.db"), {"goal": job})
                manager.start()
                first, waiting = (manager.submit("goal", name, {"name": name})["id"] for name in (expected, "waiting"))
                wait_for(lambda name=expected: name in started)
                if stopped_by_user:
                    manager.stop(waiting)
                    manager.stop(first)
                    wait_for(lambda m=manager, run_id=first: m.get(run_id)["status"] == "stopped")
                manager.close()
                self.assertEqual([manager.get(run_id)["status"] for run_id in (first, waiting)], [expected, expected])
        self.assertNotIn("waiting", started)


class DataTest(ApiCase):
    def test_answers_use_one_shape(self):
        body = self.get("/api/agents")
        self.assertEqual(set(body), {"success", "data", "error", "metadata"})
        tools = {t["name"]: t["asks_first"] for a in body["data"] if a["name"] == "coding" for t in a["tools"]}
        self.assertTrue(tools["write_file"])
        self.assertFalse(tools["read_file"])

    def test_approvals(self):
        request = ApprovalStore().create(agent="coding", tool="write_file", arguments={"a": 1}, wait_seconds=60)
        self.assertEqual(self.get("/api/approvals")["data"][0]["tool"], "write_file")
        self.assertEqual(self.post(f"/api/approvals/{request.id}", {"approved": True})["data"]["status"], "approved")
        self.post(f"/api/approvals/{request.id}", {"approved": False}, status=400)
        self.post("/api/approvals/999", {"approved": True}, status=404)
        self.post(f"/api/approvals/{request.id}", {"approved": "yes please"}, status=422)

    def test_deadlines(self):
        due = (date.today() + timedelta(days=3)).isoformat()
        self.post("/api/deadlines", {"title": "Paper", "due": due})
        listed = self.get("/api/deadlines")["data"]
        self.assertEqual((listed[0]["title"], listed[0]["days_left"]), ("Paper", 3))
        self.post("/api/deadlines", {"title": "Paper", "due": "someday"}, status=400)
        self.post("/api/deadlines/remove", {"title": "Paper", "due": due})
        self.assertEqual(self.get("/api/deadlines")["data"], [])
        self.post("/api/deadlines/remove", {"title": "Paper", "due": due}, status=404)

    def test_newest_brief(self):
        self.assertIsNone(self.get("/api/brief")["data"])
        notes = self.root / "knowledge" / "notes"
        notes.mkdir(parents=True)
        (notes / "daily-brief-2026-12-21.md").write_text("old", encoding="utf-8")
        (notes / "daily-brief-2026-12-22.md").write_text("new", encoding="utf-8")
        self.assertEqual(self.get("/api/brief")["data"], {"date": "2026-12-22", "text": "new"})

    def test_evaluations(self):
        summary = {"id": "e1", "started_at": "2026", "suite_version": "v", "trials": 1}
        store = EvaluationStore()
        store.save(summary, [{"case_id": "a", "passed": True}])
        store.save({**summary, "id": "e2"}, [{"case_id": "a", "passed": False}])
        self.assertEqual(len(self.get("/api/evaluations")["data"]), 2)
        self.assertEqual(self.get("/api/evaluations/e1")["data"]["results"][0]["case_id"], "a")
        self.assertEqual(self.get("/api/evaluations/compare/e1/e2")["data"]["worse"], ["a"])
        self.get("/api/evaluations/nope", status=404)

    def test_system_works_while_ollama_is_off(self):
        data = self.get("/api/system")["data"]
        self.assertFalse(data["ollama_online"])
        self.assertGreater(data["hardware"]["disk_free_gib"], 0)
        self.assertEqual((data["roles"][0]["role"], data["roles"][0]["wanted"]), ("main", "qwen3.6:35b"))
        self.assertEqual(self.get("/api/jobs")["data"]["jobs"], [])
        self.assertEqual(self.get("/api/audit")["data"], [])


if __name__ == "__main__":
    unittest.main()
