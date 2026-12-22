import http.client
import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from core.model_manager import (
    ModelManager,
    OllamaRequestError,
    encode_image_b64,
    extract_json,
    split_thinking,
)


class _FakeHTTPResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class ModelManagerTest(unittest.TestCase):
    def test_split_thinking_and_extract_json(self):
        cleaned, thought = split_thinking("<think>derive step 1</think>\nFinal result", explicit_thinking="extra")
        self.assertEqual(cleaned, "Final result")
        self.assertIn("extra", thought)
        self.assertIn("derive step 1", thought)

        parsed = extract_json("Output:\n```json\n{\"tier\": \"main\", \"score\": 0.8}\n```")
        self.assertEqual(parsed["tier"], "main")
        with self.assertRaises(ValueError):
            extract_json("not json at all")

    def test_a_slow_answer_is_not_reported_as_a_missing_server(self):
        manager = ModelManager(base_url="http://127.0.0.1:11434")
        with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            with self.assertRaisesRegex(OllamaRequestError, "within 7 seconds"):
                manager._request_json("/api/chat", {"model": "m"}, timeout=7)

    def test_a_reply_that_is_cut_off_is_explained(self):
        class CutOff(_FakeHTTPResponse):
            def read(self, *_args):
                raise http.client.IncompleteRead(b"{")

            def __iter__(self):
                return self

            def __next__(self):
                raise http.client.IncompleteRead(b"{")

        manager = ModelManager(base_url="http://127.0.0.1:11434")
        with patch("urllib.request.urlopen", side_effect=lambda *a, **k: CutOff()):
            with self.assertRaisesRegex(OllamaRequestError, "cut off"):
                manager._request_json("/api/chat", {"model": "m"})
            with self.assertRaisesRegex(OllamaRequestError, "cut off"):
                list(manager.chat_stream("m", [{"role": "user", "content": "hi"}]))

    def test_an_error_in_the_middle_of_a_reply_is_not_an_empty_answer(self):
        lines = b'{"message": {"content": "Hel"}}\n{"error": "out of memory"}\n'
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(lines)):
            with self.assertRaisesRegex(OllamaRequestError, "out of memory"):
                list(ModelManager(base_url="http://127.0.0.1:11434").chat_stream("m", [{"role": "user", "content": "hi"}]))

    def test_chat_payload_and_response_parsing(self):
        mgr = ModelManager(base_url="http://127.0.0.1:11434")
        fake_resp = {
            "message": {
                "role": "assistant",
                "content": "Concise answer.",
                "thinking": "Checked constraints.",
                "tool_calls": [],
            },
            "eval_count": 100,
            "eval_duration": 2_000_000_000,
            "load_duration": 500_000_000,
            "prompt_eval_count": 42,
            "prompt_eval_duration": 250_000_000,
        }
        with patch.object(mgr, "_request_json", return_value=fake_resp) as mock_req:
            res = mgr.chat(
                "qwen3.6:35b",
                [{"role": "user", "content": "Hello"}],
                context=32768,
                max_tokens=1024,
                temperature=0.2,
                think=True,
                response_format="json",
            )
            path, body = mock_req.call_args.args
            self.assertEqual(path, "/api/chat")
            self.assertEqual(body["model"], "qwen3.6:35b")
            self.assertTrue(body["think"])
            self.assertEqual(body["format"], "json")
            self.assertEqual(body["options"]["num_ctx"], 32768)
            self.assertEqual(res.content, "Concise answer.")
            self.assertEqual(res.thinking, "Checked constraints.")
            self.assertEqual(res.decode_tokens_per_sec, 50.0)
            self.assertEqual(res.prompt_tokens, 42)

    def test_chat_stream_assembles_tokens_and_ttft(self):
        mgr = ModelManager(base_url="http://127.0.0.1:11434")
        ndjson = "\n".join(
            [
                json.dumps({"message": {"role": "assistant", "thinking": "plan "}, "done": False}),
                json.dumps({"message": {"role": "assistant", "content": "Hello "}, "done": False}),
                json.dumps({"message": {"role": "assistant", "content": "Mac!"}, "done": False}),
                json.dumps({"done": True, "eval_count": 20, "eval_duration": 500_000_000, "prompt_eval_count": 10}),
            ]
        ).encode("utf-8")

        with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(ndjson)):
            chunks = list(mgr.chat_stream("qwen3.5:9b", [{"role": "user", "content": "hi"}]))
            deltas = "".join(c.delta for c in chunks if not c.done)
            self.assertEqual(deltas, "Hello Mac!")
            final = chunks[-1].final_result
            self.assertIsNotNone(final)
            self.assertEqual(final.content, "Hello Mac!")
            self.assertEqual(final.thinking, "plan")
            self.assertIsNotNone(final.ttft_seconds)
            self.assertEqual(final.decode_tokens_per_sec, 40.0)

    def test_embed_warmup_unload_and_image_encode(self):
        mgr = ModelManager(base_url="http://127.0.0.1:11434")
        with patch.object(mgr, "_request_json", return_value={"embeddings": [[0.1, 0.2], [0.3, 0.4]]}):
            vecs = mgr.embed("qwen3-embedding:0.6b", ["a", "b"])
            self.assertEqual(len(vecs), 2)

        with patch.object(mgr, "_request_json", return_value={}) as mock_req:
            mgr.unload("qwen3.6:35b")
            self.assertEqual(mock_req.call_args.args[1]["keep_alive"], 0)
            mgr.warmup("qwen3.5:9b", context=16384)
            self.assertEqual(mock_req.call_args.args[1]["options"]["num_ctx"], 16384)

        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "tiny.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n")
            encoded = encode_image_b64(img)
            self.assertTrue(len(encoded) > 0)

    def _http_error(self, status, body):
        return urllib.error.HTTPError("http://127.0.0.1:11434/api/chat", status, "error", {}, io.BytesIO(body))

    def test_refused_request_keeps_ollamas_own_message(self):
        mgr = ModelManager()
        error = self._http_error(404, b'{"error":"model \'nope\' not found"}')
        with patch("urllib.request.urlopen", side_effect=error), self.assertRaises(OllamaRequestError) as caught:
            mgr.chat("nope", [{"role": "user", "content": "hi"}])
        self.assertIn("model 'nope' not found", str(caught.exception))

    def test_think_is_left_out_for_models_without_it(self):
        answer = io.BytesIO(b'{"message": {"content": "hi"}}')
        error = self._http_error(400, b'{"error":"\\"llama\\" does not support thinking"}')
        with patch("urllib.request.urlopen", side_effect=[error, answer]) as urlopen:
            result = ModelManager().chat("llama", [{"role": "user", "content": "x"}], think=True)
        self.assertEqual(result.content, "hi")
        first, second = (json.loads(call.args[0].data) for call in urlopen.call_args_list)
        self.assertIn("think", first)
        self.assertNotIn("think", second)

    def test_a_broken_server_counts_as_offline(self):
        with patch("urllib.request.urlopen", side_effect=self._http_error(500, b"oops")):
            self.assertFalse(ModelManager().health())


if __name__ == "__main__":
    unittest.main()
