import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.model_manager import (
    ModelManager,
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


if __name__ == "__main__":
    unittest.main()
