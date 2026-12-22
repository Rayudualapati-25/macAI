"""Phase 1 — Pure-Python Local LLM Inference Engine (Ollama).

Zero third-party agent or HTTP frameworks: speaks directly to Ollama's localhost
HTTP API for blocking chat, token streaming, thinking-block preservation (Qwen 3.6),
multimodal image inputs (Qwen 3.5 / 3.6), tool definitions, embeddings, and explicit
unified-memory lifecycle management (warmup & unload).
"""
from __future__ import annotations

import base64
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

from core.telemetry import project_root

CUT_OFF = (http.client.HTTPException, json.JSONDecodeError, UnicodeDecodeError)


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    if config_path is not None:
        return json.loads(config_path.read_text(encoding="utf-8"))
    candidate = project_root() / "config" / "models.json"
    if not candidate.is_file():
        candidate = Path(__file__).resolve().parent.parent / "config" / "models.json"
    return json.loads(candidate.read_text(encoding="utf-8"))


@dataclass
class ModelInfo:
    name: str
    size_gb: float
    family: str = ""
    parameter_size: str = ""
    quantization: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LoadedModel:
    name: str
    size_vram_gb: float
    context_length: int | None = None
    expires_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InferenceResult:
    model: str
    content: str
    thinking: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    raw_message: dict[str, Any] = field(default_factory=dict)
    wall_seconds: float = 0.0
    ttft_seconds: float | None = None
    load_seconds: float = 0.0
    prompt_eval_seconds: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    decode_tokens_per_sec: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StreamChunk:
    delta: str = ""
    thinking_delta: str = ""
    done: bool = False
    final_result: InferenceResult | None = None


def split_thinking(text: str, explicit_thinking: str = "") -> tuple[str, str]:
    """Separate inline <think>...</think> blocks from final answer content."""
    parts = [explicit_thinking.strip()] if explicit_thinking else []
    pattern = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
    for match in pattern.finditer(text or ""):
        block = match.group(1).strip()
        if block:
            parts.append(block)
    cleaned = pattern.sub("", text or "").strip()
    return cleaned, "\n\n".join(p for p in parts if p)


def extract_json(text: str) -> Any:
    """Parse JSON cleanly from raw or markdown-fenced LLM responses."""
    cleaned = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("Model output does not contain valid JSON.")


def encode_image_b64(image_path: str | Path, max_bytes: int = 20 * 1024 * 1024) -> str:
    path = Path(image_path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Image file not found: {image_path}")
    if path.stat().st_size > max_bytes:
        raise ValueError(f"Image exceeds {max_bytes // (1024 * 1024)} MB safety limit.")
    return base64.b64encode(path.read_bytes()).decode("ascii")


class OllamaUnavailableError(RuntimeError):
    """Raised when the local Ollama server cannot be reached."""


class OllamaRequestError(RuntimeError):
    """Raised when Ollama is running but refuses a request, for example for a model that is not installed."""


def _error_message(error: urllib.error.HTTPError) -> str:
    text = error.read().decode("utf-8", errors="replace").strip()
    try:
        return str(json.loads(text)["error"])
    except (ValueError, KeyError, TypeError):
        return text[:300] or str(error)


class ModelManager:
    """Direct local Ollama runtime manager for Apple Silicon."""

    def __init__(self, base_url: str | None = None, config: dict[str, Any] | None = None):
        self.config = config or load_config()
        ollama_cfg = self.config.get("ollama", {})
        resolved_url = base_url or os.environ.get("OLLAMA_HOST_URL") or ollama_cfg.get("base_url", "http://127.0.0.1:11434")
        self.base_url = resolved_url.rstrip("/")
        self.timeout = int(ollama_cfg.get("timeout_seconds", 300))
        self.default_keep_alive = ollama_cfg.get("default_keep_alive", "30m")

    def _build_request(self, path: str, body: dict[str, Any] | None = None) -> urllib.request.Request:
        data = None if body is None else json.dumps(body).encode("utf-8")
        return urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if data is not None else "GET",
        )

    def _open(self, path: str, body: dict[str, Any] | None, timeout: int) -> Any:
        """Send a request. Models without a thinking mode refuse `think`, so it is then left out."""
        try:
            return urllib.request.urlopen(self._build_request(path, body), timeout=timeout)
        except urllib.error.HTTPError as exc:
            message = _error_message(exc)
            if body and "think" in body and "does not support thinking" in message:
                return self._open(path, {k: v for k, v in body.items() if k != "think"}, timeout)
            raise OllamaRequestError(f"Ollama refused the request: {message}") from exc

    def _request_json(self, path: str, body: dict[str, Any] | None = None, timeout: int | None = None) -> dict[str, Any]:
        try:
            with self._open(path, body, timeout or self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except TimeoutError as exc:
            raise OllamaRequestError(f"The model did not answer within {timeout or self.timeout} seconds.") from exc
        except CUT_OFF as exc:
            raise OllamaRequestError(f"Ollama's reply was cut off or unreadable: {exc!r}") from exc
        except (OSError, urllib.error.URLError) as exc:
            raise OllamaUnavailableError(
                f"Cannot reach local Ollama at {self.base_url} ({exc}). Start it with `ollama serve`."
            ) from exc

    def health(self, timeout: int = 3) -> bool:
        try:
            self._request_json("/api/tags", timeout=timeout)
            return True
        except (OllamaUnavailableError, OllamaRequestError):
            return False

    def list_models(self) -> list[ModelInfo]:
        data = self._request_json("/api/tags", timeout=10)
        models: list[ModelInfo] = []
        for item in data.get("models", []):
            details = item.get("details") or {}
            models.append(
                ModelInfo(
                    name=item.get("name", ""),
                    size_gb=round((item.get("size", 0) or 0) / (1024**3), 2),
                    family=details.get("family", ""),
                    parameter_size=details.get("parameter_size", ""),
                    quantization=details.get("quantization_level", ""),
                )
            )
        return [m for m in models if m.name]

    def running_models(self) -> list[LoadedModel]:
        data = self._request_json("/api/ps", timeout=5)
        loaded: list[LoadedModel] = []
        for item in data.get("models", []):
            loaded.append(
                LoadedModel(
                    name=item.get("name", ""),
                    size_vram_gb=round((item.get("size_vram", 0) or 0) / (1024**3), 2),
                    context_length=item.get("context_length"),
                    expires_at=item.get("expires_at", ""),
                )
            )
        return [m for m in loaded if m.name]

    def show_model(self, model: str) -> dict[str, Any]:
        return self._request_json("/api/show", {"model": model}, timeout=15)

    def warmup(self, model: str, context: int | None = None, keep_alive: str | None = None) -> dict[str, Any]:
        """Preload a model into M3 Max unified memory with zero generation overhead."""
        body: dict[str, Any] = {
            "model": model,
            "messages": [],
            "keep_alive": keep_alive or self.default_keep_alive,
        }
        if context is not None:
            body["options"] = {"num_ctx": context}
        return self._request_json("/api/chat", body, timeout=180)

    def unload(self, model: str) -> dict[str, Any]:
        """Explicitly evict a model from unified memory (`keep_alive: 0`)."""
        return self._request_json("/api/chat", {"model": model, "messages": [], "keep_alive": 0}, timeout=30)

    def _chat_payload(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        stream: bool,
        tools: list[dict[str, Any]] | None = None,
        context: int = 16384,
        max_tokens: int = 2048,
        temperature: float = 0.1,
        think: bool | None = None,
        response_format: str | dict[str, Any] | None = None,
        keep_alive: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
            "keep_alive": self.default_keep_alive if keep_alive is None else keep_alive,
            "options": {
                "temperature": temperature,
                "num_ctx": context,
                "num_predict": max_tokens,
            },
        }
        if tools:
            body["tools"] = tools
        if response_format is not None:
            body["format"] = response_format
        if isinstance(think, bool):
            body["think"] = think
        return body

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        context: int = 16384,
        max_tokens: int = 2048,
        temperature: float = 0.1,
        think: bool | None = None,
        response_format: str | dict[str, Any] | None = None,
        keep_alive: str | None = None,
    ) -> InferenceResult:
        body = self._chat_payload(
            model=model,
            messages=messages,
            stream=False,
            tools=tools,
            context=context,
            max_tokens=max_tokens,
            temperature=temperature,
            think=think,
            response_format=response_format,
            keep_alive=keep_alive,
        )
        t0 = time.perf_counter()
        raw = self._request_json("/api/chat", body)
        wall = time.perf_counter() - t0
        return self._parse_final_response(model, raw, wall_seconds=wall, ttft_seconds=None)

    def chat_stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        context: int = 16384,
        max_tokens: int = 2048,
        temperature: float = 0.1,
        think: bool | None = None,
        response_format: str | dict[str, Any] | None = None,
        keep_alive: str | None = None,
    ) -> Iterator[StreamChunk]:
        """Stream NDJSON tokens from Ollama while capturing real Time-To-First-Token (TTFT)."""
        body = self._chat_payload(
            model=model,
            messages=messages,
            stream=True,
            tools=tools,
            context=context,
            max_tokens=max_tokens,
            temperature=temperature,
            think=think,
            response_format=response_format,
            keep_alive=keep_alive,
        )
        t0 = time.perf_counter()
        ttft: float | None = None
        content_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        final_meta: dict[str, Any] = {}

        try:
            with self._open("/api/chat", body, self.timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    event = json.loads(line)
                    if event.get("error"):
                        raise OllamaRequestError(f"Ollama stopped with an error: {event['error']}")
                    msg = event.get("message") or {}
                    delta = msg.get("content") or ""
                    t_delta = msg.get("thinking") or ""
                    if msg.get("tool_calls"):
                        tool_calls.extend(msg["tool_calls"])
                    if (delta or t_delta) and ttft is None:
                        ttft = time.perf_counter() - t0
                    if delta:
                        content_parts.append(delta)
                    if t_delta:
                        thinking_parts.append(t_delta)
                    if event.get("done"):
                        final_meta = event
                        break
                    yield StreamChunk(delta=delta, thinking_delta=t_delta, done=False)
        except TimeoutError as exc:
            raise OllamaRequestError(f"The model sent nothing for {self.timeout} seconds.") from exc
        except CUT_OFF as exc:
            raise OllamaRequestError(f"Ollama's reply was cut off or unreadable: {exc!r}") from exc
        except (OSError, urllib.error.URLError) as exc:
            raise OllamaUnavailableError(
                f"Streaming from Ollama at {self.base_url} failed ({exc})."
            ) from exc

        wall = time.perf_counter() - t0
        assembled_msg: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(content_parts),
        }
        if thinking_parts:
            assembled_msg["thinking"] = "".join(thinking_parts)
        if tool_calls:
            assembled_msg["tool_calls"] = tool_calls
        final_meta["message"] = assembled_msg
        result = self._parse_final_response(model, final_meta, wall_seconds=wall, ttft_seconds=ttft)
        yield StreamChunk(done=True, final_result=result)

    def embed(self, model: str, texts: list[str], timeout: int = 60) -> list[list[float]]:
        if not texts:
            return []
        resp = self._request_json("/api/embed", {"model": model, "input": texts}, timeout=timeout)
        vectors = resp.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise RuntimeError(f"Unexpected /api/embed response from Ollama for model '{model}'.")
        return vectors

    @staticmethod
    def _parse_final_response(
        model: str,
        raw: dict[str, Any],
        *,
        wall_seconds: float,
        ttft_seconds: float | None,
    ) -> InferenceResult:
        msg = raw.get("message") or {}
        content, thinking = split_thinking(msg.get("content", ""), msg.get("thinking", ""))
        eval_count = int(raw.get("eval_count", 0) or 0)
        eval_ns = int(raw.get("eval_duration", 0) or 0)
        decode_tps = round(eval_count / (eval_ns / 1e9), 2) if eval_ns > 0 and eval_count > 0 else None
        return InferenceResult(
            model=model,
            content=content,
            thinking=thinking,
            tool_calls=list(msg.get("tool_calls") or []),
            raw_message=msg,
            wall_seconds=round(wall_seconds, 3),
            ttft_seconds=round(ttft_seconds, 3) if ttft_seconds is not None else None,
            load_seconds=round((raw.get("load_duration", 0) or 0) / 1e9, 3),
            prompt_eval_seconds=round((raw.get("prompt_eval_duration", 0) or 0) / 1e9, 3),
            prompt_tokens=int(raw.get("prompt_eval_count", 0) or 0),
            output_tokens=eval_count,
            decode_tokens_per_sec=decode_tps,
        )
