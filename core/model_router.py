"""Phase 1 — Intelligent Local Model Router for Apple Silicon (M3 Max 64 GB).

Routes every task transparently between:
  - `main`  (qwen3.6:35b)         : complex reasoning, coding, research, multi-step agents
  - `fast`  (qwen3.5:9b)          : lightweight background work, classification, quick extraction
  - `embed` (qwen3-embedding:0.6b): semantic memory and retrieval

Every routing decision produces an explainable complexity score + feature breakdown
and logs runtime telemetry to SQLite (`monitoring/inference_metrics.db`) so routing
strategies can be evaluated scientifically.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Iterator, Protocol

from core.model_manager import (
    InferenceResult,
    ModelManager,
    OllamaRequestError,
    OllamaUnavailableError,
    StreamChunk,
    load_config,
)
from core.telemetry import HardwareSnapshot, MetricsStore, capture_hardware_snapshot

EMBED_TASKS = {"embed", "embedding", "semantic_search", "vectorize"}
FAST_TASKS = {
    "classify",
    "classification",
    "tag",
    "tagging",
    "rename",
    "triage",
    "extract_simple",
    "short_summary",
    "background",
    "format",
    "quick_qa",
}
MAIN_TASKS = {
    "reasoning",
    "coding",
    "code",
    "debug",
    "architecture",
    "research",
    "synthesis",
    "literature_review",
    "proof",
    "planning",
    "plan",
    "critique",
    "experiment",
    "verification",
}

COMPLEX_PATTERNS = [
    (re.compile(r"\b(architect|design|implement|refactor|debug|optimize|benchmark|ablation|hypothesis)\b", re.I), 0.25, "engineering_or_research_verb"),
    (re.compile(r"\b(compare|trade-?offs?|critique|evaluate|synthesize|derive|prove|verify|falsifiable)\b", re.I), 0.22, "analytical_reasoning_verb"),
    (re.compile(r"\b(multi-?step|pipeline|orchestrat|mcp server|algorithm|concurrency|distributed|security audit)\b", re.I), 0.22, "systems_complexity_term"),
    (re.compile(r"```"), 0.20, "contains_code_block"),
    (re.compile(r"(?m)^\s*(\d+\.|-|\*)\s+.*\n\s*(\d+\.|-|\*)\s+"), 0.15, "multi_item_structured_prompt"),
]

SIMPLE_PATTERNS = [
    (re.compile(r"\b(classify|categorize|label|tag|rename|spellcheck|translate|fix typo|one sentence|tl;?dr)\b", re.I), -0.22, "lightweight_task_phrase"),
    (re.compile(r"\b(list \d+|bullet points|extract (names|dates|emails|keywords))\b", re.I), -0.15, "simple_extraction_phrase"),
]


@dataclass
class TaskRequest:
    prompt: str = ""
    messages: list[dict[str, Any]] | None = None
    system_prompt: str | None = None
    task_type: str = "auto"
    force_tier: str | None = None
    explicit_model: str | None = None
    tools: list[dict[str, Any]] | None = None
    images: list[str] | None = None
    require_thinking: bool | None = None
    response_format: str | dict[str, Any] | None = None
    prefer_latency: bool = False
    context: int | None = None
    max_tokens: int | None = None
    temperature: float | None = None

    def normalized_messages(self) -> list[dict[str, Any]]:
        if self.messages is not None:
            return list(self.messages)
        msgs: list[dict[str, Any]] = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        user_msg: dict[str, Any] = {"role": "user", "content": self.prompt}
        if self.images:
            user_msg["images"] = list(self.images)
        msgs.append(user_msg)
        return msgs

    def effective_text(self) -> str:
        if self.prompt:
            return self.prompt
        if self.messages:
            return "\n".join(str(m.get("content", "")) for m in self.messages)
        return ""


@dataclass
class ComplexityAnalysis:
    score: float
    prompt_chars: int
    signals: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RoutingDecision:
    tier: str
    configured_model: str
    selected_model: str
    fallback_used: bool
    complexity: ComplexityAnalysis
    context: int
    max_tokens: int
    temperature: float
    think: bool | None
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["complexity"] = self.complexity.to_dict()
        return data


@dataclass
class RoutedResponse:
    decision: RoutingDecision
    result: InferenceResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.to_dict(),
            "result": self.result.to_dict(),
        }


class Completer(Protocol):
    """Answers a request: the router itself, or a wrapper that can stop it or measures it."""

    def complete(self, req: TaskRequest, /) -> RoutedResponse: ...


class ModelRouter:
    """Hardware-aware, explainable local router over ModelManager + MetricsStore."""

    def __init__(
        self,
        manager: ModelManager | None = None,
        metrics: MetricsStore | None = None,
        config: dict[str, Any] | None = None,
    ):
        self.config = config or load_config()
        self.manager = manager or ModelManager(config=self.config)
        self.metrics = metrics or MetricsStore()

    def analyze_complexity(self, req: TaskRequest) -> ComplexityAnalysis:
        text = req.effective_text()
        chars = len(text)
        task = (req.task_type or "auto").strip().lower()
        router_cfg = self.config.get("router", {})
        long_chars = int(router_cfg.get("long_prompt_chars", 2400))
        very_long_chars = int(router_cfg.get("very_long_prompt_chars", 8000))

        signals: list[str] = []
        if task in EMBED_TASKS:
            return ComplexityAnalysis(score=0.0, prompt_chars=chars, signals=[f"task_type:{task}->embed"])
        if task in FAST_TASKS:
            score = 0.15
            signals.append(f"task_type:{task}(+0.15)")
        elif task in MAIN_TASKS:
            score = 0.75
            signals.append(f"task_type:{task}(+0.75)")
        else:
            score = 0.25
            signals.append("base_auto(+0.25)")

        for pattern, weight, label in COMPLEX_PATTERNS:
            if pattern.search(text):
                score += weight
                signals.append(f"{label}({weight:+.2f})")

        for pattern, weight, label in SIMPLE_PATTERNS:
            if pattern.search(text):
                score += weight
                signals.append(f"{label}({weight:+.2f})")

        if chars >= very_long_chars:
            score += 0.35
            signals.append(f"very_long_prompt:{chars}ch(+0.35)")
        elif chars >= long_chars:
            score += 0.20
            signals.append(f"long_prompt:{chars}ch(+0.20)")
        elif chars < 160 and task == "auto":
            score -= 0.08
            signals.append(f"short_prompt:{chars}ch(-0.08)")

        if req.tools:
            score += 0.25
            signals.append(f"tool_use:{len(req.tools)}_tools(+0.25)")
        if req.require_thinking is True:
            score += 0.35
            signals.append("require_thinking(+0.35)")
        if req.images:
            score += 0.10
            signals.append(f"multimodal_images:{len(req.images)}(+0.10)")

        clamped = round(max(0.0, min(1.0, score)), 4)
        return ComplexityAnalysis(score=clamped, prompt_chars=chars, signals=signals)

    def _resolve_installed_model(self, tier: str, installed_names: list[str] | None) -> tuple[str, str, bool]:
        tier_cfg = self.config["tiers"][tier]
        primary = tier_cfg["model"]
        fallbacks = list(tier_cfg.get("fallbacks", []))
        if installed_names is None:
            # Ollama offline or dry-run without model list: report configured primary
            return primary, primary, False

        installed_set = set(installed_names)
        for idx, cand in enumerate([primary, *fallbacks]):
            if cand in installed_set:
                return primary, cand, idx > 0
            if f"{cand}:latest" in installed_set:
                return primary, f"{cand}:latest", idx > 0

        # A chat model must never stand in for a missing embedding model: its vectors are not comparable.
        for name in installed_names:
            if ("embed" in name.lower()) == (tier == "embed"):
                return primary, name, True
        return primary, primary, False

    def route(
        self,
        req: TaskRequest,
        *,
        installed_models: list[str] | None = None,
        loaded_models: list[str] | None = None,
        hardware: HardwareSnapshot | None = None,
    ) -> RoutingDecision:
        complexity = self.analyze_complexity(req)
        reasons = list(complexity.signals)
        task = (req.task_type or "auto").strip().lower()
        threshold = float(self.config.get("router", {}).get("main_threshold", 0.45))

        if req.explicit_model:
            tier = req.force_tier if req.force_tier in self.config["tiers"] else ("embed" if task in EMBED_TASKS else "main")
            tier_cfg = self.config["tiers"][tier]
            reasons.append(f"explicit_model:{req.explicit_model}")
            return RoutingDecision(
                tier=tier,
                configured_model=tier_cfg["model"],
                selected_model=req.explicit_model,
                fallback_used=False,
                complexity=complexity,
                context=req.context if req.context is not None else int(tier_cfg.get("context", 16384)),
                max_tokens=req.max_tokens if req.max_tokens is not None else int(tier_cfg.get("max_tokens", 2048)),
                temperature=req.temperature if req.temperature is not None else float(tier_cfg.get("temperature", 0.1)),
                think=tier_cfg.get("think") if req.require_thinking is None else req.require_thinking,
                reasons=reasons,
            )

        if req.force_tier:
            if req.force_tier not in self.config["tiers"]:
                raise ValueError(f"Unknown tier '{req.force_tier}'. Choose from {sorted(self.config['tiers'])}.")
            tier = req.force_tier
            reasons.append(f"force_tier:{tier}")
        elif task in EMBED_TASKS:
            tier = "embed"
            reasons.append("selected_tier:embed")
        else:
            tier = "main" if complexity.score >= threshold else "fast"
            reasons.append(f"score_{complexity.score:.2f}_{'>=' if tier == 'main' else '<'}_threshold_{threshold:.2f}->{tier}")

            # Latency preference downgrades borderline main prompts to fast
            if req.prefer_latency and tier == "main" and complexity.score < 0.75:
                tier = "fast"
                reasons.append("prefer_latency_downgrade->fast")

        # Hardware-aware memory-pressure guard (Idea #4 + Idea #9)
        if installed_models is None:
            try:
                installed_models = [m.name for m in self.manager.list_models()]
            except (OllamaUnavailableError, OllamaRequestError):
                installed_models = None
        if loaded_models is None:
            try:
                loaded_models = [m.name for m in self.manager.running_models()]
            except (OllamaUnavailableError, OllamaRequestError):
                loaded_models = []
        if hardware is None:
            warn_gb = float(self.config.get("hardware", {}).get("memory_pressure_warn_free_gb", 10.0))
            hardware = capture_hardware_snapshot(warn_free_gb=warn_gb)

        prefer_fast_pressure = bool(self.config.get("router", {}).get("prefer_fast_when_loaded_under_pressure", True))
        if (
            prefer_fast_pressure
            and not req.force_tier
            and tier == "main"
            and hardware.memory_pressure_high
            and complexity.score < 0.80
        ):
            fast_primary = self.config["tiers"]["fast"]["model"]
            main_primary = self.config["tiers"]["main"]["model"]
            if fast_primary in loaded_models and main_primary not in loaded_models:
                tier = "fast"
                reasons.append(
                    f"memory_pressure_guard(avail={hardware.estimated_available_memory_gb}GB)->keep_warm_fast"
                )

        configured, selected, fallback_used = self._resolve_installed_model(tier, installed_models)
        if fallback_used:
            reasons.append(f"fallback_installed:{configured}->{selected}")

        tier_cfg = self.config["tiers"][tier]
        return RoutingDecision(
            tier=tier,
            configured_model=configured,
            selected_model=selected,
            fallback_used=fallback_used,
            complexity=complexity,
            context=req.context if req.context is not None else int(tier_cfg.get("context", 16384)),
            max_tokens=req.max_tokens if req.max_tokens is not None else int(tier_cfg.get("max_tokens", 2048)),
            temperature=req.temperature if req.temperature is not None else float(tier_cfg.get("temperature", 0.1)),
            think=tier_cfg.get("think") if req.require_thinking is None else req.require_thinking,
            reasons=reasons,
        )

    def complete(self, req: TaskRequest, *, log_metrics: bool = True) -> RoutedResponse:
        first = self._complete_once(req, log_metrics=log_metrics)
        if not first.decision.think or first.result.content.strip() or first.result.tool_calls:
            return first
        # A model sometimes writes its whole answer as thinking and leaves the reply empty.
        second = self._complete_once(replace(req, require_thinking=False), log_metrics=log_metrics)
        seconds = first.result.wall_seconds + second.result.wall_seconds
        return replace(second, result=replace(second.result, wall_seconds=seconds))

    def _complete_once(self, req: TaskRequest, *, log_metrics: bool) -> RoutedResponse:
        decision = self.route(req)
        messages = req.normalized_messages()
        try:
            result = self.manager.chat(
                decision.selected_model,
                messages,
                tools=req.tools,
                context=decision.context,
                max_tokens=decision.max_tokens,
                temperature=decision.temperature,
                think=decision.think,
                response_format=req.response_format,
            )
            if log_metrics:
                self._log_result(req, decision, result, success=True)
            return RoutedResponse(decision=decision, result=result)
        except Exception as exc:
            if log_metrics:
                self.metrics.record(
                    task_type=req.task_type,
                    complexity_score=decision.complexity.score,
                    chosen_tier=decision.tier,
                    chosen_model=decision.selected_model,
                    fallback_used=decision.fallback_used,
                    prompt_chars=decision.complexity.prompt_chars,
                    context_window=decision.context,
                    wall_seconds=0.0,
                    success=False,
                    error=str(exc),
                    reasons=decision.reasons,
                )
            raise

    def stream(self, req: TaskRequest, *, log_metrics: bool = True) -> tuple[RoutingDecision, Iterator[StreamChunk]]:
        decision = self.route(req)
        messages = req.normalized_messages()

        def _gen() -> Iterator[StreamChunk]:
            try:
                for chunk in self.manager.chat_stream(
                    decision.selected_model,
                    messages,
                    tools=req.tools,
                    context=decision.context,
                    max_tokens=decision.max_tokens,
                    temperature=decision.temperature,
                    think=decision.think,
                    response_format=req.response_format,
                ):
                    if chunk.done and chunk.final_result is not None and log_metrics:
                        self._log_result(req, decision, chunk.final_result, success=True)
                    yield chunk
            except Exception as exc:
                if log_metrics:
                    self.metrics.record(
                        task_type=req.task_type,
                        complexity_score=decision.complexity.score,
                        chosen_tier=decision.tier,
                        chosen_model=decision.selected_model,
                        fallback_used=decision.fallback_used,
                        prompt_chars=decision.complexity.prompt_chars,
                        context_window=decision.context,
                        wall_seconds=0.0,
                        success=False,
                        error=str(exc),
                        reasons=decision.reasons,
                    )
                raise

        return decision, _gen()

    def embed(self, texts: list[str], explicit_model: str | None = None) -> tuple[RoutingDecision, list[list[float]]]:
        req = TaskRequest(prompt=" ".join(texts[:2])[:400], task_type="embed", explicit_model=explicit_model)
        decision = self.route(req)
        vectors = self.manager.embed(decision.selected_model, texts)
        return decision, vectors

    def _log_result(self, req: TaskRequest, decision: RoutingDecision, result: InferenceResult, success: bool) -> None:
        self.metrics.record(
            task_type=req.task_type,
            complexity_score=decision.complexity.score,
            chosen_tier=decision.tier,
            chosen_model=decision.selected_model,
            fallback_used=decision.fallback_used,
            prompt_chars=decision.complexity.prompt_chars,
            context_window=decision.context,
            wall_seconds=result.wall_seconds,
            ttft_seconds=result.ttft_seconds,
            load_seconds=result.load_seconds,
            prompt_eval_seconds=result.prompt_eval_seconds,
            prompt_tokens=result.prompt_tokens,
            output_tokens=result.output_tokens,
            decode_tokens_per_sec=result.decode_tokens_per_sec,
            success=success,
            reasons=decision.reasons,
        )
