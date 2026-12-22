"""Phase 5 — macOS Filesystem Event Watcher & Rule Dispatcher (pure Python stdlib).

Works in two modes:
  1. One-shot scan (`scan_changes()`): designed for native macOS `launchd` `WatchPaths` triggers,
     persisting a lightweight snapshot to `monitoring/fs_state.json`.
  2. Live foreground watch (`watch_forever()`): polls cleanly for interactive development.
"""
from __future__ import annotations

import fnmatch
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from core.telemetry import project_root, utc_now


@dataclass
class FileEvent:
    kind: str  # "created" | "modified" | "deleted"
    rel_path: str
    size_bytes: int
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EventRule:
    name: str
    glob_pattern: str
    kinds: tuple[str, ...]
    handler: Callable[[list[FileEvent]], Any]


class FileEventWatcher:
    """Detects created, modified, and deleted files inside a watched directory."""

    def __init__(
        self,
        watch_dir: Path | None = None,
        state_path: Path | None = None,
        ignore_hidden: bool = True,
    ):
        self.watch_dir = (watch_dir or (project_root() / "knowledge")).resolve()
        self.state_path = state_path or (project_root() / "monitoring" / "fs_state.json")
        self.ignore_hidden = ignore_hidden
        self._rules: list[EventRule] = []

    def add_rule(self, rule: EventRule) -> None:
        self._rules.append(rule)

    def _snapshot(self) -> dict[str, dict[str, int]]:
        snap: dict[str, dict[str, int]] = {}
        if not self.watch_dir.exists():
            return snap
        for path in sorted(self.watch_dir.rglob("*")):
            if not path.is_file():
                continue
            rel_parts = path.relative_to(self.watch_dir).parts
            if self.ignore_hidden and any(p.startswith(".") for p in rel_parts):
                continue
            stat = path.stat()
            rel = path.relative_to(self.watch_dir).as_posix()
            snap[rel] = {"mtime_ns": int(stat.st_mtime_ns), "size": int(stat.st_size)}
        return snap

    def _load_state(self) -> dict[str, dict[str, int]]:
        if not self.state_path.is_file():
            return {}
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        return {}

    def _save_state(self, state: dict[str, dict[str, int]]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")

    def scan_changes(self, *, persist: bool = True) -> list[FileEvent]:
        previous = self._load_state()
        current = self._snapshot()
        ts = utc_now()
        events: list[FileEvent] = []

        for rel, meta in current.items():
            if rel not in previous:
                events.append(FileEvent(kind="created", rel_path=rel, size_bytes=meta["size"], timestamp=ts))
            elif previous[rel].get("mtime_ns") != meta["mtime_ns"] or previous[rel].get("size") != meta["size"]:
                events.append(FileEvent(kind="modified", rel_path=rel, size_bytes=meta["size"], timestamp=ts))

        for rel in sorted(set(previous) - set(current)):
            events.append(FileEvent(kind="deleted", rel_path=rel, size_bytes=0, timestamp=ts))

        if persist:
            self._save_state(current)
        return events

    def dispatch(self, events: list[FileEvent]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        if not events:
            return results
        for rule in self._rules:
            matched = [
                ev
                for ev in events
                if ev.kind in rule.kinds and fnmatch.fnmatch(ev.rel_path, rule.glob_pattern)
            ]
            if not matched:
                continue
            try:
                out = rule.handler(matched)
                results.append({"rule": rule.name, "matched": len(matched), "ok": True, "output": out})
            except Exception as exc:
                results.append({"rule": rule.name, "matched": len(matched), "ok": False, "error": str(exc)})
        return results

    def scan_and_dispatch(self) -> dict[str, Any]:
        events = self.scan_changes(persist=True)
        dispatched = self.dispatch(events)
        return {
            "watch_dir": str(self.watch_dir),
            "events": [e.to_dict() for e in events],
            "dispatched": dispatched,
        }

    def watch_loop(
        self,
        *,
        interval_seconds: float = 2.0,
        max_cycles: int | None = None,
        on_cycle: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Run foreground watch loop (set max_cycles for bounded runs/tests)."""
        history: list[dict[str, Any]] = []
        cycles = 0
        interval = max(0.05, float(interval_seconds))
        try:
            while max_cycles is None or cycles < max_cycles:
                res = self.scan_and_dispatch()
                if res["events"]:
                    history.append(res)
                    if on_cycle:
                        on_cycle(res)
                cycles += 1
                if max_cycles is not None and cycles >= max_cycles:
                    break
                time.sleep(interval)
        except KeyboardInterrupt:
            pass
        return history
