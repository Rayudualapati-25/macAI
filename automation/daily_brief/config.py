"""Brief settings: shared defaults, overridden by a git-ignored local file."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.telemetry import project_root

SHARED_NAME = "daily_brief.json"
LOCAL_NAME = "daily_brief.local.json"
INT_LIMITS = {
    "papers_per_topic": (3, 1, 15),
    "max_paper_age_days": (14, 1, 365),
    "deadline_window_days": (21, 1, 365),
}


@dataclass(frozen=True)
class Topic:
    name: str
    query: str


@dataclass(frozen=True)
class BriefConfig:
    topics: tuple[Topic, ...]
    project_dirs: tuple[Path, ...]
    papers_per_topic: int
    max_paper_age_days: int
    deadline_window_days: int


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object.")
    return data


def _topics(raw: Any) -> tuple[Topic, ...]:
    if not isinstance(raw, list):
        raise ValueError("'topics' must be a list.")
    for item in raw:
        if not isinstance(item, dict) or not all(
            isinstance(item.get(k), str) and item[k].strip() for k in ("name", "query")
        ):
            raise ValueError("Each topic needs a non-empty 'name' and 'query'.")
    return tuple(Topic(t["name"].strip(), t["query"].strip()) for t in raw)


def _int_setting(data: dict[str, Any], key: str) -> int:
    default, low, high = INT_LIMITS[key]
    value = data.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise ValueError(f"'{key}' must be a whole number from {low} to {high}.")
    return value


def load_config() -> BriefConfig:
    folder = project_root() / "config"
    data = {**_read(folder / SHARED_NAME), **_read(folder / LOCAL_NAME)}
    dirs = data.get("project_dirs", [])
    if not isinstance(dirs, list) or not all(isinstance(d, str) and d.strip() for d in dirs):
        raise ValueError("'project_dirs' must be a list of folder paths.")
    return BriefConfig(
        topics=_topics(data.get("topics", [])),
        project_dirs=tuple(Path(d).expanduser() for d in dirs),
        papers_per_topic=_int_setting(data, "papers_per_topic"),
        max_paper_age_days=_int_setting(data, "max_paper_age_days"),
        deadline_window_days=_int_setting(data, "deadline_window_days"),
    )
