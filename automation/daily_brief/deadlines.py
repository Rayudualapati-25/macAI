"""Deadlines kept in a git-ignored local file."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from core.errors import NotFoundError
from core.locks import one_at_a_time
from core.telemetry import project_root


@dataclass(frozen=True)
class Deadline:
    title: str
    due: date

    def days_left(self, today: date) -> int:
        return (self.due - today).days


def _on_one_line(title: str) -> str:
    return " ".join(title.split())


def _path() -> Path:
    return project_root() / "config" / "deadlines.local.json"


def _load() -> list[Deadline]:
    path = _path()
    if not path.is_file():
        return []
    try:
        rows = json.loads(path.read_text("utf-8"))
        return [Deadline(_on_one_line(str(row["title"])), date.fromisoformat(row["due"])) for row in rows]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path.name} is damaged: {exc}") from exc


def _save(deadlines: list[Deadline]) -> None:
    path = _path()
    temp = path.with_suffix(".tmp")
    rows = [{"title": d.title, "due": d.due.isoformat()} for d in deadlines]
    temp.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def add_deadline(title: str, due: str, *, today: date | None = None) -> Deadline:
    if not title.strip():
        raise ValueError("A deadline needs a title.")
    try:
        parsed = date.fromisoformat(due)
    except ValueError as exc:
        raise ValueError(f"Use YYYY-MM-DD for the date, not '{due}'.") from exc
    if parsed < (today or date.today()):
        raise ValueError(f"{due} is already past.")
    new = Deadline(_on_one_line(title), parsed)
    with one_at_a_time(_path().parent):
        known = _load()
        if new not in known:
            _save([*known, new])
    return new


def remove_deadline(title: str, due: str) -> Deadline:
    """Remove one deadline. Capital letters only matter when two titles differ in nothing else."""
    wanted = _on_one_line(title)
    with one_at_a_time(_path().parent):
        known = _load()
        that_day = [d for d in known if d.due.isoformat() == due]
        exact = [d for d in that_day if d.title == wanted]
        found = exact or [d for d in that_day if d.title.casefold() == wanted.casefold()]
        if not found:
            raise NotFoundError(f"There is no deadline '{title}' on {due}.")
        _save([d for d in known if d != found[0]])
    return found[0]


def upcoming_deadlines(today: date, window_days: int) -> list[Deadline]:
    return sorted((d for d in _load() if 0 <= d.days_left(today) <= window_days), key=lambda d: d.due)
