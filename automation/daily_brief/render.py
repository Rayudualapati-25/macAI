"""Turns collected brief data into Markdown."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime

from automation.daily_brief.activity import ProjectActivity
from automation.daily_brief.deadlines import Deadline
from automation.daily_brief.papers import BriefPaper

MAX_ITEMS = 5
ABSTRACT_CHARS = 280


@dataclass(frozen=True)
class BriefData:
    today: date
    since: datetime
    deadlines: list[Deadline]
    papers: list[BriefPaper]
    activity: list[ProjectActivity]
    digest: str
    model: str
    warnings: list[str]


def _plain(text: str) -> str:
    """Keep outside text on one line and unable to form links or HTML."""
    return re.sub(r"([\[\]<>`])", r"\\\1", " ".join(text.split()))


def _short(items: tuple[str, ...]) -> str:
    extra = len(items) - MAX_ITEMS
    return "; ".join(_plain(i) for i in items[:MAX_ITEMS]) + (f"; and {extra} more" if extra > 0 else "")


def _deadline_line(item: Deadline, today: date) -> str:
    days = item.days_left(today)
    when = {0: "today", 1: "tomorrow"}.get(days, f"in {days} days")
    return f"- **{when}** ({item.due.isoformat()}): {_plain(item.title)}"


def _activity_line(item: ProjectActivity) -> str:
    parts = [
        f"{len(item.commits)} commit(s): {_short(item.commits)}" if item.commits else "",
        f"{item.uncommitted} uncommitted change(s)" if item.uncommitted else "",
        f"{len(item.changed_files)} file(s) changed: {_short(item.changed_files)}" if item.changed_files else "",
    ]
    return f"- **{_plain(item.name)}**: " + ". ".join(p for p in parts if p)


def _paper_lines(papers: list[BriefPaper]) -> list[str]:
    lines: list[str] = []
    for topic in dict.fromkeys(p.topic for p in papers):
        lines += [f"### {_plain(topic)}", ""]
        for p in (p for p in papers if p.topic == topic):
            authors = ", ".join(p.authors[:3]) + (" et al." if len(p.authors) > 3 else "")
            abstract = p.abstract[:ABSTRACT_CHARS] + ("..." if len(p.abstract) > ABSTRACT_CHARS else "")
            lines += [f"- [{_plain(p.title)}]({p.url})", f"  {_plain(authors)}, {p.published}. {_plain(abstract)}"]
        lines.append("")
    return lines


def render_brief(data: BriefData) -> str:
    lines = [f"# Daily brief: {data.today:%A, %d %B %Y}", ""]
    if data.warnings:
        lines += ["## Problems", "", *(f"- {_plain(w)}" for w in data.warnings), ""]
    lines += ["## Deadlines", "", *([_deadline_line(d, data.today) for d in data.deadlines] or ["None coming up."]), ""]
    lines += [f"## Your projects since {data.since:%d %b, %H:%M}", ""]
    lines += [*([_activity_line(a) for a in data.activity] or ["No changes found."]), ""]
    lines += ["## New papers", ""]
    if data.digest:
        lines += [_plain(data.digest), "", f"_Summary by {data.model} from the abstracts below. Check before citing._", ""]
    lines += _paper_lines(data.papers) or ["Nothing new.", ""]
    return "\n".join(lines).rstrip() + "\n"
