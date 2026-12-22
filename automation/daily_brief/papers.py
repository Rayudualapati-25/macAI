"""Finds recent arXiv papers per topic, without repeating earlier briefs."""
from __future__ import annotations

import re
import ssl
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

from automation.daily_brief.config import BriefConfig, Topic
from automation.daily_brief.store import BriefStore

ATTEMPTS = 3
RETRY_SECONDS = 10  # the Mac may have just woken up without a network
ARXIV_PAUSE_SECONDS = 3  # arXiv asks API clients to wait between calls
CANDIDATES = 15

Search = Callable[..., list[dict[str, Any]]]
Sleep = Callable[[float], None]


@dataclass(frozen=True)
class BriefPaper:
    paper_id: str
    topic: str
    title: str
    authors: tuple[str, ...]
    published: date
    abstract: str

    @property
    def url(self) -> str:
        return f"https://arxiv.org/abs/{self.paper_id}"


def _to_paper(raw: dict[str, Any], topic: Topic) -> BriefPaper:
    return BriefPaper(
        paper_id=re.sub(r"v\d+$", "", raw["arxiv_id"]),
        topic=topic.name,
        title=raw["title"],
        authors=tuple(raw["authors"]),
        published=date.fromisoformat(raw["published"][:10]),
        abstract=raw["abstract"],
    )


def _worth_retrying(exc: Exception) -> bool:
    return not isinstance(getattr(exc, "reason", exc), ssl.SSLCertVerificationError)


def _search_topic(topic: Topic, search: Search, sleep: Sleep, attempts: int) -> list[BriefPaper]:
    for attempt in range(1, attempts + 1):
        try:
            results = search(topic.query, max_results=CANDIDATES, sort_by="recent")
            return [_to_paper(raw, topic) for raw in results]
        except (OSError, ET.ParseError) as exc:
            if attempt == attempts or not _worth_retrying(exc):
                raise
            sleep(RETRY_SECONDS * attempt)
    return []


def collect_papers(
    config: BriefConfig, store: BriefStore, today: date, *, search: Search, sleep: Sleep = time.sleep
) -> tuple[list[BriefPaper], list[str]]:
    seen = store.shown_before(today)
    papers: list[BriefPaper] = []
    warnings: list[str] = []
    for index, topic in enumerate(config.topics):
        if index:
            sleep(ARXIV_PAUSE_SECONDS)
        try:
            candidates = _search_topic(topic, search, sleep, attempts=1 if warnings else ATTEMPTS)
        except (OSError, ET.ParseError, ValueError) as exc:
            warnings = [*warnings, f"Paper search failed for {topic.name}: {exc}"]
            continue
        excluded = seen | {p.paper_id for p in papers}
        fresh = [
            p for p in candidates
            if p.paper_id not in excluded and (today - p.published).days <= config.max_paper_age_days
        ]
        papers = [*papers, *fresh[: config.papers_per_topic]]
    return papers, warnings
