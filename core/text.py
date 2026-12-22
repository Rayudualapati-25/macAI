"""Makes outside text safe to put into a Markdown note."""
from __future__ import annotations

import re

INLINE_LINK = re.compile(r"!?\[([^\[\]]*)\]\([^()]*(?:\([^()]*\)[^()]*)*\)")
WEB_ADDRESS = re.compile(r"<?\b(?:(?:https?|ftp)://|www\.)[^\s<>]+>?", re.IGNORECASE)


def plain_line(text: str) -> str:
    """One line that cannot form a link, an image or HTML."""
    # Backslashes already there are dropped: two in a row would leave the bracket active again.
    return re.sub(r"\\*([\[\]<>`])", r"\\\1", " ".join(text.split()))


def without_links(markdown: str) -> str:
    """Keep headings, lists and [cite_keys], but drop links, images, web addresses and HTML."""
    text, found = markdown, 1
    while found:  # an image inside a link needs a second round
        text, found = INLINE_LINK.subn(r"\1", text)
    text = WEB_ADDRESS.sub("(link removed)", text)
    text = re.sub(r"!+(?=\[)", "", text)
    text = re.sub(r"\](?=[(:])", r"]\\", text)  # no bracket left can start a link, or define one as "[name]: address"
    return re.sub(r"\\*<(?=[a-zA-Z/!?])", r"\\<", text)
