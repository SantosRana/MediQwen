# src/tools/text_utils.py

from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Set
import unicodedata
from urllib.parse import urlparse

from config.settings import (
    ALLERGY_KEYWORDS,
    NUTRITION_KEYWORDS,
    QUERY_FILLERS,
    STRUCTURAL_PHRASES,
    TOKEN_REGEX,
    TRUSTED_WEB_SOURCES,
    _SCAFFOLD_WORDS,
)

# Remove characters commonly used to visually/logically split safety keywords.
# Preserve ZWJ (U+200D), which is meaningful in some scripts and emoji.
_INVISIBLE_CHARS = dict.fromkeys(
    map(
        ord,
        (
            "\u200b", "\u2060", "\ufeff", "\u00ad",
            "\u061c", "\u200e", "\u200f",
            "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",
            "\u2066", "\u2067", "\u2068", "\u2069",
        ),
    ),
    None,
)

_QUOTE_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201b": "'", "\u02bc": "'", "\u2032": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"',
})


def normalize_input_text(text: str) -> str:
    """
    Normalize untrusted input for safety inspection without flattening structure.

    Preserves case, punctuation, tabs, newlines, and code syntax. Removes
    selected invisible/bidirectional formatting controls and other Cc controls.
    Does not lowercase, strip, or collapse whitespace. Idempotent.
    """
    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_QUOTE_MAP).translate(_INVISIBLE_CHARS)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    return "".join(
        ch for ch in text
        if ch in "\n\t" or unicodedata.category(ch) != "Cc"
    )


def normalize_query(query: str) -> str:
    """
    Reduce a user query to a compact search string for RETRIEVAL (BM25 / vector
    search / web search). Not for safety checks; use normalize_input_text() there.
    """
    if not query:
        return ""

    text = normalize_input_text(query).lower()

    for pattern in list(STRUCTURAL_PHRASES) + list(QUERY_FILLERS):
        if isinstance(pattern, re.Pattern):
            text = pattern.sub(" ", text)
        else:
            text = re.sub(r"\b" + re.escape(str(pattern)) + r"\b", " ", text)

    text = text.replace("'", "")
    text = re.sub(r"[^\w\s.\-]", " ", text)           # drop punctuation except . and -
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)   # keep dots only between digits
    text = re.sub(r"(?<!\w)-|-(?!\w)", " ", text)     # drop stray hyphens
    return re.sub(r"\s+", " ", text).strip()


def _tokens(text: str) -> Set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def _scaffold_tokens(text: str) -> List[str]:
    text = re.sub(r"[\u2018\u2019']", "", text.lower())
    text = re.sub(r"\bvitamin\s+([a-k]\d{0,2})\b", r"vitamin-\1", text)
    return [t for t in re.findall(r"[\w-]+", text) if t not in _SCAFFOLD_WORDS]


def detect_search_domain(query: str) -> str:
    """Word-safe search intent classifier executing via exact token boundaries."""
    tokens = set(TOKEN_REGEX.findall(query.lower()))

    if tokens & ALLERGY_KEYWORDS:
        return "clinical"
    if tokens & NUTRITION_KEYWORDS:
        return "nutrition"
    return "clinical"


def build_metadata(
    source: str,
    url: str,
    condition: str,
    section: str,
    trust_score: int,
    risk: str,
    category: str,
) -> Dict[str, Any]:
    """Uniform structural telemetry metadata dictionary factory pipeline."""
    return {
        "source": source,
        "condition": condition or "",
        "section_header": section or "Overview",
        "category": category,
        "risk_level": risk,
        "url": url,
        "trust_score": trust_score,
        "content_type": "web_scraped",
        "cached_from_web": True,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
    }


def _match_trusted_source(url: str) -> Dict[str, Any]:
    """Resolve institutional source name and authority score via exact host/subdomain match."""
    host = (urlparse(url).hostname or "").lower().rstrip(".")
    for trusted_domain, info in TRUSTED_WEB_SOURCES.items():
        clean_domain = trusted_domain.lower().removeprefix("www.")
        if host == clean_domain or host.endswith(f".{clean_domain}"):
            return info
    return {"name": host or "Trusted Source", "score": 0}