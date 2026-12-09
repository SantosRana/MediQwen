# src/tools/text_utils.py

from datetime import datetime, timezone
import re
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Union
import unicodedata
from urllib.parse import urlparse

from config.settings import (
    ALLERGY_KEYWORDS,
    GENERIC_METADATA_LABELS,
    NON_TOPIC_WORDS,
    NUTRITION_KEYWORDS,
    QUERY_FILLERS,
    SCAFFOLD_WORDS,
    STRUCTURAL_PHRASES,
    TRUSTED_WEB_SOURCES,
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

# ---------------------------------------------------------------------------
# Unified Generic Medical / Clinical Vocabulary & Stemming
# ---------------------------------------------------------------------------
GENERIC_QUALIFIERS: FrozenSet[str] = frozenset({
    "disease", "diseases",
    "syndrome", "syndromes",
    "disorder", "disorders",
    "infection", "infections",
    "condition", "conditions",
    "illness", "illnesses",
    "pain",
})

GENERIC_CLINICAL_TERMS: FrozenSet[str] = GENERIC_QUALIFIERS | frozenset({
    "medication", "medications", "medicine", "medicines", "drug", "drugs", "pill", "pills",
    "symptom", "symptoms", "sign", "signs",
    "problem", "problems", "issue", "issues",
    "treatment", "treatments", "treat", "therapy", "therapies", "remedy", "remedies", "cure",
    "alternative", "alternatives",
    "contraindication", "contraindications", "dosage", "dosing", "dose", "doses",
    "side", "effect", "effects", "complication", "complications", "risk", "risks", "factor", "factors",
    "prognosis", "diagnosis", "diagnose", "test", "tests", "recovery", "outcome", "outcomes",
    "cause", "causes", "prevention", "prevent", "management", "manage",
    "guidance", "doctor", "patient", "type", "types",
})

_GENERIC_WORDS: FrozenSet[str] = SCAFFOLD_WORDS | NON_TOPIC_WORDS | GENERIC_CLINICAL_TERMS | frozenset({
    "whom", "will", "may", "might", "if", "get", "got",
})


def stem(token: str) -> str:
    """Tiny plural fold applied consistently to query and index tokens."""
    return token[:-1] if len(token) > 3 and token.endswith("s") and not token.endswith("ss") else token


_GENERIC_STEMMED: FrozenSet[str] = frozenset(stem(w) for w in _GENERIC_WORDS)


def content_tokens(text: str) -> Set[str]:
    """Meaningful (non-generic, stemmed) tokens of a text."""
    raw_tokens = {stem(t) for t in re.findall(r"\w+", (text or "").lower())}
    return {t for t in raw_tokens if t not in _GENERIC_STEMMED and (len(t) > 1 or t.isdigit())}


def extract_candidate_terms(raw: str) -> List[str]:
    """Normalize and split compound metadata labels on parenthetical or list delimiters."""
    cleaned = raw.strip().lower()
    if not cleaned or cleaned in NON_TOPIC_WORDS or cleaned in GENERIC_METADATA_LABELS:
        return []

    terms: List[str] = []
    for segment in re.split(r"[(),/;]", cleaned):
        term = segment.strip()
        if (
            len(term) >= 4
            and term not in NON_TOPIC_WORDS
            and term not in GENERIC_METADATA_LABELS
        ):
            terms.append(term)
    return terms


def mentions_subject(text: str, subject: Optional[str]) -> bool:
    """Return True when subject appears as a whole word/phrase (case-insensitive)."""
    s = (subject or "").strip()
    return bool(s) and re.search(rf"\b{re.escape(s)}\b", text, flags=re.IGNORECASE) is not None


# ---------------------------------------------------------------------------
# Text Normalization & Tokenization
# ---------------------------------------------------------------------------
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

def normalize_expression(text: str) -> str:
    """Normalize conversational replies for affirmation/negation lookup."""
    cleaned = normalize_input_text(text).lower()
    cleaned = re.sub(r"[^a-z0-9'\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_query(query: str) -> str:
    """
    Reduce a user query to a compact search string for RETRIEVAL (BM25 / vector
    search / web search). Not for safety checks; use normalize_input_text() there.
    """
    if not query:
        return ""

    text = normalize_input_text(query).lower()

    for pattern in STRUCTURAL_PHRASES + QUERY_FILLERS:
        text = pattern.sub(" ", text)

    text = text.replace("'", "")
    text = re.sub(r"[^\w\s.\-]", " ", text)           # drop punctuation except . and -
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)   # keep dots only between digits
    text = re.sub(r"(?<!\w)-|-(?!\w)", " ", text)     # drop stray hyphens
    return re.sub(r"\s+", " ", text).strip()


def tokens(text: str) -> Set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def scaffold_tokens(text: str) -> List[str]:
    text = normalize_input_text(text).lower().replace("'", "")
    text = re.sub(r"\bvitamin\s+([a-k]\d{0,2})\b", r"vitamin-\1", text)
    text = re.sub(r"\bhepatitis\s+([a-e])\b", r"hepatitis-\1", text)
    text = re.sub(r"\bgroup\s+([ab])(?=\s+strep\w*\b)", r"group-\1", text)
    return [t for t in re.findall(r"[\w-]+", text) if t not in SCAFFOLD_WORDS]

# ---------------------------------------------------------------------------
# Phrase-Safe Keyword & Domain Matching
# ---------------------------------------------------------------------------
def compile_keyword_pattern(terms: Iterable[str]) -> re.Pattern[str]:
    """Compile a word-boundary regex supporting multi-word and hyphenated phrases."""
    ordered = sorted({t.strip() for t in terms if t and t.strip()}, key=len, reverse=True)
    return re.compile(
        r"\b(?:" + "|".join(re.escape(t) for t in ordered) + r")\b",
        re.IGNORECASE,
    )


_ALLERGY_KEYWORD_RE = compile_keyword_pattern(ALLERGY_KEYWORDS)
_NUTRITION_KEYWORD_RE = compile_keyword_pattern(NUTRITION_KEYWORDS)


def matches_keywords(
    text: str,
    keywords: Union[Iterable[str], re.Pattern[str]],
) -> bool:
    """Return True when text matches any keyword or phrase in `keywords`."""
    if not text:
        return False
    pattern = (
        keywords
        if isinstance(keywords, re.Pattern)
        else compile_keyword_pattern(keywords)
    )
    return bool(pattern.search(text))


def is_allergy_query(text: str) -> bool:
    """Return True when text matches any precompiled clinical allergy keyword or phrase."""
    return matches_keywords(text, _ALLERGY_KEYWORD_RE)


def detect_search_domain(query: str) -> str:
    """Phrase-safe search intent classifier (allergy safety override -> nutrition -> clinical)."""
    if is_allergy_query(query):
        return "clinical"
    if matches_keywords(query, _NUTRITION_KEYWORD_RE):
        return "nutrition"
    return "clinical"


_TRUSTED_HOSTS: FrozenSet[str] = frozenset(
    domain.lower().removeprefix("www.") for domain in TRUSTED_WEB_SOURCES
)


def is_allowed_domain(url: str, allowed_domains: Iterable[str] = _TRUSTED_HOSTS) -> bool:
    """Validate a URL's hostname against exact allowed domains and subdomains."""
    try:
        hostname = (urlparse(url).hostname or "").lower().rstrip(".")
        if not hostname:
            return False
        normalized_domains = (
            allowed_domains
            if isinstance(allowed_domains, frozenset)
            else tuple(d.lower().removeprefix("www.") for d in allowed_domains)
        )
        return any(
            hostname == domain or hostname.endswith(f".{domain}")
            for domain in normalized_domains
        )
    except Exception:
        return False


def match_trusted_source(url: str, default_score: int = 7) -> Dict[str, Any]:
    """Resolve institutional source name and authority score via exact host/subdomain match."""
    host = (urlparse(url).hostname or "").lower().rstrip(".")
    for trusted_domain, info in TRUSTED_WEB_SOURCES.items():
        clean_domain = trusted_domain.lower().removeprefix("www.")
        if host == clean_domain or host.endswith(f".{clean_domain}"):
            return info
    return {"name": host or "Trusted Source", "score": default_score}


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