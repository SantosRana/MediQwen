# src/tools/helpers.py

import re
from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple
from datetime import datetime, timezone
import unicodedata
from urllib.parse import urlparse

from config.settings import (
    TRUSTED_WEB_SOURCES,
    STRUCTURAL_PHRASES,
    QUERY_FILLERS,
    TOKEN_REGEX,
    ALLERGY_KEYWORDS,
    NUTRITION_KEYWORDS,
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

    Steps:
        1. normalize_input_text() (smart quotes, NFKC, invisible characters).
        2. Lowercase.
        3. Remove configured structural phrases ("what is the", "tell me about")
           and fillers ("please", "can you") from settings.
        4. Remove apostrophes without leaving a gap ("can't" -> "cant",
           "doesn't" -> "doesnt"), matching the contraction forms in _SCAFFOLD_WORDS.
        5. Replace other punctuation with spaces, keeping hyphens inside words
           ("heart-healthy") and decimal points between digits ("38.5").
        6. Collapse whitespace and strip.

    Returns "" for empty or non-string input.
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


def detect_search_domain(query: str) -> str:
    """Word-safe search intent classifier executing via exact token boundaries."""
    tokens = set(TOKEN_REGEX.findall(query.lower()))

    if tokens & ALLERGY_KEYWORDS:
        return "clinical"
    if tokens & NUTRITION_KEYWORDS:
        return "nutrition"
    return "clinical"


def build_metadata(source, url, condition, section, trust_score, risk, category) -> Dict[str, Any]:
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

# SHARED QUERY INTENT RESOLVER & TEMPLATES
# =========================================

_INTENT_PATTERNS = [
    ("treatment",     r"\b(?:treat\w*|cure[sd]?|curing|manag(?:e|ing|ement)|remed(?:y|ies)|relie(?:f|ve|ving)|medications?|medicines?|ointments?|creams?)\b"),
    ("causes",        r"\b(?:caus(?:e|es|ed|ing)|trigger\w*|reasons?|why|what (?:could|might|may) be|what(?:'s| is) (?:this|that|it|wrong))\b"),
    ("symptoms",      r"\b(?:symptoms?|signs?)\b"),
    ("diagnosis",     r"\b(?:diagnos\w*|tests?|testing|screening|investigations?|work[- ]?up)\b"),
    ("prevention",    r"\b(?:prevent\w*)\b"),
    ("complications", r"\bcomplications?\b"),
    ("side_effects",  r"\bside effects?\b"),
    ("risks",         r"\b(?:risks?|risk factors?)\b"),
    ("guidelines",    r"\b(?:guidelines?|recommendations?|evidence[- ]based)\b"),
    ("prognosis",     r"\b(?:prognos\w*|outlook|life expectancy|how long (?:does|do|will))\b"),
    ("urgency",       r"\b(?:serious|dangerous|urgent|emergency|worr(?:y|ied|ying)|see a doctor|should i (?:go|see)(?: (?:a|the) (?:doctor|gp|physician|specialist))?|what (?:should i do|to do)|what do i do)\b"),
]
_INTENT_REGEX = {name: re.compile(pat) for name, pat in _INTENT_PATTERNS}

# Natural reading order when several intents are joined into one query
_DISPLAY_ORDER = (
    "symptoms",
    "causes",
    "diagnosis",
    "treatment",
    "prevention",
    "complications",
    "prognosis",
    "side_effects",
    "risks",
    "guidelines",
    "urgency",
)

_INTENT_LABELS = {
    "causes":        "possible causes",
    "symptoms":      "symptoms",
    "diagnosis":     "diagnosis and testing",
    "treatment":     "treatment",
    "prevention":    "prevention",
    "complications": "complications",
    "prognosis":     "outlook",
    "side_effects":  "side effects",
    "risks":         "risk factors",
    "guidelines":    "clinical guidelines",
    "urgency":       "when to see a doctor",
}

_WEB_TEMPLATES = {
    "causes":        "possible causes of {subject}{loc}",
    "symptoms":      "{subject}{loc} symptoms",
    "diagnosis":     "{subject}{loc} diagnosis and testing",
    "treatment":     "{subject}{loc} treatment",
    "prevention":    "{subject}{loc} prevention",
    "complications": "{subject}{loc} complications",
    "prognosis":     "{subject}{loc} prognosis and outlook",
    "side_effects":  "{subject}{loc} side effects",
    "risks":         "{subject}{loc} risk factors",
    "guidelines":    "{subject}{loc} clinical guidelines",
    "urgency":       "{subject}{loc} when to see a doctor",
}

_WEB_PAIR_TEMPLATES = {
    # --- Existing Pairs ---
    frozenset({"causes", "symptoms"}):        "{subject}{loc} possible causes and symptoms",
    frozenset({"treatment", "causes"}):       "{subject}{loc} causes and treatment",
    frozenset({"treatment", "symptoms"}):     "{subject}{loc} symptoms and treatment",
    frozenset({"causes", "urgency"}):         "{subject}{loc} possible causes and when to see a doctor",
    frozenset({"symptoms", "prevention"}):    "{subject}{loc} symptoms and prevention",
    frozenset({"treatment", "prevention"}):   "{subject}{loc} treatment and prevention",
    frozenset({"diagnosis", "treatment"}):    "{subject}{loc} diagnosis and treatment",

    # --- Optional Clean Additions for New Intents ---
    frozenset({"symptoms", "complications"}): "{subject}{loc} symptoms and complications",
    frozenset({"causes", "risks"}):           "{subject}{loc} causes and risk factors",
    frozenset({"diagnosis", "guidelines"}):   "{subject}{loc} diagnosis guidelines",
}

_STANDALONE_WEB_TEMPLATES = {
    "symptoms":      "{topic} symptoms",
    "causes":        "causes of {topic}",
    "diagnosis":     "how is {topic} diagnosed",
    "prognosis":     "{topic} prognosis",
    "treatment":     "treatment for {topic}",
    "prevention":    "how to prevent {topic}",
    "complications": "complications of {topic}",
    "side_effects":  "side effects of {topic}",
    "risks":         "risk factors for {topic}",
    "guidelines":    "clinical guidelines for {topic}",
    "urgency":       "{topic} when to seek medical care",
}

_LOCAL_INTENT_KEYWORD = {
    "treatment":     "treatment",
    "causes":        "causes",
    "symptoms":      "symptoms",
    "diagnosis":     "diagnosis",
    "prognosis":     "outlook",
    "prevention":    "prevention",
    "complications": "complications",
    "side_effects":  "side effects",
    "risks":         "risk factors",
    "guidelines":    "guidelines",
    "urgency":       "when to seek medical care",
}


_BODY_PARTS = (
    "forearm|arm|elbow|wrist|hand|finger|thumb|shoulder|neck|scalp|face|cheek|forehead|"
    "eyelid|lip|chest|back|abdomen|stomach|groin|thigh|knee|shin|calf|leg|ankle|foot|toe|"
    "heel|armpit|buttock|nail"
)

_SIDE_MODIFIERS = {"left", "right", "upper", "lower", "inner", "outer", "middle"}

_LOCATION_MODIFIERS = "|".join(_SIDE_MODIFIERS)

_LOCATION_RE = re.compile(
    rf"\b(?P<mods>(?:(?:{_LOCATION_MODIFIERS})\s+){{0,2}})(?P<part>{_BODY_PARTS})s?\b"
)

_LOCATIVE_CUE_RE = re.compile(
    r"\b(?:on|in|around|near|at|over|along|under|of)\s+(?:(?:my|the|his|her|their)\s+)?$"
)
_POSSESSIVE_CUE_RE = re.compile(r"\b(?:my|his|her|their)\s+$")

_MAX_OPTIONAL_WORDS = 6


@dataclass(frozen=True)
class QueryIntent:
    """Resolved retrieval intent. Built once, consumed by local and web query builders."""
    user_query: str                  # original, untouched
    subject: Optional[str]           # clinical_subject from state
    intents: Tuple[str, ...]         # up to three, in priority order
    location: Optional[str]          # explicit, relevant, not already in subject
    clean_query: str                 # normalize_query(user_query)


def _join_intent_labels(intents: Tuple[str, ...]) -> str:
    ordered = sorted(intents, key=_DISPLAY_ORDER.index)
    return " and ".join(_INTENT_LABELS[n] for n in ordered)


def _tokens(text: str) -> set:
    return set(re.findall(r"[a-z]+", text.lower()))


def _scaffold_tokens(text: str) -> list:
    text = re.sub(r"[\u2018\u2019']", "", text.lower())
    text = re.sub(r"\bvitamin\s+([a-k]\d{0,2})\b", r"vitamin-\1", text)   # keep vitamin letter
    return [t for t in re.findall(r"[\w-]+", text) if t not in _SCAFFOLD_WORDS]

def _is_relational(query: str) -> bool:
    """
    Detects if content words exist on both outer sides of intent match(es).
    Example: 'Can stress cause hair loss?' -> 'stress' before 'cause', 'hair loss' after.
    """
    q = re.sub(r"[\u2018\u2019']", "'", query.lower())
    for rx in _INTENT_REGEX.values():
        q = rx.sub("|", q)
    segs = q.split("|")
    return len(segs) > 1 and bool(_scaffold_tokens(segs[0])) and bool(_scaffold_tokens(segs[-1]))


def _extract_intents(query_lower: str, limit: int = 3) -> Tuple[str, ...]:
    return tuple(n for n, rx in _INTENT_REGEX.items() if rx.search(query_lower))[:limit]


def _extract_location(query_lower: str) -> Optional[str]:
    best, best_key = None, None
    for i, m in enumerate(_LOCATION_RE.finditer(query_lower)):
        before = query_lower[:m.start()]
        locative = bool(_LOCATIVE_CUE_RE.search(before))
        possessive = bool(_POSSESSIVE_CUE_RE.search(before))
        if not (locative or possessive):
            continue
        mods = m.group("mods").split()
        key = (locative, len(mods), -i)
        if best_key is None or key > best_key:
            best_key, best = key, " ".join(mods + [m.group("part")])
    return best


def _location_redundant(location: str, subject: str) -> bool:
    if not subject or not location:
        return False
    subject_tokens = _tokens(subject)
    loc_tokens = set(location.split())

    if loc_tokens.issubset(subject_tokens):
        return True

    body_part = location.split()[-1]
    if body_part in subject_tokens:
        side_mods = loc_tokens & _SIDE_MODIFIERS
        if not side_mods or side_mods.issubset(subject_tokens):
            return True

    return False


def format_subject_location(subject: str, location: Optional[str]) -> str:
    if not subject:
        return location or ""
    if not location:
        return subject

    subject_tokens = _tokens(subject)
    loc_tokens = location.split()
    body_part = loc_tokens[-1]

    if body_part in subject_tokens:
        side_mods = [w for w in loc_tokens[:-1] if w in _SIDE_MODIFIERS and w not in subject_tokens]
        if side_mods:
            mod_str = " ".join(side_mods)
            pattern = re.compile(rf"\b{re.escape(body_part)}\b", re.IGNORECASE)
            return pattern.sub(f"{mod_str} {body_part}", subject)
        return subject

    return f"{subject} on {location}"


def resolve_query_intent(user_query: str, clinical_subject: Optional[str] = None) -> QueryIntent:
    """
    Shared resolver reading RAW user_query before stop word removal.
    Normalizes smart quotes (e.g. ’ -> ') so mobile input matches intent patterns.
    """
    user_query = (user_query or "").strip()
    subject = (clinical_subject or "").strip() or None
    q = user_query.lower().replace("\u2019", "'").replace("\u2018", "'")

    location = _extract_location(q)
    if location and subject and _location_redundant(location, subject):
        location = None

    return QueryIntent(
        user_query=user_query,
        subject=subject,
        intents=_extract_intents(q),
        location=location,
        clean_query=normalize_query(user_query),
    )


def _extract_standalone_topic(intent: QueryIntent) -> Optional[str]:
    """Isolates the core topic token from a standalone query by stripping intent keywords and scaffold words."""
    q = re.sub(r"[\u2018\u2019']", "'", intent.user_query.lower())
    for rx in _INTENT_REGEX.values():
        q = rx.sub(" ", q)
    return " ".join(_scaffold_tokens(q)) or None


def build_standalone_web_query(intent: QueryIntent) -> str:
    """
    Generates a web query when clinical_subject is None.
    Returns "" if there is no topic to anchor on (e.g. 'What are the treatment options?').
    """
    topic = _extract_standalone_topic(intent)
    if not topic:
        return ""

    if not intent.intents:
        return topic

    # Relational guard: if content words exist on both sides of intent words, preserve original order
    if _is_relational(intent.user_query):
        return " ".join(_scaffold_tokens(intent.user_query))

    if len(intent.intents) >= 2:
        return f"{topic} {_join_intent_labels(intent.intents)}"

    return _STANDALONE_WEB_TEMPLATES[intent.intents[0]].format(topic=topic)


def build_local_query(intent: QueryIntent) -> str:
    """Local hybrid-search query builder preserving full sentence structure for BGE vector similarity (d <= 0.65)."""
    if intent.subject and not re.search(
        rf"\b{re.escape(intent.subject)}\b", intent.user_query, flags=re.IGNORECASE
    ):
        raw = f"{intent.subject} {intent.user_query}"
    else:
        raw = intent.user_query

    query = normalize_query(raw)
    for name in intent.intents:
        if not _INTENT_REGEX[name].search(query):
            query = f"{query} {_LOCAL_INTENT_KEYWORD[name]}".strip()
    return query


def build_web_query(intent: QueryIntent) -> str:
    """Web search query builder producing clean 'Topic + Intent' strings for search engines."""
    if not intent.subject:
        return build_standalone_web_query(intent)

    subj_loc = format_subject_location(intent.subject, intent.location)

    # Filter no-intent extra words using _SCAFFOLD_WORDS instead of STOPWORDS
    if not intent.intents:
        subj_loc_tokens = _tokens(subj_loc)
        extra = [
            w for w in intent.clean_query.split()
            if w.lower() not in subj_loc_tokens and w.lower() not in _SCAFFOLD_WORDS
        ]
        extra = extra[:_MAX_OPTIONAL_WORDS]
        if extra:
            return f"{subj_loc} {' '.join(extra)}".strip()
        return subj_loc

    pair = (
        _WEB_PAIR_TEMPLATES.get(frozenset(intent.intents))
        if len(intent.intents) == 2
        else None
    )
    if pair:
        return pair.format(subject=subj_loc, loc="")

    if len(intent.intents) == 1 and intent.intents[0] in _WEB_TEMPLATES:
        return _WEB_TEMPLATES[intent.intents[0]].format(subject=subj_loc, loc="")

    return f"{subj_loc} {_join_intent_labels(intent.intents)}"


def resolve_search_domain(intent: QueryIntent) -> str:
    """Routes domain intent from subject + clean user query."""
    probe = " ".join(x for x in (intent.subject, intent.clean_query) if x)
    return detect_search_domain(probe)


def is_usable_subject(subject: str, max_words: int = 5) -> bool:
    """
    Guards dynamically extracted subjects (the generic 'what is ...' pattern captures anything).
    Rejects intent phrases ('causing this on my forearm', 'the treatment'), overly long
    captures, and subjects with nothing left after removing scaffold words.
    """
    s = (subject or "").lower().strip()
    if not s or len(s.split()) > max_words:
        return False
    if any(rx.search(s) for rx in _INTENT_REGEX.values()):
        return False
    return bool(_scaffold_tokens(s))