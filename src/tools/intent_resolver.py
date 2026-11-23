# src/tools/intent_resolver.py

from dataclasses import dataclass
import re
from typing import Optional, Tuple

from config.settings import NON_TOPIC_WORDS, _SCAFFOLD_WORDS, TOKEN_REGEX, ALLERGY_KEYWORDS
from tools.text_utils import (
    _scaffold_tokens,
    _tokens,
    detect_search_domain,
    normalize_query,
)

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
    ("recommended_intake",
        r"\b(?:"
        r"how much|"
        r"how many|"
        r"daily intake|"
        r"recommended intake|"
        r"recommended amount|"
        r"recommended daily|"
        r"per day|"
        r"daily requirement|"
        r"adequate intake|"
        r"dosage"
        r")\b",
    ),
]
_INTENT_REGEX = {name: re.compile(pat) for name, pat in _INTENT_PATTERNS}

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
    "recommended_intake",
)

_INTENT_LABELS = {
    "causes":             "possible causes",
    "symptoms":           "symptoms",
    "diagnosis":          "diagnosis and testing",
    "treatment":          "treatment",
    "prevention":         "prevention",
    "complications":      "complications",
    "prognosis":          "outlook",
    "side_effects":       "side effects",
    "risks":              "risk factors",
    "guidelines":         "clinical guidelines",
    "urgency":            "when to see a doctor",
    "recommended_intake": "recommended daily intake",
}

_WEB_TEMPLATES = {
    "causes":             "possible causes of {subject}{loc}",
    "symptoms":           "{subject}{loc} symptoms",
    "diagnosis":          "{subject}{loc} diagnosis and testing",
    "treatment":          "{subject}{loc} treatment",
    "prevention":         "{subject}{loc} prevention",
    "complications":      "{subject}{loc} complications",
    "prognosis":          "{subject}{loc} prognosis and outlook",
    "side_effects":       "{subject}{loc} side effects",
    "risks":              "{subject}{loc} risk factors",
    "guidelines":         "{subject}{loc} clinical guidelines",
    "urgency":            "{subject}{loc} when to see a doctor",
    "recommended_intake": "{subject}{loc} recommended daily intake",
}

_WEB_PAIR_TEMPLATES = {
    frozenset({"causes", "symptoms"}):        "{subject}{loc} possible causes and symptoms",
    frozenset({"treatment", "causes"}):       "{subject}{loc} causes and treatment",
    frozenset({"treatment", "symptoms"}):     "{subject}{loc} symptoms and treatment",
    frozenset({"causes", "urgency"}):         "{subject}{loc} possible causes and when to see a doctor",
    frozenset({"symptoms", "prevention"}):    "{subject}{loc} symptoms and prevention",
    frozenset({"treatment", "prevention"}):   "{subject}{loc} treatment and prevention",
    frozenset({"diagnosis", "treatment"}):    "{subject}{loc} diagnosis and treatment",
    frozenset({"symptoms", "complications"}): "{subject}{loc} symptoms and complications",
    frozenset({"causes", "risks"}):           "{subject}{loc} causes and risk factors",
    frozenset({"diagnosis", "guidelines"}):   "{subject}{loc} diagnosis guidelines",
}

_STANDALONE_WEB_TEMPLATES = {
    "symptoms":           "{topic} symptoms",
    "causes":             "causes of {topic}",
    "diagnosis":          "how is {topic} diagnosed",
    "prognosis":          "{topic} prognosis",
    "treatment":          "treatment for {topic}",
    "prevention":         "how to prevent {topic}",
    "complications":      "complications of {topic}",
    "side_effects":       "side effects of {topic}",
    "risks":              "risk factors for {topic}",
    "guidelines":         "clinical guidelines for {topic}",
    "urgency":            "{topic} when to seek medical care",
    "recommended_intake": "{topic} recommended daily intake",
}

_LOCAL_INTENT_KEYWORD = {
    "treatment":          "treatment",
    "causes":             "causes",
    "symptoms":           "symptoms",
    "diagnosis":          "diagnosis",
    "prognosis":          "outlook",
    "prevention":         "prevention",
    "complications":      "complications",
    "side_effects":       "side effects",
    "risks":              "risk factors",
    "guidelines":         "guidelines",
    "urgency":            "when to seek medical care",
    "recommended_intake": "recommended intake",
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

_EXPLICIT_INTAKE_RE = re.compile(
    r"\b(?:daily intake|recommended intake|recommended amount|recommended daily|adequate intake|daily requirement)\b"
)
_INTAKE_SCAFFOLD_RE = re.compile(
    r"\b(?:(?:do|does|should)\s+(?:i|we|you|one|a\s+person)\s+)?(?:need|needs|needed|require|requires|take|get)\b"
)


@dataclass(frozen=True)
class QueryIntent:
    """Resolved retrieval intent. Built once, consumed by local and web query builders."""
    user_query: str                  # original, untouched
    subject: Optional[str]           # clinical_subject from state
    intents: Tuple[str, ...]         # up to three, in priority order
    location: Optional[str]          # explicit, relevant, not already in subject
    clean_query: str                 # normalize_query(user_query)
    scope: Optional[str] = None      # BGE scope_classifier output ("MEDICAL", "NUTRITION", etc.)


def mentions_subject(text: str, subject: Optional[str]) -> bool:
    """Return True when subject appears as a whole word/phrase (case-insensitive)."""
    s = (subject or "").strip()
    return bool(s) and re.search(rf"\b{re.escape(s)}\b", text, flags=re.IGNORECASE) is not None


def _join_intent_labels(intents: Tuple[str, ...]) -> str:
    ordered = sorted(intents, key=_DISPLAY_ORDER.index)
    return " and ".join(_INTENT_LABELS[n] for n in ordered)


def _is_relational(query: str) -> bool:
    """Detects if content words exist on both outer sides of intent match(es)."""
    q = re.sub(r"[\u2018\u2019']", "'", query.lower())
    for rx in _INTENT_REGEX.values():
        q = rx.sub("|", q)
    segs = q.split("|")
    return len(segs) > 1 and bool(_scaffold_tokens(segs[0])) and bool(_scaffold_tokens(segs[-1]))


def _extract_intents(
    query_lower: str,
    scope: Optional[str] = None,
    limit: int = 3,
) -> Tuple[str, ...]:
    is_nutrition = (
        scope.upper() == "NUTRITION"
        if scope is not None
        else detect_search_domain(query_lower) == "nutrition"
    )
    intents = []
    for name, rx in _INTENT_REGEX.items():
        if name == "recommended_intake" and not (
            is_nutrition or _EXPLICIT_INTAKE_RE.search(query_lower)
        ):
            continue
        if rx.search(query_lower):
            intents.append(name)
    return tuple(intents[:limit])


def _normalize_web_search_terms(query: str) -> str:
    """Normalize nutrient names for web search compatibility."""
    query = re.sub(r"\bvitamin-([a-z]\d{0,2})\b", r"vitamin \1", query, flags=re.IGNORECASE)
    query = re.sub(r"\bomega-(\d+)\b", r"omega \1", query, flags=re.IGNORECASE)
    return query


def _extract_standalone_topic(intent: QueryIntent) -> Optional[str]:
    """Isolates the core topic token from a standalone query by stripping intent keywords and scaffold words."""
    q = re.sub(r"[\u2018\u2019']", "'", intent.user_query.lower())
    for rx in _INTENT_REGEX.values():
        q = rx.sub(" ", q)
    if "recommended_intake" in intent.intents:
        q = _INTAKE_SCAFFOLD_RE.sub(" ", q)
    tokens = [t for t in _scaffold_tokens(q) if t not in NON_TOPIC_WORDS]
    return " ".join(tokens) or None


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


def resolve_query_intent(
    user_query: str,
    clinical_subject: Optional[str] = None,
    scope: Optional[str] = None,
) -> QueryIntent:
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
        intents=_extract_intents(q, scope=scope),
        location=location,
        clean_query=normalize_query(user_query),
        scope=scope,
    )


def build_standalone_web_query(intent: QueryIntent) -> str:
    """Generates a web query when clinical_subject is None."""
    topic = _extract_standalone_topic(intent)
    if not topic:
        return ""

    if not intent.intents:
        query = topic
    elif _is_relational(intent.user_query):
        query = " ".join(_scaffold_tokens(intent.user_query))
    elif len(intent.intents) >= 2:
        query = f"{topic} {_join_intent_labels(intent.intents)}"
    else:
        query = _STANDALONE_WEB_TEMPLATES[intent.intents[0]].format(topic=topic)

    return _normalize_web_search_terms(query)


def build_local_query(intent: QueryIntent) -> str:
    """Local hybrid-search query builder preserving full sentence structure for BGE similarity."""
    if intent.subject and not mentions_subject(intent.user_query, intent.subject):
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
    """Routes web search domain using BGE scope_classifier output + allergy safety override."""
    probe = " ".join(x for x in (intent.subject, intent.clean_query) if x)
    tokens = set(TOKEN_REGEX.findall(probe.lower()))

    # Safety override: allergy queries always search clinical sources even if diet/food is mentioned
    if tokens & ALLERGY_KEYWORDS:
        return "clinical"

    if intent.scope is not None:
        return "nutrition" if intent.scope.upper() == "NUTRITION" else "clinical"

    return detect_search_domain(probe)


def is_usable_subject(subject: str, max_words: int = 5) -> bool:
    """Guards dynamically extracted subjects against generic or intent-only captures."""
    s = (subject or "").lower().strip()
    if not s or len(s.split()) > max_words:
        return False
    if any(rx.search(s) for rx in _INTENT_REGEX.values()):
        return False
    return any(t not in NON_TOPIC_WORDS for t in _scaffold_tokens(s))