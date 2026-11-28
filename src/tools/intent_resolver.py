# src/tools/intent_resolver.py

from dataclasses import dataclass
import re
from typing import Dict, Optional, Tuple

from config.settings import (
    ALLERGY_KEYWORDS,
    NON_ENTITY_PREDICATE_WORDS,
    NON_TOPIC_WORDS,
    PRONOUN_RE,
    TOKEN_REGEX,
    _SCAFFOLD_WORDS,
)

from tools.text_utils import (
    _scaffold_tokens,
    _tokens,
    detect_search_domain,
    normalize_query,
)

@dataclass(frozen=True)
class IntentSpec:
    pattern: str
    display_order: int
    label: str
    local_keyword: str
    web_template: str
    standalone_web_template: str
    header_terms: Tuple[str, ...]


# Insertion order = detection priority; display_order = label join order.
INTENT_SPECS: Dict[str, IntentSpec] = {
    "treatment": IntentSpec(
        pattern=r"\b(?:treat\w*|cure[sd]?|curing|manag(?:e|ing|ement)|remed(?:y|ies)|relie(?:f|ve|ving)|medications?|medicines?|ointments?|creams?)\b",
        display_order=5,
        label="treatment",
        local_keyword="treatment",
        web_template="{subject}{loc} treatment",
        standalone_web_template="treatment for {topic}",
        header_terms=("treatment", "management", "home care", "home remed", "therap", "relief", "what to do", "pharmacist", "managing", "cure"),
    ),
    "causes": IntentSpec(
        pattern=r"\b(?:caus(?:e|es|ed|ing)|trigger\w*|reasons?|why|what (?:could|might|may) be|what(?:'s| is) wrong with)\b",
        display_order=2,
        label="possible causes",
        local_keyword="causes",
        web_template="possible causes of {subject}{loc}",
        standalone_web_template="causes of {topic}",
        header_terms=("cause", "trigger", "etiolog", "transmission", "risk factor", "why", "who gets", "how it happens"),
    ),
    "symptoms": IntentSpec(
        pattern=r"\b(?:symptoms?|signs?)\b",
        display_order=1,
        label="symptoms",
        local_keyword="symptoms",
        web_template="{subject}{loc} symptoms",
        standalone_web_template="{topic} symptoms",
        header_terms=("symptom", "sign", "clinical presentation", "presentation", "what to look for"),
    ),
    "diagnosis": IntentSpec(
        pattern=r"\b(?:diagnos\w*|tests?|testing|screening|investigations?|work[- ]?up)\b",
        display_order=4,
        label="diagnosis and testing",
        local_keyword="diagnosis",
        web_template="{subject}{loc} diagnosis and testing",
        standalone_web_template="how is {topic} diagnosed",
        header_terms=("diagnos", "testing", "tests", "evaluation", "assessment"),
    ),
    "prevention": IntentSpec(
        pattern=r"\b(?:prevent\w*)\b",
        display_order=8,
        label="prevention",
        local_keyword="prevention",
        web_template="{subject}{loc} prevention",
        standalone_web_template="how to prevent {topic}",
        header_terms=("prevent", "risk reduction", "self care", "self-care", "lifestyle", "vaccin"),
    ),
    "complications": IntentSpec(
        pattern=r"\bcomplications?\b",
        display_order=12,
        label="complications",
        local_keyword="complications",
        web_template="{subject}{loc} complications",
        standalone_web_template="complications of {topic}",
        header_terms=("complication", "sequela", "long-term effect", "long term effect"),
    ),
    "side_effects": IntentSpec(
        pattern=r"\bside effects?\b",
        display_order=14,
        label="side effects",
        local_keyword="side effects",
        web_template="{subject}{loc} side effects",
        standalone_web_template="side effects of {topic}",
        header_terms=("side effect", "adverse"),
    ),
    "risks": IntentSpec(
        pattern=r"\b(?:risks?|risk factors?)\b",
        display_order=15,
        label="risk factors",
        local_keyword="risk factors",
        web_template="{subject}{loc} risk factors",
        standalone_web_template="risk factors for {topic}",
        header_terms=("risk factor", "risks"),
    ),
    "guidelines": IntentSpec(
        pattern=r"\b(?:guidelines?|recommendations?|evidence[- ]based)\b",
        display_order=16,
        label="clinical guidelines",
        local_keyword="guidelines",
        web_template="{subject}{loc} clinical guidelines",
        standalone_web_template="clinical guidelines for {topic}",
        header_terms=("guideline", "recommendation"),
    ),
    "prognosis": IntentSpec(
        pattern=r"\b(?:prognos\w*|outlook|life expectancy|how long (?:does|do|will))\b",
        display_order=13,
        label="outlook",
        local_keyword="outlook",
        web_template="{subject}{loc} prognosis and outlook",
        standalone_web_template="{topic} prognosis",
        header_terms=("outlook", "duration", "prognos", "recovery"),
    ),
    "urgency": IntentSpec(
        pattern=r"\b(?:serious|dangerous|urgent|emergency|worr(?:y|ied|ying)|see a doctor|should i (?:go|see)(?: (?:a|the) (?:doctor|gp|physician|specialist))?|what (?:should i do|to do)|what do i do)\b",
        display_order=17,
        label="when to see a doctor",
        local_keyword="when to seek medical care",
        web_template="{subject}{loc} when to see a doctor",
        standalone_web_template="{topic} when to seek medical care",
        header_terms=("when to", "seek", "see a doctor", "warning", "red flag", "emergency", "urgent", "first aid"),
    ),
    "interactions": IntentSpec(
        pattern=r"\binteractions?\b",
        display_order=10,
        label="interactions",
        local_keyword="interactions",
        web_template="{subject}{loc} interactions",
        standalone_web_template="{topic} interactions",
        header_terms=("interaction", "drug interaction", "food interaction"),
    ),
    "contraindications": IntentSpec(
        pattern=r"\bcontraindications?\b",
        display_order=11,
        label="contraindications",
        local_keyword="contraindications",
        web_template="{subject}{loc} contraindications",
        standalone_web_template="{topic} contraindications",
        header_terms=("contraindication", "who should not", "who cannot", "do not take", "do not use", "warnings and precautions"),
    ),
    "function": IntentSpec(
        pattern=r"\b(?:functions?|roles?|importance|purpose|benefits?)\b",
        display_order=7,
        label="function and importance",
        local_keyword="function role importance",
        web_template="{subject}{loc} function and role",
        standalone_web_template="function and role of {topic}",
        header_terms=("function", "role", "importance", "what it does", "why you need", "benefits"),
    ),
    "deficiency": IntentSpec(
        pattern=r"\b(?:deficien\w*|insufficien\w*|lack of|low levels?)\b",
        display_order=3,
        label="deficiency",
        local_keyword="deficiency",
        web_template="{subject}{loc} deficiency",
        standalone_web_template="{topic} deficiency",
        header_terms=("deficien", "insufficien", "low level", "lack of", "not enough"),
    ),
    "uses": IntentSpec(
        pattern=r"\b(?:uses?|used for)\b",
        display_order=6,
        label="uses",
        local_keyword="uses",
        web_template="{subject}{loc} uses",
        standalone_web_template="uses of {topic}",
        header_terms=("uses", "used for", "what is it used for", "indication"),
    ),
    "nutrition": IntentSpec(
        pattern=r"\b(?:calories?|nutrients?|nutritional value)\b",
        display_order=9,
        label="calories and nutrients",
        local_keyword="calories nutrients",
        web_template="{subject}{loc} calories and nutrients",
        standalone_web_template="{topic} calories and nutritional value",
        header_terms=("nutrition", "calorie", "nutrient", "nutritional value", "food sources", "sources of"),
    ),
    "recommended_intake": IntentSpec(
        pattern=(
            r"\b(?:"
            r"how much|how many|daily intake|recommended intake|"
            r"recommended amount|recommended daily|per day|"
            r"daily requirement|adequate intake|dosages?|doses?"
            r")\b"
        ),
        display_order=18,
        label="recommended daily intake",
        local_keyword="recommended intake",
        web_template="{subject}{loc} recommended daily intake",
        standalone_web_template="{topic} recommended daily intake",
        header_terms=(
            "recommended intake", "recommended dietary allowance", "recommended daily",
            "adequate intake", "how much", "daily requirement", "dosage",
            "intake", "recommended dose", "how much per day",
        ),
    ),
}

_INTENT_REGEX = {name: re.compile(spec.pattern) for name, spec in INTENT_SPECS.items()}
INTENT_HEADER_REGEX = {
    name: re.compile(r"\b(?:" + "|".join(re.escape(w) for w in spec.header_terms) + ")", re.IGNORECASE)
    for name, spec in INTENT_SPECS.items()
}

_WEB_PAIR_TEMPLATES = {
    frozenset({"causes", "symptoms"}):                "{subject}{loc} possible causes and symptoms",
    frozenset({"treatment", "causes"}):               "{subject}{loc} causes and treatment",
    frozenset({"treatment", "symptoms"}):     "{subject}{loc} symptoms and treatment",
    frozenset({"causes", "urgency"}):                 "{subject}{loc} possible causes and when to see a doctor",
    frozenset({"symptoms", "prevention"}):            "{subject}{loc} symptoms and prevention",
    frozenset({"treatment", "prevention"}):           "{subject}{loc} treatment and prevention",
    frozenset({"diagnosis", "treatment"}):            "{subject}{loc} diagnosis and treatment",
    frozenset({"symptoms", "complications"}):         "{subject}{loc} symptoms and complications",
    frozenset({"causes", "risks"}):                   "{subject}{loc} causes and risk factors",
    frozenset({"diagnosis", "guidelines"}):           "{subject}{loc} diagnosis guidelines",
    frozenset({"symptoms", "deficiency"}):            "{subject}{loc} deficiency symptoms",
    frozenset({"causes", "deficiency"}):              "{subject}{loc} deficiency causes",
    frozenset({"side_effects", "interactions"}):      "{subject}{loc} side effects and interactions",
    frozenset({"interactions", "contraindications"}): "{subject}{loc} interactions and contraindications",
    frozenset({"nutrition", "deficiency"}):           "{subject}{loc} nutrition and deficiency",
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


def _clean_quotes(text: str) -> str:
    return text.replace("\u2018", "'").replace("\u2019", "'")


def _join_intent_labels(intents: Tuple[str, ...]) -> str:
    ordered = sorted(intents, key=lambda n: INTENT_SPECS[n].display_order)
    return " and ".join(INTENT_SPECS[n].label for n in ordered)


def _is_relational(query: str) -> bool:
    """Detects if content words exist on both outer sides of intent match(es)."""
    q = _clean_quotes(query.lower())
    for rx in _INTENT_REGEX.values():
        q = rx.sub("|", q)
    segs = q.split("|")
    return len(segs) > 1 and bool(_scaffold_tokens(segs[0])) and bool(_scaffold_tokens(segs[-1]))

def _extract_intents(
    query_lower: str,
    scope: Optional[str] = None,
    limit: int = 3,
    include_intake: bool = False,
) -> Tuple[str, ...]:
    is_nutrition = (
        scope.upper() == "NUTRITION"
        if scope is not None
        else detect_search_domain(query_lower) == "nutrition"
    )
    intents = []
    for name, rx in _INTENT_REGEX.items():
        if name == "recommended_intake" and not (
            include_intake or is_nutrition or _EXPLICIT_INTAKE_RE.search(query_lower)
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


def extract_standalone_topic(intent: QueryIntent) -> Optional[str]:
    """Isolates the core topic token from a standalone query by stripping intent keywords and scaffold words."""
    q = _clean_quotes(intent.user_query.lower())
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
    q = _clean_quotes(user_query.lower())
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
    topic = extract_standalone_topic(intent)
    if not topic:
        return ""

    if not intent.intents:
        query = topic
    elif _is_relational(intent.user_query):
        query = " ".join(_scaffold_tokens(intent.user_query))
    elif len(intent.intents) >= 2:
        query = f"{topic} {_join_intent_labels(intent.intents)}"
    else:
        query = INTENT_SPECS[intent.intents[0]].standalone_web_template.format(topic=topic)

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
            query = f"{query} {INTENT_SPECS[name].local_keyword}".strip()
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

    if len(intent.intents) == 1 and intent.intents[0] in INTENT_SPECS:
        return INTENT_SPECS[intent.intents[0]].web_template.format(subject=subj_loc, loc="")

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

_POSSESSIVE_ITS_RE = re.compile(r"\bits\s+([^?.!]+)", re.IGNORECASE)
_TARGETLESS_ATTR_Q_RE = re.compile(
    r"^\s*(what\s+(?:is|are)\s+(?:the\s+)?[^?.!]+?)(\??)\s*$",
    re.IGNORECASE,
)


def _has_explicit_topic(query_lower: str) -> bool:
    """True when the query names a concrete entity outside intent, scaffold, and predicate words."""
    q = _clean_quotes(query_lower)
    for rx in _INTENT_REGEX.values():
        q = rx.sub(" ", q)
    q = _INTAKE_SCAFFOLD_RE.sub(" ", q)
    tokens = [
        t for t in _scaffold_tokens(q)
        if t not in NON_TOPIC_WORDS and t not in NON_ENTITY_PREDICATE_WORDS
    ]
    return bool(tokens)


def is_usable_subject(subject: str, max_words: int = 5) -> bool:
    """Guards dynamically extracted subjects against generic or intent-only captures."""
    s = (subject or "").lower().strip()
    if not s or len(s.split()) > max_words:
        return False
    return _has_explicit_topic(s)


def merge_clarification_query(pending_query: str, entity_reply: str) -> Optional[Tuple[str, str]]:
    """
    Combine a stored unanchored query with the user's entity reply into natural phrasing.
    Example: 'What are its side effects?' + 'Amoxicillin' -> 'What are the side effects of Amoxicillin?'
    """
    entity = re.sub(
        r"^\s*(?:for|about|of|regarding|it's|its|it is)\s+",
        "",
        entity_reply.strip(),
        flags=re.IGNORECASE,
    ).rstrip(".!? ").strip()

    if not entity or not is_usable_subject(entity):
        return None

    if _extract_intents(entity.lower(), include_intake=True):
        return None

    pq = pending_query.strip()

    # 1. Possessive "its <noun phrase>" -> "the <noun phrase> of <entity>"
    if _POSSESSIVE_ITS_RE.search(pq):
        resolved = _POSSESSIVE_ITS_RE.sub(
            lambda m: f"the {m.group(1).strip()} of {entity}",
            pq,
            count=1,
        )
        resolved = re.sub(r"\bwhat is the (uses)\b", r"What are the \1", resolved, flags=re.IGNORECASE)
    # 2. Objective/subject pronouns ("doses of it?", "What should I do about this?")
    elif PRONOUN_RE.search(pq):
        resolved = PRONOUN_RE.sub(entity, pq, count=1)
    # 3. Targetless attribute question ("What are the symptoms?")
    elif _TARGETLESS_ATTR_Q_RE.match(pq):
        resolved = _TARGETLESS_ATTR_Q_RE.sub(rf"\1 of {entity}\2", pq)
    # 4. Bare attribute fragment ("symptoms?", "dosage?")
    else:
        resolved = f"{entity} {pq}"

    return resolved, entity