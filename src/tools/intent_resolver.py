# src/tools/intent_resolver.py

from dataclasses import dataclass
import re
from typing import Dict, Optional, Tuple

from config.settings import (
    ALLERGY_KEYWORDS,
    NON_TOPIC_WORDS,
    PRONOUN_RE,
    SCAFFOLD_WORDS,
    match_medical_subject,
)
from tools.text_utils import (
    detect_search_domain,
    is_allergy_query,
    mentions_subject,
    normalize_input_text,
    normalize_query,
    scaffold_tokens,
    tokens,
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
        web_template="{subject} treatment",
        standalone_web_template="treatment for {topic}",
        header_terms=(
            "treatment", "treatments", "management", "home care",
            "home remedy", "home remedies", "therapy", "therapies",
            "therapeutic", "relief", "what to do", "pharmacist",
            "managing", "cure",
        ),
    ),
    "causes": IntentSpec(
        pattern=r"\b(?:caus(?:e|es|ed|ing)|trigger\w*|reasons?|why|what (?:could|might|may) be|what(?:'s| is) wrong with)\b",
        display_order=2,
        label="possible causes",
        local_keyword="causes",
        web_template="possible causes of {subject}",
        standalone_web_template="causes of {topic}",
        header_terms=(
            "cause", "causes", "trigger", "triggers", "etiology", "etiologies",
            "transmission", "risk factor", "risk factors", "why",
            "who gets", "how it happens",
        ),
    ),
    "symptoms": IntentSpec(
        pattern=r"\b(?:symptoms?|signs?)\b",
        display_order=1,
        label="symptoms",
        local_keyword="symptoms",
        web_template="{subject} symptoms",
        standalone_web_template="{topic} symptoms",
        header_terms=(
            "symptom", "symptoms", "sign", "signs",
            "clinical presentation", "presentation", "what to look for",
        ),
    ),
    "diagnosis": IntentSpec(
        pattern=r"\b(?:diagnos\w*|tests?|testing|screening|investigations?|work[- ]?up)\b",
        display_order=4,
        label="diagnosis and testing",
        local_keyword="diagnosis",
        web_template="{subject} diagnosis and testing",
        standalone_web_template="how is {topic} diagnosed",
        header_terms=(
            "diagnosis", "diagnosing", "diagnostic",
            "testing", "tests", "evaluation", "assessment",
        ),
    ),
    "prevention": IntentSpec(
        pattern=r"\b(?:prevent\w*)\b",
        display_order=8,
        label="prevention",
        local_keyword="prevention",
        web_template="{subject} prevention",
        standalone_web_template="how to prevent {topic}",
        header_terms=(
            "prevent", "prevention", "preventing", "risk reduction",
            "self care", "self-care", "lifestyle",
            "vaccine", "vaccines", "vaccination",
        ),
    ),
    "complications": IntentSpec(
        pattern=r"\bcomplications?\b",
        display_order=12,
        label="complications",
        local_keyword="complications",
        web_template="{subject} complications",
        standalone_web_template="complications of {topic}",
        header_terms=(
            "complication", "complications", "sequela", "sequelae",
            "long-term effect", "long-term effects",
            "long term effect", "long term effects",
        ),
    ),
    "side_effects": IntentSpec(
        pattern=r"\bside effects?\b",
        display_order=14,
        label="side effects",
        local_keyword="side effects",
        web_template="{subject} side effects",
        standalone_web_template="side effects of {topic}",
        header_terms=("side effect", "side effects", "adverse"),
    ),
    "risks": IntentSpec(
        pattern=r"\b(?:risks?|risk factors?)\b",
        display_order=15,
        label="risk factors",
        local_keyword="risk factors",
        web_template="{subject} risk factors",
        standalone_web_template="risk factors for {topic}",
        header_terms=("risk", "risks", "risk factor", "risk factors"),
    ),
    "guidelines": IntentSpec(
        pattern=r"\b(?:guidelines?|recommendations?|evidence[- ]based)\b",
        display_order=16,
        label="clinical guidelines",
        local_keyword="guidelines",
        web_template="{subject} clinical guidelines",
        standalone_web_template="clinical guidelines for {topic}",
        header_terms=("guideline", "guidelines", "recommendation", "recommendations"),
    ),
    "prognosis": IntentSpec(
        pattern=r"\b(?:prognos\w*|outlook|life expectancy|how long (?:does|do|will))\b",
        display_order=13,
        label="outlook",
        local_keyword="outlook",
        web_template="{subject} prognosis and outlook",
        standalone_web_template="{topic} prognosis",
        header_terms=("outlook", "duration", "prognosis", "prognostic", "recovery"),
    ),
    "urgency": IntentSpec(
        pattern=r"\b(?:serious|dangerous|urgent|emergency|worr(?:y|ied|ying)|see a doctor|should i (?:go|see)(?: (?:a|the) (?:doctor|gp|physician|specialist))?|what (?:should i do|to do)|what do i do)\b",
        display_order=17,
        label="when to see a doctor",
        local_keyword="when to seek medical care",
        web_template="{subject} when to see a doctor",
        standalone_web_template="{topic} when to seek medical care",
        header_terms=(
            "when to", "seek", "see a doctor", "warning", "warnings",
            "red flag", "red flags", "emergency", "urgent", "first aid",
        ),
    ),
    "interactions": IntentSpec(
        pattern=r"\binteractions?\b",
        display_order=10,
        label="interactions",
        local_keyword="interactions",
        web_template="{subject} interactions",
        standalone_web_template="{topic} interactions",
        header_terms=(
            "interaction", "interactions",
            "drug interaction", "drug interactions",
            "food interaction", "food interactions",
        ),
    ),
    "contraindications": IntentSpec(
        pattern=r"\bcontraindications?\b",
        display_order=11,
        label="contraindications",
        local_keyword="contraindications",
        web_template="{subject} contraindications",
        standalone_web_template="{topic} contraindications",
        header_terms=(
            "contraindication", "contraindications",
            "who should not", "who cannot", "do not take", "do not use",
            "warnings and precautions",
        ),
    ),
    "function": IntentSpec(
        pattern=r"\b(?:functions?|roles?|importance|purpose|benefits?)\b",
        display_order=7,
        label="function and importance",
        local_keyword="function role importance",
        web_template="{subject} function and role",
        standalone_web_template="function and role of {topic}",
        header_terms=(
            "function", "functions", "role", "roles",
            "importance", "what it does", "why you need",
            "benefit", "benefits",
        ),
    ),
    "deficiency": IntentSpec(
        pattern=r"\b(?:deficien\w*|insufficien\w*|lack of|low levels?)\b",
        display_order=3,
        label="deficiency",
        local_keyword="deficiency",
        web_template="{subject} deficiency",
        standalone_web_template="{topic} deficiency",
        header_terms=(
            "deficiency", "deficiencies", "deficient",
            "insufficiency", "insufficient",
            "low level", "low levels", "lack of", "not enough",
        ),
    ),
    "uses": IntentSpec(
        pattern=r"\b(?:uses?|used for)\b",
        display_order=6,
        label="uses",
        local_keyword="uses",
        web_template="{subject} uses",
        standalone_web_template="uses of {topic}",
        header_terms=("use", "uses", "used for", "what is it used for", "indication", "indications"),
    ),
    "nutrition": IntentSpec(
        pattern=r"\b(?:calories?|nutrients?|nutritional value)\b",
        display_order=9,
        label="calories and nutrients",
        local_keyword="calories nutrients",
        web_template="{subject} calories and nutrients",
        standalone_web_template="{topic} calories and nutritional value",
        header_terms=(
            "nutrition", "nutritional", "calorie", "calories",
            "nutrient", "nutrients", "nutritional value",
            "food source", "food sources", "sources of",
        ),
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
        web_template="{subject} recommended daily intake",
        standalone_web_template="{topic} recommended daily intake",
        header_terms=(
            "recommended intake", "recommended intakes", "recommended dietary allowance", "recommended daily",
            "adequate intake", "how much", "daily requirement",
            "dosage", "dosages", "dose", "doses",
            "intake", "recommended dose", "how much per day",
        ),
    ),
}

_INTENT_REGEX = {name: re.compile(spec.pattern, re.IGNORECASE) for name, spec in INTENT_SPECS.items()}
INTENT_HEADER_REGEX = {
    name: re.compile(
        r"\b(?:" + "|".join(re.escape(w) for w in spec.header_terms) + r")\b",
        re.IGNORECASE,
    )
    for name, spec in INTENT_SPECS.items()
}

_WEB_PAIR_TEMPLATES = {
    frozenset({"causes", "symptoms"}):                "{subject} possible causes and symptoms",
    frozenset({"treatment", "causes"}):               "{subject} causes and treatment",
    frozenset({"treatment", "symptoms"}):             "{subject} symptoms and treatment",
    frozenset({"causes", "urgency"}):                 "{subject} possible causes and when to see a doctor",
    frozenset({"symptoms", "prevention"}):            "{subject} symptoms and prevention",
    frozenset({"treatment", "prevention"}):           "{subject} treatment and prevention",
    frozenset({"diagnosis", "treatment"}):            "{subject} diagnosis and treatment",
    frozenset({"symptoms", "complications"}):         "{subject} symptoms and complications",
    frozenset({"causes", "risks"}):                   "{subject} causes and risk factors",
    frozenset({"diagnosis", "guidelines"}):           "{subject} diagnosis guidelines",
    frozenset({"symptoms", "deficiency"}):            "{subject} deficiency symptoms",
    frozenset({"causes", "deficiency"}):              "{subject} deficiency causes",
    frozenset({"side_effects", "interactions"}):      "{subject} side effects and interactions",
    frozenset({"interactions", "contraindications"}): "{subject} interactions and contraindications",
    frozenset({"nutrition", "deficiency"}):           "{subject} nutrition and deficiency",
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
    intents: Tuple[str, ...]         # up to three intents, in detection priority order
    location: Optional[str]          # explicit, relevant, not already in subject
    clean_query: str                 # normalize_query(user_query)
    scope: Optional[str] = None      # BGE scope_classifier output ("MEDICAL", "NUTRITION", etc.)


def _join_intent_labels(intents: Tuple[str, ...]) -> str:
    ordered = sorted(intents, key=lambda n: INTENT_SPECS[n].display_order)
    return " and ".join(INTENT_SPECS[n].label for n in ordered)


def _is_relational(query: str) -> bool:
    """Detects if content words exist on both outer sides of intent match(es)."""
    q = normalize_input_text(query).lower()
    for rx in _INTENT_REGEX.values():
        q = rx.sub("|", q)
    segs = q.split("|")
    return len(segs) > 1 and bool(scaffold_tokens(segs[0])) and bool(scaffold_tokens(segs[-1]))


def _mask_subject_phrase(query_lower: str, subject: Optional[str]) -> str:
    """Blank out the exact subject phrase so words inside condition names don't trigger intents."""
    if not subject:
        return query_lower
    parts = [re.escape(p) for p in re.split(r"[\s\-]+", subject.strip().lower()) if p]
    if not parts:
        return query_lower
    subject_rx = re.compile(r"\b" + r"[\s\-]+".join(parts) + r"\b", re.IGNORECASE)
    return subject_rx.sub(" ", query_lower)


def _extract_intents(
    query_lower: str,
    scope: Optional[str] = None,
    limit: int = 3,
    include_intake: bool = False,
    subject: Optional[str] = None,
) -> Tuple[str, ...]:
    is_nutrition = (
        scope.upper() == "NUTRITION"
        if scope is not None
        else detect_search_domain(query_lower) == "nutrition"
    )
    probe = _mask_subject_phrase(query_lower, subject)
    intents = []
    for name, rx in _INTENT_REGEX.items():
        if name == "recommended_intake" and not (
            include_intake or is_nutrition or _EXPLICIT_INTAKE_RE.search(probe)
        ):
            continue
        if rx.search(probe):
            intents.append(name)
    return tuple(intents[:limit])


def _normalize_web_search_terms(query: str) -> str:
    """Normalize hyphenated nutrient and subtype tokens for web search compatibility."""
    query = re.sub(r"\bvitamin-([a-z]\d{0,2})\b", r"vitamin \1", query, flags=re.IGNORECASE)
    query = re.sub(r"\b(hepatitis|group)-([a-e])\b", r"\1 \2", query, flags=re.IGNORECASE)
    query = re.sub(r"\bomega-(\d+)\b", r"omega \1", query, flags=re.IGNORECASE)
    return query


def _extract_topic_tokens(text: str, *, strip_intake_scaffold: bool) -> list[str]:
    """Strip intent phrases, optional intake scaffolding, and non-topic words."""
    q = normalize_input_text(text).lower()
    for rx in _INTENT_REGEX.values():
        q = rx.sub(" ", q)
    if strip_intake_scaffold:
        q = _INTAKE_SCAFFOLD_RE.sub(" ", q)
    return [t for t in scaffold_tokens(q) if t not in NON_TOPIC_WORDS]


def extract_standalone_topic(intent: QueryIntent) -> Optional[str]:
    """Isolates the core topic token from a standalone query by stripping intent keywords and scaffold words."""
    extracted = _extract_topic_tokens(
        intent.user_query,
        strip_intake_scaffold="recommended_intake" in intent.intents,
    )
    return " ".join(extracted) or None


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


def _merge_subject_location(subject: str, location: str) -> Tuple[str, bool]:
    """Return (formatted_subject, is_redundant) for non-empty subject and location."""
    subject_tokens = tokens(subject)
    loc_tokens = location.split()
    body_part = loc_tokens[-1]

    if body_part in subject_tokens:
        side_mods = [
            w for w in loc_tokens[:-1]
            if w in _SIDE_MODIFIERS and w not in subject_tokens
        ]
        if not side_mods:
            return subject, True
        mod_str = " ".join(side_mods)
        pattern = re.compile(rf"\b{re.escape(body_part)}\b", re.IGNORECASE)
        return pattern.sub(f"{mod_str} {body_part}", subject), False

    return f"{subject} on {location}", False


def format_subject_location(subject: str, location: Optional[str]) -> str:
    if not subject:
        return location or ""
    if not location:
        return subject
    formatted, _ = _merge_subject_location(subject, location)
    return formatted


def resolve_query_intent(
    user_query: str,
    clinical_subject: Optional[str] = None,
    scope: Optional[str] = None,
) -> QueryIntent:
    """
    Shared resolver reading RAW user_query before stop word removal.
    Normalizes smart quotes and invisible characters via normalize_input_text().
    """
    user_query = (user_query or "").strip()
    subject = (clinical_subject or "").strip() or None
    q = normalize_input_text(user_query).lower()
    location = _extract_location(q)
    if location and subject and _merge_subject_location(subject, location)[1]:
        location = None

    return QueryIntent(
        user_query=user_query,
        subject=subject,
        intents=_extract_intents(q, scope=scope, subject=subject),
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
        return topic
    if _is_relational(intent.user_query):
        return " ".join(scaffold_tokens(intent.user_query))
    if len(intent.intents) >= 2:
        return f"{topic} {_join_intent_labels(intent.intents)}"
    return INTENT_SPECS[intent.intents[0]].standalone_web_template.format(topic=topic)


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
        raw_web_query = build_standalone_web_query(intent)
    else:
        subj_loc = format_subject_location(intent.subject, intent.location)
        if not intent.intents:
            subj_loc_tokens = tokens(subj_loc)
            extra = [
                w for w in intent.clean_query.split()
                if w.lower() not in subj_loc_tokens and w.lower() not in SCAFFOLD_WORDS
            ][:_MAX_OPTIONAL_WORDS]
            raw_web_query = f"{subj_loc} {' '.join(extra)}".strip() if extra else subj_loc
        elif len(intent.intents) == 2 and frozenset(intent.intents) in _WEB_PAIR_TEMPLATES:
            raw_web_query = _WEB_PAIR_TEMPLATES[frozenset(intent.intents)].format(subject=subj_loc)
        elif len(intent.intents) == 1 and intent.intents[0] in INTENT_SPECS:
            raw_web_query = INTENT_SPECS[intent.intents[0]].web_template.format(subject=subj_loc)
        else:
            raw_web_query = f"{subj_loc} {_join_intent_labels(intent.intents)}"

    return _normalize_web_search_terms(raw_web_query)


def resolve_search_domain(intent: QueryIntent) -> str:
    """Routes web search domain using BGE scope_classifier output + allergy safety override."""
    probe = " ".join(x for x in (intent.subject, intent.clean_query) if x)
    if intent.scope is None or is_allergy_query(probe):
        return detect_search_domain(probe)
    return "nutrition" if intent.scope.upper() == "NUTRITION" else "clinical"

_TARGETLESS_ATTR_Q_RE = re.compile(
    r"^\s*(what\s+(?:is|are)\s+(?:the\s+)?[^?.!]+?)(\??)\s*$",
    re.IGNORECASE,
)


def _has_explicit_topic(query_lower: str) -> bool:
    """True when the query names a concrete entity outside intent, scaffold, and non-topic words."""
    return bool(_extract_topic_tokens(query_lower, strip_intake_scaffold=True))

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

    if _extract_intents(entity.lower(), include_intake=True, subject=match_medical_subject(entity)):
        return None

    pq = pending_query.strip()
    pronoun_match = PRONOUN_RE.search(pq)

    # 1. Pronoun resolution via PRONOUN_RE ("its <noun phrase>", "doses of it?", "about this?")
    if pronoun_match:
        if pronoun_match.group(0).lower() == "its":
            tail = pq[pronoun_match.end():]
            noun_match = re.match(r"\s+([^?.!]+)", tail)
            if noun_match:
                resolved = (
                    f"{pq[:pronoun_match.start()]}the {noun_match.group(1).strip()} "
                    f"of {entity}{tail[noun_match.end():]}"
                )
            else:
                resolved = f"{pq[:pronoun_match.start()]}{entity}{tail}"
            resolved = re.sub(
                r"\bwhat is the (uses)\b",
                r"What are the \1",
                resolved,
                flags=re.IGNORECASE,
            )
        else:
            resolved = f"{pq[:pronoun_match.start()]}{entity}{pq[pronoun_match.end():]}"
    # 2. Targetless attribute question ("What are the symptoms?")
    elif _TARGETLESS_ATTR_Q_RE.match(pq):
        resolved = _TARGETLESS_ATTR_Q_RE.sub(rf"\1 of {entity}\2", pq)
    # 3. Bare attribute fragment ("symptoms?", "dosage?")
    else:
        resolved = f"{entity} {pq}"

    return resolved, entity