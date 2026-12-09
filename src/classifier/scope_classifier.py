# src/classifier/scope_classifier.py
"""
Semantic scope classifier using BGE embeddings + cosine prototype matching.
"""

import logging
import re
from typing import Any, Dict, FrozenSet, Optional

from classifier.base import CONFIDENCE_THRESHOLD, MARGIN_THRESHOLD, PrototypeClassifier
from config.settings import (
    MEDICAL_SUBJECT_PATTERNS,
    NON_TOPIC_WORDS,
    NUTRITION_KEYWORDS,
    PRONOUN_RE,
)
from tools.text_utils import (
    GENERIC_CLINICAL_TERMS,
    compile_keyword_pattern,
    matches_keywords,
    mentions_subject,
    normalize_input_text,
    scaffold_tokens,
    tokens,
)

logger = logging.getLogger("mediqwen_scope_classifier")

# A query longer than this is never treated as a bare elliptical fragment.
FOLLOWUP_MAX_WORDS = 8

# dialog_state values in which an existing clinical_subject is live.
LIVE_SUBJECT_STATES: FrozenSet[str] = frozenset({"clinical", "multimodal_triage"})

# Scope prototypes (balanced: 20 per class)
SCOPE_PROTOTYPES = {
    "MEDICAL": [
        "What are the treatment options for this condition?",
        "What could be causing this symptom?",
        "Why does my skin itch?",
        "Should I see a doctor?",
        "What are the warning signs of stroke?",
        "How can I manage this infection?",
        "What medications and preventive measures are commonly used?",
        "Is this symptom serious?",
        "What can I do to relieve these symptoms?",
        "What are the possible causes of Cholesterol?",
        "How is this disease diagnosed?",
        "What are the complications of this illness?",
        "When should I seek medical help?",
        "What are the side effects of this medication?",
        "How can I prevent this condition from worsening?",
        "How can I cure this wound?",
        "What are the home remedies for common colds?",
        "What is high blood pressure?",
        "What is diabetes?",
        "What are the symptoms of a heart attack?",
    ],
    "NUTRITION": [
        "What is a healthy diet?",
        "What foods are good for heart health?",
        "What should I eat to get more protein?",
        "What foods should I avoid?",
        "Can you suggest a healthy meal?",
        "How can I improve my diet?",
        "What nutrients do I need?",
        "What are healthy foods for breakfast?",
        "How much protein should I eat?",
        "What is a balanced diet?",
        "How do I read a nutrition label?",
        "How much protein is in one egg?",
        "What are the benefits of eating vegetables?",
        "What are the best sources of vitamin C?",
        "Importance of hydration and drinking water.",
        "What are the important sources of zinc?",
        "What is the function of vitamin D in the body?",
        "How much fiber should I get per day?",
        "What are good food sources of iron and calcium?",
        "What are the nutritional benefits of whole grains?",
    ],
    "CASUAL": [
        "How are you?",
        "Good morning.",
        "Let's chat.",
        "What can you do?",
        "How is your day?",
        "What's something fun to talk about?",
        "Can we have a conversation?",
        "Hello",
        "Tell me something interesting.",
        "Nice to meet you!",
        "Thank you very much",
        "Okay sounds good",
        "Tell me about yourself.",
        "What are your capabilities?",
        "Who are you?",
        "What can you help me with?",
        "That makes sense, thanks for explaining.",
        "Good evening, how is everything going?",
        "I just wanted to say hello.",
        "Got it, I appreciate your help.",
    ],
    "OUT_OF_SCOPE": [
        "Write Python code for a game.",
        "Explain quantum computing.",
        "Help me configure a Linux server.",
        "Write a marketing strategy.",
        "How do I build a website?",
        "How can I improve my public speaking skills?",
        "Explain how a car engine works.",
        "Explain the history of ancient Rome.",
        "What is the capital of France?",
        "Tell me a fun fact about astronomy.",
        "What is the stock market trend today?",
        "Who won the football game?",
        "Tell me a joke or story.",
        "Help me create a monthly personal budget.",
        "Who won the election?",
        "What is the weather like today?",
        "Translate this paragraph into Spanish.",
        "Solve this algebra equation for me.",
        "Recommend a good movie to watch tonight.",
        "Plan a three-day travel itinerary for Tokyo.",
    ],
}

_GENERIC_FOOD_WORDS = frozenset({
    "eat", "eating", "food", "foods", "diet", "diets", "dietary",
    "meal", "meals", "snack", "snacks", "day", "night", "today",
})
_CONCRETE_NUTRITION_RE = compile_keyword_pattern(NUTRITION_KEYWORDS - _GENERIC_FOOD_WORDS)
_MEDICAL_SUBJECT_RES = [p if isinstance(p, re.Pattern) else re.compile(p, re.IGNORECASE) for p in MEDICAL_SUBJECT_PATTERNS]

# Explicit dietary/food-intake phrasing (excludes bare nutrient names like "vitamin B12").
_DIETARY_INTENT_RE = re.compile(
    r"\b(?:eat|eating|food|foods|diet|diets|dietary|meal|meals|snack|snacks|"
    r"calorie|calories|breakfast|lunch|dinner|recipe|hydration)\b",
    re.IGNORECASE,
)

# Shared acute-reaction & symptom alternatives (no duplicate list)
_ACUTE_REACTION_TERMS = (
    r"hives", r"rash\w*", r"swell\w*", r"swollen", r"itch\w*",
    r"vomit\w*", r"nause\w*", r"diarrhea",
    r"shortness\s+of\s+breath", r"difficulty\s+breathing",
    r"chest\s+pain", r"chest\s+tightness",
    r"faint\w*", r"anaphyla\w*",
)

_ADDITIONAL_SYMPTOM_TERMS = (
    r"constipat\w*", r"pain(?:s|ful)?", r"ache[sd]?", r"aching",
    r"headache\w*", r"migraine\w*", r"hurts?", r"fever", r"bleed\w*",
    r"cough\w*", r"sore\s+throat", r"numb\w*", r"dizz\w*",
    r"fatigu\w*", r"insomnia", r"heartburn", r"reflux",
    r"blood\s+(?:pressure|sugar|glucose)", r"cholesterol",
    r"heart\s+rate", r"heartbeat", r"dehydrat\w*",
    r"infect\w*", r"wound\w*", r"sprain\w*", r"burn\w*", r"allerg\w*",
)

# Acute physical reactions that take precedence over dietary framing (e.g. "hives after eating shrimp").
_ACUTE_REACTION_RE = re.compile(
    r"\b(?:" + "|".join(_ACUTE_REACTION_TERMS) + r")\b",
    re.IGNORECASE,
)

# Recognizable physical symptoms, physiological states, and clinical events.
_CONCRETE_SYMPTOM_RE = re.compile(
    r"\b(?:" + "|".join(_ACUTE_REACTION_TERMS + _ADDITIONAL_SYMPTOM_TERMS) + r")\b",
    re.IGNORECASE,
)

# Explicit engineering tasks (requires action + artifact rather than bare nouns like "python" or "software").
_STRONG_TECH_RE = re.compile(
    r"\b(?:"
    r"(?:write|generate|debug|build|create|fix|refactor)\s+(?:a\s+|an\s+|some\s+|this\s+)?"
    r"(?:python|javascript|typescript|java|c\+\+|sql|html|css|bash|shell|react|docker|git)?\s*"
    r"(?:code|script|program|query|function|app|website|web\s+scraper|chatbot|dashboard|database\s+schema|html|css|sql)"
    r"|(?:debug|refactor)\s+(?:this\s+)?(?:python|javascript|typescript|code|script)"
    r"|(?:configure|deploy|install|set\s+up)\s+(?:docker|kubernetes|linux|git|github|powershell|server)"
    r"|source\s+code|database\s+schema"
    r")\b",
    re.IGNORECASE,
)

# Thin non-clinical task boundary (creative artifacts, wordplay, admin documents).
_NON_CLINICAL_TASK_RE = re.compile(
    r"\b(?:"
    r"joke|pun|riddle|crossword|word\s+game"
    r"|(?:write|tell|create)\s+(?:a\s+|me\s+a\s+)?(?:poem|limerick|story|novel|fictional)"
    r"|(?:write|build|create|review|update)\s+(?:a|my)\s+resume"
    r"|cover\s+letter|design\s+a\s+logo"
    r")\b",
    re.IGNORECASE,
)

# Continuation cues used by detect_followup() and _is_unresolved_reference().
_FOLLOWUP_CUE_RE = re.compile(
    r"\b(?:"
    r"what about|how about|what else|anything else|and what if|what if|"
    r"is that normal|is this normal|does that mean|does this mean|"
    r"how long does (?:it|that|this)|how long will (?:it|that|this)|"
    r"what should i (?:do|expect|avoid)"
    r")\b",
    re.IGNORECASE,
)
_QUESTION_START_RE = re.compile(
    r"^(?:what|how|why|when|where|who|which|is|are|can|could|should|do|does|did|will|would)\b",
    re.IGNORECASE,
)


def is_explicit_technical_query(query: str) -> bool:
    """Detect explicit software/engineering task requests."""
    return bool(_STRONG_TECH_RE.search(normalize_input_text(query).strip()))


def _is_dietary_advice_query(q: str) -> bool:
    """
    True for explicit food/diet questions unless the query reports an acute
    physical reaction (e.g., 'hives after eating shrimp').
    """
    if not _DIETARY_INTENT_RE.search(q):
        return False
    if _ACUTE_REACTION_RE.search(q):
        return False
    return True


def _has_concrete_topic_tokens(q: str) -> bool:
    """
    True when the query contains at least one non-generic, non-scaffold token
    (e.g., an out-of-KB disease name like 'fabry' or a misspelled condition like 'diabetis').
    """
    concrete_tokens = [
        t for t in scaffold_tokens(q)
        if t not in NON_TOPIC_WORDS and t not in GENERIC_CLINICAL_TERMS
    ]
    return len(concrete_tokens) > 0


def _is_elliptical(q: str) -> bool:
    """
    True when a short query contains only scaffold/non-topic words and generic
    clinical category words (e.g., 'what should I do', 'what about the treatment?', 'treatments?').
    """
    word_tokens = tokens(q)
    if not word_tokens or len(word_tokens) > FOLLOWUP_MAX_WORDS:
        return False
    return not _has_concrete_topic_tokens(q)


def _subject_is_live(
    clinical_subject: Optional[str],
    previous_state: Optional[str],
    followup_pending: bool = False,
) -> bool:
    """Single source of truth for whether a previous subject is active under dialogue-state rules."""
    if not clinical_subject or not str(clinical_subject).strip():
        return False
    if followup_pending:
        return True
    if previous_state is None:
        return False
    return str(previous_state).lower().strip() in LIVE_SUBJECT_STATES


def _resolve_followup_target(
    clinical_subject: Optional[str],
    previous_state: Optional[str],
    followup_pending: bool = False,
    last_scope: Optional[str] = None,
) -> Optional[str]:
    """Return 'MEDICAL' or 'NUTRITION' only when _subject_is_live() is True."""
    if not _subject_is_live(clinical_subject, previous_state, followup_pending):
        return None
    normalized_last = (last_scope or "").upper().strip()
    return "NUTRITION" if normalized_last == "NUTRITION" else "MEDICAL"


def _has_identifiable_subject(q: str) -> bool:
    """True when a standalone query identifies a recognizable medical subject or concrete symptom."""
    return bool(
        _CONCRETE_SYMPTOM_RE.search(q)
        or any(rx.search(q) for rx in _MEDICAL_SUBJECT_RES)
    )


def _has_concrete_nutrition_topic(q: str) -> bool:
    """True when a nutrition query names a concrete food/nutrient/meal topic."""
    return matches_keywords(q, _CONCRETE_NUTRITION_RE)


def _is_unresolved_reference(
    q: str,
    has_identifiable_subject: bool,
    bge_confident: bool,
    bge_scope: Optional[str],
) -> bool:
    """True when a standalone query lacks a concrete topic AND requires an unidentified referent."""
    if has_identifiable_subject or _has_concrete_nutrition_topic(q):
        return False

    is_question = q.endswith("?") or bool(_QUESTION_START_RE.search(q))
    if is_question and PRONOUN_RE.search(q):
        return True

    if _is_elliptical(q) and not (bge_confident and bge_scope == "CASUAL"):
        return True

    return False


def detect_followup(
    query: str,
    *,
    has_active_context: bool,
    bge_scope: str,
    confident: bool,
    has_new_subject: bool = False,
) -> bool:
    """Detect whether the query continues a live conversation subject."""
    if not has_active_context:
        return False

    q = normalize_input_text(query).lower().strip()
    if not q:
        return False

    is_question = q.endswith("?") or bool(_QUESTION_START_RE.search(q))
    has_anaphor = bool(PRONOUN_RE.search(q))

    if is_question and has_anaphor:
        return True
    if has_new_subject:
        return False
    if confident and bge_scope == "CASUAL":
        return False

    return bool(_FOLLOWUP_CUE_RE.search(q) or _is_elliptical(q))


def _needs_clarification(
    scope: str,
    has_resolved_context: bool,
    has_identifiable_subject: bool,
    is_unresolved_reference: bool,
    has_concrete_topic: bool,
) -> bool:
    """
    Structural retrieval boundary check.

    Allows explicit out-of-KB conditions (e.g. 'Fabry disease') and misspelled
    conditions (e.g. 'diabetis') to proceed to retrieval, where fuzzy subject
    clarification ('Did you mean ...?') or offline/online evidence refusal handles them.
    Only short-circuits genuinely unanchored queries with no concrete topic tokens.
    """
    if scope == "OUT_OF_SCOPE":
        return False
    if has_resolved_context:
        return False
    if is_unresolved_reference:
        return True
    if scope == "MEDICAL" and not has_identifiable_subject and not has_concrete_topic:
        return True
    return False


class ScopeClassifier(PrototypeClassifier):
    """BGE-based semantic scope classifier."""

    def __init__(self, embeddings=None):
        super().__init__(SCOPE_PROTOTYPES, embeddings=embeddings)

    def classify_scope(self, query: str) -> Dict[str, Any]:
        """Classify a query using maximum cosine similarity against scope prototypes."""
        result = self.score(query, empty_label=None)
        return {
            "query": result["query"],
            "best_scope": result["best_label"],
            "best_score": result["best_score"],
            "second_scope": result["second_label"],
            "second_score": result["second_score"],
            "margin": result["margin"],
            "scores": result["scores"],
            "decision": result["decision"],
            "latency_ms": result["latency_ms"],
        }


def classify_scope_with_gate(
    classifier: ScopeClassifier,
    query: str,
    clinical_subject: Optional[str] = None,
    previous_state: Optional[str] = None,
    followup_pending: bool = False,
    last_scope: Optional[str] = None,
) -> Dict[str, Any]:
    """Single public scope router."""
    bge_result = classifier.classify_scope(query)
    q = normalize_input_text(query).lower().strip()

    bge_scope = bge_result["best_scope"]
    bge_decision = bge_result["decision"]
    bge_confident = bge_decision == "CONFIDENT"

    subject_live = _subject_is_live(clinical_subject, previous_state, followup_pending)
    followup_target = _resolve_followup_target(
        clinical_subject, previous_state, followup_pending, last_scope
    )
    mentions_active_subject = mentions_subject(q, clinical_subject)
    standalone_subject = _has_identifiable_subject(q)
    has_identifiable_subject = standalone_subject or (
        subject_live and mentions_active_subject
    )
    has_concrete_topic = has_identifiable_subject or _has_concrete_topic_tokens(q)
    has_new_subject = standalone_subject and not mentions_active_subject

    followup_candidate = detect_followup(
        q,
        has_active_context=bool(followup_target),
        bge_scope=bge_scope,
        confident=bge_confident,
        has_new_subject=has_new_subject,
    )

    unresolved_ref = _is_unresolved_reference(
        q=q,
        has_identifiable_subject=has_identifiable_subject,
        bge_confident=bge_confident,
        bge_scope=bge_scope,
    )

    def _finalize(
        scope: str,
        source: str,
        decision: str,
        resolved_followup: bool = False,
    ) -> Dict[str, Any]:
        has_resolved_context = resolved_followup and followup_target is not None
        clarify = _needs_clarification(
            scope=scope,
            has_resolved_context=has_resolved_context,
            has_identifiable_subject=has_identifiable_subject,
            is_unresolved_reference=unresolved_ref,
            has_concrete_topic=has_concrete_topic,
        )

        overrode = scope != bge_scope
        if overrode:
            logger.debug(
                "Gate override: query=%r bge=%s(%s) -> final=%s(%s)",
                query,
                bge_scope,
                bge_decision,
                scope,
                source,
            )

        return {
            **bge_result,
            "scope": scope,
            "scope_source": source,
            "decision": decision,
            "bge_scope": bge_scope,
            "bge_decision": bge_decision,
            "gate_overrode_bge": overrode,
            "requires_clarification": clarify,
            "subject_is_live": subject_live,
            "is_followup": resolved_followup,
            "has_resolved_context": has_resolved_context,
            "has_identifiable_subject": has_identifiable_subject,
            "mentions_active_subject": mentions_active_subject,
        }

    if is_explicit_technical_query(q):
        return _finalize("OUT_OF_SCOPE", "TECHNICAL_INTENT_OVERRIDE", "HIGH_CONFIDENCE")

    if _NON_CLINICAL_TASK_RE.search(q):
        return _finalize("OUT_OF_SCOPE", "NON_CLINICAL_TASK_OVERRIDE", "HIGH_CONFIDENCE")

    if _is_dietary_advice_query(q) and not (followup_candidate and followup_target == "NUTRITION"):
        return _finalize("NUTRITION", "DIETARY_INTENT_OVERRIDE", "HIGH_CONFIDENCE")

    if followup_candidate and followup_target:
        return _finalize(
            followup_target,
            "ANAPHORA_CONTEXT_OVERRIDE",
            "CONTEXT_RESOLVED",
            resolved_followup=True,
        )

    if bge_confident:
        return _finalize(bge_scope, "BGE", "HIGH_CONFIDENCE")

    return _finalize(bge_scope, "BGE_UNCERTAIN", "UNCERTAIN")