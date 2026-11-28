"""
Semantic scope classifier using BGE embeddings + cosine prototype matching.

The classifier uses the same embedding backend and SCOPE_PROTOTYPES
validated in notebooks/04_scope_classifier.ipynb.

Responsibility Split:
    BGEScopeClassifier         -> Semantic domain scoring (MEDICAL / NUTRITION / CASUAL / OUT_OF_SCOPE)
    _subject_is_live()         -> Whether a previous subject is active under dialogue-state rules
    detect_followup()          -> Whether the current query continues that active subject
    _resolve_followup_target() -> Which active domain (MEDICAL or NUTRITION) a live follow-up uses
    _has_identifiable_subject()-> Whether a standalone query identifies a concrete medical subject/symptom
    _needs_clarification()     -> Structural retrieval guard after considering has_resolved_context

This module only routes (MEDICAL / NUTRITION /CASUAL / OUT_OF_SCOPE).
"""

import logging
import re
import time
from typing import Any, Dict, Iterable, Optional

import numpy as np

from config.settings import (
    MEDICAL_SUBJECT_PATTERNS,
    NON_TOPIC_WORDS,
    NUTRITION_KEYWORDS,
)
from models.embeddings import get_shared_embeddings, normalize_vectors
from tools.intent_resolver import mentions_subject
from tools.text_utils import _scaffold_tokens, _tokens

logger = logging.getLogger("mediqwen_scope_classifier")

CONFIDENCE_THRESHOLD = 0.50
MARGIN_THRESHOLD = 0.05

# A query longer than this is never treated as a bare elliptical fragment.
FOLLOWUP_MAX_WORDS = 8

# dialog_state values in which an existing clinical_subject is live.
LIVE_SUBJECT_STATES = {"clinical", "multimodal_triage"}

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

# Minimal Deterministic Marker

def _compile_terms(terms: Iterable[str]) -> "re.Pattern[str]":
    ordered = sorted(set(terms), key=len, reverse=True)
    return re.compile(
        r"\b(?:" + "|".join(re.escape(t) for t in ordered) + r")\b",
        re.IGNORECASE,
    )


_NUTRITION_RE = _compile_terms(NUTRITION_KEYWORDS)
_MEDICAL_SUBJECT_RES = [re.compile(p, re.IGNORECASE) for p in MEDICAL_SUBJECT_PATTERNS]

# Explicit dietary/food-intake phrasing (excludes bare nutrient names like "vitamin B12").
_DIETARY_INTENT_RE = re.compile(
    r"\b(?:eat|eating|food|foods|diet|diets|dietary|meal|meals|snack|snacks|"
    r"calorie|calories|breakfast|lunch|dinner|recipe|hydration)\b",
    re.IGNORECASE,
)

# Acute physical reactions that take precedence over dietary framing (e.g. "hives after eating shrimp").
_ACUTE_REACTION_RE = re.compile(
    r"\b(?:hives|rash\w*|swell\w*|swollen|itch\w*|vomit\w*|nause\w*|diarrhea|"
    r"shortness\s+of\s+breath|difficulty\s+breathing|chest\s+pain|chest\s+tightness|"
    r"faint\w*|anaphyla\w*)\b",
    re.IGNORECASE,
)

# Recognizable physical symptoms, physiological states, and clinical events (excludes generic category words).
_CONCRETE_SYMPTOM_RE = re.compile(
    r"\b(?:"
    r"hives|rash\w*|swell\w*|swollen|itch\w*|vomit\w*|nause\w*|diarrhea|constipat\w*|"
    r"shortness\s+of\s+breath|difficulty\s+breathing|chest\s+pain|chest\s+tightness|"
    r"faint\w*|anaphyla\w*|pain(?:s|ful)?|ache[sd]?|aching|headache\w*|migraine\w*|hurts?|"
    r"fever|bleed\w*|cough\w*|sore\s+throat|numb\w*|dizz\w*|fatigu\w*|insomnia|"
    r"heartburn|reflux|blood\s+(?:pressure|sugar|glucose)|cholesterol|heart\s+rate|heartbeat|"
    r"dehydrat\w*|infect\w*|wound\w*|sprain\w*|burn\w*|allerg\w*"
    r")\b",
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

# Referent and continuation cues used by detect_followup() and _is_unresolved_reference().
_ANAPHOR_RE = re.compile(r"\b(?:it|its|this|that|they|them|these|those)\b", re.IGNORECASE)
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

# Generic clinical category words that do not identify a concrete subject on their own.
_GENERIC_CLINICAL_TERMS = frozenset({
    "medication", "medications", "medicine", "medicines", "drug", "drugs", "pill", "pills",
    "symptom", "symptoms", "sign", "signs",
    "condition", "conditions", "disease", "diseases", "illness", "illnesses",
    "disorder", "disorders", "problem", "problems", "issue", "issues",
    "treatment", "treatments", "therapy", "therapies", "remedy", "remedies", "cure",
    "option", "options", "alternative", "alternatives",
    "contraindication", "contraindications", "dosage", "dosing", "dose",
    "side", "effect", "effects", "complication", "complications", "risk", "risks",
    "prognosis", "diagnosis", "test", "tests", "recovery", "outcome", "outcomes",
})

# Core Predicates (Separated Responsibilities)

def is_explicit_technical_query(query: str) -> bool:
    """Detect explicit software/engineering task requests."""
    return bool(_STRONG_TECH_RE.search(query.strip()))


def _is_dietary_advice_query(q: str) -> bool:
    """
    True for explicit food/diet questions unless the query reports an acute
    physical reaction (e.g., 'hives after eating shrimp').
    Allergy mentions without an acute reaction (e.g., 'peanut allergy') remain NUTRITION.
    """
    if not _DIETARY_INTENT_RE.search(q):
        return False
    if _ACUTE_REACTION_RE.search(q):
        return False
    return True


def _is_elliptical(q: str) -> bool:
    """
    True when a short query contains only scaffold/non-topic words and generic
    clinical category words (e.g., 'what should I do', 'what about the treatment?', 'treatments?').
    """
    tokens = _tokens(q)
    if not tokens or len(tokens) > FOLLOWUP_MAX_WORDS:
        return False
    concrete_tokens = [
        t for t in _scaffold_tokens(q)
        if t not in NON_TOPIC_WORDS and t not in _GENERIC_CLINICAL_TERMS
    ]
    return len(concrete_tokens) == 0


def _subject_is_live(
    clinical_subject: Optional[str],
    previous_state: Optional[str],
    followup_pending: bool = False,
) -> bool:
    """
    Single source of truth for whether a previous subject is active under
    dialogue-state rules. Never treats previous_state=None as live.
    """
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
    """
    True when a standalone query identifies a recognizable medical subject
    (via MEDICAL_SUBJECT_PATTERNS) or a concrete physical symptom/reaction,
    rather than relying on generic words like 'medication' or 'treatment'.
    """
    if _CONCRETE_SYMPTOM_RE.search(q):
        return True

    for rx in _MEDICAL_SUBJECT_RES:
        match = rx.search(q)
        if match and match.group(0).lower().strip() not in _GENERIC_CLINICAL_TERMS:
            return True

    return False


def _has_concrete_nutrition_topic(q: str) -> bool:
    """
    True when a nutrition query names a concrete food/nutrient/meal topic
    (excluding generic dietary verbs/nouns like 'eat', 'food', 'diet', 'meal').
    """
    generic_food_words = {
        "eat", "eating", "food", "foods", "diet", "diets", "dietary",
        "meal", "meals", "snack", "snacks", "day", "night", "today",
    }
    for match in _NUTRITION_RE.finditer(q):
        if match.group(0).lower().strip() not in generic_food_words:
            return True
    return False


def _is_unresolved_reference(
    q: str,
    has_identifiable_subject: bool,
    bge_confident: bool,
    bge_scope: Optional[str],
) -> bool:
    """
    True when a standalone query lacks a concrete topic AND requires an
    unidentified referent to make sense (e.g., 'What about this?', 'How long
    does it take?', 'Can I eat that every day?', 'What should I do?').
    Social pleasantries ('I like this', 'Thanks, that helps') return False.
    """
    if has_identifiable_subject or _has_concrete_nutrition_topic(q):
        return False

    is_question = q.endswith("?") or bool(_QUESTION_START_RE.search(q))
    if is_question and _ANAPHOR_RE.search(q):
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
    """
    Detect whether the query continues a live conversation subject.

    Anaphoric questions can resolve through active context.
    Clearly independent new subjects do not inherit old context.
    """
    if not has_active_context:
        return False

    q = query.lower().strip()
    if not q:
        return False

    is_question = (
        q.endswith("?")
        or bool(_QUESTION_START_RE.search(q))
    )
    has_anaphor = bool(_ANAPHOR_RE.search(q))

    # 1. Explicit reference to the active subject.
    #    Example: "What do you recommend for it?"
    if is_question and has_anaphor:
        return True

    # 2. A clearly independent subject should not inherit context.
    #    Example: "Should I take ibuprofen?"
    if has_new_subject:
        return False

    # 3. Confident casual statements should not inherit context.
    #    Example: "Thanks, that makes sense!"
    if confident and bge_scope == "CASUAL":
        return False

    # 4. Contextual cues or elliptical follow-up fragments.
    return bool(
        _FOLLOWUP_CUE_RE.search(q)
        or _is_elliptical(q)
    )


def _needs_clarification(
    scope: str,
    has_resolved_context: bool,
    has_identifiable_subject: bool,
    is_unresolved_reference: bool,
) -> bool:
    """
    Structural retrieval boundary check:
      1. OUT_OF_SCOPE never triggers clinical clarification.
      2. Resolved follow-up context supplies the subject -> no clarification.
      3. Unresolved referent/elliptical questions without a topic -> clarify.
      4. Standalone MEDICAL queries require an identifiable subject -> clarify if missing.
      5. General NUTRITION requests and social CASUAL statements proceed.
    """
    if scope == "OUT_OF_SCOPE":
        return False
    if has_resolved_context:
        return False
    if is_unresolved_reference:
        return True
    if scope == "MEDICAL" and not has_identifiable_subject:
        return True
    return False


# BGE Prototype Classifier
class BGEScopeClassifier:
    """
    BGE-based semantic scope classifier.

    Prototype embeddings are generated once during initialization.
    Each query is embedded once and compared against all scope prototypes
    using cosine similarity.
    """

    def __init__(self, embeddings=None):
        logger.info("Initializing BGE scope classifier...")

        self.hf_embeddings = (
            embeddings if embeddings is not None else get_shared_embeddings()
        )
        self.prototype_embeddings: Dict[str, np.ndarray] = {}

        for scope, examples in SCOPE_PROTOTYPES.items():
            raw_vectors = self.hf_embeddings.embed_documents(examples)
            self.prototype_embeddings[scope] = normalize_vectors(
                np.asarray(raw_vectors)
            )
            logger.info("scope=%-12s prototypes=%d", scope, len(examples))

        logger.info("BGE scope classifier ready.")

    def classify_scope(self, query: str) -> Dict[str, Any]:
        """Classify a query using maximum cosine similarity against scope prototypes."""
        start_time = time.perf_counter()
        query = query.strip()

        if not query:
            return {
                "query": query,
                "best_scope": None,
                "best_score": 0.0,
                "second_scope": None,
                "second_score": 0.0,
                "margin": 0.0,
                "scores": {},
                "decision": "UNCERTAIN",
                "latency_ms": 0.0,
            }

        raw_query_vector = self.hf_embeddings.embed_query(query)
        query_vector = normalize_vectors(np.asarray([raw_query_vector]))[0]

        scores: Dict[str, float] = {
            scope: float(np.max(prototype_matrix @ query_vector))
            for scope, prototype_matrix in self.prototype_embeddings.items()
        }

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        best_scope, best_score = ranked[0]
        second_scope, second_score = ranked[1]
        margin = best_score - second_score

        is_confident = (
            best_score >= CONFIDENCE_THRESHOLD
            and margin >= MARGIN_THRESHOLD
        )

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return {
            "query": query,
            "best_scope": best_scope,
            "best_score": round(best_score, 4),
            "second_scope": second_scope,
            "second_score": round(second_score, 4),
            "margin": round(margin, 4),
            "scores": {scope: round(score, 4) for scope, score in scores.items()},
            "decision": "CONFIDENT" if is_confident else "UNCERTAIN",
            "latency_ms": round(elapsed_ms, 2),
        }

# Single Public Routing Gate
def classify_scope_with_gate(
    classifier: BGEScopeClassifier,
    query: str,
    clinical_subject: Optional[str] = None,
    previous_state: Optional[str] = None,
    followup_pending: bool = False,
    last_scope: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Single public scope router.

    Priority order:
        1. Explicit technical task               -> OUT_OF_SCOPE
        2. Explicit non-clinical task            -> OUT_OF_SCOPE
        3. Explicit dietary advice (non-acute)   -> NUTRITION (unless continuing NUTRITION follow-up)
        4. Live active context + follow-up       -> followup_target (MEDICAL or NUTRITION)
        5. Confident BGE prediction              -> bge_scope (decision='HIGH_CONFIDENCE')
        6. Otherwise                             -> bge_scope (decision='UNCERTAIN')
        7. Structural clarification guard        -> sets requires_clarification from has_resolved_context
    """
    bge_result = classifier.classify_scope(query)
    q = query.lower().strip()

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
    has_new_subject = standalone_subject and not mentions_active_subject

    is_followup = detect_followup(
    q,
    has_active_context=bool(followup_target),
    bge_scope=bge_scope,
    confident=bge_confident,
    has_new_subject=has_new_subject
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
            "mentions_condition": has_identifiable_subject,
            "mentions_active_subject": mentions_active_subject,
        }

    # 1. Explicit technical task overrides stale clinical context.
    if is_explicit_technical_query(q):
        return _finalize("OUT_OF_SCOPE", "TECHNICAL_INTENT_OVERRIDE", "HIGH_CONFIDENCE")

    # 2. Explicit non-clinical creative/admin task.
    if _NON_CLINICAL_TASK_RE.search(q):
        return _finalize("OUT_OF_SCOPE", "NON_CLINICAL_TASK_OVERRIDE", "HIGH_CONFIDENCE")

    # 3. Explicit dietary advice (domain switch unless already in a NUTRITION follow-up).
    if _is_dietary_advice_query(q) and not (is_followup and followup_target == "NUTRITION"):
        return _finalize("NUTRITION", "DIETARY_INTENT_OVERRIDE", "HIGH_CONFIDENCE")

    # 4. Active conversation follow-up.
    if is_followup and followup_target:
        return _finalize(
            followup_target,
            "ANAPHORA_CONTEXT_OVERRIDE",
            "CONTEXT_RESOLVED",
            resolved_followup=True,
        )

    # 5. Confident BGE prediction.
    if bge_confident:
        return _finalize(bge_scope, "BGE", "HIGH_CONFIDENCE")

    # 6. Uncertain BGE result remains UNCERTAIN rather than being forced into a fallback class.
    return _finalize(bge_scope, "BGE_UNCERTAIN", "UNCERTAIN")