"""
Semantic scope classifier using BGE embeddings + cosine prototype matching.

The classifier uses the same embedding backend and SCOPE_PROTOTYPES
validated in notebooks/04_scope_classifier.ipynb.

Architecture:
    User Query
        |
    BGE Scope Classifier           -> bge_scope / bge_decision (never overwritten)
        |
    Deterministic gate (priority order, see classify_scope_with_gate)
        |
    scope  (final)  +  is_followup / mentions_condition / mentions_active_subject

This module intentionally does NOT use an LLM or a separate Context Resolver
agent. Follow-ups are resolved from state the Dialogue Manager already owns
(clinical_subject, previous_state, followup_pending, last_scope).

Thresholds should be re-tuned in the notebook before changing them here.

Layering: guardrails.py hard-blocks code, injection, self-harm and restricted
requests before this module runs. This module only routes (MEDICAL / NUTRITION /
CASUAL / OUT_OF_SCOPE). Its technical override is a thin safety net so a stale
clinical_subject cannot capture an obviously technical query.
"""

import logging
import re
import time
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np

from config.settings import (
    ALLERGY_KEYWORDS,
    MEDICAL_SUBJECT_PATTERNS,
    NON_TOPIC_WORDS,
    NUTRITION_KEYWORDS,
    TOKEN_REGEX,
)
from models.embeddings import get_shared_embeddings, normalize_vectors
from tools.intent_resolver import _INTENT_REGEX, mentions_subject
from tools.text_utils import _scaffold_tokens, _tokens

logger = logging.getLogger("mediqwen_scope_classifier")

CONFIDENCE_THRESHOLD = 0.50
MARGIN_THRESHOLD = 0.05

# Lowest BGE score at which an UNCERTAIN MEDICAL/NUTRITION guess is trusted
# instead of falling back to CASUAL. PLACEHOLDER: tune in the notebook.
UNCERTAIN_FLOOR = 0.40

# A query longer than this is never "elliptical" (too much content to be a bare follow-up).
FOLLOWUP_MAX_WORDS = 8

# dialog_state values in which an existing clinical_subject is still "live".
LIVE_SUBJECT_STATES = {"clinical", "multimodal_triage"}

CLINICAL_SCOPES = ("MEDICAL", "NUTRITION")

# Clinical-only intent keys reused from intent_resolver (excludes broad words like "why" or "serious").
_CLINICAL_INTENT_KEYS = ("treatment", "diagnosis", "side_effects", "complications", "prognosis")
_CLINICAL_INTENT_RES = tuple(_INTENT_REGEX[k] for k in _CLINICAL_INTENT_KEYS)

# Scope prototypes
SCOPE_PROTOTYPES = {
    "MEDICAL": [
        "What are the treatment options for this condition?",
        "What could be causing this symptom?",
        "Why does my skin itch?",
        "Should I see a doctor?",
        "What are the warning signs?",
        "How can I manage this condition?",
        "What medications are commonly used?",
        "Is this symptom serious?",
        "What can I do to relieve these symptoms?",
        "What are the possible causes?",
        "How is this diagnosed?",
        "What are the complications of this illness?",
        "When should I seek medical help?",
        "What are the side effects of this medication?",
        "How can I prevent this condition from worsening?",
        "How can i cure this condition?",
        "What are the home remedies for this symptom?",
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
        "Hy there",
        "Nice to meet you!",
        "Thank you very much",
        "Okay sounds good",
        "Tell me about yourself.",
        "What are your capabilities?",
        "Who are you?",
        "What can you help me with?",
    ],
    "OUT_OF_SCOPE": [
        "Write Python code for a game.",
        "Explain quantum computing.",
        "Help me configure a Linux server.",
        "Write a marketing strategy.",
        "How do I build a website?",
        "Help me debug this JavaScript code.",
        "Explain how a car engine works.",
        "Write a Python web scraper.",
        "Help me with my programming assignment.",
        "Explain computer networking.",
        "What is the stock market trend today?",
        "Who won the football game?",
        "Tell me a joke.",
        "Tell me a story.",
        "Who won the election?",
        "What is the weather like today?",
    ],
}


# ---------------------------------------------------------------------------
# Deterministic markers (compiled once).
#
# Used only around the BGE result: technical/nutrition intent overrides,
# follow-up detection, and the UNCERTAIN fallback. Word boundaries matter:
# "eat" must not match "treatment".
# ---------------------------------------------------------------------------

def _compile_terms(terms: Iterable[str]) -> "re.Pattern[str]":
    ordered = sorted(set(terms), key=len, reverse=True)
    return re.compile(
        r"\b(?:" + "|".join(re.escape(t) for t in ordered) + r")\b",
        re.IGNORECASE,
    )


_NUTRITION_RE = _compile_terms(NUTRITION_KEYWORDS)
_MEDICAL_SUBJECT_RES = [re.compile(p, re.IGNORECASE) for p in MEDICAL_SUBJECT_PATTERNS]
_SYMPTOM_RE = re.compile(
    r"\b(?:itch\w*|pain(?:s|ful)?|ache[sd]?|aching|swell\w*|swollen|bleed\w*|"
    r"sore|numb(?:ness)?|dizzy|nauseous|bumps?|blood (?:sugar|glucose|pressure))\b",
    re.IGNORECASE,
)

# Unambiguous tooling words only. Code requests are hard-blocked earlier by guardrails.py.
_STRONG_TECH_RE = _compile_terms((
    "javascript", "typescript", "docker", "kubernetes", "linux",
    "sql", "html", "css", "github", "powershell", "scraper",
))

# Follow-up signals.
_ANAPHOR_RE = re.compile(r"\b(?:it|its|this|that|they|them|these|those)\b", re.IGNORECASE)
_FOLLOWUP_PHRASE_RE = re.compile(
    r"\bwhat (?:should|can|could|do) i do\b"
    r"|\b(?:what|how) about\b"
    r"|\b(?:is|are|does|do|will|can|could|should|did|was|were) "
    r"(?:it|that|this|they|them|these|those)\b"
    r"|\bcan i (?:take|use|eat|drink|have|try)\b",
    re.IGNORECASE,
)


def is_explicit_technical_query(query: str) -> bool:
    """Detect clear technical intent without relying on stale context."""
    q = query.lower().strip()
    return bool(_STRONG_TECH_RE.search(q))


def _mentions_condition(q: str) -> bool:
    """True when the query names a condition, symptom, allergy, or clinical intent."""
    if set(TOKEN_REGEX.findall(q)) & ALLERGY_KEYWORDS:
        return True
    return (
        any(rx.search(q) for rx in _MEDICAL_SUBJECT_RES)
        or bool(_SYMPTOM_RE.search(q))
        or any(rx.search(q) for rx in _CLINICAL_INTENT_RES)
    )


def _is_elliptical(q: str) -> bool:
    """Short query made only of scaffold/non-topic words, e.g. 'what should I do'."""
    tokens = _tokens(q)
    if not tokens or len(tokens) > FOLLOWUP_MAX_WORDS:
        return False
    return not [t for t in _scaffold_tokens(q) if t not in NON_TOPIC_WORDS]


def _subject_is_live(
    clinical_subject: Optional[str],
    previous_state: Optional[str],
    followup_pending: bool,
) -> bool:
    """
    A clinical_subject only counts as context while the conversation is still
    clinical. Unknown previous_state is treated as live (backward compatible).
    """
    if not clinical_subject:
        return False
    if followup_pending or previous_state is None:
        return True
    return str(previous_state).lower().strip() in LIVE_SUBJECT_STATES


def _resolve_followup_target(
    clinical_subject: Optional[str],
    previous_state: Optional[str],
    followup_pending: bool,
    last_scope: Optional[str] = None,
) -> Optional[str]:
    """Return the target domain ('MEDICAL' or 'NUTRITION') if a follow-up context is live."""
    if _subject_is_live(clinical_subject, previous_state, followup_pending):
        return "MEDICAL"
    normalized_last = (last_scope or "").upper().strip()
    if normalized_last in CLINICAL_SCOPES:
        return normalized_last
    return None


def detect_followup(query: str, bge_result: Dict[str, Any], has_active_context: bool) -> bool:
    """
    Conservative follow-up rule:

        is_followup = active context AND follow-up signal AND NOT confidently non-clinical

    Signal strength:
      * explicit phrase ("what should I do", "is it", "what about") survives a
        confident CASUAL prediction, but not a confident OUT_OF_SCOPE one;
      * bare anaphor ("it", "that") or an elliptical short query needs BGE to
        be neither confidently CASUAL nor OUT_OF_SCOPE.
    Length alone is never sufficient.
    """
    if not has_active_context:
        return False

    q = query.lower().strip()
    confident = bge_result.get("decision") == "CONFIDENT"
    bge_scope = bge_result.get("best_scope")

    if confident and bge_scope == "OUT_OF_SCOPE":
        return False
    if _FOLLOWUP_PHRASE_RE.search(q):
        return True
    if confident and bge_scope == "CASUAL":
        return False
    return bool(_ANAPHOR_RE.search(q)) or _is_elliptical(q)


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

            logger.info(
                "scope=%-12s prototypes=%d",
                scope,
                len(examples),
            )

        logger.info("BGE scope classifier ready.")

    def classify_scope(self, query: str) -> Dict[str, Any]:
        """
        Classify a query using maximum cosine similarity against each
        scope's prototype examples.

        Returns:
            best_scope (None for an empty query)
            best_score
            second_scope
            second_score
            margin
            decision  (CONFIDENT | UNCERTAIN)
            latency_ms
        """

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

        query_vector = normalize_vectors(
            np.asarray([raw_query_vector])
        )[0]

        scores: Dict[str, float] = {}

        for scope, prototype_matrix in self.prototype_embeddings.items():
            similarities = prototype_matrix @ query_vector
            scores[scope] = float(np.max(similarities))

        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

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
            "scores": {
                scope: round(score, 4)
                for scope, score in scores.items()
            },
            "decision": "CONFIDENT" if is_confident else "UNCERTAIN",
            "latency_ms": round(elapsed_ms, 2),
        }


def _resolve_uncertain(
    q: str,
    bge_result: Dict[str, Any],
    subject_live: bool,
    mentions_condition: bool,
) -> Tuple[str, str]:
    """
    Deterministic fallback for an UNCERTAIN BGE result. Returns (scope, source).

    Errors are asymmetric: routing a casual message to MEDICAL costs one
    retrieval, routing a medical message to CASUAL can drop clinical handling.

    Priority:
      1. Query names a condition/symptom      -> MEDICAL
      2. Live clinical subject                -> MEDICAL
      3. Explicit nutrition keyword           -> NUTRITION
      4. BGE best guess is clinical and >= UNCERTAIN_FLOOR -> that scope
      5. Otherwise                            -> CASUAL
    """
    if mentions_condition:
        return "MEDICAL", "MEDICAL_SIGNAL_FALLBACK"
    if subject_live:
        return "MEDICAL", "DIALOG_CONTEXT"
    if _NUTRITION_RE.search(q):
        return "NUTRITION", "DETERMINISTIC_FALLBACK"

    best_scope = bge_result.get("best_scope")
    if best_scope in CLINICAL_SCOPES and bge_result.get("best_score", 0.0) >= UNCERTAIN_FLOOR:
        return best_scope, "BGE_LOW_CONFIDENCE"

    return "CASUAL", "DETERMINISTIC_FALLBACK"


def resolve_scope_with_context(
    query: str,
    clinical_subject: Optional[str],
    bge_result: Optional[Dict[str, Any]] = None,
) -> str:
    """Backward-compatible wrapper: resolve an UNCERTAIN classification to a scope."""
    q = query.lower().strip()
    scope, _ = _resolve_uncertain(
        q,
        bge_result or {},
        bool(clinical_subject),
        _mentions_condition(q),
    )
    return scope


def classify_scope_with_gate(
    classifier: BGEScopeClassifier,
    query: str,
    clinical_subject: Optional[str],
    previous_state: Optional[str] = None,
    followup_pending: bool = False,
    last_scope: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Classify scope with explicit-intent and dialogue-context handling.

    Result keys (superset of the previous contract):
        scope, scope_source, decision      final routing (unchanged meaning)
        bge_scope, bge_decision            raw BGE prediction, never overwritten
        is_followup                        active context + follow-up signal
        mentions_condition                 query names a condition/symptom/allergy
        mentions_active_subject            query repeats the active subject
        ... plus every key from classifier.classify_scope()

    Priority hierarchy:
        1. Explicit technical intent                  -> OUT_OF_SCOPE
        2. Nutrition keyword, no clinical context     -> NUTRITION
           Nutrition keyword WITH a condition         -> confident BGE, otherwise MEDICAL
           Nutrition keyword WITH active context      -> NUTRITION if followup_target == NUTRITION,
                                                         confident clinical BGE, otherwise MEDICAL
        3. Follow-up of an active domain              -> followup_target (MEDICAL or NUTRITION)
        4. Confident BGE                              -> BGE best scope
        5. Uncertain                                  -> _resolve_uncertain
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
    mentions_condition = _mentions_condition(q)
    mentions_nutrition = bool(_NUTRITION_RE.search(q))
    mentions_active_subject = mentions_subject(q, clinical_subject)
    is_followup = detect_followup(q, bge_result, bool(followup_target))

    def _result(scope: str, source: str, decision: str) -> Dict[str, Any]:
        return {
            **bge_result,
            "scope": scope,
            "scope_source": source,
            "decision": decision,
            "bge_scope": bge_scope,
            "bge_decision": bge_decision,
            "is_followup": is_followup,
            "mentions_condition": mentions_condition,
            "mentions_active_subject": mentions_active_subject,
        }

    # 1. Explicit technical intent overrides stale clinical context.
    if is_explicit_technical_query(q):
        return _result("OUT_OF_SCOPE", "TECHNICAL_INTENT_OVERRIDE", "HIGH_CONFIDENCE")

    # 2. Nutrition keywords.
    if mentions_nutrition:
        if not (mentions_condition or is_followup or mentions_active_subject):
            return _result("NUTRITION", "NUTRITION_INTENT_OVERRIDE", "HIGH_CONFIDENCE")

        # Mixed food + condition ("hives after eating shrimp", "what can I eat
        # with diabetes"): trust confident BGE across all scopes; fall back to MEDICAL.
        if mentions_condition:
            if bge_confident:
                return _result(bge_scope, "BGE_MIXED_FOOD_CONDITION", "HIGH_CONFIDENCE")
            return _result("MEDICAL", "MIXED_FOOD_CONDITION_FALLBACK", "FALLBACK_ROUTED")

        # Contextual food follow-up: keep NUTRITION if continuing a nutrition turn;
        # otherwise preserve clinical context unless BGE is confidently clinical.
        if followup_target == "NUTRITION":
            return _result("NUTRITION", "ANAPHORA_CONTEXT_OVERRIDE", "CONTEXT_RESOLVED")
        if bge_confident and bge_scope in CLINICAL_SCOPES:
            return _result(bge_scope, "BGE_MIXED_FOOD_CONDITION", "HIGH_CONFIDENCE")
        return _result("MEDICAL", "MIXED_FOOD_CONDITION_FALLBACK", "FALLBACK_ROUTED")

    # 3. Follow-ups resolve to the active domain (MEDICAL or NUTRITION).
    if is_followup and followup_target:
        return _result(followup_target, "ANAPHORA_CONTEXT_OVERRIDE", "CONTEXT_RESOLVED")

    # 4. Confident BGE.
    if bge_confident:
        return _result(bge_scope, "BGE", "HIGH_CONFIDENCE")

    # 5. Conservative fallback for uncertain queries (uses subject_live, not last_scope).
    scope, source = _resolve_uncertain(q, bge_result, subject_live, mentions_condition)
    return _result(scope, source, "FALLBACK_ROUTED")