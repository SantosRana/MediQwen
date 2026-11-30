# src/tools/subject_clarifier.py

import difflib
import logging
import re
from typing import Any, List, Optional, Sequence, Tuple

from config.settings import (
    AFFIRMATION_EXPRESSIONS,
    NEGATION_EXPRESSIONS,
    NON_TOPIC_WORDS,
)
from tools.intent_resolver import extract_standalone_topic
from tools.text_utils import (
    GENERIC_CLINICAL_TERMS,
    GENERIC_QUALIFIERS,
    extract_candidate_terms,
    normalize_input_text,
    scaffold_tokens,
)

logger = logging.getLogger("mediqwen_clarifier")

_QUERY_ACTION_WORDS = frozenset({
    "treated", "treating", "diagnosed", "diagnosing",
    "caused", "causing", "prevented", "preventing",
    "managed", "managing", "cured", "curing",
    "relieved", "relieving", "tested", "testing",
})


def _core_tokens(term: str) -> str:
    """Remove generic trailing qualifiers so similarity checks weigh distinguishing terms.

    Example: Strips trailing generic medical nouns so 'celiac disease' compares on 'celiac'.
    """
    words = [w for w in term.split() if w not in GENERIC_QUALIFIERS]
    return " ".join(words) or term


def _extract_fallback_topic(intent: Any) -> str:
    """Extract residual content tokens when intent.subject and extract_standalone_topic() are empty."""
    raw = (
        getattr(intent, "clean_query", None)
        or getattr(intent, "user_query", None)
        or ""
    )
    residual = [
        t for t in scaffold_tokens(raw)
        if t not in NON_TOPIC_WORDS
        and t not in GENERIC_CLINICAL_TERMS
        and t not in _QUERY_ACTION_WORDS
    ]
    return " ".join(residual)


def get_known_kb_conditions(vs: Any) -> List[str]:
    """Return sorted, normalized condition/title terms cached alongside the vector store."""
    if vs is None or not hasattr(vs, "list_conditions"):
        return []
    try:
        terms: set[str] = set()
        for raw in vs.list_conditions():
            cleaned = str(raw or "").strip().lower()
            if len(cleaned) >= 4 and cleaned not in NON_TOPIC_WORDS:
                terms.add(cleaned)
            terms.update(extract_candidate_terms(str(raw or "")))
        return sorted(terms)
    except Exception as exc:
        logger.debug("Could not read KB condition list for typo check: %s", exc)
        return []


def _match_candidates(
    probe: str,
    sorted_candidates: List[str],
    cutoff: float,
) -> List[str]:
    """Return close candidate matches whose non-generic core also meets `cutoff`."""
    probe_core = _core_tokens(probe)
    raw_matches = difflib.get_close_matches(probe, sorted_candidates, n=3, cutoff=cutoff)
    return [
        m for m in raw_matches
        if difflib.SequenceMatcher(None, probe_core, _core_tokens(m)).ratio() >= cutoff
    ]


def harvest_subject_suggestion(
    intent: Any,
    docs: Sequence[Any] = (),
    vs: Any = None,
    cutoff: float = 0.80,
) -> Tuple[Optional[str], bool]:
    """
    Finds an unambiguous close condition match for a rejected query topic.
    Returns (suggested_subject, is_ambiguous). Leaves validate_evidence() untouched.
    """
    topic = (
        getattr(intent, "subject", None)
        or extract_standalone_topic(intent)
        or _extract_fallback_topic(intent)
        or ""
    ).strip().lower()
    if not topic or len(topic) < 4:
        return None, False

    candidates: set[str] = set(get_known_kb_conditions(vs))
    for doc in docs or ():
        meta = getattr(doc, "metadata", None) or {}
        for field in ("condition", "title"):
            val = str(meta.get(field) or "")
            candidates.update(extract_candidate_terms(val))

    candidates.discard(topic)
    if not candidates:
        return None, False

    sorted_candidates = sorted(candidates)
    matches = _match_candidates(topic, sorted_candidates, cutoff)

    # Fallback: if a multi-word topic didn't match as a whole (e.g. "chronic hypertention"),
    # check individual non-generic tokens of length >= 5.
    if not matches and " " in topic:
        for word in topic.split():
            if len(word) >= 5 and word not in GENERIC_QUALIFIERS and word not in candidates:
                matches = _match_candidates(word, sorted_candidates, cutoff)
                if matches:
                    break

    if len(matches) == 1:
        logger.info("💡 Typo candidate harvested: '%s' -> '%s'", topic, matches[0])
        return matches[0], False
    if len(matches) > 1:
        logger.info("🤔 Ambiguous typo candidates for '%s': %s", topic, matches)
        return None, True
    return None, False


def classify_clarification_reply(reply: str) -> str:
    """
    Classifies a follow-up reply to a subject clarification prompt using
    AFFIRMATION_EXPRESSIONS and NEGATION_EXPRESSIONS from config.settings.
    Returns 'affirmed', 'declined', or 'unrelated'.
    """
    cleaned = normalize_input_text(reply).lower()
    cleaned = re.sub(r"[^a-z0-9'\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if cleaned in AFFIRMATION_EXPRESSIONS:
        return "affirmed"
    if cleaned in NEGATION_EXPRESSIONS:
        return "declined"
    return "unrelated"