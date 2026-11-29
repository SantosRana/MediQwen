# src/tools/subject_clarifier.py

import difflib
import logging
import re
from typing import Any, List, Optional, Sequence, Tuple

from config.settings import (
    AFFIRMATION_EXPRESSIONS,
    NEGATION_EXPRESSIONS,
)
from tools.intent_resolver import extract_standalone_topic
from tools.text_utils import (
    GENERIC_QUALIFIERS,
    extract_candidate_terms,
    normalize_input_text,
)

logger = logging.getLogger("mediqwen_clarifier")


def _core_tokens(term: str) -> str:
    """Remove generic trailing qualifiers so similarity checks weigh distinguishing terms.

    Example: Strips trailing generic medical nouns so 'celiac disease' compares on 'celiac'.
    """
    words = [w for w in term.split() if w not in GENERIC_QUALIFIERS]
    return " ".join(words) or term


def get_known_kb_conditions(vs: Any) -> List[str]:
    """Return sorted condition/title terms cached alongside the vector store's BM25 index."""
    if vs is None or not hasattr(vs, "list_conditions"):
        return []
    try:
        return vs.list_conditions()
    except Exception as exc:
        logger.debug("Could not read KB condition list for typo check: %s", exc)
        return []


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

    topic_core = _core_tokens(topic)
    raw_matches = difflib.get_close_matches(topic, sorted(candidates), n=3, cutoff=cutoff)
    matches = [
        m for m in raw_matches
        if difflib.SequenceMatcher(None, topic_core, _core_tokens(m)).ratio() >= cutoff
    ]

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