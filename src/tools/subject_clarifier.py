# src/tools/subject_clarifier.py

import difflib
import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from config.settings import (
    AFFIRMATION_EXPRESSIONS,
    GENERIC_CONDITION_LABELS,
    NEGATION_EXPRESSIONS,
)
from tools.intent_resolver import _extract_standalone_topic
from tools.text_utils import normalize_input_text

logger = logging.getLogger("mediqwen_clarifier")

_KB_CONDITIONS_CACHE: Dict[int, List[str]] = {}


_GENERIC_QUALIFIERS = frozenset({
    "disease", "diseases",
    "syndrome",
    "disorder", "disorders",
    "infection", "infections",
    "pain",
})


def _extract_candidate_terms(raw: str) -> List[str]:
    """Normalize and split compound metadata labels on parenthetical or list delimiters.

    Example: Splits 'high blood pressure (hypertension)' into ['high blood pressure', 'hypertension']."""
    cleaned = raw.strip().lower()
    if not cleaned or cleaned in GENERIC_CONDITION_LABELS:
        return []

    terms: List[str] = []
    for segment in re.split(r"[(),/;]", cleaned):
        term = segment.strip()
        if len(term) >= 4 and term not in GENERIC_CONDITION_LABELS:
            terms.append(term)
    return terms


def _core_tokens(term: str) -> str:
    """Remove generic trailing qualifiers so similarity checks weigh distinguishing terms.

    Example: Strips trailing generic medical nouns so 'celiac disease' compares on 'celiac'."""
    words = [w for w in term.split() if w not in _GENERIC_QUALIFIERS]
    return " ".join(words) or term


def get_known_kb_conditions(vs: Any) -> List[str]:
    """Lazily collects unique normalized condition/title terms and aliases from the vector store."""
    if vs is None:
        return []
    cache_key = id(vs)
    if cache_key in _KB_CONDITIONS_CACHE:
        return _KB_CONDITIONS_CACHE[cache_key]

    names: set[str] = set()
    try:
        collection = getattr(getattr(vs, "vectorstore", None), "_collection", None)
        if collection is not None:
            records = collection.get(include=["metadatas"]) or {}
            for meta in records.get("metadatas") or []:
                if not isinstance(meta, dict):
                    continue
                for field in ("condition", "title"):
                    val = str(meta.get(field) or "")
                    names.update(_extract_candidate_terms(val))
    except Exception as exc:
        logger.debug("Could not read KB condition metadata for typo check: %s", exc)

    sorted_names = sorted(names)
    if sorted_names:
        _KB_CONDITIONS_CACHE[cache_key] = sorted_names
    return sorted_names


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
        or _extract_standalone_topic(intent)
        or ""
    ).strip().lower()
    if not topic or len(topic) < 4:
        return None, False

    candidates: set[str] = set(get_known_kb_conditions(vs))
    for doc in docs or ():
        meta = getattr(doc, "metadata", None) or {}
        for field in ("condition", "title"):
            val = str(meta.get(field) or "")
            candidates.update(_extract_candidate_terms(val))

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