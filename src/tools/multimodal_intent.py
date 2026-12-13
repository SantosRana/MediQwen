# src/tools/multimodal_intent.py
"""
Multimodal query interpretation helpers.

Interprets user text in the context of an uploaded medical image while
delegating general query intent and subject validation to intent_resolver.
"""

import re
from typing import Optional, Tuple

from config.settings import are_subject_aliases
from tools.intent_resolver import (
    QueryIntent,
    is_usable_subject,
    resolve_query_intent,
)
from tools.text_utils import normalize_input_text

_VISUAL_OBSERVATION_ONLY_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+)?"
    r"(?:analyze|analyse|examine|inspect|describe|check|look\s+at|review|assess|evaluate|view|observe)"
    r"(?:\s+(?:what\s+(?:you\s+)?(?:can\s+)?see(?:\s+here|\s+in\s+(?:this|the)\s+(?:image|photo|picture))?"
    r"|(?:this|the|my|attached|uploaded)?\s*(?:image|photo|picture|pic|skin|rash|area|spot|lesion|wound|it)?))"
    r"\s*[.!?]*\s*$",
    re.IGNORECASE,
)

_PROPOSED_CONDITION_RE = re.compile(
    r"\b(?:could|can|might|may|is|does)\s+"
    r"(?:this|it|that|the\s+(?:rash|spot|lesion|bump|area|skin|mark|swelling))"
    r"(?:\s+(?:be|look\s+like|seem\s+like|appear\s+to\s+be|indicate|mean|represent))?\s+"
    r"(?:an?\s+)?([a-z][a-z0-9\s\-]{2,40}?)"
    r"(?:\s*(?:[?.!,]|\b(?:and|or|if|when|because|since|but)\b)|$)",
    re.IGNORECASE,
)

_NON_CONDITION_COMPLEMENTS = frozenset({
    "serious", "dangerous", "urgent", "normal", "bad", "worse", "infected", "contagious",
    "harmful", "cancerous", "benign", "malignant", "chronic", "acute", "treatable", "curable",
    "fatal", "life threatening", "life-threatening", "related", "caused", "due", "from",
    "going away", "healing", "spreading", "getting worse", "worth seeing a doctor",
    "something to worry about", "an emergency",
})


def extract_proposed_condition(user_query: str) -> Optional[str]:
    """
    Extract a condition explicitly suggested by the user (e.g., 'Could this be eczema?',
    'Does this look like psoriasis?'), returning None for non-condition adjectives.
    """
    q = normalize_input_text(user_query or "").strip()
    if not q:
        return None
    match = _PROPOSED_CONDITION_RE.search(q)
    if not match:
        return None
    candidate = re.sub(r"\s+", " ", match.group(1)).strip().lower()
    if not candidate or candidate in _NON_CONDITION_COMPLEMENTS:
        return None
    if any(
        candidate.startswith(prefix)
        for prefix in ("caused by ", "due to ", "from ", "getting ", "going ", "spreading ", "worth ")
    ):
        return None
    if not is_usable_subject(candidate):
        return None
    return candidate


def is_visual_observation_only(user_query: str) -> bool:
    """Identify empty requests or prompts asking purely for visual inspection."""
    q = normalize_input_text(user_query or "").strip()
    if not q:
        return True
    return bool(_VISUAL_OBSERVATION_ONLY_RE.match(q))


def _prefer_clinical_alias(primary: str, secondary: Optional[str]) -> str:
    """When two subjects are known aliases (e.g. 'hives' and 'urticaria'), keep the more specific clinical term."""
    if secondary and are_subject_aliases(primary, secondary):
        return max((primary, secondary), key=lambda s: len(s.strip()))
    return primary


def should_retrieve_multimodal(
    user_query: str,
    visual_subject: Optional[str],
    live_subject: Optional[str] = None,
    scope: Optional[str] = "MULTIMODAL",
) -> Tuple[bool, Optional[str], Optional[QueryIntent]]:
    """
    Decide whether a multimodal turn requires medical evidence retrieval.

    Prioritizes an explicit condition hypothesis in the current query over any
    active conversation subject, falling back to Stage 1's visual observation,
    while reconciling known lay/clinical aliases via SUBJECT_ALIAS_GROUPS.
    """
    valid_live_subject = (
        live_subject.strip()
        if isinstance(live_subject, str) and is_usable_subject(live_subject)
        else None
    )
    valid_visual_subject = (
        visual_subject.strip()
        if isinstance(visual_subject, str) and is_usable_subject(visual_subject)
        else None
    )

    proposed = extract_proposed_condition(user_query)
    if proposed:
        retrieval_subject = _prefer_clinical_alias(proposed, valid_visual_subject)
    elif valid_live_subject:
        retrieval_subject = _prefer_clinical_alias(valid_live_subject, valid_visual_subject)
    else:
        retrieval_subject = valid_visual_subject

    if not retrieval_subject:
        return False, None, None

    intent = resolve_query_intent(
        user_query,
        clinical_subject=retrieval_subject,
        scope=scope,
    )

    if is_visual_observation_only(user_query):
        return False, retrieval_subject, intent

    return True, retrieval_subject, intent