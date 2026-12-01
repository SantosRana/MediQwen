# src/rag/evidence_validator.py
"""
Evidence validation between hybrid retrieval and generation (MediQwen).
"""

import logging
import re
from typing import Any, List, Sequence, Tuple

from tools.intent_resolver import (
    INTENT_HEADER_REGEX,
    QueryIntent,
    extract_standalone_topic,
)
from tools.text_utils import content_tokens

logger = logging.getLogger("mediqwen_evidence")

SUFFICIENT, PARTIAL, INSUFFICIENT = "SUFFICIENT", "PARTIAL", "INSUFFICIENT"


_OVERVIEW_RX = re.compile(
    r"\b(?:" + "|".join(
        re.escape(w) for w in (
            "overview", "key facts", "what is",
            "definition", "introduction", "about", "summary",
        )
    ) + r")\b",
    re.IGNORECASE,
)

_HEADER_RX = {**INTENT_HEADER_REGEX, "overview": _OVERVIEW_RX}

_NORM_SPACE_RE = re.compile(r"[^a-z0-9]+")

_NUTRITION_SCOPES = frozenset({"NUTRITION"})
_CLINICAL_SCOPES = frozenset({"MEDICAL", "CLINICAL", "MULTIMODAL"})

def _normalize_phrase(text: str) -> str:
    return _NORM_SPACE_RE.sub(" ", (text or "").lower()).strip()


def _phrase_in_body(topic: str, body: str) -> bool:
    norm_topic = _normalize_phrase(topic)
    if not norm_topic:
        return False
    norm_body = _normalize_phrase(body)
    return bool(re.search(rf"\b{re.escape(norm_topic)}\b", norm_body))

def _nutrition_subject_match(want: set[str], named: set[str], body: set[str]) -> bool:
    """Allow title-anchored descriptive coverage for nutrition topics."""
    return bool(want & named) and want <= (named | body)


def _medical_subject_match(want: set[str], named: set[str], body: set[str]) -> bool:
    """Require title-anchored coverage for medical topics."""
    return bool(want & named) and want <= (named | body)

def validate_evidence(
    docs: Sequence[Any],
    intent: QueryIntent,
    keep: int = 3,
) -> Tuple[List[Any], str, str]:
    """
    Filter and order retrieved Documents. Returns (kept_docs, status, reason).
    """
    if not docs or keep <= 0:
        return [], INSUFFICIENT, "no_candidates"

    raw_wanted = list(intent.intents or [])
    explicit_intent = bool(raw_wanted)
    wanted = raw_wanted if explicit_intent else ["overview"]
    topic = intent.subject or extract_standalone_topic(intent) or ""
    want = content_tokens(topic)
    scope = str(getattr(intent, "scope", "") or "").upper()

    items = []  # (doc, subject_rank, intents matched by section_header)
    for doc in docs:
        meta = getattr(doc, "metadata", None) or {}
        condition = meta.get("condition", "")
        title = meta.get("title", "")
        header = meta.get("section_header", "") or ""
        named = content_tokens(f"{condition} {title}")
        body_text = getattr(doc, "page_content", "") or ""

        if not topic:
            rank = 1
        elif not want:
            rank = 0
        elif want <= named:
            rank = 2
        elif _phrase_in_body(topic, body_text):
            rank = 1
        else:
            body = content_tokens(body_text)
            if scope in _NUTRITION_SCOPES:
                rank = int(_nutrition_subject_match(want, named, body))
            elif scope in _CLINICAL_SCOPES:
                rank = int(_medical_subject_match(want, named, body))
            else:
                rank = 0

        if rank:
            matched = {
                i for i in wanted if i in _HEADER_RX and _HEADER_RX[i].search(header)
            }
            items.append((doc, rank, matched))

    if not items:
        return [], INSUFFICIENT, "subject_mismatch"

    def _is_filler(idx: int) -> bool:
        hdr = (getattr(items[idx][0], "metadata", None) or {}).get("section_header", "")
        hdr = hdr.strip().lower()
        return hdr == "notes" or (hdr == "overview" and "overview" not in wanted)

    order = sorted(
        range(len(items)),
        key=lambda n: (-items[n][1], -len(items[n][2]), _is_filler(n)),
    )
    picked: List[int] = []

    for name in wanted:
        n = next((n for n in order if name in items[n][2] and n not in picked), None)
        if n is not None:
            picked.append(n)

    if explicit_intent:
        picked += [n for n in order if items[n][2] and n not in picked]
        # Preserve subject-matched evidence when no requested intent has a matching section header.
        if not picked:
            picked = order[:keep]
    else:
        picked += [n for n in order if n not in picked]

    selected_indices = picked[:keep]
    kept = [items[n][0] for n in selected_indices]

    strong = [items[n][2] for n in selected_indices if items[n][1] == 2]
    covered = set().union(*strong) if strong else set()
    gaps = [i for i in wanted if i not in covered]

    if not kept:
        status, reason = PARTIAL, "no_evidence_for:" + ",".join(wanted)
    elif gaps:
        status, reason = PARTIAL, "no_evidence_for:" + ",".join(gaps)
    elif not strong:
        status, reason = PARTIAL, "subject_unverified"
    else:
        status, reason = SUFFICIENT, "ok"

    logger.info(
        "Evidence %s (%s) | kept %d of %d retrieved",
        status,
        reason,
        len(kept),
        len(docs),
    )
    return kept, status, reason