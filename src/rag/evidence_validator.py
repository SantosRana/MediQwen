"""
Evidence validation between hybrid retrieval and generation (MediQwen).

Checks the documents returned by MedicalVectorStore.hybrid_search():
  * subject - does the chunk belong to the condition being asked about?
  * intent  - does its section_header cover what was asked (treatment, causes, ...)?

Returns the best documents (at least one per requested intent when available)
plus a status. Pure Python: no models, no extra dependencies.

    kept, status, reason = validate_evidence(search_results, intent)

Status:
    SUFFICIENT    a chunk about the right condition covers every requested intent
    PARTIAL       right condition, but some requested intent has no matching chunk
                  (or the subject could not be verified)
    INSUFFICIENT  nothing retrieved is about the asked condition -> kept == []
"""

import logging
import re
from typing import Any, List, Sequence, Tuple

from rag.vector_store import _content_tokens
from tools.intent_resolver import _extract_standalone_topic

logger = logging.getLogger("mediqwen_evidence")

SUFFICIENT, PARTIAL, INSUFFICIENT = "SUFFICIENT", "PARTIAL", "INSUFFICIENT"

_INTENT_HEADERS = {
    "overview": (
        "overview", "key facts", "what is",
        "definition", "introduction", "about", "summary", 
    ),
    "treatment": (
        "treatment", "management", "home care",
        "home remed", "therap", "relief",
        "what to do", "pharmacist", "managing", "cure"
    ),
    "causes": (
        "cause", "trigger", "etiolog",
        "transmission", "risk factor", "why", "who gets", "how it happens"
    ),
    "symptoms": (
        "symptom", "sign", "clinical presentation",
        "presentation", "what to look for",
    ),
    "diagnosis": (
        "diagnos", "testing", "tests",
        "evaluation", "assessment",
    ),
    "prevention": (
        "prevent", "risk reduction", "self care",
        "self-care", "lifestyle", "vaccin",
    ),
    "complications": (
        "complication", "sequela",
        "long-term effect", "long term effect",
    ),
    "prognosis": (
        "outlook", "duration", "prognos", "recovery",
    ),
    "side_effects": (
        "side effect", "adverse",
    ),
    "risks": (
        "risk factor", "risks",
    ),
    "guidelines": (
        "guideline", "recommendation",
    ),
    "urgency": (
        "when to", "seek", "see a doctor",
        "warning", "red flag", "emergency",
        "urgent", "first aid",
    ),
    "recommended_intake": (
        "recommended intake",
        "recommended dietary allowance",
        "recommended daily",
        "adequate intake",
        "how much",
        "daily requirement",
        "dosage",
        "intake",
        "recommended dose",
        "how much per day",
    ),
}

_HEADER_RX = {
    name: re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + ")", re.IGNORECASE)
    for name, words in _INTENT_HEADERS.items()
}

_NORM_SPACE_RE = re.compile(r"[^a-z0-9]+")


def _normalize_phrase(text: str) -> str:
    return _NORM_SPACE_RE.sub(" ", (text or "").lower()).strip()


def _phrase_in_body(topic: str, body: str) -> bool:
    norm_topic = _normalize_phrase(topic)
    if not norm_topic:
        return False
    norm_body = _normalize_phrase(body)
    return bool(re.search(rf"\b{re.escape(norm_topic)}\b", norm_body))

def validate_evidence(
    docs: Sequence[Any],
    intent: Any,
    keep: int = 3,
) -> Tuple[List[Any], str, str]:
    """
    Filter and order retrieved Documents. Returns (kept_docs, status, reason).

    `intent` is a tools.intent_resolver.QueryIntent. Subject rank per chunk:
        2  condition/title names every meaningful token of the asked topic
        1  no topic to check, or complete topic phrase appears in chunk body
        but is not fully verified by condition/title metadata
        0  topic not found anywhere in the chunk -> dropped
    Only rank-2 chunks count as verified subject evidence for SUFFICIENT.
    """
    if not docs or keep <= 0:
        return [], INSUFFICIENT, "no_candidates"

    raw_wanted = list(getattr(intent, "intents", None) or [])
    explicit_intent = bool(raw_wanted)
    wanted = raw_wanted if explicit_intent else ["overview"]
    topic = getattr(intent, "subject", None) or _extract_standalone_topic(intent) or ""
    want = _content_tokens(topic)

    items = []  # (doc, subject_rank, intents matched by section_header)
    for doc in docs:
        meta = getattr(doc, "metadata", None) or {}
        condition = meta.get("condition", "")
        title = meta.get("title", "")
        header = meta.get("section_header", "") or ""
        named = _content_tokens(f"{condition} {title}")
        body_text = getattr(doc, "page_content", "") or ""

        if not want:
            rank = 1
        elif want <= named:
            rank = 2
        elif _phrase_in_body(topic, body_text):
            rank = 1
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

    # Best chunk for each requested intent first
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
        # Only fill remaining slots with chunks that matched at least one requested intent
        picked += [n for n in order if items[n][2] and n not in picked]
    else:
        # Definition/general query: allow general topic chunks to fill remaining slots
        picked += [n for n in order if n not in picked]

    selected_indices = picked[:keep]
    kept = [items[n][0] for n in selected_indices]

    # Evaluate coverage strictly across the chunks actually retained in `kept`
    strong = [items[n][2] for n in selected_indices if items[n][1] == 2]
    covered = set().union(*strong) if strong else set()
    gaps = [i for i in wanted if i not in covered]

    if not kept:
        status, reason = PARTIAL, "no_evidence_for:" + ",".join(wanted)
    elif not strong:
        status, reason = PARTIAL, "subject_unverified"
    elif gaps:
        status, reason = PARTIAL, "no_evidence_for:" + ",".join(gaps)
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