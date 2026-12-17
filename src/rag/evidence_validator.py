# src/rag/evidence_validator.py
"""
Evidence validation between hybrid retrieval and generation (MediQwen).
"""

import logging
import re
from typing import Any, List, Optional, Sequence, Tuple

from config.settings import SUBJECT_ALIASES
from tools.intent_resolver import (
    INTENT_HEADER_REGEX,
    QueryIntent,
    extract_standalone_topic,
)
from tools.text_utils import (
    GENERIC_QUALIFIERS,
    content_tokens,
    mentions_subject,
    scaffold_tokens,
    stem,
)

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
_CLINICAL_QUALIFIERS = frozenset({
    "chronic", "acute", "severe", "mild", "recurrent", "early", "late",
})
_GENERIC_QUALIFIERS = frozenset(stem(w) for w in GENERIC_QUALIFIERS)

# Pure UK->US orthographic equivalents; add single-word spelling pairs here as needed.
_UK_TO_US_TERMS = {
    "anaemia": "anemia",
}
_UK_TO_US_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in _UK_TO_US_TERMS) + r")\b",
    re.IGNORECASE,
)


def _canon_spelling(text: str) -> str:
    return _UK_TO_US_RE.sub(lambda m: _UK_TO_US_TERMS[m.group(0).lower()], text)


def _normalize_phrase(text: str) -> str:
    return _canon_spelling(_NORM_SPACE_RE.sub(" ", (text or "").lower()).strip())


def _toks(text: str) -> set[str]:
    return {stem(_canon_spelling(t)) for t in scaffold_tokens(text)}


def _expand_topic_aliases(topic: str) -> List[str]:
    raw_norm = _NORM_SPACE_RE.sub(" ", (topic or "").lower()).strip()
    if not raw_norm:
        return []
    canon_norm = _canon_spelling(raw_norm)
    candidates = (
        canon_norm,
        *SUBJECT_ALIASES.get(raw_norm, ()),
        *SUBJECT_ALIASES.get(canon_norm, ()),
    )
    return list(dict.fromkeys(_normalize_phrase(v) for v in candidates if v))


def build_evidence_note(status: str, reason: str) -> Optional[str]:
    """Map validation status and reason codes to clear, non-jargon LLM instructions."""
    if status == INSUFFICIENT:
        return (
            "The retrieved documents did not provide sufficient evidence "
            "for the requested subject. Avoid presenting unsupported "
            "information as established fact."
        )
    if status == "DISABLED":
        return (
            "Evidence validation is disabled. Retrieved documents have not "
            "been checked for subject and intent coverage."
        )
    if status != PARTIAL:
        return None

    if reason == "subject_unverified":
        return (
            "The retrieved documents may describe a related but different condition; "
            "say the exact condition was not verified and do not fill gaps from general "
            "medical knowledge."
        )
    if reason.startswith("no_evidence_for:"):
        missing = reason.split(":", 1)[1].replace("_", " ").replace(",", ", ")
        return (
            f"No retrieved section covers: {missing}. "
            "Answer only aspects supported by the approved context, clearly state "
            "which requested aspects are not covered, and do not fill gaps from "
            "general medical knowledge."
        )
    return (
        f"Partial evidence ({reason}). "
        "Answer only aspects supported by the approved context and do not fill "
        "gaps from general medical knowledge."
    )


def _score_narrative_match(query_toks: set[str], doc_text: str) -> int:
    """Score a chunk against a subjectless symptom narrative via non-generic tokens."""
    if not query_toks:
        return 0
    doc_toks = content_tokens(_canon_spelling(doc_text))
    min_required = min(2, len(query_toks))
    return 1 if len(query_toks & doc_toks) >= min_required else 0


def _score_topic_match(
    topic_variant: str,
    cond_toks: set[str],
    title_toks: set[str],
    named: set[str],
    doc_quals: set[str],
    norm_body: str,
    body_text: str,
    scope: str,
) -> int:
    want = _toks(topic_variant)
    core = want - _CLINICAL_QUALIFIERS - _GENERIC_QUALIFIERS
    want_quals = want & _CLINICAL_QUALIFIERS
    qualifier_conflict = bool(
        want_quals and doc_quals and want_quals.isdisjoint(doc_quals)
    )

    if not want or qualifier_conflict:
        return 0
    if not core:
        return 2 if want in (cond_toks, title_toks) else 0
    if want <= named:
        return 2
    if (
        mentions_subject(norm_body, topic_variant)
        or (want - _CLINICAL_QUALIFIERS) <= named
    ):
        return 1
    if scope in _NUTRITION_SCOPES:
        return int(bool(want & named) and want <= (named | _toks(body_text)))
    return 0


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

    explicit_subject = (intent.subject or "").strip()
    fallback_topic = (extract_standalone_topic(intent) or "").strip()
    if not explicit_subject and not fallback_topic:
        return [], INSUFFICIENT, "no_subject"

    topic_variants = _expand_topic_aliases(explicit_subject) if explicit_subject else []
    narrative_toks = (
        content_tokens(_canon_spelling(fallback_topic))
        if not explicit_subject
        else set()
    )
    if explicit_subject and not topic_variants:
        return [], INSUFFICIENT, "subject_mismatch"
    if not explicit_subject and not narrative_toks:
        return [], INSUFFICIENT, "no_subject"

    scope = str(getattr(intent, "scope", "") or "").upper()

    items = []  # (doc, subject_rank, intents matched by section_header)
    for doc in docs:
        meta = getattr(doc, "metadata", None) or {}
        condition = meta.get("condition", "")
        title = meta.get("title", "")
        header = meta.get("section_header", "") or ""
        body_text = getattr(doc, "page_content", "") or ""

        if explicit_subject:
            cond_toks = _toks(condition)
            title_toks = _toks(title)
            named = cond_toks | title_toks
            doc_quals = named & _CLINICAL_QUALIFIERS
            norm_body = _normalize_phrase(body_text)
            rank = max(
                _score_topic_match(
                    variant,
                    cond_toks,
                    title_toks,
                    named,
                    doc_quals,
                    norm_body,
                    body_text,
                    scope,
                )
                for variant in topic_variants
            )
        else:
            rank = _score_narrative_match(
                narrative_toks,
                f"{condition} {title} {header} {body_text}",
            )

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

    # Select documents by requested intent first.
    picked: List[int] = []
    for name in wanted:
        matching = [
            n for n in order
            if name in items[n][2] and n not in picked
        ]
        if matching:
            picked.append(matching[0])

    # Restrict backfill to exact-subject (rank 2) hits once one is selected,
    # so broader rank 1 articles do not dilute verified evidence.
    pool = (
        [n for n in order if items[n][1] == 2]
        if any(items[n][1] == 2 for n in picked)
        else order
    )

    # Preserve relevant subject-matched context when no requested
    # intent section was found, or backfill without diluting explicit intents.
    if explicit_intent:
        picked += [n for n in pool if items[n][2] and n not in picked]
        if not picked:
            picked = pool[:keep]
    else:
        picked += [n for n in pool if n not in picked]

    selected_indices = picked[:keep]
    kept = [items[n][0] for n in selected_indices]

    # Track subject verification separately from intent coverage.
    strong_docs = [
        items[n] for n in selected_indices
        if items[n][1] == 2
    ]

    if not strong_docs:
        status, reason = PARTIAL, "subject_unverified"
    else:
        covered = set().union(
            *(matched for _, _, matched in strong_docs)
        )
        gaps = [name for name in wanted if name not in covered]
        if gaps:
            status = PARTIAL
            reason = "no_evidence_for:" + ",".join(gaps)
        else:
            status = SUFFICIENT
            reason = "ok"

    logger.info(
        "Evidence %s (%s) | kept %d of %d retrieved",
        status,
        reason,
        len(kept),
        len(docs),
    )
    return kept, status, reason