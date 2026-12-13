# src/agent/nodes/retrieval.py
"""
Local ChromaDB + BM25 hybrid retrieval and trusted web search fallback nodes.
"""

import hashlib
import time
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document

from agent.nodes._shared import get_vector_store, get_web_scraper, logger
from agent.state import AgentState
from config.settings import (
    EVIDENCE_FILTER_ENABLED,
    LOCAL_FINAL_TOP_K,
    LOCAL_RETRIEVAL_K,
    LOCAL_SCORE_THRESHOLD,
    MIN_CHUNK_CHARS,
    WEB_EVIDENCE_KEEP_K,
    WEB_FALLBACK_TOP_K,
    WEB_SEARCH_MAX_RESULTS,
)
from rag.evidence_validator import INSUFFICIENT, PARTIAL, validate_evidence, build_evidence_note
from tools.subject_clarifier import harvest_subject_suggestion
from tools.text_utils import build_metadata, match_trusted_source
from tools.intent_resolver import (
    QueryIntent,
    build_local_query,
    build_web_query,
    resolve_query_intent,
    resolve_search_domain,
)


def _fresh_intent(state: AgentState) -> QueryIntent:
    """Return cached QueryIntent when aligned with state, otherwise resolve fresh."""
    user_query = state.get("user_query", "").strip()
    clinical_subject = state.get("clinical_subject")
    current_scope = state.get("scope")
    intent = state.get("query_intent")
    if (
        intent is None
        or intent.user_query != user_query
        or intent.subject != clinical_subject
        or intent.scope != current_scope
    ):
        return resolve_query_intent(
            user_query=user_query,
            clinical_subject=clinical_subject,
            scope=current_scope,
        )
    return intent


def _format_evidence_chunks(docs: List[Document]) -> List[str]:
    """Extract non-empty text chunks from validated evidence documents."""
    return [
        doc.page_content.strip()
        for doc in docs
        if isinstance(doc.page_content, str) and doc.page_content.strip()
    ]


def run_vector_search(state: AgentState) -> Dict[str, Any]:
    """
    Node 4: Contextual Vector Search + Evidence Validation.
    Executes ONLY when requires_retrieval == True (uses user_query/clinical_subject only).
    """
    logger.info("=== [Node: Local Vector Retrieval] ===")
    start_time = time.perf_counter()

    if not state.get("requires_retrieval", False):
        logger.info("ℹ️ requires_retrieval is False. Bypassing vector retrieval.")
        return {
            "retrieved_context": [],
            "context_sources": [],
            "top_retrieval_distance": 0.0,
            "retrieval_query": None,
            "evidence_note": None,
            "routing_trace": ["retriever -> retrieval_not_required -> generator"],
        }

    vector_store = get_vector_store()
    user_query = state.get("user_query", "").strip()
    clinical_subject = state.get("clinical_subject")

    # 1. Reuse Dialogue Manager's QueryIntent when up to date; refresh only if visual extraction updated subject
    current_scope = state.get("scope")
    intent = state.get("query_intent")
    if (
        intent is None
        or intent.user_query != user_query
        or intent.subject != clinical_subject
        or intent.scope != current_scope
    ):
        intent = resolve_query_intent(
            user_query=user_query,
            clinical_subject=clinical_subject,
            scope=current_scope,
        )

    # 2. Build local query optimized for BGE embedding similarity
    search_query = build_local_query(intent)
    logger.info("Targeted Local RAG query: '%s'", search_query)

    search_results: List[Document] = []
    top_distance = 1.0
    status = INSUFFICIENT
    reason = "no_candidates"
    evidence_note = None

    raw_candidates: List[Document] = []
    suggested_subject: Optional[str] = None
    ambiguous_subject = False

    try:
        # Fetch LOCAL_RETRIEVAL_K candidates so intent-matched chunks beyond top-k can be promoted
        search_results = (
            vector_store.hybrid_search(
                query=search_query,
                k=LOCAL_RETRIEVAL_K,
                score_threshold=LOCAL_SCORE_THRESHOLD,
            )
            or []
        )
        raw_candidates = list(search_results)

        if EVIDENCE_FILTER_ENABLED:
            kept, status, reason = validate_evidence(search_results, intent)
            search_results = kept
            if status == PARTIAL:
                evidence_note = (
                    f"Partial evidence ({reason}). "
                    "The response should clearly identify information gaps "
                    "and avoid unsupported claims."
                )
        else:
            status = "DISABLED"
            reason = "evidence_filter_disabled"

        if status == INSUFFICIENT and reason in {"subject_mismatch", "no_candidates"}:
            suggested_subject, ambiguous_subject = harvest_subject_suggestion(
                intent, raw_candidates, vector_store
            )

        search_results = search_results[:LOCAL_FINAL_TOP_K]

        if search_results:
            top_distance = float(search_results[0].metadata.get("score", 0.35))
            logger.info("📊 Top candidate match distance score: %.4f", top_distance)
        else:
            logger.info("ℹ️ Zero candidates cleared retrieval/evidence validation.")

    except Exception as e:
        reason = "vector_search_error"
        logger.exception("❌ Local vector search execution failed: %s", e)

    retrieved_chunks = [doc.page_content for doc in search_results]
    sources = list(
        dict.fromkeys(
            doc.metadata.get("source", "verified_doc") for doc in search_results
        )
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000
    logger.info(
        "⏱️ Vector Retrieval Complete | Latency: %.2f ms | Retained Chunks: %d",
        elapsed_ms,
        len(retrieved_chunks),
    )

    route_outcome = "context_found" if retrieved_chunks else "db_miss"

    return {
        "query_intent": intent,
        "retrieved_context": retrieved_chunks,
        "context_sources": sources,
        "retrieval_query": search_query,
        "top_retrieval_distance": top_distance,
        "evidence_status": status,
        "evidence_reason": reason,
        "evidence_note": evidence_note,
        "routing_trace": [f"retriever -> {route_outcome} (status={status})"],
        "suggested_subject": suggested_subject,
        "pending_query": user_query if (suggested_subject or ambiguous_subject) else None,
        "ambiguous_subject": ambiguous_subject,
    }


def run_web_search_tool(state: AgentState) -> Dict[str, Any]:
    """
    Search trusted medical sources, retrieve cached or freshly scraped
    documents, validate evidence, and prepare context for generation.

    Evidence validation is independent of clinical risk level.
    Emergency instructions are handled separately by the safety and generation layers.
    """
    user_query = state.get("user_query", "").strip()
    current_scope = state.get("scope")
    risk_level = state.get("risk_level") or "LOW"

    # ---------------------------------------------------------
    # 1. Check whether retrieval is required
    # ---------------------------------------------------------
    if not state.get("requires_retrieval", False):
        return {
            "retrieved_context": [],
            "context_sources": [],
            "retrieval_query": None,
            "evidence_status": None,
            "evidence_reason": "retrieval_not_required",
            "evidence_note": None,
            "risk_level": risk_level,
            "show_risk_badge": False,
            "routing_trace": ["web_search_tool -> retrieval_not_required"],
        }

    # Snapshot unverified local partial context so it survives if web fallback misses
    has_local_fallback = (
        bool(state.get("retrieved_context"))
        and state.get("evidence_status") == PARTIAL
        and state.get("evidence_reason") == "subject_unverified"
    )
    fallback_context = list(state.get("retrieved_context") or []) if has_local_fallback else []
    fallback_sources = list(state.get("context_sources") or []) if has_local_fallback else []
    fallback_note = (
        state.get("evidence_note") or build_evidence_note(PARTIAL, "subject_unverified")
        if has_local_fallback
        else None
    )

    vector_store = get_vector_store()
    web_scraper = get_web_scraper()

    # ---------------------------------------------------------
    # 2. Resolve fresh query intent & search domain
    # ---------------------------------------------------------
    intent = _fresh_intent(state)
    search_query = build_web_query(intent) or intent.clean_query
    search_domain = resolve_search_domain(intent)

    def _web_miss_payload(
        miss_reason: str,
        miss_note: Optional[str],
        route_tag: str,
        *,
        sugg: Optional[str] = None,
        p_query: Optional[str] = None,
        p_scope: Optional[str] = None,
        ambig: bool = False,
    ) -> Dict[str, Any]:
        if has_local_fallback:
            logger.info(
                "↩️ Web search missed (%s); preserving %d local subject_unverified fallback chunks.",
                miss_reason,
                len(fallback_context),
            )
            return {
                "query_intent": intent,
                "retrieved_context": fallback_context,
                "context_sources": fallback_sources,
                "retrieval_query": search_query,
                "evidence_status": PARTIAL,
                "evidence_reason": "subject_unverified",
                "evidence_note": fallback_note,
                "risk_level": risk_level,
                "show_risk_badge": search_domain != "nutrition",
                "routing_trace": [f"web_search_tool -> {route_tag} -> local_fallback_kept"],
            }

        return {
            "query_intent": intent,
            "retrieved_context": [],
            "context_sources": [],
            "retrieval_query": search_query,
            "evidence_status": INSUFFICIENT,
            "evidence_reason": miss_reason,
            "evidence_note": miss_note,
            "risk_level": risk_level,
            "show_risk_badge": search_domain != "nutrition",
            "suggested_subject": sugg,
            "pending_query": p_query,
            "pending_scope": p_scope,
            "ambiguous_subject": ambig,
            "routing_trace": [f"web_search_tool -> {route_tag} (status=INSUFFICIENT)"],
        }

    logger.info("🔍 Scoped Web Target: '%s' | Domain: '%s'", search_query, search_domain)

    # ---------------------------------------------------------
    # 3. Search & rank trusted URLs by domain authority score
    # ---------------------------------------------------------
    urls = web_scraper.fetch_whitelisted_urls(
        query=search_query,
        max_results=WEB_SEARCH_MAX_RESULTS,
        domain_type=search_domain,
    ) or []

    if not urls:
        return _web_miss_payload(
            "no_trusted_urls_found",
            "No trusted medical sources were found for this query.",
            "no_trusted_urls_found",
        )

    urls = sorted(
        urls,
        key=lambda u: match_trusted_source(u)["score"],
        reverse=True,
    )

    # ---------------------------------------------------------
    # 4. Collect cached and freshly scraped documents (validating per URL before caching)
    # ---------------------------------------------------------
    all_web_docs: List[Document] = []
    new_records_to_store: List[Dict[str, Any]] = []
    seen_new_ids: set = set()

    for url in urls:
        source_info = match_trusted_source(url)
        source_name = source_info["name"]
        trust_score = source_info["score"]

        # =====================================================
        # 4A. Check local cache (queue for validation; never bypass)
        # =====================================================
        try:
            existing_cache = vector_store.vectorstore.get(
                where={"url": url},
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            logger.warning("Cache lookup failed for %s: %s", url, exc)
            existing_cache = {}

        cached_docs = existing_cache.get("documents") or []
        cached_metas = existing_cache.get("metadatas") or []
        cached_count_before = len(all_web_docs)

        for idx, doc_text in enumerate(cached_docs):
            if not isinstance(doc_text, str) or len(doc_text.strip()) <= MIN_CHUNK_CHARS:
                continue

            doc_meta = (
                cached_metas[idx]
                if idx < len(cached_metas) and cached_metas[idx]
                else {}
            )
            meta = dict(doc_meta)

            if not meta.get("section_header"):
                meta["section_header"] = meta.get("section") or "Overview"

            meta["condition"] = meta.get("condition") or ""
            meta["title"] = meta.get("title") or ""
            meta["source"] = meta.get("source") or source_name
            meta["url"] = meta.get("url") or url

            all_web_docs.append(
                Document(
                    page_content=doc_text,
                    metadata=meta,
                )
            )

        if len(all_web_docs) > cached_count_before:
            logger.info(
                "💾 Loaded %d cached chunks from %s",
                len(all_web_docs) - cached_count_before,
                url,
            )
            continue

        # =====================================================
        # 4B. Scrape fresh content on cache miss
        # =====================================================
        try:
            raw_chunks = web_scraper.scrape_to_structured_markdown(url) or []
        except Exception as exc:
            logger.warning("Scraping failed for %s: %s", url, exc)
            continue

        if not raw_chunks:
            continue

        # =====================================================
        # 4C. Normalize fresh chunks for this URL and validate before permanent caching
        # =====================================================
        url_docs: List[Document] = []
        url_records: List[Dict[str, Any]] = []

        for raw_chunk in raw_chunks:
            if isinstance(raw_chunk, Document):
                text = raw_chunk.page_content
                existing_meta = dict(raw_chunk.metadata or {})
            elif isinstance(raw_chunk, dict):
                text = raw_chunk.get("page_content") or raw_chunk.get("text") or ""
                existing_meta = dict(raw_chunk.get("metadata") or {})
            else:
                continue

            if not isinstance(text, str) or len(text.strip()) <= MIN_CHUNK_CHARS:
                continue

            title = str(existing_meta.get("title") or "").strip()
            condition = str(existing_meta.get("condition") or title).strip()
            section = (
                existing_meta.get("section_header")
                or existing_meta.get("section")
                or "Overview"
            )

            meta = build_metadata(
                source=existing_meta.get("source") or source_name,
                url=url,
                condition=condition,
                section=section,
                trust_score=trust_score,
                risk=risk_level,
                category=(
                    "Diet & Nutrition"
                    if search_domain == "nutrition"
                    else "General Medicine"
                ),
            )
            meta["title"] = title or condition

            for key in ("author", "published_date"):
                if existing_meta.get(key):
                    meta[key] = existing_meta[key]

            clean_text = text.strip()
            url_docs.append(Document(page_content=clean_text, metadata=meta))

            doc_id = hashlib.sha256(f"{url}:{clean_text}".encode("utf-8")).hexdigest()
            if doc_id not in seen_new_ids:
                seen_new_ids.add(doc_id)
                url_records.append(
                    {
                        "id": doc_id,
                        "content": clean_text,
                        "metadata": meta,
                    }
                )

        if not url_docs:
            continue

        all_web_docs.extend(url_docs)

        if EVIDENCE_FILTER_ENABLED:
            _, url_status, _ = validate_evidence(
                docs=url_docs,
                intent=intent,
                keep=len(url_docs),
            )
            if url_status == INSUFFICIENT:
                logger.info(
                    "⏭️ Skipping KB cache write for %s (per-URL status=INSUFFICIENT)",
                    url,
                )
                continue

        new_records_to_store.extend(url_records)

    # ---------------------------------------------------------
    # 5. Persist validated newly scraped URLs & mark BM25 dirty
    # ---------------------------------------------------------
    if new_records_to_store:
        try:
            stored = vector_store.add_documents(new_records_to_store)
            if stored:
                logger.info(
                    "Stored %d validated web chunks in local cache.",
                    len(new_records_to_store),
                )
            else:
                logger.warning(
                    "Failed to persist %d scraped web chunks to local cache.",
                    len(new_records_to_store),
                )
        except Exception as exc:
            logger.warning("Failed to persist scraped documents: %s", exc)

    # ---------------------------------------------------------
    # 6. Validate all candidate documents together
    # ---------------------------------------------------------
    if not all_web_docs:
        return _web_miss_payload(
            "no_usable_documents",
            "Trusted sources were found, but no usable document content could be retrieved.",
            "no_usable_documents",
        )

    unnamed_count = sum(
        1
        for doc in all_web_docs
        if not (
            (doc.metadata or {}).get("condition")
            or (doc.metadata or {}).get("title")
        )
    )
    if unnamed_count:
        logger.warning(
            "⚠️ %d/%d web chunks have empty condition and title metadata before validation.",
            unnamed_count,
            len(all_web_docs),
        )

    suggested_subject: Optional[str] = state.get("suggested_subject")
    ambiguous_subject: bool = bool(state.get("ambiguous_subject", False))
    pending_query: Optional[str] = (
        state.get("pending_query") if (suggested_subject or ambiguous_subject) else None
    )
    pending_scope: Optional[str] = (
        state.get("pending_scope") if (suggested_subject or ambiguous_subject) else None
    )

    if EVIDENCE_FILTER_ENABLED:
        kept_docs, evidence_status, evidence_reason = validate_evidence(
            docs=all_web_docs,
            intent=intent,
            keep=WEB_EVIDENCE_KEEP_K,
        )
        if evidence_status == INSUFFICIENT and evidence_reason == "subject_mismatch":
            web_suggested, web_ambiguous = harvest_subject_suggestion(
                intent, all_web_docs, vector_store
            )
            if web_suggested or web_ambiguous:
                suggested_subject = web_suggested
                ambiguous_subject = web_ambiguous
                pending_query = user_query
                pending_scope = current_scope
    else:
        kept_docs = all_web_docs[:WEB_FALLBACK_TOP_K]
        evidence_status = "DISABLED"
        evidence_reason = "evidence_filter_disabled"

    # ---------------------------------------------------------
    # 7. Handle insufficient / partial evidence status
    # ---------------------------------------------------------
    if evidence_status == INSUFFICIENT:
        return _web_miss_payload(
            evidence_reason,
            build_evidence_note(INSUFFICIENT, evidence_reason),
            "web_miss",
            sugg=suggested_subject,
            p_query=pending_query,
            p_scope=pending_scope,
            ambig=ambiguous_subject,
        )

    evidence_note = build_evidence_note(evidence_status, evidence_reason)

    # ---------------------------------------------------------
    # 8. Build List[str] context from retained documents only
    # ---------------------------------------------------------
    retrieved_context = _format_evidence_chunks(kept_docs)
    context_sources: List[str] = list(
        dict.fromkeys(
            (doc.metadata or {}).get("source", "Unknown source")
            for doc in kept_docs
            if (doc.metadata or {}).get("source")
        )
    )

    logger.info(
        "Web retrieval complete | candidates=%d | retained=%d | status=%s (%s) | risk=%s",
        len(all_web_docs),
        len(kept_docs),
        evidence_status,
        evidence_reason,
        risk_level,
    )

    web_outcome = "web_context_found" if retrieved_context else "web_miss"

    return {
        "query_intent": intent,
        "retrieved_context": retrieved_context,
        "context_sources": context_sources,
        "retrieval_query": search_query,
        "evidence_status": evidence_status,
        "evidence_reason": evidence_reason,
        "evidence_note": evidence_note,
        "risk_level": risk_level,
        "show_risk_badge": search_domain != "nutrition",
        "suggested_subject": suggested_subject,
        "pending_query": pending_query,
        "pending_scope": pending_scope,
        "ambiguous_subject": ambiguous_subject,
        "routing_trace": [f"web_search_tool -> {web_outcome} (status={evidence_status})"],
    }