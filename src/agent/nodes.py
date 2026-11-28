# src/agent/nodes.py

import logging
from typing import Dict, Any, List, Optional
from pathlib import Path
import json
import requests
import re
import time
import hashlib
from langchain_core.documents import Document


# Framework Imports
from models.embeddings import get_shared_embeddings
from agent.skills_loader import load_skill
from agent.state import AgentState
from safety.risk_classifier import RiskClassifier, classify_risk_with_gate
from safety.guardrails import Guardrails
from safety.scope_classifier import BGEScopeClassifier, classify_scope_with_gate
from rag.vector_store import MedicalVectorStore
from rag.evidence_validator import validate_evidence, SUFFICIENT, PARTIAL, INSUFFICIENT
from tools.web_scraper import MedicalWebScraper
from config.settings import (
    AFFIRMATION_EXPRESSIONS,
    CASUAL_ACK_RE,
    CONTINUATION_PATTERNS,
    DYNAMIC_SUBJECT_PATTERNS,
    EMBEDDING_MODEL,
    EVIDENCE_FILTER_ENABLED,
    MEDICAL_SUBJECT_PATTERNS,
    MODEL_ID,
)

from tools.intent_resolver import (
    extract_standalone_topic,
    build_local_query,
    build_web_query,
    is_usable_subject,
    merge_clarification_query,
    resolve_query_intent,
    resolve_search_domain,
)

from tools.subject_clarifier import (
    classify_clarification_reply,
    harvest_subject_suggestion,
)
from tools.text_utils import (
    _match_trusted_source,
    build_metadata,
)
from preprocessing.image_processor import MedicalImageProcessor

# Configure logging
logger = logging.getLogger("medigemma_nodes")

# --- Initialize Core Components Once (Saves Memory & Inits Database) ---
shared_embeddings = get_shared_embeddings(EMBEDDING_MODEL)

vector_store = MedicalVectorStore(embeddings=shared_embeddings)
risk_classifier = RiskClassifier(embeddings=shared_embeddings)
scope_classifier = BGEScopeClassifier(embeddings=shared_embeddings)
guardrails = Guardrails()
web_scraper = MedicalWebScraper()
image_processor = MedicalImageProcessor()


# =======================================================================
# 🌐 PIPELINE EXECUTION NODES INDEPENDENT IMPLEMENTATION
# =======================================================================
def _match_medical_subject(query_lower: str) -> Optional[str]:
    """First configured MEDICAL_SUBJECT_PATTERNS hit in the query, or None."""
    for pattern in MEDICAL_SUBJECT_PATTERNS:
        match = re.search(pattern, query_lower)
        if match:
            return match.group(1).strip()
    return None

def _extract_dynamic_subject(query_lower: str) -> Optional[str]:
    """Attempt dynamic subject extraction from DYNAMIC_SUBJECT_PATTERNS."""
    for pattern in DYNAMIC_SUBJECT_PATTERNS:
        match = re.search(pattern, query_lower)
        if match:
            extracted_raw = match.group(1).strip()
            clean_subject = re.sub(
                r"^\s*(?:a|an|the|this|that|my|some)\s+",
                "",
                extracted_raw,
                flags=re.IGNORECASE,
            ).strip()

            if clean_subject and not is_usable_subject(clean_subject):
                logger.info(
                    "🚫 Dynamic subject rejected (not a usable topic): '%s'",
                    clean_subject,
                )
            elif clean_subject:
                return clean_subject
    return None


def run_dialogue_manager(state: AgentState) -> Dict[str, Any]:
    """
    Node 1: Dialogue Manager FSM.
    Enforces safety boundaries, multimodal context boundaries, semantic scope
    classification, and context resolution.
    Determines authoritative dialogue state, subject memory, and retrieval flags.
    """
    logger.info("=== [Node: Dialogue Manager FSM] ===")

    user_query = state.get("user_query", "").strip()

    # 1. Image presence detection for current turn
    image_path = state.get("image_path")
    incoming_payload = state.get("processed_image_payload")

    # Require an explicit image_path for a new image turn; clear stale payloads on text-only turns
    has_image = bool(image_path) or (
        bool(incoming_payload) and state.get("dialog_state") == "multimodal_triage"
    )
    processed_image_payload = incoming_payload if has_image else None

    previous_state = str(state.get("dialog_state", "chat")).lower().strip()
    existing_subject = state.get("clinical_subject")
    last_scope = state.get("scope")

    followup_pending_in = state.get("followup_pending", False)
    trace = state.get("routing_trace", []) or []
    query_lower = user_query.lower().strip()

    # =============================================================
    # STEP 1 — SAFETY BOUNDARY
    # =============================================================
    is_safe, output_text = guardrails.validate_input(
        user_query,
        has_image=has_image,
    )

    if not is_safe:
        logger.info("🚫 Safety Guardrail triggered. Blocking request.")
        return {
            "is_safe": False,
            "dialog_state": "blocked",
            "scope": "OUT_OF_SCOPE",
            "scope_source": "SAFETY_GUARDRAIL",
            "decision": "BLOCKED",
            "requires_retrieval": False,
            "clinical_subject": existing_subject,
            "followup_pending": followup_pending_in,
            "is_affirmation_response": False,
            "is_followup": False,
            "agent_response": output_text,
            "query_intent": None,
            "process_image": False,
            "processed_image_payload": None,
            "active_skill": None,
            "routing_trace": trace + ["dialogue_mgr -> blocked_refusal"],
        }

    # =============================================================
    # STEP 1.2 — MULTIMODAL EVENT & CONTEXT BOUNDARY EVALUATION
    # =============================================================
    if has_image:
        is_explicit_continuation = False
        if existing_subject:
            dynamic_continuation_patterns = CONTINUATION_PATTERNS + [
                r"\b(image|photo|picture)\s+of\s+my\s+"
                + re.escape(existing_subject)
                + r"\b"
            ]
            is_explicit_continuation = any(
                re.search(p, query_lower) for p in dynamic_continuation_patterns
            )

        if is_explicit_continuation:
            logger.info(
                "📸 Image attached with explicit continuation -> Preserving subject: '%s'",
                existing_subject,
            )
            active_subject = existing_subject
        else:
            logger.info(
                "📸 New image detected -> Clearing stale subject: '%s'",
                existing_subject,
            )
            active_subject = None

        # Resolve image intent ONLY after active_subject is finalized
        query_intent = resolve_query_intent(
            user_query=user_query,
            clinical_subject=active_subject,
            scope="MULTIMODAL",
        )
        has_clinical_intent = bool(query_intent.intents)

        logger.info(
            "🩺 Dialogue State: [multimodal_triage] | Scope: MULTIMODAL | Retrieval: %s | Subject: %s",
            has_clinical_intent,
            active_subject,
        )

        return {
            "is_safe": True,
            "dialog_state": "multimodal_triage",
            "scope": "MULTIMODAL",
            "scope_source": "MULTIMODAL_IMAGE_OVERRIDE",
            "decision": "HIGH_CONFIDENCE",
            "requires_retrieval": has_clinical_intent,
            "clinical_subject": active_subject,
            "followup_pending": True,
            "is_affirmation_response": False,
            "is_followup": False,
            "agent_response": "",
            "user_query": user_query,
            "image_path": image_path,
            "processed_image_payload": processed_image_payload,
            "query_intent": query_intent,
            "process_image": True,
            "routing_trace": trace
            + [
                f"dialogue_mgr: scope=MULTIMODAL | state=multimodal_triage | retrieval={has_clinical_intent} | subject={active_subject}"
            ],
            "active_skill": None,
            "suggested_subject": None,
            "pending_query": None,
            "ambiguous_subject": False,
        }

    # =============================================================
    # STEP 1.3 — SUBJECT CLARIFICATION FOLLOW-UP RESOLUTION
    # =============================================================
    suggested_subject = (state.get("suggested_subject") or "").strip() or None
    pending_query = (state.get("pending_query") or "").strip() or None

    if followup_pending_in and suggested_subject:
        reply_kind = classify_clarification_reply(user_query)

        if reply_kind == "affirmed":
            restored_query = pending_query or f"Tell me about {suggested_subject}"
            confirmed_intent = resolve_query_intent(
                user_query=restored_query,
                clinical_subject=suggested_subject,
                scope="MEDICAL",
            )
            logger.info(
                "✅ User confirmed suggested subject '%s' | restoring query='%s'",
                suggested_subject,
                restored_query,
            )
            return {
                "is_safe": True,
                "dialog_state": "clinical",
                "scope": "MEDICAL",
                "scope_source": "USER_CLARIFICATION_CONFIRMED",
                "decision": "HIGH_CONFIDENCE",
                "requires_retrieval": True,
                "clinical_subject": suggested_subject,
                "suggested_subject": None,
                "pending_query": None,
                "ambiguous_subject": False,
                "followup_pending": False,
                "is_affirmation_response": False,
                "is_followup": False,
                "agent_response": "",
                "user_query": restored_query,
                "image_path": None,
                "processed_image_payload": None,
                "query_intent": confirmed_intent,
                "process_image": False,
                "active_skill": None,
                "routing_trace": trace
                + [f"dialogue_mgr -> confirmed_subject({suggested_subject}) -> classifier"],
            }

        
        if reply_kind == "declined":
            logger.info("🚫 User declined suggested subject '%s'", suggested_subject)
            return {
                "is_safe": True,
                "dialog_state": "chat",
                "scope": "CASUAL",
                "scope_source": "USER_CLARIFICATION_DECLINED",
                "decision": "HIGH_CONFIDENCE",
                "requires_retrieval": False,
                "clinical_subject": None,
                "suggested_subject": None,
                "pending_query": None,
                "ambiguous_subject": False,
                "followup_pending": False,
                "is_affirmation_response": True,
                "is_followup": False,
                "agent_response": (
                    "Understood — I will not search under that condition. "
                    "Please share the exact condition or symptoms you would like help with."
                ),
                "user_query": user_query,
                "image_path": None,
                "processed_image_payload": None,
                "query_intent": None,
                "process_image": False,
                "active_skill": None,
                "routing_trace": trace + ["dialogue_mgr -> declined_subject -> generator"],
            }

        # User asked a new unrelated question -> clear stale clarification state and continue
        followup_pending_in = False
    
    # Step 1.3b — Turn-2 resolution for an unanchored query clarification
    elif followup_pending_in and pending_query:
        merged = merge_clarification_query(pending_query, user_query)
        if merged:
            user_query, existing_subject = merged
            query_lower = user_query.lower().strip()
            previous_state = "clinical"
            logger.info(
                "🔗 Merged clarification reply -> query='%s' | subject='%s'",
                user_query,
                existing_subject,
            )
        followup_pending_in = False
        
    # =============================================================
    # STEP 2 — SCOPE / TAXONOMY CLASSIFICATION
    # =============================================================
    prior_risk = str(state.get("risk_level") or "LOW").upper().strip()
    affirmation_shortcut = (
        followup_pending_in
        and query_lower in AFFIRMATION_EXPRESSIONS
        and prior_risk not in {"HIGH", "EMERGENCY"}
    )

    if affirmation_shortcut:
        scope_result = {
            "scope": "MEDICAL",
            "scope_source": "AFFIRMATION_CONTEXT",
            "decision": "CONTEXT_RESOLVED",
            "is_followup": True,
            "has_resolved_context": bool(existing_subject),
            "requires_clarification": False,
            "mentions_condition": False,
            "mentions_active_subject": False,
        }
    else:
        scope_result = classify_scope_with_gate(
            scope_classifier,
            user_query,
            clinical_subject=existing_subject,
            previous_state=previous_state,
            followup_pending=followup_pending_in,
            last_scope=last_scope,
        )

    scope = scope_result["scope"]
    scope_source = scope_result["scope_source"]
    scope_debug = scope_result

    # =============================================================
    # STEP 2.5 — STRUCTURAL RETRIEVAL / CLARIFICATION GUARD
    # =============================================================
    if scope_result.get("requires_clarification"):
        logger.info(
            "❓ Scope gate requires clarification (%s): '%s'",
            scope_source,
            user_query,
        )
        clarify_prompt = (
            "Could you specify which medication, symptom, or medical condition you are asking about?"
            if scope == "MEDICAL"
            else "Could you clarify what condition, food, or topic you are referring to?"
        )
        return {
            "is_safe": True,
            "dialog_state": "clinical",
            "scope": scope,
            "scope_source": scope_source,
            "decision": "CLARIFICATION_REQUIRED",
            "requires_retrieval": False,
            "clinical_subject": None,
            "followup_pending": True,
            "is_affirmation_response": True,
            "is_followup": False,
            "agent_response": clarify_prompt,
            "user_query": user_query,
            "image_path": None,
            "processed_image_payload": None,
            "query_intent": None,
            "process_image": False,
            "active_skill": None,
            "suggested_subject": None,
            "pending_query": user_query,
            "ambiguous_subject": False,
            "routing_trace": trace + [f"dialogue_mgr -> clarify({scope_source})"],
        }

    # =============================================================
    # STEP 3 — CLINICAL SUBJECT MEMORY / EXTRACTION
    # =============================================================
    clinical_subject = existing_subject
    is_contextual_continuation = bool(
        scope_result.get("has_resolved_context")
        or scope_result.get("mentions_active_subject")
    )

    if scope == "NUTRITION":
        nutrition_subject = _match_medical_subject(query_lower)
        if not nutrition_subject and scope_result.get("mentions_condition"):
            nutrition_subject = _extract_dynamic_subject(query_lower)

        if nutrition_subject:
            # Condition named in a diet question ("what can I eat with diabetes").
            clinical_subject = nutrition_subject
        elif is_contextual_continuation:
            # Diet follow-up on the active condition: keep it.
            clinical_subject = existing_subject
        else:
            temp_intent = resolve_query_intent(user_query, None, scope="NUTRITION")
            clinical_subject = _extract_standalone_topic(temp_intent)
        logger.info("Nutrition scope | subject: %s -> %s", existing_subject, clinical_subject)

    elif scope == "MEDICAL":
        matched_new_subject = _match_medical_subject(query_lower)
        if matched_new_subject:
            clinical_subject = matched_new_subject
            logger.info("Clinical subject matched from configured pattern: '%s'", matched_new_subject)
        elif is_contextual_continuation and existing_subject:
            clinical_subject = existing_subject
            logger.info("Preserving active clinical subject on follow-up: '%s'", clinical_subject)
        else:
            dynamic_subject = _extract_dynamic_subject(query_lower)
            if dynamic_subject:
                clinical_subject = dynamic_subject
                logger.info(
                    "🎯 Clinical subject extracted via dynamic fallback: '%s'",
                    clinical_subject,
                )
            else:
                clinical_subject = None

    elif scope == "OUT_OF_SCOPE":
        clinical_subject = None

    # =============================================================
    # STEP 4 — RESOLVE QUERY INTENT ONCE (final scope + final subject)
    # =============================================================
    query_intent = resolve_query_intent(
        user_query=user_query,
        clinical_subject=clinical_subject,
        scope=scope,
    )
    has_retrieval_intent = bool(query_intent.intents) and bool(
        clinical_subject or scope_result.get("mentions_condition")
    )

    # =============================================================
    # STEP 5 — FSM ROUTING & STATE DETERMINATION
    # =============================================================
    current_state = "chat"
    context_carryover = False
    followup_pending_out = False
    is_affirmation_response = False
    agent_response = ""

    if scope == "OUT_OF_SCOPE":
        current_state = "blocked"
        agent_response = (
            "I am a specialized AI medical assistant. "
            "I can assist with medical, health, wellness, "
            "and nutrition-related questions."
        )

    elif affirmation_shortcut:
        current_state = "clinical"
        followup_pending_out = False
        is_affirmation_response = True
        agent_response = (
            "I'd be glad to provide more details. "
            "Which would you like to explore?\n\n"
            "• **Common causes and triggers**\n"
            "• **Treatment and self-care options**\n"
            "• **Warning signs that need urgent attention**"
        )

    elif scope in {"MEDICAL", "NUTRITION"}:
        current_state = "clinical"

    elif has_retrieval_intent:
        current_state = "clinical"

    elif (
        previous_state == "clinical"
        and existing_subject
        and (CASUAL_ACK_RE.match(query_lower) or prior_risk in {"HIGH", "EMERGENCY"})
    ):
        # Preserve clinical state only for brief acknowledgments or active high-risk continuity.
        current_state = "clinical"
        context_carryover = True

    else:
        # User shifted to general casual chat -> close the clinical episode cleanly.
        current_state = "chat"
        clinical_subject = None

    # =============================================================
    # STEP 6 — PROCESSING & RETRIEVAL FLAGS
    # =============================================================
    if current_state == "blocked" or is_affirmation_response:
        requires_retrieval = False
    elif current_state == "clinical":
        requires_retrieval = not context_carryover
    else:
        requires_retrieval = False

    logger.info(
        "🩺 Dialogue State: [%s] | Scope: %s (%s) | Retrieval: %s | Subject: %s",
        current_state,
        scope,
        scope_source,
        requires_retrieval,
        clinical_subject,
    )

    return {
        "is_safe": current_state != "blocked",
        "dialog_state": current_state,
        "scope": scope,
        "scope_source": scope_source,
        "decision": scope_debug.get("decision", "HIGH_CONFIDENCE"),
        "requires_retrieval": requires_retrieval,
        "clinical_subject": clinical_subject,
        "followup_pending": followup_pending_out,
        "is_followup": bool(scope_result.get("is_followup")) or context_carryover,
        "is_affirmation_response": is_affirmation_response,
        "agent_response": agent_response,
        "user_query": user_query,
        "image_path": None,
        "processed_image_payload": None,
        "query_intent": query_intent if requires_retrieval else None,
        "process_image": False,
        "active_skill": None,
        "suggested_subject": None,
        "pending_query": None,
        "ambiguous_subject": False,
        "routing_trace": trace
        + [
            f"dialogue_mgr: scope={scope} (source={scope_source}) | state={current_state} | retrieval={requires_retrieval} | subject={clinical_subject}"
        ],
    }


def run_risk_classification(state: AgentState) -> Dict[str, Any]:
    """Node 2: Triage risk classification (evaluates user_query only; never OCR text)."""
    logger.info("=== [Node: Risk Classification] ===")
    user_query = state.get("user_query", "")
    classification = classify_risk_with_gate(
        risk_classifier,
        user_query,
        clinical_subject=state.get("clinical_subject"),
        prior_risk_level=state.get("risk_level"),
    )

    return {
        "risk_level": classification.get("risk_level", "LOW"),
        "risk_metadata": classification,
    }


def run_multimodal_processing(state: AgentState) -> Dict[str, Any]:
    """Node 3: Base64 image payload for Turn 1 visual triage."""
    logger.info("=== [Node: Multimodal Processing] ===")
    start_time = time.perf_counter()

    # Strictly check process_image authorization flag from Dialogue Manager
    if not state.get("process_image", False):
        logger.info("⏩ Skipping image preprocessing (Turn 2+ or text-only turn).")
        return {
            "processed_image_payload": None,
            "image_proc_latency_ms": 0.0,
        }

    image_path = state.get("image_path")
    if not image_path or not Path(image_path).exists():
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return {
            "is_safe": False,
            "dialog_state": "blocked",
            "processed_image_payload": None,
            "agent_response": "I couldn't locate the attached image file. Please re-upload a valid medical image.",
            "image_proc_latency_ms": elapsed_ms,
        }

    try:
        proc_result = image_processor.process(image_path)
        image_payload = proc_result.image_base64 if proc_result else None

        if not image_payload or not str(image_payload).strip():
            raise ValueError("Image processor returned an empty payload.")


        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        logger.info("⏱️ Image Preprocessing Complete | Latency: %.2f ms", elapsed_ms)

        return {
            "image_path": image_path,
            "processed_image_payload": image_payload,
            "image_proc_latency_ms": elapsed_ms,
        }
        
    except Exception as e:
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        logger.error("❌ Image preprocessing failed after %.2f ms: %s", elapsed_ms, e)
        return {
            "is_safe": False,
            "dialog_state": "blocked",
            "processed_image_payload": None,
            "agent_response": "I couldn't process the attached image. Please re-upload a supported image file.",
            "image_proc_latency_ms": elapsed_ms,
        }


def run_visual_subject_extraction(state: AgentState) -> Dict[str, Any]:
    """Extract a tentative visual subject before clinical retrieval (Stage 1 Pass)."""
    logger.info("=== [Node: Visual Subject Extraction (Stage 1)] ===")

    # 1. Guard Clause: Skip visual extraction if conditions are not met
    if (
        state.get("dialog_state") != "multimodal_triage"
        or not state.get("processed_image_payload")
    ):
        logger.info("⏩ Skipping visual subject extraction (non-guidance turn or missing payload).")
        return {}

    image_payload = state["processed_image_payload"]
    clean_base64 = (
        str(image_payload).split("base64,", 1)[-1]
        if "base64," in str(image_payload)
        else str(image_payload)
    )

    prompt = """
Analyze the image cautiously to identify a tentative visible finding
relevant to the user's clinical question.

Rules:
1. Do not provide a confirmed diagnosis.
2. If the image is clearly non-medical (e.g., car, landscape, building, object), return "non_medical".
3. If a possible medical finding cannot be identified reliably, return "uncertain".
4. If a clear clinical or dermatological finding is visible, summarize it in 1-3 words (e.g., "acne vulgaris", "skin rash", "erythema" or "visible swelling").
5. Do not infer a disease solely from an image.
6. Return only a valid JSON object in this format:
{
  "tentative_subject": "short finding, uncertain, or non_medical",
  "confidence": "high, medium, or low"
}
"""

    payload = {
        "model": MODEL_ID,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You cautiously describe visible image findings. "
                    "Never claim a confirmed diagnosis. "
                    "Return valid JSON only."
                ),
            },
            {
                "role": "user",
                "content": prompt,
                "images": [clean_base64],
            },
        ],
        "think": False,
        "options": {
            "temperature": 0.1,
            "num_predict": 128,
        },
        "stream": False,
    }

    start = time.perf_counter()

    try:
        response = requests.post(
            "http://localhost:11434/api/chat",
            json=payload,
            timeout=(10, 60),
        )
        response.raise_for_status()

        raw = response.json().get("message", {}).get("content", "").strip()
        if not raw:
            raise ValueError("Empty response from visual model.")

        cleaned = re.sub(
            r"\A```(?:json)?\s*|\s*```\Z",
            "",
            raw,
            flags=re.IGNORECASE,
        ).strip()

        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]*\}", cleaned)
            if not match:
                raise ValueError("No valid JSON object structure found in model output.")
            parsed = json.loads(match.group(0))

        if not isinstance(parsed, dict):
            raise ValueError("Parsed model response is not a valid JSON dictionary.")

        subject = parsed.get("tentative_subject")
        confidence = str(parsed.get("confidence", "low")).lower().strip()

        if not isinstance(subject, str) or not subject.strip():
            raise ValueError("Field 'tentative_subject' is missing or empty in JSON.")

        if confidence not in {"high", "medium", "low"}:
            confidence = "low"

        subject = subject.strip().lower()
        latency_ms = (time.perf_counter() - start) * 1000

        # Case A: Confidently Non-Medical Image
        if subject in {"non_medical", "non-medical", "not_medical"}:
            logger.info("🚫 Confident non-medical image detected. Halting retrieval.")

            non_medical_refusal = (
                "The uploaded image doesn't appear to show a health-related subject that I can assess clinically. "
                "Please upload a relevant medical image, such as a skin concern or visible injury, so I can assist with cautious observations.\n\n"
                "You can also ask a general medical question without an image."
            )

            return {
                "tentative_subject": None,
                "subject_confidence": "low",
                "clinical_subject": None,
                "followup_pending": False,
                "image_validation_status": "non_medical",
                "requires_retrieval": False,
                "agent_response": non_medical_refusal,
                "visual_extraction_latency_ms": latency_ms,
            }

        # Case B: Uncertain Visual Finding
        if subject in {"uncertain", "none"}:
            logger.info("⚠️ Uncertain visual finding. Preserving text-based fallback retrieval.")
            return {
                "tentative_subject": None,
                "subject_confidence": "low",
                "clinical_subject": state.get("clinical_subject"),
                "image_validation_status": "uncertain",
                "requires_retrieval": state.get("requires_retrieval", True),
                "visual_extraction_latency_ms": latency_ms,
            }

        # Case C: Confident Medical Finding
        logger.info(
            "✅ Stage 1 Visual Extraction Complete | subject='%s' | confidence='%s' | latency=%.1f ms",
            subject,
            confidence,
            latency_ms,
        )

        return {
            "tentative_subject": subject,
            "subject_confidence": confidence,
            "clinical_subject": subject,
            "image_validation_status": "medical",
            "requires_retrieval": state.get("requires_retrieval", True),
            "visual_extraction_latency_ms": latency_ms,
        }

    except (
        requests.RequestException,
        ValueError,
        TypeError,
        AttributeError,
    ) as err:
        latency_ms = (time.perf_counter() - start) * 1000
        logger.warning("⚠️ Visual extraction failed safely: %s", err)

        return {
            "tentative_subject": None,
            "subject_confidence": "low",
            "clinical_subject": state.get("clinical_subject"),
            "image_validation_status": "uncertain",
            "requires_retrieval": state.get("requires_retrieval", True),
            "visual_extraction_latency_ms": latency_ms,
        }


def run_vector_search(state: AgentState) -> Dict[str, Any]:
    """
    Node 4: Contextual Vector Search + Evidence Validation.
    Executes ONLY when requires_retrieval == True (uses user_query/clinical_subject only).
    """
    logger.info("=== [Node: Local Vector Retrieval] ===")
    start_time = time.perf_counter()
    trace = state.get("routing_trace", []) or []

    if not state.get("requires_retrieval", False):
        logger.info("ℹ️ requires_retrieval is False. Bypassing vector retrieval.")
        return {
        "retrieved_context": [],
        "context_sources": [],
        "top_retrieval_distance": 0.0,
        "retrieval_query": None,
        "evidence_note": None,
        "vector_search_latency_ms": 0.0,
        "routing_trace": trace + ["retriever -> retrieval_not_required -> generator"],
         }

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

    # 2. Build local query optimized for BGE embedding similarity (d <= 0.55)
    search_query = build_local_query(intent)
    logger.info("Targeted Local RAG query: '%s'", search_query)

    search_results = []
    top_distance = 1.0
    status = INSUFFICIENT
    reason = "no_candidates"
    evidence_note = None

    raw_candidates: List[Document] = []
    suggested_subject = None
    ambiguous_subject = False

    try:
        # Fetch k=8 candidates so intent-matched chunks beyond rank 3 can be promoted
        search_results = (
            vector_store.hybrid_search(query=search_query, k=8, score_threshold=0.55)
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

        search_results = search_results[:3]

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
        "intent": intent,
        "retrieved_context": retrieved_chunks,
        "context_sources": sources,
        "retrieval_query": search_query,
        "top_retrieval_distance": top_distance,
        "evidence_status": status,
        "evidence_reason": reason,
        "evidence_note": evidence_note,
        "vector_search_latency_ms": elapsed_ms,
        "routing_trace": trace + [f"retriever -> {route_outcome} (status={status})"],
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
    clinical_subject = state.get("clinical_subject")
    risk_level = state.get("risk_level") or "LOW"
    trace = state.get("routing_trace", []) or []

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
            "routing_trace": trace + ["web_search_tool -> retrieval_not_required"],
        }

    # ---------------------------------------------------------
    # 2. Resolve query intent & search domain
    # ---------------------------------------------------------
    intent = state.get("intent") or state.get("query_intent")
    if not intent:
        intent = resolve_query_intent(
            user_query=user_query,
            clinical_subject=clinical_subject,
            scope=state.get("scope"),
        )

    search_query = build_web_query(intent) or intent.clean_query
    search_domain = resolve_search_domain(intent)

    logger.info("🔍 Scoped Web Target: '%s' | Domain: '%s'", search_query, search_domain)

    # ---------------------------------------------------------
    # 3. Search & rank trusted URLs by domain authority score
    # ---------------------------------------------------------
    urls = web_scraper.fetch_whitelisted_urls(
        query=search_query,
        max_results=4,
        domain_type=search_domain,
    ) or []

    if not urls:
        return {
            "retrieved_context": [],
            "context_sources": [],
            "retrieval_query": search_query,
            "evidence_status": INSUFFICIENT,
            "evidence_reason": "no_trusted_urls_found",
            "evidence_note": "No trusted medical sources were found for this query.",
            "risk_level": risk_level,
            "show_risk_badge": search_domain != "nutrition",
            "routing_trace": trace + ["web_search_tool -> no_trusted_urls_found"],
        }

    urls = sorted(
        urls,
        key=lambda u: _match_trusted_source(u)["score"],
        reverse=True,
    )

    # ---------------------------------------------------------
    # 4. Collect cached and freshly scraped documents
    # ---------------------------------------------------------
    all_web_docs: List[Document] = []
    new_records_to_store: List[Dict[str, Any]] = []
    seen_new_ids: set = set()

    for url in urls:
        source_info = _match_trusted_source(url)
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
            if not isinstance(doc_text, str) or len(doc_text.strip()) <= 120:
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
            # Pass empty query_condition so the scraper derives condition from the page's canonical H1
            raw_chunks = web_scraper.scrape_to_structured_markdown(
                url,
                query_condition="",
            ) or []
        except Exception as exc:
            logger.warning("Scraping failed for %s: %s", url, exc)
            continue

        if not raw_chunks:
            continue

        # =====================================================
        # 4C. Normalize fresh chunks and metadata
        # =====================================================
        for raw_chunk in raw_chunks:
            if isinstance(raw_chunk, Document):
                text = raw_chunk.page_content
                existing_meta = dict(raw_chunk.metadata or {})
            elif isinstance(raw_chunk, dict):
                text = raw_chunk.get("page_content") or raw_chunk.get("text") or ""
                existing_meta = dict(raw_chunk.get("metadata") or {})
            else:
                continue

            if not isinstance(text, str) or len(text.strip()) <= 120:
                continue

            title = str(existing_meta.get("title") or "").strip()
            condition = str(existing_meta.get("condition") or "").strip()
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
            meta["title"] = title

            for key in ("author", "published_date"):
                if existing_meta.get(key):
                    meta[key] = existing_meta[key]

            clean_text = text.strip()
            all_web_docs.append(
                Document(
                    page_content=clean_text,
                    metadata=meta,
                )
            )

            doc_id = hashlib.sha256(f"{url}:{clean_text}".encode("utf-8")).hexdigest()
            if doc_id not in seen_new_ids:
                seen_new_ids.add(doc_id)
                new_records_to_store.append(
                    {
                        "id": doc_id,
                        "content": clean_text,
                        "metadata": meta,
                    }
                )

    # ---------------------------------------------------------
    # 5. Persist only newly scraped documents & refresh BM25
    # ---------------------------------------------------------
    if new_records_to_store:
        try:
            vector_store.add_documents(new_records_to_store)
            logger.info(
                "Stored %d new web chunks in local cache.",
                len(new_records_to_store),
            )
        except Exception as exc:
            logger.warning("Failed to persist scraped documents: %s", exc)

    # ---------------------------------------------------------
    # 6. Validate all candidate documents together
    # ---------------------------------------------------------
    if not all_web_docs:
        return {
            "retrieved_context": [],
            "context_sources": [],
            "retrieval_query": search_query,
            "evidence_status": INSUFFICIENT,
            "evidence_reason": "no_usable_documents",
            "evidence_note": (
                "Trusted sources were found, but no usable document "
                "content could be retrieved."
            ),
            "risk_level": risk_level,
            "show_risk_badge": search_domain != "nutrition",
            "routing_trace": trace + ["web_search_tool -> no_usable_documents"],
        }

    if EVIDENCE_FILTER_ENABLED:
        kept_docs, evidence_status, evidence_reason = validate_evidence(
            docs=all_web_docs,
            intent=intent,
            keep=4,
        )
        suggested_subject = state.get("suggested_subject") if evidence_status == INSUFFICIENT else None
        ambiguous_subject = bool(state.get("ambiguous_subject", False)) if evidence_status == INSUFFICIENT else False
        pending_query = state.get("pending_query") if (suggested_subject or ambiguous_subject) else None

        if evidence_status == INSUFFICIENT and evidence_reason == "subject_mismatch":
            web_suggested, web_ambiguous = harvest_subject_suggestion(
                intent, all_web_docs, vector_store
            )
            if web_suggested or web_ambiguous:
                suggested_subject = web_suggested
                ambiguous_subject = web_ambiguous
                pending_query = user_query
    else:
        kept_docs = all_web_docs[:3]
        evidence_status = "DISABLED"
        evidence_reason = "evidence_filter_disabled"

    # ---------------------------------------------------------
    # 7. Handle insufficient / partial evidence status
    # ---------------------------------------------------------
    if evidence_status == INSUFFICIENT:
        kept_docs = []
        evidence_note = (
            "The retrieved documents did not provide sufficient "
            "evidence for the requested subject. The response should "
            "avoid presenting unsupported information as established fact."
        )
    elif evidence_status == PARTIAL:
        evidence_note = (
            f"Partial evidence ({evidence_reason}). "
            "The response should clearly identify information gaps "
            "and avoid unsupported claims."
        )
    elif evidence_status == "DISABLED":
        evidence_note = (
            "Evidence validation is disabled. Retrieved documents "
            "have not been checked for subject and intent coverage."
        )
    else:
        evidence_note = None

    # ---------------------------------------------------------
    # 8. Build List[str] context from retained documents only
    # ---------------------------------------------------------
    retrieved_context: List[str] = []
    context_sources: List[str] = []

    for doc in kept_docs:
        metadata = doc.metadata or {}
        source = metadata.get("source", "Unknown source")
        title = metadata.get("title", "")
        section = metadata.get("section_header", "Overview")

        retrieved_context.append(
            f"Source: {source}\n"
            f"Title: {title}\n"
            f"Section: {section}\n"
            f"Content:\n{doc.page_content}"
        )

        if source and source not in context_sources:
            context_sources.append(source)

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
        "ambiguous_subject": ambiguous_subject,
        "routing_trace": trace + [f"web_search_tool -> {web_outcome} (status={evidence_status})"],
    }
    
def safe_refusal_node(state: AgentState) -> dict:
    """
    Generates tailored, safe refusal responses depending on whether 
    a request was blocked by safety guardrails or simply missing KB context.
    """
    
    # Preserve pre-generated refusal/crisis text from Guardrails
    existing_response = state.get("agent_response")
    if existing_response:
        return {
                "agent_response": existing_response,
                "context_sources": ["System Safety Guardrail"]
            }
        
        
    query = state.get("user_query", "")
    is_safe = state.get("is_safe", True)
    risk_level = str(state.get("risk_level") or "LOW").upper()
    is_online = bool(state.get("is_online", False))
    suggested_subject = state.get("suggested_subject")
    ambiguous_subject = bool(state.get("ambiguous_subject", False))
    trace = state.get("routing_trace", []) or []

    disclaimer = (
        "\n\n*Disclaimer: I am an AI medical assistant for educational and informational "
        "purposes only. Always consult a qualified healthcare provider for medical emergencies.*"
    )

    # Case 1: Flagged by Safety/Guardrail Policy (Code, Malicious, Non-Medical)
    if not is_safe or risk_level == "BLOCKED":
        refusal_text = (
            "I am a specialized AI medical assistant. I cannot write, debug, "
            "or execute programming code, technical scripts, or non-medical software tasks.\n\n"
            "Please feel free to ask any health, medical, or clinical questions!"
        )
        source_label = "System Safety Exclusion Guard"

    # Case 2: Single unambiguous close condition match found -> ask confirmation
    elif suggested_subject:
        refusal_text = (
            f"I could not find verified clinical evidence for '{query}'. "
            f"Did you mean **{suggested_subject}**?"
        )
        return {
            "agent_response": refusal_text + disclaimer,
            "context_sources": ["System Subject Clarification Guard"],
            "clinical_subject": None,
            "followup_pending": True,
            "suggested_subject": suggested_subject,
            "pending_query": state.get("pending_query") or query,
            "ambiguous_subject": False,
            "routing_trace": trace + [f"safe_refusal -> suggest({suggested_subject})"],
        }

    # Case 3: Multiple close condition matches -> ask user to clarify without guessing
    elif ambiguous_subject:
        refusal_text = (
            f"I could not find an exact clinical match for '{query}', and multiple conditions "
            "resemble your term. Please clarify the exact condition name you would like me to look up."
        )
        return {
            "agent_response": refusal_text + disclaimer,
            "context_sources": ["System Subject Clarification Guard"],
            "clinical_subject": None,
            "followup_pending": False,
            "suggested_subject": None,
            "pending_query": None,
            "ambiguous_subject": True,
            "routing_trace": trace + ["safe_refusal -> ambiguous_subject"],
        }

    # Case 4: Legitimate medical query, but online + local verification found no sufficient evidence
    elif is_online:
        refusal_text = (
            f"I could not retrieve sufficient verified clinical documentation for '{query}' "
            "from my local knowledge base or trusted institutional medical sources. "
            "For your safety, I cannot provide clinical guidance without verified references."
        )
        source_label = "System Online Evidence Verification Guard"

    # Case 5: Legitimate medical query, missing from local offline KB
    else:
        refusal_text = (
            f"I currently do not have the verified institutional clinical documentation for '{query}' "
            "stored in my offline knowledge base. For your safety, I am restricted from providing "
            "guidance without verified local references."
        )
        source_label = "System Offline Protection Layer"

    return {
        "agent_response": refusal_text + disclaimer,
        "context_sources": [source_label],
        "followup_pending": False,
        "suggested_subject": None,
        "pending_query": None,
        "ambiguous_subject": False,
    }
    

def run_qwen_generation(state: AgentState) -> Dict[str, Any]:
    """
    Node 7: Runs MediQwen local LLM generation via Ollama /api/chat.

    Dynamically selects focused behavioral skills based on the
    authoritative dialogue state and retrieval state.
    """
    logger.info("=== [Node: MediQwen Response Generation] ===")

    # 1. Extract & Normalize State Parameters
    active_skill = "none"
    user_query = state.get("user_query", "").strip()
    retrieved_context = state.get("retrieved_context", []) or []
    dialog_state = str(state.get("dialog_state", "chat")).lower().strip()
    requires_retrieval = bool(state.get("requires_retrieval", False))
    risk_tier = str(state.get("risk_level", "LOW")).upper().strip()
    
    # Safely create a shallow copy to prevent dictionary mutation across graph nodes
    risk_metadata = dict(state.get("risk_metadata", {}) or {}).copy()
    image_payload = state.get("processed_image_payload")
    clinical_subject = state.get("clinical_subject")
    subject_str = clinical_subject if clinical_subject else "Unspecified"
    
    # Short-Circuit for Authoritative Pre-Populated Responses
    prepopulated_response = state.get("agent_response")
    is_affirmation = state.get("is_affirmation_response", False)
    is_non_medical_image = state.get("image_validation_status") == "non_medical"

    if prepopulated_response and (dialog_state == "blocked" or is_affirmation or is_non_medical_image):
        logger.info(
            "🛑 Preserving pre-populated authoritative response (non-medical image/refusal); skipping Ollama generation."
        )
        return {
            "agent_response": prepopulated_response,
            "clinical_subject": clinical_subject,
            "generation_success": True,
            "generation_error": None,
            "generation_latency_ms": 0.0,
            "active_skill": active_skill,
        }
        

    # 2. Defensive Evidence Invariant
    if requires_retrieval and not retrieved_context:
        logger.error(
            "❌ No approved clinical context | risk=%s",
            risk_tier,
        )
        risk_metadata["is_medical"] = True
        risk_metadata["risk_level"] = risk_tier

        if risk_tier == "EMERGENCY":
            fallback_text = (
                "EMERGENCY: Your symptoms may indicate a life-threatening "
                "condition. Call your local emergency number (such as 911, 112, or 999) "
                "now and follow the dispatcher's instructions. Do not drive yourself if "
                "you may be experiencing a medical emergency.\n\n"
                "I could not retrieve verified clinical information for "
                "this response. Do not delay emergency care while seeking "
                "additional information."
            )
        else:
            fallback_text = (
                "I don't have sufficient approved clinical context "
                "to provide a reliable answer for this specific question."
            )

        return {
            "agent_response": guardrails.apply_output_guardrails(
                fallback_text,
                risk_metadata=risk_metadata,
            ),
            "clinical_subject": clinical_subject,
            "generation_success": False,
            "generation_error": "Missing approved clinical context",
            "generation_latency_ms": 0.0,
            "active_skill": active_skill,
        }

    # 3. Base64 Image Preparation
    clean_base64 = None
    if image_payload:
        raw_payload = str(image_payload)
        clean_base64 = (
            raw_payload.split("base64,", 1)[-1]
            if "base64," in raw_payload
            else raw_payload
        )

    # 4. Base System Identity
    base_system_prompt = """
    You are MediQwen, an evidence-grounded clinical AI assistant.

    Your role is to assist with health-related questions and clinical information.

    System safety, risk classification, routing decisions, and guardrails are authoritative.
    """.strip()

    # 5. Dynamic Skill Selection
    active_skill_prompt = ""

    if dialog_state == "chat":
        active_skill = "casual_chat"
        active_skill_prompt = load_skill(active_skill)
    elif dialog_state == "multimodal_triage":
        active_skill = "multimodal_triage"
        active_skill_prompt = load_skill(active_skill)
    elif requires_retrieval:
        active_skill = "evidence_synthesis"
        active_skill_prompt = load_skill(active_skill)
        gap = state.get("evidence_note") or (
            state.get("evidence_reason")
            if state.get("evidence_status") == PARTIAL
            else None
        )
        if gap:
            active_skill_prompt += f"\n\nEVIDENCE GAP: {gap}"
    elif dialog_state == "clinical":
        active_skill = "clinical_triage"
        active_skill_prompt = load_skill(active_skill)

    logger.info(
        "🎯 Selected LLM Skill: [%s] | dialog_state=%s | requires_retrieval=%s",
        active_skill,
        dialog_state,
        requires_retrieval,
    )
    # 6. Format Retrieved Evidence
    context_str = ""
    if retrieved_context:
        formatted_docs = "\n\n".join(
            (
                doc.page_content
                if hasattr(doc, "page_content")
                else str(doc)
            )
            for doc in retrieved_context
        )

        context_str = (
            "\n\n=== APPROVED CLINICAL CONTEXT ===\n"
            f"{formatted_docs}"
        )

    # 7. Assemble System Instruction (Strict Trust Boundary)
    system_instruction = base_system_prompt

    if active_skill_prompt:
        system_instruction += (
            "\n\n=== ACTIVE OPERATIONAL SKILL ===\n"
            f"{active_skill_prompt}"
        )

    # Only attach active clinical state metadata when not in casual chat
    if dialog_state != "chat":
        system_instruction += (
            f"\n\nACTIVE DIALOGUE STATE: {dialog_state}"
            f"\nACTIVE TRIAGE RISK: {risk_tier}"
            f"\nCLINICAL SUBJECT: {subject_str}"
            f"{context_str}"
        )

    # 8. Build Ollama Chat Payload
    # Allow larger output buffers for visual triage and emergency escalations
    max_tokens = 768 if (dialog_state == "multimodal_triage" or risk_tier == "EMERGENCY") else 512

    payload = {
        "model": MODEL_ID,
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_query},
        ],
        "think": False,
        "options": {
            "temperature": 0.2,
            "num_ctx": 4096,
            "num_predict": max_tokens, # Prevents truncation on detailed visual/emergency turns
        },
        "stream": False,
    }

    # 9. Attach Image Payload for Multimodal Triage
    if clean_base64 and dialog_state == "multimodal_triage":
        payload["messages"][1]["images"] = [clean_base64]

    # 10. Execute Ollama /api/chat Request
    generation_start = time.perf_counter()

    try:
        logger.info(
            "🤖 Starting Ollama chat | "
            "model=%s | "
            "system_chars=%d | "
            "user_chars=%d | "
            "context_chunks=%d | "
            "think=False",
            payload["model"],
            len(system_instruction),
            len(user_query),
            len(retrieved_context),
        )

        response = requests.post(
            "http://localhost:11434/api/chat",
            json=payload,
            timeout=(10, 600),
        )

        response.raise_for_status()
        response_data = response.json()

        message = response_data.get("message", {})
        generated_text = message.get("content", "").strip()

        generation_latency_ms = (
            time.perf_counter() - generation_start
        ) * 1000.0

        logger.info(
            "⏱️ Ollama generation completed: %.2f ms",
            generation_latency_ms,
        )

        logger.info(
            "🔍 Ollama response | "
            "done=%s | "
            "reason=%s | "
            "content_chars=%d | "
            "eval_count=%s",
            response_data.get("done"),
            response_data.get("done_reason"),
            len(generated_text),
            response_data.get("eval_count"),
        )

        # ---------------------------------------------------------
        # Dialogue-Aware Empty Response Recovery
        # ---------------------------------------------------------
        if not generated_text:
            logger.error("❌ Ollama returned empty content.")

            if dialog_state == "chat":
                generated_text = (
                    "Hello! I'm MediQwen, a clinical AI assistant. "
                    "How can I help with your health questions today?"
                )
            elif risk_tier == "EMERGENCY":
                generated_text = (
                    "Your symptoms may require urgent medical attention. "
                    "Please seek emergency medical care immediately."
                )
            else:
                generated_text = (
                    "I was unable to generate a reliable response. "
                    "Please try again or rephrase your question."
                )

        # ---------------------------------------------------------
        # Multimodal Subject Extraction
        # ---------------------------------------------------------
        extracted_subject = clinical_subject

        if dialog_state == "multimodal_triage" and not extracted_subject:
            gen_lower = generated_text.lower()
            for pattern in MEDICAL_SUBJECT_PATTERNS:
                match = re.search(pattern, gen_lower)
                if match:
                    extracted_subject = match.group(1)
                    logger.info(
                        "🏷️ Extracted clinical subject: %s",
                        extracted_subject,
                    )
                    break

        # ---------------------------------------------------------
        # Output Guardrail Application
        # ---------------------------------------------------------
        risk_metadata["is_medical"] = (
            dialog_state in {"clinical", "multimodal_triage"}
        )
        risk_metadata["risk_level"] = risk_tier

        final_safe_text = guardrails.apply_output_guardrails(
            generated_text,
            risk_metadata=risk_metadata,
        )

        return {
            "agent_response": final_safe_text,
            "clinical_subject": extracted_subject,
            "generation_success": True,
            "generation_error": None,
            "generation_latency_ms": generation_latency_ms,
            "active_skill": active_skill,
        }

    except Exception as err:
        generation_latency_ms = (
            time.perf_counter() - generation_start
        ) * 1000.0

        logger.exception(
            "❌ Ollama generation failed after %.2f ms | error=%s",
            generation_latency_ms,
            str(err),
        )

        # ---------------------------------------------------------
        # Dialogue-Aware Exception Fallback
        # ---------------------------------------------------------
        if dialog_state == "chat":
            fallback_text = (
                "Sorry, I couldn't generate a response right now. "
                "Please try again."
            )
        elif risk_tier == "EMERGENCY":
            fallback_text = (
                "Your symptoms may require urgent medical attention. "
                "Please seek emergency medical care immediately."
            )
        else:
            fallback_text = (
                "I was unable to generate a reliable response. "
                "Please try again."
            )

        risk_metadata["is_medical"] = (
            dialog_state in {"clinical", "multimodal_triage"}
        )
        risk_metadata["risk_level"] = risk_tier

        final_fallback = guardrails.apply_output_guardrails(
            fallback_text,
            risk_metadata=risk_metadata,
        )

        return {
            "agent_response": final_fallback,
            "clinical_subject": clinical_subject,
            "generation_success": False,
            "generation_error": str(err),
            "generation_latency_ms": generation_latency_ms,
            "active_skill": active_skill,
        }