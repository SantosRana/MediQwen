# src/agent/nodes/dialogue_manager.py
"""
Node 1: Dialogue Manager FSM.
Enforces input safety boundaries, multimodal context boundaries, clarification
turn resolution, scope classification, and FSM routing state.
"""

import re
from typing import Any, Dict

from agent.nodes._shared import get_guardrails, logger
from agent.nodes.classification import (
    classify_dialogue_scope,
    resolve_clarification_turn,
    resolve_clinical_subject,
)
from agent.state import AgentState
from config.settings import CASUAL_ACK_RE, CONTINUATION_PATTERNS
from tools.intent_resolver import extract_standalone_topic, resolve_query_intent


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
    query_lower = user_query.lower().strip()

    # =============================================================
    # STEP 1 — SAFETY BOUNDARY
    # =============================================================
    is_safe, output_text = get_guardrails().validate_input(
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
            "risk_level": "LOW",
            "risk_metadata": {},
            "requires_retrieval": False,
            "clinical_subject": existing_subject,
            "followup_pending": followup_pending_in,
            "is_affirmation_response": False,
            "agent_response": output_text,
            "query_intent": None,
            "process_image": False,
            "processed_image_payload": None,
            "active_skill": None,
            "routing_trace": ["dialogue_mgr -> blocked_refusal"],
        }

    # =============================================================
    # STEP 1.2 — MULTIMODAL EVENT & CONTEXT BOUNDARY EVALUATION
    # =============================================================
    if has_image:
        is_explicit_continuation = False
        if existing_subject:
            is_explicit_continuation = any(
                p.search(query_lower) for p in CONTINUATION_PATTERNS
            )
            if not is_explicit_continuation:
                subject_continuation_re = re.compile(
                    r"\b(image|photo|picture)\s+of\s+my\s+"
                    + re.escape(existing_subject)
                    + r"\b",
                    re.IGNORECASE,
                )
                is_explicit_continuation = bool(
                    subject_continuation_re.search(query_lower)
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
            "agent_response": "",
            "user_query": user_query,
            "image_path": image_path,
            "processed_image_payload": processed_image_payload,
            "query_intent": query_intent,
            "process_image": True,
            "routing_trace": [
                f"dialogue_mgr: scope=MULTIMODAL | state=multimodal_triage | retrieval={has_clinical_intent} | subject={active_subject}"
            ],
            "active_skill": None,
            "suggested_subject": None,
            "pending_query": None,
            "pending_scope": None,
            "ambiguous_subject": False,
        }

    # =============================================================
    # STEP 1.3 — SUBJECT CLARIFICATION FOLLOW-UP RESOLUTION
    # =============================================================
    suggested_subject = (state.get("suggested_subject") or "").strip() or None
    pending_query = (state.get("pending_query") or "").strip() or None
    pending_scope = (state.get("pending_scope") or "").strip() or None

    clarification = resolve_clarification_turn(
        user_query=user_query,
        followup_pending=followup_pending_in,
        suggested_subject=suggested_subject,
        pending_query=pending_query,
        pending_scope=pending_scope,
        existing_subject=existing_subject,
        previous_state=previous_state,
    )

    if clarification.outcome == "affirmed_subject":
        confirmed_scope = clarification.confirmed_scope or "MEDICAL"
        return {
            "is_safe": True,
            "dialog_state": "clinical",
            "scope": confirmed_scope,
            "scope_source": "USER_CLARIFICATION_CONFIRMED",
            "decision": "HIGH_CONFIDENCE",
            "requires_retrieval": True,
            "clinical_subject": clarification.clinical_subject,
            "suggested_subject": None,
            "pending_query": None,
            "pending_scope": None,
            "ambiguous_subject": False,
            "followup_pending": False,
            "is_affirmation_response": False,
            "agent_response": "",
            "user_query": clarification.user_query,
            "image_path": None,
            "processed_image_payload": None,
            "query_intent": clarification.confirmed_intent,
            "process_image": False,
            "active_skill": None,
            "routing_trace": [
                f"dialogue_mgr -> confirmed_subject({clarification.clinical_subject}, scope={confirmed_scope}) -> classifier"
            ],
        }

    if clarification.outcome == "declined_subject":
        return {
            "is_safe": True,
            "dialog_state": "chat",
            "scope": "CASUAL",
            "scope_source": "USER_CLARIFICATION_DECLINED",
            "decision": "HIGH_CONFIDENCE",
            "risk_level": "LOW",
            "risk_metadata": {},
            "requires_retrieval": False,
            "clinical_subject": None,
            "suggested_subject": None,
            "pending_query": None,
            "pending_scope": None,
            "ambiguous_subject": False,
            "followup_pending": False,
            "is_affirmation_response": True,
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
            "routing_trace": ["dialogue_mgr -> declined_subject -> generator"],
        }

    user_query = clarification.user_query
    existing_subject = clarification.clinical_subject
    previous_state = clarification.previous_state
    followup_pending_in = clarification.followup_pending
    query_lower = user_query.lower().strip()

    # =============================================================
    # STEP 2 — SCOPE / TAXONOMY CLASSIFICATION
    # =============================================================
    prior_risk = str(state.get("risk_level") or "LOW").upper().strip()
    scope_result, affirmation_shortcut = classify_dialogue_scope(
        user_query=user_query,
        existing_subject=existing_subject,
        previous_state=previous_state,
        followup_pending=followup_pending_in,
        last_scope=last_scope,
        prior_risk=prior_risk,
    )

    scope = scope_result["scope"]
    scope_source = scope_result["scope_source"]
    scope_debug = scope_result

    def _clarification_response(source_tag: str) -> Dict[str, Any]:
        clarify_prompt = (
            "Could you specify which medication, symptom, or medical condition you are asking about?"
            if scope == "MEDICAL"
            else "Could you clarify what condition, food, or topic you are referring to?"
        )
        return {
            "is_safe": True,
            "dialog_state": "clinical",
            "scope": scope,
            "scope_source": source_tag,
            "decision": "CLARIFICATION_REQUIRED",
            "requires_retrieval": False,
            "clinical_subject": None,
            "followup_pending": True,
            "is_affirmation_response": True,
            "agent_response": clarify_prompt,
            "user_query": user_query,
            "image_path": None,
            "processed_image_payload": None,
            "query_intent": None,
            "process_image": False,
            "active_skill": None,
            "suggested_subject": None,
            "pending_query": user_query,
            "pending_scope": scope,
            "ambiguous_subject": False,
            "routing_trace": [f"dialogue_mgr -> clarify({source_tag})"],
        }

    # =============================================================
    # STEP 2.5 — STRUCTURAL RETRIEVAL / CLARIFICATION GUARD
    # =============================================================
    if scope_result.get("requires_clarification"):
        logger.info(
            "❓ Scope gate requires clarification (%s): '%s'",
            scope_source,
            user_query,
        )
        return _clarification_response(scope_source)

    # =============================================================
    # STEP 3 — CLINICAL SUBJECT MEMORY / EXTRACTION
    # =============================================================
    clinical_subject = resolve_clinical_subject(
        scope=scope,
        user_query=user_query,
        query_lower=query_lower,
        existing_subject=existing_subject,
        scope_result=scope_result,
    )

    # =============================================================
    # STEP 4 — RESOLVE QUERY INTENT ONCE (final scope + final subject)
    # =============================================================
    query_intent = resolve_query_intent(
        user_query=user_query,
        clinical_subject=clinical_subject,
        scope=scope,
    )
    effective_subject = clinical_subject or extract_standalone_topic(query_intent)
    if scope in {"MEDICAL", "NUTRITION"} and not effective_subject:
        logger.info(
            "❓ Clinical/nutrition turn lacks an identifiable subject -> requesting clarification: '%s'",
            user_query,
        )
        return _clarification_response("NO_SUBJECT_CLARIFY")

    has_retrieval_intent = bool(query_intent.intents) and bool(
        effective_subject or scope_result.get("has_identifiable_subject")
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

    output_state: Dict[str, Any] = {
        "is_safe": current_state != "blocked",
        "dialog_state": current_state,
        "scope": scope,
        "scope_source": scope_source,
        "decision": scope_debug.get("decision", "HIGH_CONFIDENCE"),
        "requires_retrieval": requires_retrieval,
        "clinical_subject": clinical_subject,
        "followup_pending": followup_pending_out,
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
        "pending_scope": None,
        "ambiguous_subject": False,
        "routing_trace": [
            f"dialogue_mgr: scope={scope} (source={scope_source}) | state={current_state} | retrieval={requires_retrieval} | subject={clinical_subject}"
        ],
    }

    # Clear prior clinical risk state when entering non-clinical chat or blocked states
    if current_state in {"chat", "blocked"}:
        output_state["risk_level"] = "LOW"
        output_state["risk_metadata"] = {}

    return output_state