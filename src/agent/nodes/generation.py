# src/agent/nodes/generation.py
"""
Terminal response generation nodes: safe refusal / clarification responses
and Ollama LLM clinical synthesis with output guardrails.
"""

import time
from typing import Any, Dict, List, Optional, Sequence

import requests

from agent.nodes._shared import get_guardrails, get_vector_store, logger
from agent.skills_loader import load_skill
from agent.state import AgentState
from config.settings import (
    MAX_CONTEXT_CHARS,
    MEDICAL_SUBJECT_PATTERNS,
    MODEL_ID,
    NON_TOPIC_WORDS,
    OLLAMA_CHAT_URL,
    OLLAMA_DEFAULT_MAX_TOKENS,
    OLLAMA_EXTENDED_MAX_TOKENS,
    OLLAMA_GENERATION_TIMEOUT,
    OLLAMA_NUM_CTX,
)
from rag.evidence_validator import PARTIAL, build_evidence_note
from safety.guardrails import Guardrails
from tools.subject_clarifier import get_known_kb_conditions
from tools.text_utils import GENERIC_CLINICAL_TERMS


def _format_bounded_context(
    chunks: Sequence[Any],
    max_chars: int = MAX_CONTEXT_CHARS,
) -> str:
    """Format retrieved context chunks within a hard character budget to protect system prompt tokens."""
    blocks: List[str] = []
    used = 0
    for chunk in chunks:
        text = (
            chunk.page_content
            if hasattr(chunk, "page_content")
            else str(chunk)
        ).strip()
        if not text:
            continue
        remaining = max_chars - used
        if remaining <= 120:
            break
        if len(text) > remaining:
            text = text[: remaining - 3].rstrip() + "..."
        blocks.append(text)
        used += len(text) + 2
    return "\n\n".join(blocks)


def _extract_validated_vlm_subject(generated_text: str) -> Optional[str]:
    """
    Extract a clinical subject from multimodal VLM output only when it matches
    a single, non-generic condition known in the local KB.
    """
    kb_conditions = set(get_known_kb_conditions(get_vector_store()))
    if not kb_conditions:
        return None

    hits: set[str] = set()
    for pattern in MEDICAL_SUBJECT_PATTERNS:
        for match in pattern.finditer(generated_text):
            candidate = match.group(1).strip().lower()
            if (
                candidate in GENERIC_CLINICAL_TERMS
                or candidate in NON_TOPIC_WORDS
                or len(candidate) < 4
            ):
                continue
            if candidate in kb_conditions:
                hits.add(candidate)

    return next(iter(hits)) if len(hits) == 1 else None


def safe_refusal_node(state: AgentState) -> Dict[str, Any]:
    """
    Generates tailored, safe refusal responses depending on whether
    a request was blocked by safety guardrails or simply missing KB context.
    """
    # Preserve pre-generated refusal/crisis text from Guardrails
    existing_response = state.get("agent_response")
    if existing_response:
        return {
            "agent_response": existing_response,
            "context_sources": ["System Safety Guardrail"],
        }

    query = state.get("user_query", "")
    is_safe = state.get("is_safe", True)
    risk_level = str(state.get("risk_level") or "LOW").upper()
    is_online = bool(state.get("is_online", False))
    suggested_subject = state.get("suggested_subject")
    ambiguous_subject = bool(state.get("ambiguous_subject", False))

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
            "agent_response": refusal_text + Guardrails.DISCLAIMER,
            "context_sources": ["System Subject Clarification Guard"],
            "clinical_subject": None,
            "followup_pending": True,
            "suggested_subject": suggested_subject,
            "pending_query": state.get("pending_query") or query,
            "pending_scope": state.get("pending_scope") or state.get("scope"),
            "ambiguous_subject": False,
            "routing_trace": [f"safe_refusal -> suggest({suggested_subject})"],
        }

    # Case 3: Multiple close condition matches -> ask user to clarify without guessing
    elif ambiguous_subject:
        refusal_text = (
            f"I could not find an exact clinical match for '{query}', and multiple conditions "
            "resemble your term. Please clarify the exact condition name you would like me to look up."
        )
        return {
            "agent_response": refusal_text + Guardrails.DISCLAIMER,
            "context_sources": ["System Subject Clarification Guard"],
            "clinical_subject": None,
            "followup_pending": False,
            "suggested_subject": None,
            "pending_query": None,
            "pending_scope": None,
            "ambiguous_subject": True,
            "routing_trace": ["safe_refusal -> ambiguous_subject"],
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
        "agent_response": refusal_text + Guardrails.DISCLAIMER,
        "context_sources": [source_label],
        "followup_pending": False,
        "suggested_subject": None,
        "pending_query": None,
        "pending_scope": None,
        "ambiguous_subject": False,
    }


def run_qwen_generation(state: AgentState) -> Dict[str, Any]:
    """
    Node 7: Runs MediQwen local LLM generation via Ollama /api/chat.

    Dynamically selects focused behavioral skills based on the
    authoritative dialogue state and retrieval state.
    """
    logger.info("=== [Node: MediQwen Response Generation] ===")

    guardrails = get_guardrails()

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
            build_evidence_note(PARTIAL, state.get("evidence_reason") or "")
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

    # 6. Format Retrieved Evidence (bounded to protect system prompt tokens)
    context_str = ""
    if retrieved_context:
        formatted_docs = _format_bounded_context(retrieved_context)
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
    max_tokens = (
        OLLAMA_EXTENDED_MAX_TOKENS
        if (dialog_state == "multimodal_triage" or risk_tier == "EMERGENCY")
        else OLLAMA_DEFAULT_MAX_TOKENS
    )

    payload = {
        "model": MODEL_ID,
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_query},
        ],
        "think": False,
        "options": {
            "temperature": 0.2,
            "num_ctx": OLLAMA_NUM_CTX,
            "num_predict": max_tokens,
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
            OLLAMA_CHAT_URL,
            json=payload,
            timeout=OLLAMA_GENERATION_TIMEOUT,
        )

        response.raise_for_status()
        response_data = response.json()

        message = response_data.get("message", {})
        generated_text = message.get("content", "").strip()

        generation_latency_ms = (
            time.perf_counter() - generation_start
        ) * 1000.0

        prompt_tokens = response_data.get("prompt_eval_count")
        if isinstance(prompt_tokens, int):
            warn_threshold = int(OLLAMA_NUM_CTX * 0.85)
            if prompt_tokens >= warn_threshold:
                logger.warning(
                    "⚠️ Ollama prompt_eval_count=%d/%d is near or at OLLAMA_NUM_CTX; system prompt truncation risk",
                    prompt_tokens,
                    OLLAMA_NUM_CTX,
                )
            else:
                logger.info(
                    "📏 Ollama prompt_eval_count=%d/%d",
                    prompt_tokens,
                    OLLAMA_NUM_CTX,
                )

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
        # Multimodal Subject Extraction (KB-verified & unambiguous only)
        # ---------------------------------------------------------
        extracted_subject = clinical_subject

        if dialog_state == "multimodal_triage" and not extracted_subject:
            matched_subject = _extract_validated_vlm_subject(generated_text)
            if matched_subject:
                extracted_subject = matched_subject
                logger.info(
                    "🏷️ Extracted KB-verified clinical subject: %s",
                    extracted_subject,
                )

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
            "active_skill": active_skill,
        }