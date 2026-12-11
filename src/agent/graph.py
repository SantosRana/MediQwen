# src/agent/graph.py
"""
Production Orchestrator Graph for MediQwen.
Enforces non-linear, data-driven execution routing, strict validation gates,
and visual-first risk classification.
"""

import logging
from typing import Literal
from langgraph.graph import StateGraph, START, END
from agent.state import AgentState

logger = logging.getLogger("graph_orchestrator")


# =======================================================================
# 🌐 CONDITIONAL ROUTING FUNCTIONS
# =======================================================================

def dialogue_fsm_switchboard(
    state: AgentState,
) -> Literal["blocked_refusal", "generator", "multimodal_processor", "classifier"]:
    """
    Routes execution based on the Dialogue Manager FSM state.

    - BLOCKED -> Safe refusal
    - CHAT -> Generator (Bypasses classification & retrieval)
    - CLINICAL -> Risk classifier / Multimodal router
    - MULTIMODAL_TRIAGE -> Multimodal processor
    """
    active_state = state.get("dialog_state", "chat").lower().strip()

    if active_state == "blocked":
        logger.info("🛑 FSM Switchboard: [BLOCKED] -> Safe Refusal")
        return "blocked_refusal"

    if active_state == "chat":
        logger.info("💬 FSM Switchboard: [CHAT] -> Generator")
        return "generator"

    if active_state == "multimodal_triage":
        logger.info("📸 FSM Switchboard: [MULTIMODAL] -> Pre-processing Image Before Classification")
        return "multimodal_processor"

    if active_state == "clinical":
        logger.info("🩺 FSM Switchboard: [CLINICAL] -> Risk Classifier")
        return "classifier"

    logger.warning(
        "⚠️ Unknown dialogue state [%s]. Defaulting to Generator.",
        active_state.upper(),
    )
    return "generator"


def post_classification_router(
    state: AgentState,
) -> Literal["visual_subject_extractor", "retriever", "generator"]:
    """
    Routes after the risk classifier.

    - Multimodal turn (Image present) -> Always run visual subject extractor first (Stage 1)
    - Text requiring retrieval -> retriever
    - Text casual conversation -> generator
    """
    dialog_state = state.get("dialog_state")
    requires_retrieval = state.get("requires_retrieval", False)
    has_image = bool(state.get("processed_image_payload"))

    if dialog_state == "multimodal_triage" or has_image:
        logger.info("📸 Multimodal turn detected -> Routing to Visual Subject Extractor (Stage 1)")
        return "visual_subject_extractor"

    if requires_retrieval:
        logger.info("🔎 Retrieval required -> Retriever")
        return "retriever"

    logger.info("💬 Retrieval not required -> Generator")
    return "generator"


def _local_context_trusted(state: AgentState) -> bool:
    """True when retrieved context exists and is not an unverified subject fallback."""
    return bool(state.get("retrieved_context")) and not (
        state.get("evidence_status") == "PARTIAL"
        and state.get("evidence_reason") == "subject_unverified"
    )


def should_run_web_search(state: AgentState) -> bool:
    """True when online, retrieval is required, and local retrieval yielded no trusted context."""
    return (
        bool(state.get("is_online", False))
        and bool(state.get("requires_retrieval", False))
        and not _local_context_trusted(state)
    )


def knowledge_base_router(
    state: AgentState,
) -> Literal["generator", "web_search_tool", "safe_refusal_node"]:
    """
    Evaluates retrieval outcomes after local vector search and enforces evidence grounding.
    Routes unverified local partial matches to web search when online, keeping them as fallback.
    Multimodal triage turns degrade gracefully to Stage 2 VLM inspection when retrieval misses.
    """
    context = state.get("retrieved_context", [])
    is_emergency = str(state.get("risk_level", "LOW")).upper() == "EMERGENCY"
    is_multimodal = state.get("dialog_state") == "multimodal_triage"

    # 1. Trusted Local Context Found: Proceed directly to grounded generation
    if _local_context_trusted(state):
        logger.info(
            "✅ Trusted RAG context located (%d chunks). Routing to generator.",
            len(context),
        )
        return "generator"

    # 2. Local miss or unverified subject match: try trusted web retrieval when online
    if should_run_web_search(state):
        logger.warning(
            "🌐 Local context missing or unverified | emergency=%s | trying web fallback",
            is_emergency,
        )
        return "web_search_tool"

    # 3. Offline rescue: retain unverified local partial context with its evidence gap note
    if context:
        logger.info(
            "ℹ️ Offline unverified partial context (%d chunks). Routing to generator with gap note.",
            len(context),
        )
        return "generator"

    # 4. Multimodal triage fallback: VLM inspects the uploaded medical image directly
    if is_multimodal:
        logger.info(
            "📸 Multimodal retrieval miss -> Routing to Stage 2 VLM visual triage."
        )
        return "generator"

    # 5. Offline emergency: no web fallback is possible. Route to emergency generator fallback.
    if is_emergency:
        logger.warning(
            "🚨 Emergency retrieval miss in offline mode. "
            "Routing to emergency-safe generation fallback."
        )
        return "generator"

    # 6. Offline non-emergency text miss: enforce safe refusal
    logger.warning("🛡️ Offline retrieval miss. Routing to safe refusal.")
    return "safe_refusal_node"


def web_search_validation_router(
    state: AgentState,
) -> Literal["generator", "safe_refusal_node"]:
    """Route after web retrieval validation while preserving multimodal and emergency handling."""
    context = state.get("retrieved_context", [])
    is_emergency = str(state.get("risk_level", "LOW")).upper() == "EMERGENCY"
    is_multimodal = state.get("dialog_state") == "multimodal_triage"

    if context:
        return "generator"

    if is_multimodal:
        logger.info(
            "📸 Multimodal web retrieval miss -> Routing to Stage 2 VLM visual triage."
        )
        return "generator"

    if is_emergency:
        logger.error(
            "🚨 Local and web retrieval failed for an emergency. "
            "Routing to emergency-safe generation fallback."
        )
        return "generator"

    logger.error("❌ Web retrieval returned no verified documents.")
    return "safe_refusal_node"


def post_visual_extraction_router(
    state: AgentState,
) -> Literal["safe_refusal_node", "retriever", "generator"]:
    """Route after visual subject extraction based on image validation and retrieval requirements."""
    if state.get("image_validation_status") == "non_medical":
        logger.info("🚫 Non-medical image detected -> Direct Safe Refusal")
        return "safe_refusal_node"

    if not state.get("requires_retrieval", False):
        logger.info("📸 Visual observation without retrieval -> Stage 2 Generator")
        return "generator"

    logger.info("🔎 Multimodal retrieval required -> Retriever")
    return "retriever"


# =======================================================================
# 🔗 GRAPH BUILDER
# =======================================================================

def build_graph():
    """
    Lazily imports node implementations (preventing model/DB initialization at import time),
    wires the MediQwen StateGraph, and returns the compiled application.
    """
    from agent.nodes import (
        run_dialogue_manager,
        run_risk_classification,
        run_multimodal_processing,
        run_vector_search,
        run_web_search_tool,
        safe_refusal_node,
        run_qwen_generation,
        run_visual_subject_extraction,
    )

    workflow = StateGraph(AgentState)

    workflow.add_node("dialogue_manager", run_dialogue_manager)
    workflow.add_node("multimodal_processor", run_multimodal_processing)
    workflow.add_node("classifier", run_risk_classification)
    workflow.add_node("retriever", run_vector_search)
    workflow.add_node("web_search_tool", run_web_search_tool)
    workflow.add_node("safe_refusal_node", safe_refusal_node)
    workflow.add_node("generator", run_qwen_generation)
    workflow.add_node("visual_subject_extractor", run_visual_subject_extraction)

    workflow.add_edge(START, "dialogue_manager")

    workflow.add_conditional_edges(
        "dialogue_manager",
        dialogue_fsm_switchboard,
        {
            "blocked_refusal": "safe_refusal_node",
            "generator": "generator",
            "multimodal_processor": "multimodal_processor",
            "classifier": "classifier",
        },
    )

    workflow.add_edge("multimodal_processor", "classifier")
    workflow.add_conditional_edges("classifier", post_classification_router)
    workflow.add_conditional_edges("visual_subject_extractor", post_visual_extraction_router)
    workflow.add_conditional_edges("retriever", knowledge_base_router)
    workflow.add_conditional_edges("web_search_tool", web_search_validation_router)

    workflow.add_edge("safe_refusal_node", END)
    workflow.add_edge("generator", END)

    return workflow.compile()