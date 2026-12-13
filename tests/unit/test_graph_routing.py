# tests/unit/test_graph_routing.py
import pytest

from agent.graph import (
    build_graph,
    dialogue_fsm_switchboard,
    knowledge_base_router,
    post_classification_router,
    post_visual_extraction_router,
    should_run_web_search,
    web_search_validation_router,
)


# =======================================================================
# 1. Compiled Graph Topology Smoke Check
# =======================================================================


def test_compiled_graph_registers_all_expected_nodes():
    compiled_app = build_graph()
    expected_nodes = {
        "__start__",
        "dialogue_manager",
        "multimodal_processor",
        "classifier",
        "visual_subject_extractor",
        "retriever",
        "web_search_tool",
        "safe_refusal_node",
        "generator",
    }
    assert expected_nodes.issubset(set(compiled_app.nodes.keys()))


# =======================================================================
# 2. Dialogue FSM Switchboard
# =======================================================================


@pytest.mark.parametrize(
    "dialog_state,expected_route",
    [
        ("blocked", "blocked_refusal"),
        ("chat", "generator"),
        ("multimodal_triage", "multimodal_processor"),
        ("clinical", "classifier"),
        ("  CLINICAL  ", "classifier"),
        ("unrecognized_state", "generator"),
    ],
)
def test_dialogue_fsm_switchboard_routes_all_states(dialog_state, expected_route):
    assert dialogue_fsm_switchboard({"dialog_state": dialog_state}) == expected_route


def test_dialogue_fsm_switchboard_defaults_missing_state_to_generator():
    assert dialogue_fsm_switchboard({}) == "generator"


# =======================================================================
# 3. Post-Classification & Post-Visual Routing
# =======================================================================


def test_post_classification_router_prioritizes_multimodal_over_text_retrieval():
    assert (
        post_classification_router(
            {"dialog_state": "multimodal_triage", "requires_retrieval": True}
        )
        == "visual_subject_extractor"
    )
    assert (
        post_classification_router(
            {
                "dialog_state": "clinical",
                "processed_image_payload": "base64data",
                "requires_retrieval": False,
            }
        )
        == "visual_subject_extractor"
    )


def test_post_classification_router_text_turns():
    assert (
        post_classification_router({"dialog_state": "clinical", "requires_retrieval": True})
        == "retriever"
    )
    assert (
        post_classification_router({"dialog_state": "clinical", "requires_retrieval": False})
        == "generator"
    )


@pytest.mark.parametrize(
    "image_status,requires_retrieval,expected_route",
    [
        ("non_medical", True, "safe_refusal_node"),
        ("non_medical", False, "safe_refusal_node"),
        ("medical", False, "generator"),
        ("medical", True, "retriever"),
    ],
)
def test_post_visual_extraction_router_matrix(
    image_status, requires_retrieval, expected_route
):
    state = {
        "image_validation_status": image_status,
        "requires_retrieval": requires_retrieval,
    }
    assert post_visual_extraction_router(state) == expected_route


# =======================================================================
# 4. should_run_web_search Predicate
# =======================================================================


@pytest.mark.parametrize(
    "is_online,requires_retrieval,context,evidence_status,evidence_reason,expected",
    [
        # Empty local context when online & retrieval required -> search web
        (True, True, [], "INSUFFICIENT", "no_candidates", True),
        # Unverified local subject match when online -> search web for stronger verification
        (True, True, ["partial chunk"], "PARTIAL", "subject_unverified", True),
        # Trusted local context (SUFFICIENT or verified-subject PARTIAL) -> skip web search
        (True, True, ["chunk 1"], "SUFFICIENT", "ok", False),
        (True, True, ["chunk 1"], "PARTIAL", "no_evidence_for:treatment", False),
        # Offline or retrieval not required -> never search web
        (False, True, [], "INSUFFICIENT", "no_candidates", False),
        (False, True, ["partial chunk"], "PARTIAL", "subject_unverified", False),
        (True, False, [], "INSUFFICIENT", "no_candidates", False),
    ],
)
def test_should_run_web_search_matrix(
    is_online, requires_retrieval, context, evidence_status, evidence_reason, expected
):
    state = {
        "is_online": is_online,
        "requires_retrieval": requires_retrieval,
        "retrieved_context": context,
        "evidence_status": evidence_status,
        "evidence_reason": evidence_reason,
    }
    assert should_run_web_search(state) is expected


# =======================================================================
# 5. Knowledge Base Router (Evidence Status x Chunks x Online x Modality)
# =======================================================================


@pytest.mark.parametrize(
    "evidence_status,evidence_reason,context,is_online,risk_level,dialog_state,expected_route",
    [
        # 1. Trusted local context -> generate directly (online or offline)
        ("SUFFICIENT", "ok", ["chunk 1"], True, "LOW", "clinical", "generator"),
        ("SUFFICIENT", "ok", ["chunk 1"], False, "LOW", "clinical", "generator"),
        ("PARTIAL", "no_evidence_for:treatment", ["chunk 1"], True, "LOW", "clinical", "generator"),
        ("PARTIAL", "no_evidence_for:treatment", ["chunk 1"], False, "LOW", "clinical", "generator"),
        # 2. Unverified local subject match -> try web search when online; retain with gap note when offline
        ("PARTIAL", "subject_unverified", ["partial chunk"], True, "LOW", "clinical", "web_search_tool"),
        ("PARTIAL", "subject_unverified", ["partial chunk"], False, "LOW", "clinical", "generator"),
        # 3. 0 chunks (online) -> web fallback across all non-blocked modes
        ("PARTIAL", "no_evidence_for:treatment", [], True, "LOW", "clinical", "web_search_tool"),
        ("INSUFFICIENT", "subject_mismatch", [], True, "LOW", "clinical", "web_search_tool"),
        ("INSUFFICIENT", "subject_mismatch", [], True, "MEDIUM", "multimodal_triage", "web_search_tool"),
        ("INSUFFICIENT", "subject_mismatch", [], True, "EMERGENCY", "clinical", "web_search_tool"),
        # 4. 0 chunks (offline) -> multimodal degrades gracefully to Stage 2 VLM triage
        ("INSUFFICIENT", "subject_mismatch", [], False, "MEDIUM", "multimodal_triage", "generator"),
        # 5. 0 chunks (offline) -> emergency falls back to emergency-safe generator
        ("INSUFFICIENT", "subject_mismatch", [], False, "EMERGENCY", "clinical", "generator"),
        # 6. 0 chunks (offline) -> standard clinical query enforces safe refusal
        ("PARTIAL", "no_evidence_for:treatment", [], False, "LOW", "clinical", "safe_refusal_node"),
        ("INSUFFICIENT", "subject_mismatch", [], False, "LOW", "clinical", "safe_refusal_node"),
    ],
)
def test_knowledge_base_router_decision_table(
    evidence_status,
    evidence_reason,
    context,
    is_online,
    risk_level,
    dialog_state,
    expected_route,
):
    state = {
        "requires_retrieval": True,
        "evidence_status": evidence_status,
        "evidence_reason": evidence_reason,
        "retrieved_context": context,
        "is_online": is_online,
        "risk_level": risk_level,
        "dialog_state": dialog_state,
    }
    assert knowledge_base_router(state) == expected_route


def test_knowledge_base_router_is_pure_and_does_not_mutate_input_state():
    state = {
        "requires_retrieval": True,
        "retrieved_context": [],
        "is_online": True,
        "routing_trace": ["dialogue_mgr -> clinical"],
    }
    route = knowledge_base_router(state)
    assert route == "web_search_tool"
    assert state["routing_trace"] == ["dialogue_mgr -> clinical"]


# =======================================================================
# 6. Web Search Validation Router (Post-Web Gate & Loop Prevention)
# =======================================================================


@pytest.mark.parametrize(
    "evidence_status,context,risk_level,dialog_state,expected_route",
    [
        ("SUFFICIENT", ["verified web chunk"], "LOW", "clinical", "generator"),
        ("PARTIAL", ["partial web chunk"], "LOW", "clinical", "generator"),
        # Multimodal web miss -> graceful fallback to Stage 2 VLM visual inspection
        ("INSUFFICIENT", [], "MEDIUM", "multimodal_triage", "generator"),
        # Emergency web miss -> emergency-safe generator fallback
        ("INSUFFICIENT", [], "EMERGENCY", "clinical", "generator"),
        # Standard clinical web miss -> terminate at safe refusal (never loop back)
        ("PARTIAL", [], "LOW", "clinical", "safe_refusal_node"),
        ("INSUFFICIENT", [], "LOW", "clinical", "safe_refusal_node"),
    ],
)
def test_web_search_validation_router(
    evidence_status, context, risk_level, dialog_state, expected_route
):
    state = {
        "evidence_status": evidence_status,
        "retrieved_context": context,
        "risk_level": risk_level,
        "dialog_state": dialog_state,
    }
    route = web_search_validation_router(state)
    assert route == expected_route
    assert route not in {"retriever", "web_search_tool"}