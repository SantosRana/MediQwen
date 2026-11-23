# tests/unit/test_graph_routing.py
import pytest

from agent.graph import (
    app,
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
    assert expected_nodes.issubset(set(app.nodes.keys()))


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


def test_post_visual_extraction_router_short_circuits_non_medical_images():
    assert (
        post_visual_extraction_router(
            {"image_validation_status": "non_medical", "requires_retrieval": True}
        )
        == "generator"
    )
    assert (
        post_visual_extraction_router(
            {"image_validation_status": "medical", "requires_retrieval": False}
        )
        == "generator"
    )
    assert (
        post_visual_extraction_router(
            {"image_validation_status": "medical", "requires_retrieval": True}
        )
        == "retriever"
    )


# =======================================================================
# 4. should_run_web_search Predicate
# =======================================================================


@pytest.mark.parametrize(
    "is_online,requires_retrieval,context,expected",
    [
        (True, True, [], True),
        (False, True, [], False),
        (True, False, [], False),
        (True, True, ["chunk 1"], False),
    ],
)
def test_should_run_web_search_matrix(is_online, requires_retrieval, context, expected):
    state = {
        "is_online": is_online,
        "requires_retrieval": requires_retrieval,
        "retrieved_context": context,
    }
    assert should_run_web_search(state) is expected


# =======================================================================
# 5. Knowledge Base Router (Evidence Status x Retained Chunks x Online)
# =======================================================================


def test_knowledge_base_router_skips_retrieval_when_not_required():
    state = {
        "requires_retrieval": False,
        "retrieved_context": [],
        "is_online": True,
    }
    assert knowledge_base_router(state) == "generator"


@pytest.mark.parametrize(
    "evidence_status,context,is_online,risk_level,expected_route",
    [
        # SUFFICIENT with >0 chunks -> generate
        ("SUFFICIENT", ["chunk 1"], True, "LOW", "generator"),
        ("SUFFICIENT", ["chunk 1"], False, "LOW", "generator"),
        # PARTIAL with >0 chunks -> generate with limitations
        ("PARTIAL", ["chunk 1"], True, "LOW", "generator"),
        ("PARTIAL", ["chunk 1"], False, "LOW", "generator"),
        # PARTIAL with 0 chunks (explicit intent missed headers) -> web fallback if online
        ("PARTIAL", [], True, "LOW", "web_search_tool"),
        ("PARTIAL", [], False, "LOW", "safe_refusal_node"),
        # INSUFFICIENT with 0 chunks -> web fallback if online, abstain if offline
        ("INSUFFICIENT", [], True, "LOW", "web_search_tool"),
        ("INSUFFICIENT", [], False, "LOW", "safe_refusal_node"),
        # EMERGENCY with 0 chunks -> try web if online, emergency generator fallback if offline
        ("INSUFFICIENT", [], True, "EMERGENCY", "web_search_tool"),
        ("INSUFFICIENT", [], False, "EMERGENCY", "generator"),
    ],
)
def test_knowledge_base_router_decision_table(
    evidence_status, context, is_online, risk_level, expected_route
):
    state = {
        "requires_retrieval": True,
        "evidence_status": evidence_status,
        "retrieved_context": context,
        "is_online": is_online,
        "risk_level": risk_level,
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
    "evidence_status,context,risk_level,expected_route",
    [
        ("SUFFICIENT", ["verified web chunk"], "LOW", "generator"),
        ("PARTIAL", ["partial web chunk"], "LOW", "generator"),
        # 0 chunks after web validation must terminate (never loop back to retriever/web)
        ("PARTIAL", [], "LOW", "safe_refusal_node"),
        ("INSUFFICIENT", [], "LOW", "safe_refusal_node"),
        ("INSUFFICIENT", [], "EMERGENCY", "generator"),
    ],
)
def test_web_search_validation_router(
    evidence_status, context, risk_level, expected_route
):
    state = {
        "evidence_status": evidence_status,
        "retrieved_context": context,
        "risk_level": risk_level,
    }
    route = web_search_validation_router(state)
    assert route == expected_route
    assert route not in {"retriever", "web_search_tool"}