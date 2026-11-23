# tests/unit/test_typo_clarification.py
from dataclasses import dataclass, field

from agent.nodes import run_dialogue_manager, safe_refusal_node
from tools.intent_resolver import resolve_query_intent
from tools.subject_clarifier import (
    classify_clarification_reply,
    harvest_subject_suggestion,
)


@dataclass
class FakeDoc:
    page_content: str
    metadata: dict = field(default_factory=dict)


def test_misspelled_diabates_harvests_diabetes_and_asks_clarification():
    intent = resolve_query_intent("What is the treatment for diabates?")
    rejected_docs = [
        FakeDoc(
            page_content="Treatment for diabetes includes lifestyle changes and medication.",
            metadata={"condition": "diabetes", "title": "Diabetes", "section_header": "Treatment"},
        )
    ]

    suggested, is_ambiguous = harvest_subject_suggestion(intent, rejected_docs)
    assert suggested == "diabetes"
    assert is_ambiguous is False

    refusal = safe_refusal_node(
        {
            "user_query": "What is the treatment for diabates?",
            "is_safe": True,
            "is_online": True,
            "clinical_subject": "diabates",
            "suggested_subject": suggested,
            "pending_query": "What is the treatment for diabates?",
            "ambiguous_subject": is_ambiguous,
        }
    )
    assert "Did you mean **diabetes**?" in refusal["agent_response"]
    assert refusal["followup_pending"] is True
    assert refusal["suggested_subject"] == "diabetes"
    assert refusal["clinical_subject"] is None


def test_user_says_yes_promotes_diabetes_and_preserves_original_intent():
    assert classify_clarification_reply("Yes, please!") == "affirmed"
    out = run_dialogue_manager(
        {
            "user_query": "yes",
            "is_online": True,
            "dialog_state": "clinical",
            "clinical_subject": None,
            "suggested_subject": "diabetes",
            "pending_query": "What is the treatment for diabates?",
            "followup_pending": True,
            "routing_trace": [],
        }
    )
    assert out["dialog_state"] == "clinical"
    assert out["requires_retrieval"] is True
    assert out["clinical_subject"] == "diabetes"
    assert out["suggested_subject"] is None
    assert out["followup_pending"] is False

    restored_intent = resolve_query_intent(
        out["user_query"], clinical_subject=out["clinical_subject"]
    )
    assert restored_intent.subject == "diabetes"
    assert restored_intent.intents == ("treatment",)


def test_user_says_no_declines_suggestion_without_retrieving_under_diabetes():
    assert classify_clarification_reply("No thanks") == "declined"
    out = run_dialogue_manager(
        {
            "user_query": "no",
            "is_online": True,
            "dialog_state": "clinical",
            "clinical_subject": None,
            "suggested_subject": "diabetes",
            "pending_query": "What is the treatment for diabates?",
            "followup_pending": True,
            "routing_trace": [],
        }
    )
    assert out["clinical_subject"] is None
    assert out["suggested_subject"] is None
    assert out["followup_pending"] is False
    assert out["requires_retrieval"] is False
    assert out["is_affirmation_response"] is True
    assert "will not search under that condition" in out["agent_response"]
    
def test_ambiguous_candidates_ask_user_to_clarify_without_suggesting_one():
    intent = resolve_query_intent("What is the treatment for hypetension?")
    rejected_docs = [
        FakeDoc("Hypertension overview.", {"condition": "hypertension", "title": "Hypertension"}),
        FakeDoc("Hypotension overview.", {"condition": "hypotension", "title": "Hypotension"}),
    ]

    suggested, is_ambiguous = harvest_subject_suggestion(intent, rejected_docs)
    assert suggested is None
    assert is_ambiguous is True

    refusal = safe_refusal_node(
        {
            "user_query": "What is the treatment for hypetension?",
            "is_safe": True,
            "is_online": True,
            "suggested_subject": suggested,
            "ambiguous_subject": is_ambiguous,
        }
    )
    assert refusal["followup_pending"] is False
    assert refusal["suggested_subject"] is None
    assert "hypertension" not in refusal["agent_response"].lower()
    assert "hypotension" not in refusal["agent_response"].lower()
    assert "clarify the exact condition name" in refusal["agent_response"].lower()


def test_no_candidate_retains_existing_insufficient_evidence_behavior():
    intent = resolve_query_intent("What is the treatment for xyzqwerty?")
    rejected_docs = [
        FakeDoc("Gout overview.", {"condition": "gout", "title": "Gout"}),
    ]

    suggested, is_ambiguous = harvest_subject_suggestion(intent, rejected_docs)
    assert suggested is None
    assert is_ambiguous is False

    refusal = safe_refusal_node(
        {
            "user_query": "What is the treatment for xyzqwerty?",
            "is_safe": True,
            "is_online": True,
            "suggested_subject": suggested,
            "ambiguous_subject": is_ambiguous,
        }
    )
    assert refusal["followup_pending"] is False
    assert "could not retrieve sufficient verified clinical documentation" in refusal["agent_response"].lower()