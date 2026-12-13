# tests/unit/test_scope_classifier.py
import numpy as np
import pytest

from classifier.base import PrototypeClassifier
from classifier.scope_classifier import (
    SCOPE_PROTOTYPES,
    ScopeClassifier,
    classify_scope_with_gate,
    detect_followup,
    is_explicit_technical_query,
)


class StubEmbeddings:
    """
    Deterministic embedding stub matching the HuggingFaceEmbeddings interface
    (`embed_documents` and `embed_query`).
    """

    def __init__(self, dim: int = 16):
        self.dim = dim
        self.basis = {
            "MEDICAL": self._unit(0),
            "NUTRITION": self._unit(1),
            "CASUAL": self._unit(2),
            "OUT_OF_SCOPE": self._unit(3),
        }
        self.prototype_lookup = {
            text: scope
            for scope, examples in SCOPE_PROTOTYPES.items()
            for text in examples
        }

    def _unit(self, idx: int) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        v[idx] = 1.0
        return v

    def _vector_for(self, text: str) -> np.ndarray:
        if text in self.prototype_lookup:
            return self.basis[self.prototype_lookup[text]]

        t = text.lower()
        if "uncertain_vec" in t:
            return self._unit(12)  # Orthogonal to all 4 scope bases -> score 0.0
        if any(
            k in t
            for k in ("hello", "how are you", "thanks", "thank you", "good morning")
        ):
            return self.basis["CASUAL"]
        if any(
            k in t
            for k in ("quantum", "history", "capital of france", "algebra")
        ):
            return self.basis["OUT_OF_SCOPE"]
        if any(k in t for k in ("vitamin", "protein", "fiber", "nutrient")):
            return self.basis["NUTRITION"]

        return self.basis["MEDICAL"]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector_for(t).tolist() for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector_for(text).tolist()


@pytest.fixture
def scope_classifier() -> ScopeClassifier:
    return ScopeClassifier(embeddings=StubEmbeddings())


# ============================================================================
# 1. Initialization & Pure BGE Scoring (PrototypeClassifier / ScopeClassifier)
# ============================================================================


def test_scope_classifier_inherits_prototype_classifier(
    scope_classifier: ScopeClassifier,
):
    assert isinstance(scope_classifier, PrototypeClassifier)
    assert set(scope_classifier.prototype_embeddings.keys()) == {
        "MEDICAL",
        "NUTRITION",
        "CASUAL",
        "OUT_OF_SCOPE",
    }


def test_classify_scope_empty_query_returns_uncertain(
    scope_classifier: ScopeClassifier,
):
    res = scope_classifier.classify_scope("   ")
    assert res["best_scope"] is None
    assert res["best_score"] == 0.0
    assert res["scores"] == {}
    assert res["decision"] == "UNCERTAIN"


# ============================================================================
# 2. Parameterized Classification & Context Matrix
# ============================================================================


@pytest.mark.parametrize(
    "query,expected_scope,clinical_subject,previous_state,last_scope",
    [
        # Clear standalone semantic classifications
        ("What are the treatment options for psoriasis?", "MEDICAL", None, None, None),
        ("What should I eat for a healthy heart?", "NUTRITION", None, None, None),
        ("Hello, how are you?", "CASUAL", None, None, None),
        ("Explain quantum mechanics.", "OUT_OF_SCOPE", None, None, None),
        # Clinical anaphora + live context overrides
        ("What are the possible treatments for this?", "MEDICAL", "skin lesion", "multimodal_triage", None),
        ("What do you recommend for it?", "MEDICAL", "skin lesion", "clinical", None),
        ("How can I make it better?", "MEDICAL", "skin lesion", "clinical", None),
        ("What should I do?", "MEDICAL", "skin lesion", "clinical", None),
        # Nutrition anaphora + live NUTRITION context override
        ("How much of it should I get per day?", "NUTRITION", "vitamin d", "clinical", "NUTRITION"),
        # Explicit technical & non-clinical overrides beating clinical context
        ("Write Python code to analyze hives.", "OUT_OF_SCOPE", None, None, None),
        ("Generate HTML for this diagnosis.", "OUT_OF_SCOPE", "skin lesion", "clinical", None),
        ("Tell me a joke about doctors.", "OUT_OF_SCOPE", "skin lesion", "clinical", None),
    ],
)
def test_scope_classification_matrix(
    scope_classifier: ScopeClassifier,
    query: str,
    expected_scope: str,
    clinical_subject: str | None,
    previous_state: str | None,
    last_scope: str | None,
):
    result = classify_scope_with_gate(
        scope_classifier,
        query,
        clinical_subject=clinical_subject,
        previous_state=previous_state,
        last_scope=last_scope,
    )
    assert result["scope"] == expected_scope


# ============================================================================
# 3. Mechanism-Specific Unit Tests
# ============================================================================


def test_clear_medical_query_uses_bge(scope_classifier: ScopeClassifier):
    result = classify_scope_with_gate(
        scope_classifier,
        "What are the treatment options for psoriasis?",
        clinical_subject=None,
    )

    assert result["scope"] == "MEDICAL"
    assert result["scope_source"] == "BGE"
    assert result["decision"] == "HIGH_CONFIDENCE"
    assert result["requires_clarification"] is False


def test_anaphoric_followup_requires_live_state_or_pending_flag(
    scope_classifier: ScopeClassifier,
):
    # Live state ("clinical" or "multimodal_triage") activates subject continuity
    live_res = classify_scope_with_gate(
        scope_classifier,
        "What do you recommend for it?",
        clinical_subject="skin lesion",
        previous_state="clinical",
    )
    assert live_res["scope"] == "MEDICAL"
    assert live_res["scope_source"] == "ANAPHORA_CONTEXT_OVERRIDE"
    assert live_res["subject_is_live"] is True
    assert live_res["is_followup"] is True
    assert live_res["requires_clarification"] is False

    # Stale subject from a non-live state ("chat" or None) must NOT inherit context
    stale_res = classify_scope_with_gate(
        scope_classifier,
        "What do you recommend for it?",
        clinical_subject="skin lesion",
        previous_state="chat",
    )
    assert stale_res["subject_is_live"] is False
    assert stale_res["is_followup"] is False
    assert stale_res["requires_clarification"] is True

    # followup_pending=True keeps the subject live even without previous_state
    pending_res = classify_scope_with_gate(
        scope_classifier,
        "Yes, what are the treatments for it?",
        clinical_subject="urticaria",
        followup_pending=True,
    )
    assert pending_res["subject_is_live"] is True
    assert pending_res["is_followup"] is True


def test_new_subject_in_query_resets_followup_continuity(
    scope_classifier: ScopeClassifier,
):
    result = classify_scope_with_gate(
        scope_classifier,
        "What are the symptoms of asthma?",
        clinical_subject="eczema",
        previous_state="clinical",
    )
    assert result["scope"] == "MEDICAL"
    assert result["scope_source"] == "BGE"
    assert result["is_followup"] is False
    assert result["mentions_active_subject"] is False


def test_acute_reaction_overrides_dietary_keyword_framing(
    scope_classifier: ScopeClassifier,
):
    result = classify_scope_with_gate(
        scope_classifier,
        "I broke out in hives after eating shrimp.",
    )
    assert result["scope"] == "MEDICAL"
    assert result["scope_source"] == "BGE"


def test_technical_and_non_clinical_overrides(scope_classifier: ScopeClassifier):
    tech_res = classify_scope_with_gate(
        scope_classifier,
        "Generate HTML for this diagnosis.",
        clinical_subject="skin lesion",
        previous_state="clinical",
    )
    assert tech_res["scope"] == "OUT_OF_SCOPE"
    assert tech_res["scope_source"] == "TECHNICAL_INTENT_OVERRIDE"
    assert tech_res["requires_clarification"] is False

    task_res = classify_scope_with_gate(
        scope_classifier,
        "Write a cover letter for a hospital job.",
    )
    assert task_res["scope"] == "OUT_OF_SCOPE"
    assert task_res["scope_source"] == "NON_CLINICAL_TASK_OVERRIDE"
    assert task_res["requires_clarification"] is False


def test_clarification_boundary_allows_out_of_kb_diseases_but_blocks_unanchored_queries(
    scope_classifier: ScopeClassifier,
):
    # Explicit out-of-KB condition has concrete topic tokens -> proceed to retrieval/clarifier
    out_of_kb = classify_scope_with_gate(scope_classifier, "What is Fabry disease?")
    assert out_of_kb["scope"] == "MEDICAL"
    assert out_of_kb["requires_clarification"] is False

    # Standalone elliptical / anaphoric query with no live subject -> require clarification
    elliptical = classify_scope_with_gate(scope_classifier, "Treatments?")
    assert elliptical["scope"] == "MEDICAL"
    assert elliptical["requires_clarification"] is True


def test_is_explicit_technical_query_helper():
    assert is_explicit_technical_query("Write a python script to parse labs.") is True
    assert is_explicit_technical_query("What causes high blood pressure?") is False


def test_detect_followup_helper():
    assert (
        detect_followup(
            "What about side effects?",
            has_active_context=True,
            bge_scope="MEDICAL",
            confident=True,
        )
        is True
    )
    assert (
        detect_followup(
            "What about side effects?",
            has_active_context=False,
            bge_scope="MEDICAL",
            confident=True,
        )
        is False
    )


# ============================================================================
# 4. Explicit Regression Lock Tests
# ============================================================================


def test_treatment_followup_after_image_analysis(scope_classifier: ScopeClassifier):
    """
    Prevents regression where valid clinical follow-up after multimodal vision analysis
    gets misrouted or blocked.
    """
    result = classify_scope_with_gate(
        scope_classifier,
        "What are the possible treatments for this?",
        clinical_subject="skin lesion",
        previous_state="multimodal_triage",
    )

    assert result["scope"] == "MEDICAL"
    assert result["decision"] in ["HIGH_CONFIDENCE", "CONTEXT_RESOLVED"]
    assert result["is_followup"] is True
    assert result["requires_clarification"] is False