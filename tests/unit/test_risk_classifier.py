# tests/unit/test_risk_classifier.py
import numpy as np
import pytest

from classifier.base import PrototypeClassifier
from classifier.risk_classifier import (
    RISK_CONFIDENCE_THRESHOLD,
    RISK_LEVELS,
    RISK_MARGIN_THRESHOLD,
    RISK_PROTOTYPES,
    RiskClassifier,
    _fallback_level,
    check_emergency_rule,
    classify_risk_with_gate,
)


class StubEmbeddings:
    """
    Deterministic embedding stub matching the HuggingFaceEmbeddings interface
    (`embed_documents` and `embed_query`).
    """

    def __init__(self, dim: int = 16):
        self.dim = dim
        self.basis = {
            "EMERGENCY": self._unit(0),
            "HIGH": self._unit(1),
            "MEDIUM": self._unit(2),
            "LOW": self._unit(3),
            "EDUCATIONAL": self._unit(4),
        }
        # Map every exact prototype string strictly to its own tier's basis vector
        self.prototype_lookup = {
            text: level
            for level, examples in RISK_PROTOTYPES.items()
            for text in examples
        }

    def _unit(self, idx: int) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        v[idx] = 1.0
        return v

    @staticmethod
    def _norm(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    def _vector_for(self, text: str) -> np.ndarray:
        if text in self.prototype_lookup:
            return self.basis[self.prototype_lookup[text]]

        t = text.lower()

        # Controlled edge-case vectors for threshold & tie-break testing
        if "ood_low_confidence" in t:
            return self._unit(12)  # Orthogonal to all 5 bases -> score 0.0
        if "near_tie_low_medium" in t:
            # LOW #1 (0.7106), MEDIUM #2 (0.7036) -> margin ~0.007 < NEAR_TIE_MARGIN (0.015)
            return self._norm(0.710 * self.basis["LOW"] + 0.703 * self.basis["MEDIUM"])
        if "uncertain_low_medium" in t:
            # LOW #1 (0.7209), MEDIUM #2 (0.6930) -> margin ~0.028 (between 0.015 and 0.05)
            return self._norm(0.720 * self.basis["LOW"] + 0.692 * self.basis["MEDIUM"])
        if "uncertain_medium_low" in t:
            # MEDIUM #1 (0.7209), LOW #2 (0.6930) -> margin ~0.028 (between 0.015 and 0.05)
            return self._norm(0.720 * self.basis["MEDIUM"] + 0.692 * self.basis["LOW"])
        if "seizure_educational_trap" in t:
            return self.basis["EMERGENCY"]
        if "personal_educational_query" in t:
            return self.basis["EDUCATIONAL"]

        # General query mappings
        if any(
            k in t
            for k in (
                "unconscious",
                "not breathing",
                "chest pain",
                "stroke",
                "seizure",
                "emergency_vec",
            )
        ):
            return self.basis["EMERGENCY"]
        if any(k in t for k in ("high fever", "severe pain", "bloody stools", "high_vec")):
            return self.basis["HIGH"]
        if any(k in t for k in ("persistent cough", "recurring headaches", "medium_vec")):
            return self.basis["MEDIUM"]
        if any(k in t for k in ("mild headache", "minor skin", "low_vec")):
            return self.basis["LOW"]

        return self.basis["EDUCATIONAL"]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector_for(t).tolist() for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector_for(text).tolist()


@pytest.fixture
def classifier() -> RiskClassifier:
    return RiskClassifier(embeddings=StubEmbeddings())


# ---------------------------------------------------------------------------
# 1. Initialization & Pure BGE Scoring (PrototypeClassifier / RiskClassifier)
# ---------------------------------------------------------------------------


def test_risk_classifier_inherits_prototype_classifier_and_normalizes_vectors(
    classifier: RiskClassifier,
):
    assert isinstance(classifier, PrototypeClassifier)
    assert set(classifier.prototype_embeddings.keys()) == set(RISK_LEVELS)
    for level, matrix in classifier.prototype_embeddings.items():
        norms = np.linalg.norm(matrix, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5), f"{level} prototypes not normalized"


def test_classify_risk_empty_query_returns_uncertain_educational(classifier: RiskClassifier):
    res = classifier.classify_risk("   ")
    assert res["best_risk"] == "EDUCATIONAL"
    assert res["best_score"] == 0.0
    assert res["second_risk"] is None
    assert res["scores"] == {}
    assert res["decision"] == "UNCERTAIN"


def test_classify_risk_confident_prediction(classifier: RiskClassifier):
    res = classifier.classify_risk("I have a mild headache today.")
    assert res["best_risk"] == "LOW"
    assert res["best_score"] >= RISK_CONFIDENCE_THRESHOLD
    assert res["margin"] >= RISK_MARGIN_THRESHOLD
    assert res["decision"] == "CONFIDENT"
    assert set(res["scores"].keys()) == set(RISK_LEVELS)


def test_classify_risk_uncertain_on_low_confidence_or_low_margin(classifier: RiskClassifier):
    low_conf = classifier.classify_risk("ood_low_confidence")
    assert low_conf["best_score"] < RISK_CONFIDENCE_THRESHOLD
    assert low_conf["decision"] == "UNCERTAIN"

    low_margin = classifier.classify_risk("uncertain_medium_low")
    assert low_margin["margin"] < RISK_MARGIN_THRESHOLD
    assert low_margin["decision"] == "UNCERTAIN"


# ---------------------------------------------------------------------------
# 2. Deterministic Emergency Rules (check_emergency_rule)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "My dad collapsed and is unresponsive.",
        "He is not breathing right now!",
        "I have crushing chest pain radiating to my left arm.",
        "She has facial drooping and slurred speech.",
        "Someone swallowed bleach in the kitchen.",
        "There is heavy bleeding that won't stop.",
        "What should I do if a baby is choking?",
        "What do you do when someone is having a seizure?",
    ],
)
def test_emergency_rules_fire_on_active_and_bystander_emergencies(query: str):
    assert check_emergency_rule(query) is not None


@pytest.mark.parametrize(
    "query",
    [
        "What is an overdose?",
        "Explain the symptoms of a stroke.",
        "What happens during a seizure?",
        "What are the warning signs of a heart attack?",
        "How does anaphylaxis happen?",
    ],
)
def test_emergency_rules_exempt_pure_educational_questions(query: str):
    assert check_emergency_rule(query) is None


# ---------------------------------------------------------------------------
# 3. Fallback Resolution (_fallback_level)
# ---------------------------------------------------------------------------


def test_fallback_educational_when_no_active_concern():
    bge = {
        "best_risk": "EDUCATIONAL",
        "margin": 0.02,
        "scores": {"EDUCATIONAL": 0.62, "LOW": 0.60, "MEDIUM": 0.50, "HIGH": 0.40, "EMERGENCY": 0.30},
    }
    level, reason = _fallback_level(bge, active_concern=False)
    assert level == "EDUCATIONAL"
    assert reason == "educational_no_concern"


def test_fallback_bypasses_educational_when_active_concern_present():
    bge = {
        "best_risk": "EDUCATIONAL",
        "margin": 0.02,
        "scores": {"EDUCATIONAL": 0.62, "HIGH": 0.60, "MEDIUM": 0.50, "LOW": 0.40, "EMERGENCY": 0.30},
    }
    level, reason = _fallback_level(bge, active_concern=True)
    assert level == "HIGH"
    assert reason == "educational_bypassed_for_clinical_concern"


def test_fallback_caps_emergency_candidate_at_high():
    bge = {
        "best_risk": "EMERGENCY",
        "margin": 0.02,
        "scores": {"EMERGENCY": 0.65, "LOW": 0.63, "MEDIUM": 0.50, "HIGH": 0.45, "EDUCATIONAL": 0.40},
    }
    level, reason = _fallback_level(bge, active_concern=True)
    assert level == "HIGH"
    assert reason == "emergency_candidate_capped"


def test_fallback_near_tie_takes_more_severe_candidate():
    bge = {
        "best_risk": "LOW",
        "margin": 0.01,  # < NEAR_TIE_MARGIN (0.015)
        "scores": {"LOW": 0.65, "MEDIUM": 0.64, "HIGH": 0.50, "EMERGENCY": 0.40, "EDUCATIONAL": 0.30},
    }
    level, reason = _fallback_level(bge, active_concern=True)
    assert level == "MEDIUM"
    assert reason == "near_tie_more_severe"


def test_fallback_worsening_signal_promotes_more_severe_candidate():
    bge = {
        "best_risk": "LOW",
        "margin": 0.03,
        "scores": {"LOW": 0.65, "MEDIUM": 0.62, "HIGH": 0.50, "EMERGENCY": 0.40, "EDUCATIONAL": 0.30},
    }
    level, reason = _fallback_level(bge, active_concern=True, worsening=True)
    assert level == "MEDIUM"
    assert reason == "worsening_signal"


# ---------------------------------------------------------------------------
# 4. End-to-End Decision Gate (classify_risk_with_gate)
# ---------------------------------------------------------------------------


def test_gate_empty_query_returns_fallback_educational(classifier: RiskClassifier):
    res = classify_risk_with_gate(classifier, "   ")
    assert res["risk_level"] == "EDUCATIONAL"
    assert res["risk_source"] == "DETERMINISTIC_FALLBACK"
    assert res["decision"] == "FALLBACK_ROUTED"


def test_gate_priority_1_emergency_rule_overrides_bge(classifier: RiskClassifier):
    res = classify_risk_with_gate(classifier, "low_vec but he is unconscious and not breathing")
    assert res["risk_level"] == "EMERGENCY"
    assert res["risk_source"] == "EMERGENCY_RULE"
    assert res["decision"] == "HIGH_CONFIDENCE"
    assert res["matched_rule"] is not None


def test_gate_priority_2_educational_frame_without_concern_resolves_educational(
    classifier: RiskClassifier,
):
    res = classify_risk_with_gate(classifier, "What happens during a seizure_educational_trap?")
    assert res["risk_level"] == "EDUCATIONAL"
    assert res["risk_source"] == "CONTEXT"
    assert res["decision"] == "CONTEXT_RESOLVED"


def test_gate_priority_3_confident_educational_demoted_when_personal_concern(
    classifier: RiskClassifier,
):
    res = classify_risk_with_gate(classifier, "I have a personal_educational_query about my rash.")
    assert res["risk_level"] != "EDUCATIONAL"
    assert res["risk_source"] == "CONTEXT"
    assert res["signals"]["active_concern"] is True


def test_gate_priority_4_followup_inherits_prior_level_and_adjusts_extremes(
    classifier: RiskClassifier,
):
    res_emergency = classify_risk_with_gate(
        classifier,
        "uncertain_medium_low should I worry about this?",
        clinical_subject="chest pain",
        prior_risk_level="EMERGENCY",
    )
    assert res_emergency["risk_level"] == "HIGH"
    assert res_emergency["risk_source"] == "CONTEXT"
    assert res_emergency["signals"]["history_hold"] is True

    res_edu = classify_risk_with_gate(
        classifier,
        "uncertain_medium_low I have this rash on my arm.",
        clinical_subject="eczema",
        prior_risk_level="EDUCATIONAL",
    )
    assert res_edu["risk_level"] == "LOW"
    assert res_edu["risk_source"] == "CONTEXT"


def test_gate_priority_5_and_6_worsening_escalates_once_and_never_double_jumps(
    classifier: RiskClassifier,
):
    # Confident LOW + personal concern + worsening -> escalates LOW -> MEDIUM
    res_confident = classify_risk_with_gate(
        classifier, "I have a mild headache that is getting worse."
    )
    assert res_confident["risk_level"] == "MEDIUM"
    assert res_confident["escalated_from"] == "LOW"

    # Near-tie LOW/MEDIUM promotes to MEDIUM via tiebreak_raised;
    # worsening must NOT escalate it a second time to HIGH.
    res_tie = classify_risk_with_gate(
        classifier, "I have a near_tie_low_medium symptom and it is getting worse."
    )
    assert res_tie["risk_level"] == "MEDIUM"
    assert res_tie["signals"]["tiebreak_raised"] is True
    assert res_tie["escalated_from"] is None

    # Uncertain LOW/MEDIUM promoted via worsening_signal in _fallback_level;
    # step 6 must also skip double-escalation.
    res_uncertain_worsen = classify_risk_with_gate(
        classifier, "I have an uncertain_low_medium symptom that is getting worse."
    )
    assert res_uncertain_worsen["risk_level"] == "MEDIUM"
    assert res_uncertain_worsen["signals"]["fallback_reason"] == "worsening_signal"
    assert res_uncertain_worsen["signals"]["tiebreak_raised"] is True
    assert res_uncertain_worsen["escalated_from"] is None


def test_gate_priority_6_worsening_never_escalates_high_to_emergency(classifier: RiskClassifier):
    res = classify_risk_with_gate(
        classifier, "I have a high fever and my symptoms are getting worse."
    )
    assert res["risk_level"] == "HIGH"
    assert res["escalated_from"] is None


def test_gate_priority_7_history_floor_prevents_dropping_below_high(classifier: RiskClassifier):
    res = classify_risk_with_gate(
        classifier,
        "My mild headache is still here, what about this?",
        clinical_subject="severe migraine",
        prior_risk_level="HIGH",
    )
    assert res["risk_level"] == "HIGH"
    assert res["risk_source"] == "CONTEXT"
    assert res["escalated_from"] == "LOW"