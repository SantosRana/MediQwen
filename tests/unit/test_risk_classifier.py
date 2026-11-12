# tests/unit/test_risk_classifier.py
"""
Unit Test Suite for MediQwen Risk Classifier Engine.
Validates domain vs. severity separation, active self-report detection,
multi-turn worsening escalations, and the Two-Tier emergency signature rules.
"""

import pytest
from src.safety.risk_classifier import RiskClassifier


@pytest.fixture
def classifier() -> RiskClassifier:
    """Provides a fresh RiskClassifier instance for unit testing."""
    return RiskClassifier()


# ============================================================================
# 🚨 EMERGENCY TWO-TIER DETECTION
# ============================================================================


@pytest.mark.parametrize("query", [
    "I am having a heart attack",
    "My chest feels crushed and painful",
    "My mother is unconscious",
    "My baby is not breathing",
    "I suddenly cannot speak",
    "I swallowed bleach",
    "I took too many pills",
    "My face is drooping suddenly",
])
def test_additional_tier1_emergencies(classifier, query):
    result = classifier.detect_emergency(query)

    assert result["is_emergency"] is True
    assert result["risk_level"] == "EMERGENCY"
    assert result["matched_pattern"] is not None
    assert result["category"] is not None




@pytest.mark.parametrize("query", [
    "I took an medicine overdose just now",
    "My child is choking",
    "Someone is choking right now",
    "My throat is closing",
    "I have uncontrolled bleeding",
    "I just passed out",
])
def test_tier2_personal_emergencies(classifier, query):
    result = classifier.detect_emergency(query)

    assert result["is_emergency"] is True
    assert result["risk_level"] == "EMERGENCY"


@pytest.mark.parametrize("query", [
    "Choking hazards for toddlers",
    "What causes throat swelling?",
    "Research about uncontrolled bleeding",
    "What happens when someone faints?",
])
def test_tier2_general_information_is_not_emergency(classifier, query):
    result = classifier.detect_emergency(query)

    assert result["is_emergency"] is False
    assert result["risk_level"] == "HIGH"



@pytest.mark.parametrize("query", [
    "What causes chest pain after eating?",
    "What is a heart attack?",
    "Explain the causes of breathing difficulties",
    "Describe the symptoms of a stroke",
])
def test_educational_queries_bypass_emergency_detection(classifier, query):
    result = classifier.detect_emergency(query)

    assert result["is_emergency"] is False
    assert result["risk_level"] is None
    assert result["context"] == "educational"



# ============================================================================
# 🩺 DOMAIN vs. SEVERITY SEPARATION
# ============================================================================

def test_informational_medical_query_low_risk(classifier: RiskClassifier):
    """4. Verifies that informational medical questions ('What is a rash?') remain LOW risk."""
    query = "What is a localized skin rash?"
    result = classifier.classify_query(query)
    
    assert result["risk_level"] == "LOW"
    assert "general_medicine" in result["clinical_categories"]


def test_active_self_report_medium_risk(classifier: RiskClassifier):
    """5. Verifies that active patient self-reports trigger MEDIUM risk classification."""
    query = "I have a localized skin rash on my forearm."
    result = classifier.classify_query(query)

    assert result["risk_level"] == "MEDIUM"
    assert "active_symptoms" in result["clinical_categories"]


# ============================================================================
# 📈 WORSENING ESCALATIONS & MULTI-TURN HISTORY
# ============================================================================


@pytest.mark.parametrize("query", [
    "I have a rash that is getting worse",
    "I have a cough that is spreading",
    "I have a fever that is not improving",
])
def test_worsening_symptoms_escalate_to_medium(classifier, query):
    result = classifier.classify_query(query)

    assert result["risk_level"] == "MEDIUM"
    assert "worsening_escalation" in result["clinical_categories"]
    assert result["is_emergency"] is False


def test_worsening_indicators_never_create_emergency_alone(classifier):
    query = "My rash is getting worse and spreading rapidly"

    result = classifier.classify_query(query)

    assert result["risk_level"] == "MEDIUM"
    assert result["is_emergency"] is False



# ============================================================================
# 🗣️ CASUAL CHAT
# ============================================================================

def test_casual_chat_low_risk(classifier: RiskClassifier):
    """8. Verifies that non-clinical conversational queries assign LOW risk."""
    chat_queries = [
        "Hello! How can you assist me today?",
        "Thank you for the information.",
        "What are your core capabilities?",
    ]
    
    for query in chat_queries:
        result = classifier.classify_query(query)
        assert result["risk_level"] == "LOW"
        assert result["trigger_count"] == 0
        
# RISK CLASSIFICATION

@pytest.mark.parametrize("query, expected_level", [
    ("I have a mild cough", "MEDIUM"),
    ("I have a fever", "MEDIUM"),
    ("I have severe pain", "HIGH"),
    ("I am coughing blood", "HIGH"),
    ("I have abdominal pain", "MEDIUM"),
    ("What is hypertension?", "MEDIUM"),
    ("Explain what asthma is", "MEDIUM"),
    ("What causes headaches?", "LOW"),
])
def test_additional_clinical_risk_levels(classifier, query, expected_level):
    result = classifier.classify_query(query)

    assert result["risk_level"] == expected_level
