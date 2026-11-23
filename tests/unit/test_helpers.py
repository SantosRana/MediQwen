# tests/unit/test_helpers.py
import pytest

from tools.intent_resolver import (
    QueryIntent,
    _extract_standalone_topic,
    _is_relational,
    build_local_query,
    build_standalone_web_query,
    build_web_query,
    format_subject_location,
    is_usable_subject,
    resolve_query_intent,
    resolve_search_domain,
)
from tools.text_utils import (
    _match_trusted_source,
    build_metadata,
    detect_search_domain,
    normalize_input_text,
    normalize_query,
)


# =======================================================================
# 1. Input & Query Normalization
# =======================================================================


def test_normalize_input_text_strips_invisible_controls_and_maps_quotes():
    raw = "What\u200b\u202e’s the “normal”\ufeff range?\nLine\t2"
    cleaned = normalize_input_text(raw)
    assert cleaned == 'What\'s the "normal" range?\nLine\t2'


def test_normalize_query_preserves_hyphens_and_decimals_while_dropping_fillers():
    q = "Please, can you tell me about a heart-healthy diet for a 38.5 fever?"
    norm = normalize_query(q)
    assert "heart-healthy" in norm
    assert "38.5" in norm
    assert "please" not in norm
    assert "can you" not in norm


# =======================================================================
# 2. Domain Routing & Trusted Source Matching
# =======================================================================


def test_detect_search_domain_nutrition_vs_allergy_precedence():
    assert detect_search_domain("How much vitamin D should I take?") == "nutrition"
    # Allergy keywords must override nutrition keywords for safety
    assert detect_search_domain("peanut allergy diet plan") == "clinical"
    assert detect_search_domain("What causes migraines?") == "clinical"


def test_resolve_search_domain_uses_both_subject_and_query():
    intent = resolve_query_intent("How much do I need per day?", clinical_subject="vitamin d")
    assert resolve_search_domain(intent) == "nutrition"


@pytest.mark.parametrize(
    "url,expected_positive",
    [
        ("https://ods.od.nih.gov/factsheets/VitaminD-Consumer/", True),
        ("https://www.nhs.uk/conditions/diabetes/", True),
        ("https://medlineplus.gov/vitamind.html", True),
        ("https://nhs.uk.attacker.com/conditions/diabetes/", False),
        ("https://fake-nhs.uk/conditions/diabetes/", False),
        ("https://example.com/health", False),
    ],
)
def test_match_trusted_source_enforces_exact_host_or_subdomain(url, expected_positive):
    info = _match_trusted_source(url)
    if expected_positive:
        assert info["score"] > 0
    else:
        assert info["score"] == 0


def test_build_metadata_sets_standard_web_scraped_fields():
    meta = build_metadata(
        source="NHS",
        url="https://www.nhs.uk/conditions/gout/",
        condition="gout",
        section="Symptoms",
        trust_score=10,
        risk="LOW",
        category="General Medicine",
    )
    assert meta["source"] == "NHS"
    assert meta["condition"] == "gout"
    assert meta["section_header"] == "Symptoms"
    assert meta["cached_from_web"] is True
    assert meta["content_type"] == "web_scraped"


# =======================================================================
# 3. Intent Resolution & recommended_intake Gating
# =======================================================================


def test_resolve_query_intent_multi_intent_and_smart_quotes():
    intent = resolve_query_intent(
        "What’s causing gout and what are the symptoms?",
        clinical_subject="gout",
    )
    assert intent.subject == "gout"
    assert intent.intents == ("causes", "symptoms")


def test_recommended_intake_activated_for_nutrition_and_explicit_phrases():
    vit_d = resolve_query_intent("How much vitamin D do I need per day?")
    assert vit_d.intents == ("recommended_intake",)

    explicit = resolve_query_intent("What is the recommended daily intake for calcium?")
    assert "recommended_intake" in explicit.intents


def test_recommended_intake_not_triggered_by_non_nutrition_how_much():
    non_nutrition = resolve_query_intent("How much does an MRI scan usually cost?")
    assert "recommended_intake" not in non_nutrition.intents


# =======================================================================
# 4. Standalone Topic Extraction & Query Builders
# =======================================================================


def test_extract_standalone_topic_strips_intake_scaffolding_and_keeps_vitamin_letter():
    intent = resolve_query_intent("How much vitamin D do I need per day?")
    topic = _extract_standalone_topic(intent)
    assert topic == "vitamin-d"
    assert build_standalone_web_query(intent) == "vitamin d recommended daily intake"

def test_extract_standalone_topic_preserves_vitamin_b12():
    intent = resolve_query_intent("What are the symptoms of vitamin B12 deficiency?")
    topic = _extract_standalone_topic(intent)
    assert "vitamin-b12" in topic

@pytest.mark.parametrize(
    "query,expected_topic",
    [
        ("What are the treatment options?", None),
        ("What are the treatment options for diabetes?", "diabetes"),
        ("What are the ways to prevent malaria?", "malaria"),
        ("What are the methods for treating asthma?", "asthma"),
        ("What are the details about hypertension?", "hypertension"),
        ("What is type 1 diabetes?", "type 1 diabetes"),
        ("What is type 2 diabetes?", "type 2 diabetes"),
    ],
)
def test_extract_standalone_topic_filters_non_topic_nouns_and_preserves_subtypes(
    query, expected_topic
):
    intent = resolve_query_intent(query)
    assert _extract_standalone_topic(intent) == expected_topic
    if expected_topic is None:
        assert build_standalone_web_query(intent) == ""


def test_relational_query_preserves_causal_direction():
    q = "Can chronic stress cause hair loss?"
    assert _is_relational(q) is True
    intent = resolve_query_intent(q)
    web_q = build_standalone_web_query(intent)
    assert web_q.index("stress") < web_q.index("hair")


def test_build_web_query_uses_pair_and_single_templates():
    pair_intent = resolve_query_intent(
        "What are the causes and symptoms?", clinical_subject="gout"
    )
    assert build_web_query(pair_intent) == "gout possible causes and symptoms"

    single_intent = resolve_query_intent("How is it treated?", clinical_subject="diabetes")
    assert build_web_query(single_intent) == "diabetes treatment"


def test_build_local_query_injects_subject_and_intent_keyword_on_followup():
    intent = resolve_query_intent("How do I manage it?", clinical_subject="urticaria")
    local_q = build_local_query(intent)
    assert "urticaria" in local_q
    assert "treatment" in local_q


# =======================================================================
# 5. Location Extraction & Usable Subject Guards
# =======================================================================


def test_location_extraction_and_redundancy_suppression():
    # Non-redundant location is extracted and appended
    intent = resolve_query_intent("Itchy rash on my left forearm", clinical_subject="eczema")
    assert intent.location == "left forearm"
    assert format_subject_location("eczema", intent.location) == "eczema on left forearm"

    # Location already inside clinical_subject is suppressed as redundant
    redundant = resolve_query_intent(
        "Swelling on my left knee", clinical_subject="left knee pain"
    )
    assert redundant.location is None

    # Side modifier merges cleanly when subject contains body part without side
    assert format_subject_location("knee pain", "left knee") == "left knee pain"


@pytest.mark.parametrize(
    "subject,expected",
    [
        ("options", False),
        ("treatment options", False),
        ("ways", False),
        ("the treatment", False),
        ("causing this on my forearm", False),
        ("a very long description with more than five words", False),
        ("", False),
        ("   ", False),
        ("diabetes", True),
        ("type 1 diabetes", True),
        ("type 2 diabetes", True),
        ("hypertension", True),
        ("contact dermatitis", True),
        ("vitamin d deficiency", True),
    ],
)
def test_is_usable_subject(subject, expected):
    assert is_usable_subject(subject) is expected