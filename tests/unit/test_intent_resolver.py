# tests/unit/test_intent_resolver.py
import pytest

from config.settings import are_subject_aliases
from tools.intent_resolver import (
    _is_relational,
    build_local_query,
    build_standalone_web_query,
    build_web_query,
    extract_standalone_topic,
    format_subject_location,
    is_usable_subject,
    merge_clarification_query,
    resolve_query_intent,
    resolve_search_domain,
)
from tools.multimodal_intent import (
    extract_proposed_condition,
    is_visual_observation_only,
    should_retrieve_multimodal,
)


# =======================================================================
# 1. Domain Routing (resolve_search_domain)
# =======================================================================


def test_resolve_search_domain_uses_subject_and_query():
    intent = resolve_query_intent(
        "How much do I need per day?", clinical_subject="vitamin d"
    )
    assert resolve_search_domain(intent) == "nutrition"


def test_resolve_search_domain_respects_scope_and_allergy_safety_override():
    nutrition_intent = resolve_query_intent(
        "How much should I get per day?",
        clinical_subject="vitamin d",
        scope="NUTRITION",
    )
    assert resolve_search_domain(nutrition_intent) == "nutrition"

    allergy_override = resolve_query_intent(
        "Can I eat peanuts?",
        clinical_subject="peanut allergy",
        scope="NUTRITION",
    )
    assert resolve_search_domain(allergy_override) == "clinical"


# =======================================================================
# 2. Intent Resolution & recommended_intake Gating
# =======================================================================


def test_resolve_query_intent_multi_intent_and_smart_quotes():
    intent = resolve_query_intent(
        "What’s causing gout and what are the symptoms?",
        clinical_subject="gout",
    )
    assert intent.subject == "gout"
    assert intent.intents == ("causes", "symptoms")


def test_resolve_query_intent_caps_intents_at_three():
    intent = resolve_query_intent(
        "What are the symptoms, causes, diagnosis, and treatment of asthma?",
        clinical_subject="asthma",
    )
    assert len(intent.intents) == 3
    assert intent.intents == ("treatment", "causes", "symptoms")


def test_recommended_intake_activated_for_nutrition_and_explicit_phrases():
    vit_d = resolve_query_intent("How much vitamin D do I need per day?")
    assert vit_d.intents == ("recommended_intake",)

    explicit = resolve_query_intent(
        "What is the recommended daily intake for calcium?"
    )
    assert "recommended_intake" in explicit.intents


def test_recommended_intake_not_triggered_by_non_nutrition_how_much():
    non_nutrition = resolve_query_intent(
        "How much does an MRI scan usually cost?"
    )
    assert "recommended_intake" not in non_nutrition.intents


# =======================================================================
# 3. Standalone Topic Extraction & Query Builders
# =======================================================================


def test_extract_standalone_topic_strips_intake_scaffolding_and_keeps_vitamin_letter():
    intent = resolve_query_intent("How much vitamin D do I need per day?")
    topic = extract_standalone_topic(intent)
    assert topic == "vitamin-d"
    assert build_standalone_web_query(intent) == "vitamin-d recommended daily intake"
    assert build_web_query(intent) == "vitamin d recommended daily intake"


def test_extract_standalone_topic_preserves_vitamin_b12():
    intent = resolve_query_intent(
        "What are the symptoms of vitamin B12 deficiency?"
    )
    topic = extract_standalone_topic(intent)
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
    assert extract_standalone_topic(intent) == expected_topic
    if expected_topic is None:
        assert build_standalone_web_query(intent) == ""


def test_relational_query_preserves_causal_direction():
    q = "Can chronic stress cause hair loss?"
    assert _is_relational(q) is True
    intent = resolve_query_intent(q)
    web_q = build_standalone_web_query(intent)
    assert web_q.index("stress") < web_q.index("hair")


def test_build_web_query_uses_pair_single_and_normalized_terms():
    pair_intent = resolve_query_intent(
        "What are the causes and symptoms?", clinical_subject="gout"
    )
    assert build_web_query(pair_intent) == "gout possible causes and symptoms"

    single_intent = resolve_query_intent(
        "How is it treated?", clinical_subject="diabetes"
    )
    assert build_web_query(single_intent) == "diabetes treatment"

    omega_intent = resolve_query_intent("What are the benefits of omega-3?")
    assert build_web_query(omega_intent) == "function and role of omega 3"

    intentless = resolve_query_intent("Is it contagious?", clinical_subject="ringworm")
    assert build_web_query(intentless) == "ringworm contagious"


def test_build_local_query_injects_subject_and_intent_keyword_on_followup():
    intent = resolve_query_intent(
        "How do I manage it?", clinical_subject="urticaria"
    )
    local_q = build_local_query(intent)
    assert "urticaria" in local_q
    assert "treatment" in local_q


# =======================================================================
# 4. Location Extraction, Usable Subject Guards & Clarification Merging
# =======================================================================


def test_location_extraction_and_redundancy_suppression():
    # Non-redundant location is extracted and appended
    intent = resolve_query_intent(
        "Itchy rash on my left forearm", clinical_subject="eczema"
    )
    assert intent.location == "left forearm"
    assert (
        format_subject_location("eczema", intent.location)
        == "eczema on left forearm"
    )

    # Location already inside clinical_subject is suppressed as redundant
    redundant = resolve_query_intent(
        "Swelling on my left knee", clinical_subject="left knee pain"
    )
    assert redundant.location is None

    # Non-locative body part usage is ignored
    non_locative = resolve_query_intent("arm yourself with facts")
    assert non_locative.location is None

    # Side modifier merges cleanly when subject contains body part without side
    assert format_subject_location("knee pain", "left knee") == "left knee pain"


@pytest.mark.parametrize(
    "subject,expected",
    [
        ("options", False),
        ("treatment options", False),
        ("ways", False),
        ("the treatment", False),
        ("causing this", False),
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


@pytest.mark.parametrize(
    "pending_query,entity_reply,expected",
    [
        (
            "What are its side effects?",
            "Amoxicillin",
            ("What are the side effects of Amoxicillin?", "Amoxicillin"),
        ),
        (
            "What is its uses?",
            "for Metformin.",
            ("What are the uses of Metformin?", "Metformin"),
        ),
        (
            "How do I treat it?",
            "about eczema",
            ("How do I treat eczema?", "eczema"),
        ),
        (
            "What are the symptoms?",
            "gout",
            ("What are the symptoms of gout?", "gout"),
        ),
        (
            "symptoms?",
            "psoriasis",
            ("psoriasis symptoms?", "psoriasis"),
        ),
        ("What is it?", "treatment", None),
        ("What is it?", "options", None),
        ("What is it?", "   ", None),
    ],
)
def test_merge_clarification_query(pending_query, entity_reply, expected):
    assert merge_clarification_query(pending_query, entity_reply) == expected


# =======================================================================
# 5. Multimodal Intent & Retrieval Gating (multimodal_intent)
# =======================================================================


@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
        "Analyze this image",
        "Can you look at this photo?",
        "Please examine my rash.",
        "Describe what you can see in this image!",
        "Check it",
    ],
)
def test_is_visual_observation_only_true_for_empty_and_bare_inspection(query: str):
    assert is_visual_observation_only(query) is True


@pytest.mark.parametrize(
    "query",
    [
        "Could this rash be eczema?",
        "How do I treat this lesion?",
        "Is this serious?",
        "What could be causing this?",
    ],
)
def test_is_visual_observation_only_false_for_clinical_questions(query: str):
    assert is_visual_observation_only(query) is False


@pytest.mark.parametrize(
    "query,expected",
    [
        ("Could this be eczema?", "eczema"),
        ("Does the rash look like ringworm?", "ringworm"),
        ("Might it appear to be contact dermatitis?", "contact dermatitis"),
        ("Is this psoriasis?", "psoriasis"),
    ],
)
def test_extract_proposed_condition_captures_explicit_conditions(
    query: str, expected: str
):
    assert extract_proposed_condition(query) == expected


@pytest.mark.parametrize(
    "query",
    [
        "",
        "Is this serious?",
        "Is this infected?",
        "Could this be getting worse?",
        "Is this caused by a bug bite?",
        "Is this worth seeing a doctor?",
        "Could this be treatment options?",
    ],
)
def test_extract_proposed_condition_rejects_non_condition_complements(query: str):
    assert extract_proposed_condition(query) is None


def test_should_retrieve_multimodal_subject_precedence():
    # 1. Explicit condition hypothesis in current query overrides live and visual subjects
    should_ret, subj, intent = should_retrieve_multimodal(
        "Could this be psoriasis and how do I treat it?",
        visual_subject="erythematous plaque",
        live_subject="eczema",
    )
    assert should_ret is True
    assert subj == "psoriasis"
    assert intent is not None
    assert intent.subject == "psoriasis"
    assert intent.scope == "MULTIMODAL"

    # 2. Valid live_subject overrides visual_subject when no new condition is proposed
    should_ret, subj, _ = should_retrieve_multimodal(
        "How do I treat this?",
        visual_subject="skin rash",
        live_subject="urticaria",
    )
    assert (should_ret, subj) == (True, "urticaria")

    # 3. Falls back to visual_subject when live_subject is missing or unusable
    should_ret, subj, _ = should_retrieve_multimodal(
        "How do I treat this?",
        visual_subject="contact dermatitis",
        live_subject="options",
    )
    assert (should_ret, subj) == (True, "contact dermatitis")


def test_should_retrieve_multimodal_skips_retrieval_for_observation_or_missing_subject():
    # Pure visual inspection skips retrieval while still resolving subject and intent
    should_ret, subj, intent = should_retrieve_multimodal(
        "Please examine this photo.",
        visual_subject="contact dermatitis",
    )
    assert should_ret is False
    assert subj == "contact dermatitis"
    assert intent is not None

    # No usable subject anywhere returns (False, None, None)
    assert should_retrieve_multimodal(
        "What is this?", visual_subject="options", live_subject=""
    ) == (False, None, None)


def test_multimodal_alias_reconciliation_uses_subject_alias_groups():
    assert are_subject_aliases("hives", "urticaria") is True
    assert are_subject_aliases("ringworm", "tinea corporis") is True
    assert are_subject_aliases("eczema", "atopic dermatitis") is True
    assert are_subject_aliases("eczema", "psoriasis") is False

    # Lay hypothesis ("hives") + clinical visual observation ("urticaria") upgrades to "urticaria"
    should_ret, subj, _ = should_retrieve_multimodal(
        "Could this be hives?",
        visual_subject="urticaria",
        live_subject=None,
    )
    assert (should_ret, subj) == (True, "urticaria")

    # Lay live_subject ("ringworm") + clinical visual ("tinea corporis") reconciles to "tinea corporis"
    should_ret, subj, _ = should_retrieve_multimodal(
        "How do I treat this?",
        visual_subject="tinea corporis",
        live_subject="ringworm",
    )
    assert (should_ret, subj) == (True, "tinea corporis")