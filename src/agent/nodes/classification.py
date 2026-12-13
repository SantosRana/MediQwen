# src/agent/nodes/classification.py
"""
Clinical risk classification, scope gating, subject extraction,
and multi-turn clarification resolution helpers.
"""

from dataclasses import dataclass
import re
from typing import Any, Dict, Literal, Optional, Tuple

from agent.nodes._shared import (
    extract_dynamic_subject,
    get_risk_classifier,
    get_scope_classifier,
    logger,
    match_medical_subject,
)
from agent.state import AgentState
from classifier.risk_classifier import classify_risk_with_gate
from classifier.scope_classifier import classify_scope_with_gate
from config.settings import AFFIRMATION_EXPRESSIONS, NUTRITION_KEYWORDS
from tools.intent_resolver import (
    extract_standalone_topic,
    merge_clarification_query,
    resolve_query_intent,
)
from tools.subject_clarifier import classify_clarification_reply
from tools.text_utils import compile_keyword_pattern, normalize_expression
from tools.multimodal_intent import is_visual_observation_only

ClarificationOutcome = Literal[
    "none",
    "affirmed_subject",
    "declined_subject",
    "merged_query",
    "cleared",
]

_NUTRITION_ENTITY_RE = compile_keyword_pattern(
    {
        *NUTRITION_KEYWORDS,
        *(f"vitamin {ch}" for ch in "abcdek"),
        "vitamin b1", "vitamin b2", "vitamin b3", "vitamin b5",
        "vitamin b6", "vitamin b7", "vitamin b9", "vitamin b12",
    }
    - {
        "diet", "diets", "dietary", "food", "foods", "nutrition", "nutritional",
        "nutrient", "nutrients", "meal", "meals", "eating", "eat", "intake",
        "consumption", "feeding", "calorie", "calories", "kilocalorie",
        "kilocalories", "macronutrient", "macronutrients", "micronutrient",
        "micronutrients", "rda", "recommended daily allowance", "daily value",
        "daily intake", "supplement", "supplements", "supplementation",
        "deficiency", "deficiencies", "vegan", "vegetarian", "keto",
        "ketogenic", "pescatarian", "mediterranean", "gluten-free",
        "lactose-free", "low-carb", "low-fat", "high-protein",
    }
)


@dataclass(frozen=True)
class ClarificationResolution:
    """Structured outcome of resolving a pending clarification or subject suggestion."""

    outcome: ClarificationOutcome
    user_query: str
    clinical_subject: Optional[str]
    previous_state: str
    followup_pending: bool
    confirmed_scope: Optional[str] = None
    confirmed_intent: Optional[Any] = None


def resolve_clarification_turn(
    *,
    user_query: str,
    followup_pending: bool,
    suggested_subject: Optional[str],
    pending_query: Optional[str],
    pending_scope: Optional[str],
    existing_subject: Optional[str],
    previous_state: str,
) -> ClarificationResolution:
    """Resolve Turn-2 replies to subject suggestions or unanchored query clarifications."""
    if not followup_pending:
        return ClarificationResolution(
            outcome="none",
            user_query=user_query,
            clinical_subject=existing_subject,
            previous_state=previous_state,
            followup_pending=False,
        )

    if suggested_subject:
        reply_kind = classify_clarification_reply(user_query)

        if reply_kind == "affirmed":
            restored_query = pending_query or f"Tell me about {suggested_subject}"
            restored_scope = (pending_scope or "MEDICAL").upper()
            confirmed_intent = resolve_query_intent(
                user_query=restored_query,
                clinical_subject=suggested_subject,
                scope=restored_scope,
            )
            logger.info(
                "✅ User confirmed suggested subject '%s' (scope=%s) | restoring query='%s'",
                suggested_subject,
                restored_scope,
                restored_query,
            )
            return ClarificationResolution(
                outcome="affirmed_subject",
                user_query=restored_query,
                clinical_subject=suggested_subject,
                previous_state=previous_state,
                followup_pending=False,
                confirmed_scope=restored_scope,
                confirmed_intent=confirmed_intent,
            )

        if reply_kind == "declined":
            logger.info("🚫 User declined suggested subject '%s'", suggested_subject)
            return ClarificationResolution(
                outcome="declined_subject",
                user_query=user_query,
                clinical_subject=None,
                previous_state=previous_state,
                followup_pending=False,
            )

        # User asked a new unrelated question -> clear stale clarification state and continue
        return ClarificationResolution(
            outcome="cleared",
            user_query=user_query,
            clinical_subject=existing_subject,
            previous_state=previous_state,
            followup_pending=False,
        )

    if pending_query:
        merged = merge_clarification_query(pending_query, user_query)
        if merged:
            merged_query, merged_subject = merged
            logger.info(
                "🔗 Merged clarification reply -> query='%s' | subject='%s'",
                merged_query,
                merged_subject,
            )
            return ClarificationResolution(
                outcome="merged_query",
                user_query=merged_query,
                clinical_subject=merged_subject,
                previous_state="clinical",
                followup_pending=False,
            )

        return ClarificationResolution(
            outcome="cleared",
            user_query=user_query,
            clinical_subject=existing_subject,
            previous_state=previous_state,
            followup_pending=False,
        )

    # Preserve followup_pending when neither a suggested subject nor a pending query was queued
    # (e.g., Turn-2 follow-up after an initial multimodal triage turn).
    return ClarificationResolution(
        outcome="none",
        user_query=user_query,
        clinical_subject=existing_subject,
        previous_state=previous_state,
        followup_pending=True,
    )


def classify_dialogue_scope(
    *,
    user_query: str,
    existing_subject: Optional[str],
    previous_state: str,
    followup_pending: bool,
    last_scope: Optional[str],
    prior_risk: str,
) -> Tuple[Dict[str, Any], bool]:
    """Classify turn scope, applying the low-risk affirmation shortcut when eligible."""
    normalized_reply = normalize_expression(user_query)
    affirmation_shortcut = (
        followup_pending
        and normalized_reply in AFFIRMATION_EXPRESSIONS
        and prior_risk not in {"HIGH", "EMERGENCY"}
    )

    if affirmation_shortcut:
        return (
            {
                "scope": "MEDICAL",
                "scope_source": "AFFIRMATION_CONTEXT",
                "decision": "CONTEXT_RESOLVED",
                "has_resolved_context": bool(existing_subject),
                "requires_clarification": False,
                "mentions_condition": False,
                "has_identifiable_subject": False,
                "mentions_active_subject": False,
            },
            True,
        )

    scope_result = classify_scope_with_gate(
        get_scope_classifier(),
        user_query,
        clinical_subject=existing_subject,
        previous_state=previous_state,
        followup_pending=followup_pending,
        last_scope=last_scope,
    )
    return scope_result, False


def resolve_clinical_subject(
    *,
    scope: str,
    user_query: str,
    query_lower: str,
    existing_subject: Optional[str],
    scope_result: Dict[str, Any],
) -> Optional[str]:
    """Resolve or update the active clinical_subject for the classified scope."""
    is_contextual_continuation = bool(
        scope_result.get("has_resolved_context")
        or scope_result.get("mentions_active_subject")
    )

    if scope == "NUTRITION":
        nutrient_match = _NUTRITION_ENTITY_RE.search(query_lower)
        nutrition_subject = nutrient_match.group(0).strip() if nutrient_match else None
        if not nutrition_subject:
            nutrition_subject = match_medical_subject(query_lower)
        if not nutrition_subject and scope_result.get("has_identifiable_subject"):
            nutrition_subject = extract_dynamic_subject(query_lower)

        if nutrition_subject:
            resolved = nutrition_subject
        elif is_contextual_continuation:
            resolved = existing_subject
        else:
            temp_intent = resolve_query_intent(user_query, None, scope="NUTRITION")
            resolved = extract_standalone_topic(temp_intent)

        logger.info("Nutrition scope | subject: %s -> %s", existing_subject, resolved)
        return resolved

    if scope == "MEDICAL":
        matched_new_subject = match_medical_subject(query_lower)
        if matched_new_subject:
            logger.info(
                "Clinical subject matched from configured pattern: '%s'",
                matched_new_subject,
            )
            return matched_new_subject

        if is_contextual_continuation and existing_subject:
            logger.info(
                "Preserving active clinical subject on follow-up: '%s'",
                existing_subject,
            )
            return existing_subject

        dynamic_subject = extract_dynamic_subject(query_lower)
        if dynamic_subject:
            logger.info(
                "🎯 Clinical subject extracted via dynamic fallback: '%s'",
                dynamic_subject,
            )
            return dynamic_subject

        return None

    if scope == "OUT_OF_SCOPE":
        return None

    return existing_subject


def run_risk_classification(state: AgentState) -> Dict[str, Any]:
    """Node 2: Triage risk classification (evaluates user_query only; never OCR text)."""
    logger.info("=== [Node: Risk Classification] ===")
    user_query = state.get("user_query", "")
    prior_risk = str(state.get("risk_level") or "LOW").upper().strip()

    if (
        str(state.get("dialog_state") or "").lower().strip() == "multimodal_triage"
        and is_visual_observation_only(user_query)
        and prior_risk not in {"HIGH", "EMERGENCY"}
    ):
        logger.info("👁️ Bare visual observation query -> defaulting risk_level to LOW.")
        return {
            "risk_level": "LOW",
            "risk_metadata": {
                "risk_level": "LOW",
                "risk_source": "VISUAL_OBSERVATION_DEFAULT",
                "is_medical": True,
            },
        }

    classification = classify_risk_with_gate(
        get_risk_classifier(),
        user_query,
        clinical_subject=state.get("clinical_subject"),
        prior_risk_level=state.get("risk_level"),
    )

    return {
        "risk_level": classification.get("risk_level", "LOW"),
        "risk_metadata": classification,
    }