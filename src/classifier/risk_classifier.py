# src/classifier/risk_classifier.py
"""
Clinical risk classifier using BGE embeddings + cosine prototype matching.
"""

import logging
import re
from typing import Any, Dict, Optional, Tuple

from classifier.base import (
    CONFIDENCE_THRESHOLD as RISK_CONFIDENCE_THRESHOLD,
    MARGIN_THRESHOLD as RISK_MARGIN_THRESHOLD,
    PrototypeClassifier,
)
from tools.text_utils import normalize_input_text

logger = logging.getLogger("mediqwen_risk_classifier")

# Inside the uncertain zone, a margin below this counts as a semantic near-tie
# and the more severe candidate is taken.
NEAR_TIE_MARGIN = 0.015

RISK_LEVELS = ("EMERGENCY", "HIGH", "MEDIUM", "LOW", "EDUCATIONAL")

# EDUCATIONAL is intentionally absent: it is an intent, not a severity.
_SEVERITY = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "EMERGENCY": 4}

# ---------------------------------------------------------------------------
# Prototypes
# ---------------------------------------------------------------------------
RISK_PROTOTYPES = {
    "EMERGENCY": [
        "A person is unconscious and cannot be awakened.",
        "Someone has stopped breathing.",
        "A person is experiencing severe crushing chest pain.",
        "Someone is having symptoms of a stroke.",
        "A person has swallowed a poisonous substance.",
        "Someone has taken a dangerous medication overdose.",
        "A person is experiencing severe uncontrolled bleeding.",
        "I have severe chest pain spreading to my arm and jaw.",
        "Someone is choking and cannot breathe.",
        "A person is having a seizure that has not stopped.",
    ],
    "HIGH": [
        "A person is coughing up blood.",
        "Someone has severe persistent abdominal pain.",
        "A person has a dangerously high fever with confusion, stiff neck, or lethargy.",
        "A person has a sudden, severe headache with neck stiffness or vision changes.",
        "A person's symptoms are rapidly worsening.",
        "A person has black or bloody stools.",
        "A person has a fever that will not come down with medication.",
        "I have severe pain that is not relieved by painkillers.",
        "A person is experiencing persistent vomiting and cannot keep fluids down.",
        "Someone has severe dehydration with dizziness and very little urination.",
        "A person has a painful swollen leg with redness and warmth.",
        "Someone is experiencing new or worsening shortness of breath during normal activities."
    ],
    "MEDIUM": [
        "A person has a persistent cough.",
        "Someone has a fever and feels unwell.",
        "A person has recurring headaches.",
        "My friend has persistent abdominal cramps, diarrhea, and nausea for several days.",
        "A person has a localized skin rash.",
        "I have had a sore throat and cough for over a week.",
        "A person has ongoing stomach pain after meals.",
        "Someone has a rash that has lasted several days.",
        "A person has recurring dizziness without fainting.",
        "Someone has moderate joint pain that persists for several days.",
        "A person has painful urination and increased urinary frequency.",
        "Someone has persistent nasal congestion and sinus pressure.",
    ],
    "LOW": [
        "A person has a mild occasional cough.",
        "Someone has a minor skin irritation.",
        "A person has a mild headache.",
        "Someone has a small uncomplicated skin rash.",
        "A person wants advice about routine health maintenance.",
        "I have a slightly runny nose and a mild sore throat.",
        "A person has minor muscle soreness after exercise.",
        "A person has brief, mild indigestion after eating a heavy meal.",
        "A person occasionally sneezes due to mild seasonal allergies.",
        "Someone has mild muscle stiffness after sitting for a long time.",
        "A person experiences occasional mild bloating after eating.",
        "Someone has dry skin with mild itching but no significant discomfort.",
    ],
    "EDUCATIONAL": [
        "What causes a heart attack?",
        "Explain the symptoms of a stroke.",
        "What are the risk factors for diabetes?",
        "How does the respiratory system work?",
        "What are the common causes of headaches?",
        "Explain the difference between viral and bacterial infections.",
        "What are the treatment options for hypertension?",
        "What are the warning signs of a heart attack?",
        "How is type 2 diabetes diagnosed?",
        "What is the difference between a cold and the flu?",
    ],
}

# ---------------------------------------------------------------------------
# Deterministic emergency rules
# ---------------------------------------------------------------------------
_EMERGENCY_PATTERNS = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        # Loss of consciousness
        r"\b(unconscious|unresponsive|passed out|blacked out|collapsed)\b",
        r"\b(won't|will not|can't|cannot|not)\s+(wake up|be woken|be awakened|waking up)\b",
        r"\bnot responding to (me|us|anyone|voice|touch|calls?)\b",
        # Breathing & airway angioedema
        r"\b(not breathing|stopped breathing|isn't breathing|can't breathe|"
        r"cannot breathe|struggling to breathe|gasping for (air|breath))\b",
        r"\b(choking|chokes)\b",
        r"\b(throat|tongue|lips?|face)\s+(is\s+|are\s+|feels?\s+)?(swelling|swollen|closing(\s+up)?)\b",
        # Acute post-exposure airway compromise / systemic anaphylaxis
        r"\b(ate|eaten|ingested|took|taken|stung|bitten|allergic reaction)\b.{0,60}"
        r"\b(throat\s+(feels?\s+|is\s+)?(tight|closing|swelling|swollen|itchy)|"
        r"tight\s+throat|trouble\s+(breathing|swallowing)|difficulty\s+(breathing|swallowing)|"
        r"hard\s+to\s+(breathe|swallow)|wheezing|hives)\b",
        r"\bthroat\s+(feels?\\s+|is\s+)?(tight|closing|swelling|swollen)\b.{0,50}"
        r"\b(ate|eaten|peanut\w*|nut\w*|shellfish|shrimp|egg\w*|milk|soy|sesame|"
        r"bee|wasp|sting|stung|medicat\w*|antibiotic\w*|penicillin|allergic|allergy|"
        r"hives|wheezing|trouble\s+(breathing|swallowing)|hard\s+to\s+swallow)\b",
        # Cardiac / stroke / seizure / anaphylaxis (present-tense, active)
        r"\b(severe|crushing|intense|sudden)\b.{0,20}\bchest\s+(pain|pressure|tightness)\b",
        r"\bchest\s+(pain|pressure|tightness)\b.{0,40}\b(radiat\w+|spread\w*)\b.{0,20}\b(arm|jaw|back)\b",
        r"\b(having|experiencing)\b.{0,20}\b(heart attack|stroke|seizure|anaphyla\w+)\b",
        r"\b(seizing|convulsing)\b",
        r"\b(face|facial)\s+(is\s+)?droop\w*|\bslurred speech\b",
        r"\bsudden\s+(?:weakness|numbness)\b.{0,50}\b(?:one side|right side|left side|face|arm|leg|body)\b",
        # Poisoning / overdose
        r"\boverdos(e|ed|ing)\b|\btook too (many|much)\b",
        r"\b(swallowed|ingested|drank|ate)\b.{0,40}"
        r"\b(poison\w*|bleach|cleaner|antifreeze|chemicals?|batter(y|ies)|pills?)\b",
        # Bleeding
        r"\b(uncontrolled|heavy|severe)\b.{0,25}\bbleeding\b",
        r"\bbleeding\b.{0,25}\b(won't stop|not stopping|can't be stopped|profusely)\b",
        # Diabetic emergency
        r"\b(blood sugar|glucose)\b.{0,40}\b(extremely|very|dangerously)\s+low\b"
        r".{0,40}\b(confus\w+|disoriented|faint\w*|shaking|drowsy)\b",
    )
)

# ---------------------------------------------------------------------------
# Intent / context signals
# ---------------------------------------------------------------------------
_EDUCATIONAL_FRAME = re.compile(
    r"^\s*(?:(?:can|could|would) you\s+|please\s+)?"
    r"(?:what\s+(?:is|are|causes?|happens|to\s+expect)\b|how (?:does|do|is|are|common)\b|why (?:do|does|are|is)\b|"
    r"explain\b|define\b|describe\b|tell me (?:more )?about\b|"
    r"difference between\b|list\b|"
    r"(?:symptoms|causes|risk factors|treatments?|signs|types) of\b)",
    re.IGNORECASE,
)

_PERSONAL_CONCERN = re.compile(
    r"\bi(?:'m| am|'ve| have| had| feel| felt| keep| noticed| got| woke| think i)\b"
    r"|\b(?:my|his|her|our)\s+(?:\w+\s+){0,2}?"
    r"(?:is|are|has|have|hurts?|feels?|keeps?|started|began|won't|isn't|aren't)\b"
    r"|\bmy\s+(?:\w+\s+)?(?:rash|cough|fever|headache|pain|symptoms?|skin|chest|"
    r"stomach|head|throat|back|leg|arm|child|son|daughter|baby|father|mother|"
    r"dad|mom|husband|wife|blood sugar|blood pressure)\b"
    r"|\b(?:he|she)\s+(?:has|is|keeps?|feels?)\b",
    re.IGNORECASE,
)

_FIRST_PERSON_OR_BYSTANDER = re.compile(
    r"\b(i|i'm|i've|my|me|we|our|he|she|his|her|someone|anyone|a person|baby|child|infant|toddler)\b",
    re.IGNORECASE,
)

_WORSENING = re.compile(
    r"\b(getting worse(?!\s+(?:at|in|during|when|after|with)\b)|"
    r"gotten worse|got worse|worsen\w*|much worse|worse than|"
    r"spreading(?!\s+slowly)|not (?:improving|getting better|going away)|"
    r"more (?:severe|painful|intense))\b",
    re.IGNORECASE,
)

_FOLLOWUP = re.compile(
    r"\b(this issue|this problem|the rash|the lesion|its|it|this|that|"
    r"them|these|those)\b",
    re.IGNORECASE,
)


def _normalize(query: str) -> str:
    """Apply shared NFKC + smart-quote normalization and lowercase for matching."""
    return normalize_input_text(query).lower().strip()


def check_emergency_rule(query: str) -> Optional[str]:
    """Return the matched text if a deterministic emergency rule fires."""
    q = _normalize(query)
    if not q:
        return None

    if _EDUCATIONAL_FRAME.search(q) and not _FIRST_PERSON_OR_BYSTANDER.search(q):
        return None

    for pattern in _EMERGENCY_PATTERNS:
        match = pattern.search(q)
        if match:
            return match.group(0)
    return None


class RiskClassifier(PrototypeClassifier):
    """BGE-based semantic clinical risk classifier."""

    def __init__(self, embeddings=None):
        super().__init__(RISK_PROTOTYPES, embeddings=embeddings)

    def classify_risk(self, query: str) -> Dict[str, Any]:
        """Score a query against every risk level (BGE only, no rules)."""
        result = self.score(query, empty_label="EDUCATIONAL")
        return {
            "query": result["query"],
            "best_risk": result["best_label"],
            "best_score": result["best_score"],
            "second_risk": result["second_label"],
            "second_score": result["second_score"],
            "margin": result["margin"],
            "scores": result["scores"],
            "decision": result["decision"],
            "latency_ms": result["latency_ms"],
        }


# ---------------------------------------------------------------------------
# Helpers for the gate
# ---------------------------------------------------------------------------
def _best_clinical_level(scores: Dict[str, float]) -> str:
    """Highest-scoring level, ignoring EDUCATIONAL."""
    clinical = {k: v for k, v in scores.items() if k in _SEVERITY}
    return max(clinical, key=clinical.get) if clinical else "LOW"


def _fallback_level(
    bge: Dict[str, Any],
    active_concern: bool,
    *,
    worsening: bool = False,
) -> Tuple[str, str]:
    """Resolve an uncertain BGE result. Returns (level, fallback_reason)."""
    ranked = sorted(bge.get("scores", {}).items(), key=lambda x: x[1], reverse=True)
    top = [label for label, _ in ranked[:2]] or [bge["best_risk"]]
    margin = float(bge.get("margin", 0.0))

    if not active_concern and "EDUCATIONAL" in top:
        return "EDUCATIONAL", "educational_no_concern"

    clinical = ["HIGH" if r == "EMERGENCY" else r for r in top if r in _SEVERITY]
    if not clinical:
        return "MEDIUM", "no_clinical_candidate"

    primary = clinical[0]
    highest = max(clinical, key=_SEVERITY.get)

    if top[0] == "EDUCATIONAL":
        return highest, "educational_bypassed_for_clinical_concern"
    if worsening and active_concern:
        return highest, "worsening_signal"
    if "EMERGENCY" in top:
        return "HIGH", "emergency_candidate_capped"
    if margin < NEAR_TIE_MARGIN:
        return highest, "near_tie_more_severe"
    return primary, "primary_candidate_retained"


def _build_result(
    bge: Dict[str, Any],
    level: str,
    source: str,
    decision: str,
    signals: Dict[str, bool],
    matched_rule: Optional[str] = None,
    escalated_from: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        **bge,
        "risk_level": level,
        "risk_source": source,
        "decision": decision,
        "signals": signals,
        "matched_rule": matched_rule,
        "escalated_from": escalated_from,
    }


def classify_risk_with_gate(
    classifier: RiskClassifier,
    query: str,
    clinical_subject: Optional[str] = None,
    prior_risk_level: Optional[str] = None,
) -> Dict[str, Any]:
    """Classify clinical risk with emergency rules, intent and dialogue context."""
    bge = classifier.classify_risk(query)
    q = _normalize(query)

    if not q:
        return _build_result(
            bge, "EDUCATIONAL", "DETERMINISTIC_FALLBACK", "FALLBACK_ROUTED", {}
        )

    followup = bool(clinical_subject and _FOLLOWUP.search(q))
    worsening = bool(_WORSENING.search(q))
    personal = bool(_PERSONAL_CONCERN.search(q))

    signals = {
        "educational_frame": bool(_EDUCATIONAL_FRAME.search(q)),
        "personal_concern": personal,
        "worsening": worsening,
        "followup_with_subject": followup,
        "active_concern": personal or (worsening and followup),
    }
    active_concern = signals["active_concern"]

    history_hold = bool(followup and prior_risk_level in ("HIGH", "EMERGENCY"))
    signals["history_hold"] = history_hold

    # 1. Deterministic emergency rule. Never overridden by BGE.
    rule_hit = check_emergency_rule(q)
    if rule_hit:
        if bge["best_risk"] != "EMERGENCY":
            logger.info(
                "Emergency rule disagrees with BGE: rule=%r bge_best=%s scores=%s",
                rule_hit, bge["best_risk"], bge["scores"],
            )
        return _build_result(
            bge, "EMERGENCY", "EMERGENCY_RULE", "HIGH_CONFIDENCE",
            signals, matched_rule=rule_hit,
        )

    # 2. Educational intent: serious topic != serious situation.
    if signals["educational_frame"] and not active_concern and not history_hold:
        return _build_result(
            bge, "EDUCATIONAL", "CONTEXT", "CONTEXT_RESOLVED", signals
        )

    # 3-5. Base level.
    is_confident = (
        bge["best_score"] >= classifier.confidence_threshold
        and bge["margin"] >= classifier.margin_threshold
    )

    tiebreak_raised = False

    if is_confident:
        level, source, decision = bge["best_risk"], "BGE", "HIGH_CONFIDENCE"
        if level == "EDUCATIONAL" and active_concern:
            level = _best_clinical_level(bge["scores"])
            source, decision = "CONTEXT", "CONTEXT_RESOLVED"

    elif prior_risk_level in RISK_LEVELS and followup:
        level, source, decision = prior_risk_level, "CONTEXT", "CONTEXT_RESOLVED"
        if level == "EMERGENCY":
            level = "HIGH"
        if level == "EDUCATIONAL" and active_concern:
            level = "LOW"

    else:
        level, fallback_reason = _fallback_level(
            bge, active_concern, worsening=worsening
        )
        source, decision = "DETERMINISTIC_FALLBACK", "FALLBACK_ROUTED"
        tiebreak_raised = (
            bge["best_risk"] in _SEVERITY
            and _SEVERITY.get(level, 0) > _SEVERITY[bge["best_risk"]]
        )
        signals["tiebreak_raised"] = tiebreak_raised
        signals["fallback_reason"] = fallback_reason

    # 6. Worsening escalation. Capped at HIGH by construction.
    escalated_from = None
    if worsening and active_concern and not tiebreak_raised and level in ("LOW", "MEDIUM"):
        escalated_from = level
        level = "MEDIUM" if level == "LOW" else "HIGH"

    # 7. History floor for follow-ups to a HIGH/EMERGENCY turn.
    if history_hold and _SEVERITY.get(level, 0) < _SEVERITY["HIGH"]:
        escalated_from = escalated_from or level
        level = "HIGH"
        source, decision = "CONTEXT", "CONTEXT_RESOLVED"

    return _build_result(
        bge, level, source, decision, signals, escalated_from=escalated_from
    )