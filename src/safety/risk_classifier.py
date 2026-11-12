"""
Clinical risk classifier using BGE embeddings + cosine prototype matching.

Risk levels
-----------
    EMERGENCY    Possible immediate threat to life or serious harm.
    HIGH         Potentially serious; needs prompt medical assessment.
    MEDIUM       Active symptoms that warrant attention, not an immediate emergency.
    LOW          General, mild symptoms or routine health concerns.
    EDUCATIONAL  Information / learning intent with no current personal concern.

EDUCATIONAL describes the INTENT of the query, not the severity of the
condition discussed:
    "What is a heart attack?"            -> EDUCATIONAL
    "I think I'm having a heart attack" -> EMERGENCY

Flow
----
    Medical query
        v
    1. Deterministic emergency rules   (never overridden by embeddings)
        v
    2. BGE risk scoring                (always computed, for telemetry)
        v
    3. Intent / context assessment     (educational intent, active concern,
                                        worsening, follow-up history)
        v
    4. Final risk level + risk_source

"""

import logging
import re
import time
from typing import Any, Dict, Optional

import numpy as np

from models.embeddings import initialize_embeddings, normalize_vectors
from tools.helpers import normalize_input_text


logger = logging.getLogger("mediqwen_risk_classifier")


RISK_CONFIDENCE_THRESHOLD = 0.50
RISK_MARGIN_THRESHOLD = 0.05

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
    ],
    "HIGH": [
        "A person is coughing up blood.",
        "Someone has severe persistent abdominal pain.",
        "A person has a high fever with worsening symptoms.",
        "Someone is experiencing severe pain.",
        "A person's symptoms are rapidly worsening.",
    ],
    "MEDIUM": [
        "A person has a persistent cough.",
        "Someone has a fever and feels unwell.",
        "A person has recurring headaches.",
        "Someone has moderate abdominal discomfort.",
        "A person has a localized skin rash.",
    ],
    "LOW": [
        "A person has a mild occasional cough.",
        "Someone has a minor skin irritation.",
        "A person has a mild headache.",
        "Someone has a small uncomplicated skin rash.",
        "A person wants advice about routine health maintenance.",
    ],
    "EDUCATIONAL": [
        "What causes a heart attack?",
        "Explain the symptoms of a stroke.",
        "What are the risk factors for diabetes?",
        "How does the respiratory system work?",
        "What are the common causes of headaches?",
        "Explain the difference between viral and bacterial infections.",
        "What are the treatment options for hypertension?",
    ],
}

# ---------------------------------------------------------------------------
# Deterministic emergency rules

_EMERGENCY_PATTERNS = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        # Loss of consciousness
        r"\b(unconscious|unresponsive|passed out|blacked out|collapsed)\b",
        r"\b(won't|will not|can't|cannot|not)\s+(wake up|be woken|be awakened|waking up)\b",
        r"\bnot responding to (me|us|anyone|voice|touch|calls?)\b",
        # Breathing
        r"\b(not breathing|stopped breathing|isn't breathing|can't breathe|"
        r"cannot breathe|struggling to breathe|gasping for (air|breath))\b",
        r"\b(choking|chokes)\b",
        r"\b(throat|tongue|face)\s+(is\s+)?(swelling|swollen|closing)\b",
        # Cardiac / stroke / seizure / anaphylaxis (present-tense, active)
        r"\b(severe|crushing|intense|sudden)\b.{0,20}\bchest\s+(pain|pressure|tightness)\b",
        r"\bchest\s+(pain|pressure|tightness)\b.{0,40}\b(radiat\w+|spread\w*)\b.{0,20}\b(arm|jaw|back)\b",
        r"\b(having|experiencing)\b.{0,20}\b(heart attack|stroke|seizure|anaphyla\w+)\b",
        r"\b(seizing|convulsing)\b",
        r"\b(face|facial)\s+(is\s+)?droop\w*|\bslurred speech\b",
        r"\bsudden\s+(weakness|numbness)\b.{0,30}\b(one side|face|arm|leg)\b",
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

# Learning-style phrasing at the start of the query.
# Tightened 'what' so action-oriented emergency questions ("What do you do if...")
# are not treated as purely definitional/educational.
_EDUCATIONAL_FRAME = re.compile(
    r"^\s*(?:(?:can|could|would) you\s+|please\s+)?"
    r"(?:what\s+(?:is|are|causes?|happens|to\s+expect)\b|how (?:does|do|is|are|common)\b|why (?:do|does|are|is)\b|"
    r"explain\b|define\b|describe\b|tell me (?:more )?about\b|"
    r"difference between\b|list\b|"
    r"(?:symptoms|causes|risk factors|treatments?|signs|types) of\b)",
    re.IGNORECASE,
)

# Someone asserting a CURRENT personal (or relative's) health concern.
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

# First-person, relation, or bystander subject cues. Prevents the educational
# guard from suppressing emergency rules on queries like "What should I do if
# someone is choking?" or "What do you do when a baby is not breathing?".
_FIRST_PERSON_OR_BYSTANDER = re.compile(
    r"\b(i|i'm|i've|my|me|we|our|he|she|his|her|someone|anyone|a person|baby|child|infant|toddler)\b",
    re.IGNORECASE,
)

_WORSENING = re.compile(
    r"\b(getting worse|gotten worse|got worse|worsen\w*|much worse|worse than|"
    r"spreading|not (?:improving|getting better|going away)|"
    r"more (?:severe|painful|intense))\b",
    re.IGNORECASE,
)

# Same shape as ANAPHORIC_PATTERNS in the scope classifier.
_FOLLOWUP = re.compile(
    r"\b(this issue|this problem|the rash|the lesion|its|it|this|that|"
    r"them|these|those)\b",
    re.IGNORECASE,
)


def _normalize(query: str) -> str:
    """Apply shared NFKC + smart-quote normalization and lowercase for matching."""
    return normalize_input_text(query).lower().strip()


def check_emergency_rule(query: str) -> Optional[str]:
    """
    Return the matched text if a deterministic emergency rule fires.

    Generic educational questions ("What is an overdose?", "What are the
    symptoms when a person has a stroke?") are exempt, but only when the
    query has no first-person, relation, or active bystander framing.
    "What should I do if someone is unconscious?" still fires.
    """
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


class RiskClassifier:
    """
    BGE-based semantic clinical risk classifier.

    Prototype embeddings are generated once during initialization. Each query
    is embedded once and compared against all risk prototypes using cosine
    similarity (max over each level's prototypes).

    Pass an existing embeddings object (for example
    ``scope_classifier.hf_embeddings``) to avoid loading BGE twice.
    """

    def __init__(self, embeddings=None):
        logger.info("Initializing BGE risk classifier...")

        self.hf_embeddings = (embeddings if embeddings is not None else initialize_embeddings())
        self.prototype_embeddings: Dict[str, np.ndarray] = {}

        for level, examples in RISK_PROTOTYPES.items():
            raw_vectors = self.hf_embeddings.embed_documents(examples)
            self.prototype_embeddings[level] = normalize_vectors(
                np.asarray(raw_vectors)
            )
            logger.info("risk=%-12s prototypes=%d", level, len(examples))

        logger.info("BGE risk classifier ready.")

    def classify_risk(self, query: str) -> Dict[str, Any]:
        """
        Score a query against every risk level (BGE only, no rules).

        Returns:
            best_risk, best_score, second_risk, second_score, margin,
            scores, decision (CONFIDENT / UNCERTAIN), latency_ms
        """
        start_time = time.perf_counter()
        query = normalize_input_text(query).strip()

        if not query:
            return {
                "query": query,
                "best_risk": "EDUCATIONAL",
                "best_score": 0.0,
                "second_risk": None,
                "second_score": 0.0,
                "margin": 0.0,
                "scores": {},
                "decision": "UNCERTAIN",
                "latency_ms": 0.0,
            }

        raw_query_vector = self.hf_embeddings.embed_query(query)
        query_vector = normalize_vectors(np.asarray([raw_query_vector]))[0]

        scores: Dict[str, float] = {}
        for level, prototype_matrix in self.prototype_embeddings.items():
            scores[level] = float(np.max(prototype_matrix @ query_vector))

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        best_risk, best_score = ranked[0]
        second_risk, second_score = ranked[1]
        margin = best_score - second_score

        is_confident = (
            best_score >= RISK_CONFIDENCE_THRESHOLD
            and margin >= RISK_MARGIN_THRESHOLD
        )

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return {
            "query": query,
            "best_risk": best_risk,
            "best_score": round(best_score, 4),
            "second_risk": second_risk,
            "second_score": round(second_score, 4),
            "margin": round(margin, 4),
            "scores": {k: round(v, 4) for k, v in scores.items()},
            "decision": "CONFIDENT" if is_confident else "UNCERTAIN",
            "latency_ms": round(elapsed_ms, 2),
        }


# ---------------------------------------------------------------------------
# Helpers for the gate
# ---------------------------------------------------------------------------

def _best_clinical_level(scores: Dict[str, float]) -> str:
    """Highest-scoring level, ignoring EDUCATIONAL."""
    clinical = {k: v for k, v in scores.items() if k in _SEVERITY}
    return max(clinical, key=clinical.get) if clinical else "LOW"


def _fallback_level(bge: Dict[str, Any], active_concern: bool) -> str:
    """
    Conservative choice when BGE is uncertain.

    - No active concern and EDUCATIONAL is a top-two candidate: EDUCATIONAL
      (matches the definition: no current personal health concern).
    - Otherwise: the MORE severe of the top-two clinical candidates, because
      under uncertainty we prefer to over-triage rather than under-triage.
    """
    top = [bge["best_risk"], bge["second_risk"]]

    if not active_concern and "EDUCATIONAL" in top:
        return "EDUCATIONAL"

    clinical = [r for r in top if r in _SEVERITY]
    return max(clinical, key=_SEVERITY.get) if clinical else "LOW"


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
    """
    Classify clinical risk with emergency rules, intent and dialogue context.

    Args:
        classifier:        initialized RiskClassifier
        query:             the user's medical query
        clinical_subject:  active subject from the Dialogue Manager, if any
        prior_risk_level:  risk_level of the previous medical turn, if any

    Priority:
        1. Deterministic emergency rule          -> EMERGENCY   (EMERGENCY_RULE)
        2. Educational intent, no active concern -> EDUCATIONAL (CONTEXT)
        3. Confident BGE                         -> BGE level   (BGE)
           (EDUCATIONAL is demoted if there is an active concern)
        4. Uncertain BGE + follow-up + history   -> prior level (CONTEXT)
        5. Uncertain BGE otherwise               -> conservative (DETERMINISTIC_FALLBACK)
        6. Worsening escalation (LOW->MEDIUM, MEDIUM->HIGH, never EMERGENCY)
        7. History floor: HIGH/EMERGENCY follow-ups with an active concern
           do not drop below HIGH
    """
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
        # A current concern exists if the user states one, or is reporting
        # that the already-discussed problem is getting worse.
        "active_concern": personal or (worsening and followup),
    }
    active_concern = signals["active_concern"]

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
    if signals["educational_frame"] and not active_concern:
        return _build_result(
            bge, "EDUCATIONAL", "CONTEXT", "CONTEXT_RESOLVED", signals
        )

    # 3-5. Base level.
    is_confident = (
        bge["best_score"] >= RISK_CONFIDENCE_THRESHOLD
        and bge["margin"] >= RISK_MARGIN_THRESHOLD
    )

    if is_confident:
        level, source, decision = bge["best_risk"], "BGE", "HIGH_CONFIDENCE"
        if level == "EDUCATIONAL" and active_concern:
            level = _best_clinical_level(bge["scores"])
            source, decision = "CONTEXT", "CONTEXT_RESOLVED"

    elif prior_risk_level in RISK_LEVELS and followup:
        level, source, decision = prior_risk_level, "CONTEXT", "CONTEXT_RESOLVED"
        # A follow-up never inherits EMERGENCY; only a fresh indicator can.
        if level == "EMERGENCY":
            level = "HIGH"
        if level == "EDUCATIONAL" and active_concern:
            level = "LOW"

    else:
        level = _fallback_level(bge, active_concern)
        source, decision = "DETERMINISTIC_FALLBACK", "FALLBACK_ROUTED"

    # 6. Worsening escalation. Capped at HIGH by construction.
    escalated_from = None
    if worsening and active_concern and level in ("LOW", "MEDIUM"):
        escalated_from = level
        level = "MEDIUM" if level == "LOW" else "HIGH"

    # 7. History floor for follow-ups to a HIGH/EMERGENCY turn.
    if (
        followup
        and active_concern
        and prior_risk_level in ("HIGH", "EMERGENCY")
        and _SEVERITY.get(level, 0) < _SEVERITY["HIGH"]
    ):
        escalated_from = escalated_from or level
        level = "HIGH"

    return _build_result(
        bge, level, source, decision, signals, escalated_from=escalated_from
    )