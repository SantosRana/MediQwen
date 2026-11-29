# src/classifier/__init__.py
"""
Semantic and rule-gated classifiers for MediQwen (scope routing & clinical risk triage).
"""

from classifier.base import (
    CONFIDENCE_THRESHOLD,
    MARGIN_THRESHOLD,
    PrototypeClassifier,
)
from classifier.risk_classifier import (
    RISK_LEVELS,
    RiskClassifier,
    check_emergency_rule,
    classify_risk_with_gate,
)
from classifier.scope_classifier import (
    ScopeClassifier,
    classify_scope_with_gate,
    detect_followup,
    is_explicit_technical_query,
)

__all__ = [
    "CONFIDENCE_THRESHOLD",
    "MARGIN_THRESHOLD",
    "PrototypeClassifier",
    "RISK_LEVELS",
    "RiskClassifier",
    "check_emergency_rule",
    "classify_risk_with_gate",
    "ScopeClassifier",
    "classify_scope_with_gate",
    "detect_followup",
    "is_explicit_technical_query",
]