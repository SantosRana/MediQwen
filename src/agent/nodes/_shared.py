# src/agent/nodes/_shared.py
"""
Shared lazy singletons, logger, and cross-node helpers for MediQwen graph nodes.
Node modules may import from _shared.py, never from sibling node modules in cycles.
"""

from functools import lru_cache
import logging
import re
from typing import Optional

from classifier.risk_classifier import RiskClassifier
from classifier.scope_classifier import ScopeClassifier
from config.settings import (
    DYNAMIC_SUBJECT_PATTERNS,
    EMBEDDING_MODEL,
    match_medical_subject,
)
from models.embeddings import get_shared_embeddings
from preprocessing.image_processor import MedicalImageProcessor
from rag.vector_store import MedicalVectorStore
from safety.guardrails import Guardrails
from tools.intent_resolver import is_usable_subject
from tools.web_scraper import MedicalWebScraper

logger = logging.getLogger("mediqwen_nodes")


@lru_cache(maxsize=1)
def get_embeddings():
    return get_shared_embeddings(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_vector_store() -> MedicalVectorStore:
    return MedicalVectorStore(embeddings=get_embeddings())


@lru_cache(maxsize=1)
def get_risk_classifier() -> RiskClassifier:
    return RiskClassifier(embeddings=get_embeddings())


@lru_cache(maxsize=1)
def get_scope_classifier() -> ScopeClassifier:
    return ScopeClassifier(embeddings=get_embeddings())


@lru_cache(maxsize=1)
def get_guardrails() -> Guardrails:
    return Guardrails()


@lru_cache(maxsize=1)
def get_web_scraper() -> MedicalWebScraper:
    return MedicalWebScraper()


@lru_cache(maxsize=1)
def get_image_processor() -> MedicalImageProcessor:
    return MedicalImageProcessor()


_LEADING_DET_RE = re.compile(
    r"^\s*(?:a|an|the|this|that|my|your|our|his|her|their|some)\s+",
    re.IGNORECASE,
)

_DYNAMIC_OVERLONG_TRIM_RE = re.compile(
    r"\s+\b(?:in|on|at|after|before|during|from|with|without|by|for|"
    r"that|which|who|when|where|while|because|caused|due|vs\.?|versus)\b.*$",
    re.IGNORECASE,
)


def extract_dynamic_subject(query_lower: str) -> Optional[str]:
    """Attempt dynamic subject extraction from precompiled DYNAMIC_SUBJECT_PATTERNS."""
    for pattern in DYNAMIC_SUBJECT_PATTERNS:
        match = pattern.search(query_lower)
        if not match:
            continue
        clean_subject = _LEADING_DET_RE.sub("", match.group(1).strip()).strip()
        if not clean_subject:
            continue

        if not is_usable_subject(clean_subject):
            if len(clean_subject.split()) > 5:
                trimmed = _DYNAMIC_OVERLONG_TRIM_RE.sub("", clean_subject).strip()
                if trimmed and trimmed != clean_subject and is_usable_subject(trimmed):
                    return trimmed
            logger.info(
                "🚫 Dynamic subject rejected (not a usable topic): '%s'",
                clean_subject,
            )
            continue
        return clean_subject
    return None


__all__ = [
    "logger",
    "get_embeddings",
    "get_vector_store",
    "get_risk_classifier",
    "get_scope_classifier",
    "get_guardrails",
    "get_web_scraper",
    "get_image_processor",
    "match_medical_subject",
    "extract_dynamic_subject",
]