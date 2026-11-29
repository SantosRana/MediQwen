# src/agent/nodes/_shared.py
"""
Shared lazy singletons, logger, and cross-node helpers for MediQwen graph nodes.
Node modules may import from _shared.py, never from sibling node modules in cycles.
"""

from functools import lru_cache
import logging
import re
from typing import Optional

from config.settings import (
    DYNAMIC_SUBJECT_PATTERNS,
    EMBEDDING_MODEL,
    match_medical_subject,
)
from models.embeddings import get_shared_embeddings
from preprocessing.image_processor import MedicalImageProcessor
from rag.vector_store import MedicalVectorStore
from safety.guardrails import Guardrails
from src.classifier.risk_classifier import RiskClassifier
from src.classifier.scope_classifier import BGEScopeClassifier
from tools.intent_resolver import is_usable_subject
from tools.web_scraper import MedicalWebScraper

logger = logging.getLogger("medigemma_nodes")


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
def get_scope_classifier() -> BGEScopeClassifier:
    return BGEScopeClassifier(embeddings=get_embeddings())


@lru_cache(maxsize=1)
def get_guardrails() -> Guardrails:
    return Guardrails()


@lru_cache(maxsize=1)
def get_web_scraper() -> MedicalWebScraper:
    return MedicalWebScraper()


@lru_cache(maxsize=1)
def get_image_processor() -> MedicalImageProcessor:
    return MedicalImageProcessor()


def extract_dynamic_subject(query_lower: str) -> Optional[str]:
    """Attempt dynamic subject extraction from precompiled DYNAMIC_SUBJECT_PATTERNS."""
    for pattern in DYNAMIC_SUBJECT_PATTERNS:
        match = pattern.search(query_lower)
        if match:
            extracted_raw = match.group(1).strip()
            clean_subject = re.sub(
                r"^\s*(?:a|an|the|this|that|my|some)\s+",
                "",
                extracted_raw,
                flags=re.IGNORECASE,
            ).strip()

            if clean_subject and not is_usable_subject(clean_subject):
                logger.info(
                    "🚫 Dynamic subject rejected (not a usable topic): '%s'",
                    clean_subject,
                )
            elif clean_subject:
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