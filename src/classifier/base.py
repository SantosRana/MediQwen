# src/classifier/base.py
"""
Shared BGE prototype similarity classifier base class.
"""

import logging
import time
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from models.embeddings import get_shared_embeddings, normalize_vectors
from tools.text_utils import normalize_input_text

logger = logging.getLogger("mediqwen_prototype_classifier")

CONFIDENCE_THRESHOLD = 0.50
MARGIN_THRESHOLD = 0.05


class PrototypeClassifier:
    """
    Base class for BGE-embedding + cosine prototype classifiers.

    Subclasses pass a mapping of `{label: [prototype_sentences...]}` and wrap
    `score()` to expose domain-specific output keys.
    """

    CONFIDENCE_THRESHOLD = CONFIDENCE_THRESHOLD
    MARGIN_THRESHOLD = MARGIN_THRESHOLD

    def __init__(
        self,
        prototypes: Mapping[str, Sequence[str]],
        embeddings: Optional[Any] = None,
        *,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        margin_threshold: float = MARGIN_THRESHOLD,
    ):
        logger.info("Initializing %s...", self.__class__.__name__)
        self.confidence_threshold = confidence_threshold
        self.margin_threshold = margin_threshold

        self.hf_embeddings = (
            embeddings if embeddings is not None else get_shared_embeddings()
        )
        self.prototype_embeddings: Dict[str, np.ndarray] = {}

        for label, examples in prototypes.items():
            raw_vectors = self.hf_embeddings.embed_documents(list(examples))
            self.prototype_embeddings[label] = normalize_vectors(
                np.asarray(raw_vectors)
            )
            logger.info("label=%-12s prototypes=%d", label, len(examples))

        logger.info("%s ready.", self.__class__.__name__)

    def score(
        self,
        query: str,
        *,
        empty_label: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Score a normalized query against all prototype classes."""
        start_time = time.perf_counter()
        cleaned = normalize_input_text(query).strip()

        if not cleaned:
            return {
                "query": cleaned,
                "best_label": empty_label,
                "best_score": 0.0,
                "second_label": None,
                "second_score": 0.0,
                "margin": 0.0,
                "scores": {},
                "decision": "UNCERTAIN",
                "latency_ms": 0.0,
            }

        raw_query_vector = self.hf_embeddings.embed_query(cleaned)
        query_vector = normalize_vectors(np.asarray([raw_query_vector]))[0]

        scores: Dict[str, float] = {
            label: float(np.max(prototype_matrix @ query_vector))
            for label, prototype_matrix in self.prototype_embeddings.items()
        }

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        best_label, best_score = ranked[0]
        second_label, second_score = ranked[1] if len(ranked) > 1 else (None, 0.0)
        margin = best_score - second_score

        is_confident = (
            best_score >= self.confidence_threshold
            and margin >= self.margin_threshold
        )

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return {
            "query": cleaned,
            "best_label": best_label,
            "best_score": round(best_score, 4),
            "second_label": second_label,
            "second_score": round(second_score, 4),
            "margin": round(margin, 4),
            "scores": {label: round(score, 4) for label, score in scores.items()},
            "decision": "CONFIDENT" if is_confident else "UNCERTAIN",
            "latency_ms": round(elapsed_ms, 2),
        }