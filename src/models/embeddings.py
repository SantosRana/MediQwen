# src/models/embeddings.py

from typing import Dict, List, Optional, Tuple
from langchain_huggingface import HuggingFaceEmbeddings
import numpy as np
import torch

from config.settings import (
    DEVICE as DEFAULT_DEVICE,
    EMBEDDING_MODEL as DEFAULT_MODEL,
)

_EMBEDDING_CACHE: Dict[Tuple[str, str], HuggingFaceEmbeddings] = {}


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """
    Normalize 1D or 2D embedding vectors to L2 unit length.
    """
    vectors = np.asarray(vectors, dtype=np.float32)

    if vectors.ndim not in (1, 2):
        raise ValueError("Expected a 1D or 2D array of vectors")

    if not np.isfinite(vectors).all():
        raise ValueError("Embedding vectors contain NaN or infinity")

    # Handle single 1D vector (e.g., embed_query)
    if vectors.ndim == 1:
        norm = np.linalg.norm(vectors)
        if norm == 0:
            return vectors
        return vectors / norm

    # Handle 2D matrix of vectors (e.g., embed_documents)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-12  # Avoid division by zero
    return vectors / norms


def _attach_unit_normalization(
    embeddings_obj: HuggingFaceEmbeddings,
) -> HuggingFaceEmbeddings:
    """Wrap embed_documents and embed_query once so all outputs are L2 unit-normalized."""
    if getattr(embeddings_obj, "_unit_normalized", False):
        return embeddings_obj

    orig_embed_documents = embeddings_obj.embed_documents
    orig_embed_query = embeddings_obj.embed_query

    def normalized_embed_documents(texts: List[str]) -> List[List[float]]:
        raw_vecs = orig_embed_documents(texts)
        return normalize_vectors(np.asarray(raw_vecs, dtype=np.float32)).tolist()

    def normalized_embed_query(text: str) -> List[float]:
        raw_vec = orig_embed_query(text)
        return normalize_vectors(np.asarray(raw_vec, dtype=np.float32)).tolist()

    object.__setattr__(embeddings_obj, "embed_documents", normalized_embed_documents)
    object.__setattr__(embeddings_obj, "embed_query", normalized_embed_query)
    object.__setattr__(embeddings_obj, "_unit_normalized", True)
    return embeddings_obj


def initialize_embeddings(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
    normalize: bool = True,
) -> HuggingFaceEmbeddings:
    """
    Initialize (and optionally L2 unit-normalize) the HuggingFace embedding model.

    Args:
        model_name: Name of the embedding model (defaults to config).
        device: Device to run on ('cpu', 'cuda', 'auto').
        normalize: If True, wraps embed_documents and embed_query with L2 normalization.

    Returns:
        A configured HuggingFaceEmbeddings instance.
    """
    resolved_model = model_name or DEFAULT_MODEL
    resolved_device = device or DEFAULT_DEVICE

    if resolved_device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"🔍 Initializing embedding model: {resolved_model}")
    print(f"🔧 Using device: {resolved_device}")

    hf_embeddings = HuggingFaceEmbeddings(
        model_name=resolved_model,
        model_kwargs={"device": resolved_device},
    )
    return _attach_unit_normalization(hf_embeddings) if normalize else hf_embeddings


def get_shared_embeddings(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
) -> HuggingFaceEmbeddings:
    """
    Return a cached, L2 unit-normalized HuggingFaceEmbeddings singleton
    keyed by (model_name, resolved_device).
    """
    resolved_model = model_name or DEFAULT_MODEL
    resolved_device = device or DEFAULT_DEVICE

    if resolved_device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

    key = (resolved_model, resolved_device)
    if key not in _EMBEDDING_CACHE:
        _EMBEDDING_CACHE[key] = initialize_embeddings(
            model_name=resolved_model,
            device=resolved_device,
            normalize=True,
        )
    return _EMBEDDING_CACHE[key]


if __name__ == "__main__":
    # 1. Verify singleton cache behavior (loads weights only once)
    embeddings = get_shared_embeddings()
    embeddings_again = get_shared_embeddings()
    assert embeddings is embeddings_again, "Expected cached singleton instance!"
    print("✅ Singleton cache verified (identical instance returned, single load).")

    # 2. Verify idempotency if wrapper is called again
    _attach_unit_normalization(embeddings)

    test_sentences = [
        "Medical symptom: chest pain",
        "Treatment options for acute urticaria",
    ]

    # 3. Document embeddings (already L2-normalized without external normalize_vectors call)
    doc_vecs = np.asarray(embeddings.embed_documents(test_sentences), dtype=np.float32)
    doc_norms = np.linalg.norm(doc_vecs, axis=1)
    assert np.allclose(doc_norms, 1.0, atol=1e-5), f"Unexpected doc norms: {doc_norms}"
    print(f"✅ Document embedding shape : {doc_vecs.shape} | L2 norms: {doc_norms}")
    print(f"   First 10 values (doc[0]) : {doc_vecs[0][:10]}")

    # 4. Query embedding (already L2-normalized)
    query_vec = np.asarray(embeddings.embed_query(test_sentences[0]), dtype=np.float32)
    query_norm = float(np.linalg.norm(query_vec))
    assert np.isclose(query_norm, 1.0, atol=1e-5), f"Unexpected query norm: {query_norm}"
    print(f"✅ Query embedding shape    : {query_vec.shape} | L2 norm: {query_norm:.6f}")
    print(f"   First 10 values (query)  : {query_vec[:10]}")

    # 5. Consistency check between embed_query and embed_documents on identical text
    cosine_sim = float(np.dot(doc_vecs[0], query_vec))
    assert np.isclose(cosine_sim, 1.0, atol=1e-5), f"Query/doc mismatch: {cosine_sim}"
    print(f"✅ Query vs. Document self-similarity: {cosine_sim:.6f}")