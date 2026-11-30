"""
ChromaDB Vector Store for Medical RAG
Handles embedding, storage, and true hybrid retrieval (BGE + BM25 + RRF + MMR) of medical documents.
"""
import logging
import os
import re
import threading
from typing import List, Dict, Optional, Any, Tuple, Set
import numpy as np
from rank_bm25 import BM25Okapi

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from config.settings import (
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION_NAME,
    EMBEDDING_MODEL
)
from models.embeddings import get_shared_embeddings
from dataclasses import asdict
from rag.knowledge_base import MedicalChunk

logger = logging.getLogger(__name__)


class RetrievalError(RuntimeError):
    """Backend failure during retrieval (distinct from 'no relevant chunks')."""


# ---------------------------------------------------------------------------
# Subject gate helpers
# ---------------------------------------------------------------------------
# A chunk is "about" a condition only if a NON-generic query word appears in its
# condition/title metadata. Question words and generic medical words (symptoms,
# treatment, ...) can never establish that match. Tune _GENERIC_WORDS as needed.
_SUBJECT_FIELDS = ("condition", "title")  # metadata fields that name what a chunk is about

_GENERIC_WORDS = {
    # question / filler words
    "what", "which", "who", "whom", "when", "where", "why", "how", "is", "are", "was", "were",
    "be", "been", "am", "do", "does", "did", "can", "could", "should", "would", "will", "may",
    "might", "i", "me", "my", "we", "you", "your", "he", "she", "it", "they", "them", "a", "an",
    "the", "of", "in", "on", "at", "to", "for", "with", "by", "from", "about", "and", "or", "if",
    "this", "that", "these", "those", "have", "has", "had", "get", "got", "tell", "please", "any",
    "some", "there", "know", "explain", "give", "list", "available", "option", "options",
    # generic medical words
    "symptom", "sign", "cause", "treatment", "treat", "therapy", "prevention", "prevent",
    "diagnosis", "diagnose", "management", "manage", "risk", "factor", "complication",
    "overview", "guidance", "information", "info", "advice", "help", "medicine", "medication",
    "drug", "condition", "disease", "disorder", "syndrome", "infection", "illness", "problem",
    "pain", "health", "care", "doctor", "patient", "type",
}


def _stem(token: str) -> str:
    """Tiny plural fold applied to both sides, so it only needs to be consistent."""
    return token[:-1] if len(token) > 3 and token.endswith("s") and not token.endswith("ss") else token


_GENERIC = {_stem(w) for w in _GENERIC_WORDS}


def _content_tokens(text: str) -> Set[str]:
    """Meaningful (non-generic) tokens of a text."""
    tokens = {_stem(t) for t in re.findall(r"\w+", (text or "").lower())}
    return {t for t in tokens if t not in _GENERIC and (len(t) > 1 or t.isdigit())}


def _first_row(result: Dict[str, Any], key: str) -> list:
    """First query row for `key`; safe for lists and numpy arrays alike."""
    value = result.get(key)
    return value[0] if value is not None and len(value) else []


def transform_kb_chunks_to_docs(kb_chunks: List[MedicalChunk]) -> List[Dict]:
    """Transform native MedicalChunk dataclass objects into vector store ingestion dicts."""
    docs = []
    for chunk in kb_chunks:
        chunk_dict = asdict(chunk)
        metadata = dict(chunk_dict['metadata'])
        if 'raw_text' in chunk_dict:
            metadata['raw_text'] = chunk_dict['raw_text']

        docs.append({
            'id': chunk_dict['chunk_id'],
            'content': chunk_dict['text'],
            'metadata': metadata
        })
    return docs


class MedicalVectorStore:
    """Manages ChromaDB vector store and in-memory BM25 index for true hybrid medical retrieval."""

    def __init__(self, embeddings: Optional[Any]=None):
        self.persist_dir = CHROMA_PERSIST_DIR
        self.collection_name = CHROMA_COLLECTION_NAME
        self.embedding_model = EMBEDDING_MODEL

        logger.info(f"Initializing Persistent ChromaDB client at: {self.persist_dir}")
        self.client = chromadb.PersistentClient(path=self.persist_dir)

        self.embeddings = embeddings if embeddings is not None else get_shared_embeddings(self.embedding_model)

        self.vectorstore = None
        # _bm25_lock: guards the published index (readers hold it only to grab references).
        # _rebuild_lock: serializes writers so an older rebuild can never overwrite a newer one.
        # Lock order is always _rebuild_lock -> _bm25_lock; readers never take _rebuild_lock.
        self._bm25_lock = threading.RLock()
        self._rebuild_lock = threading.RLock()
        self._reset_bm25()

        self._init_collection()
        self._rebuild_bm25_index()


    def _init_collection(self):
        """Initializes the LangChain Chroma wrapper layer."""
        try:
            self.vectorstore = Chroma(
                client=self.client,
                collection_name=self.collection_name,
                embedding_function=self.embeddings
            )
            logger.info(f"Successfully loaded collection: '{self.collection_name}'")
        except Exception as e:
            logger.error(f"❌ Failed to initialize collection: {e}")
            raise e

    # ------------------------------------------------------------------
    # BM25 (lexical) index
    # ------------------------------------------------------------------
    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Simple alphanumeric tokenizer for BM25 lexical search."""
        if not text:
            return []
        return re.findall(r"\w+", text.lower())

    @staticmethod
    def _build_lexical_text(content: str, metadata: Dict[str, Any]) -> str:
        """Chunk content plus key metadata fields, as one lexical search string."""
        fields = [
            content,
            metadata.get("condition", ""),
            metadata.get("aliases", ""),
            metadata.get("category", ""),
            metadata.get("section_header", ""),
            metadata.get("title", ""),
        ]
        return " ".join(str(value) for value in fields if value)

    def _set_bm25(self, bm25, ids, tokens, subjects, conditions) -> None:
        """Publish a complete BM25 index in one step; readers snapshot under the same lock."""
        with self._bm25_lock:
            self.bm25: Optional[BM25Okapi] = bm25
            self.bm25_ids: List[str] = ids
            self.bm25_tokens: List[Set[str]] = tokens      # stemmed token set per chunk (overlap checks)
            self.bm25_subjects: List[Set[str]] = subjects  # non-generic tokens of condition/title per chunk
            self.bm25_conditions: List[str] = sorted(conditions)     # unique condition/title strings

    def _reset_bm25(self) -> None:
        self._set_bm25(None, [], [], [], [])

    def _rebuild_bm25_index(self) -> None:
        """Serialized rebuild: each rebuild reads Chroma and publishes while holding the rebuild lock,
        so the last rebuild to finish always reflects every write that completed before it started."""
        with self._rebuild_lock:
            self._build_and_publish_bm25()
            
    def list_conditions(self) -> List[str]:
        """Return sorted distinct condition/title strings cached from the vector store."""
        with self._bm25_lock:
            return list(self.bm25_conditions)

    def _build_and_publish_bm25(self) -> None:
        """
        Rebuilds the in-memory BM25 index from the persistent Chroma collection.
        The new index is built in local variables and swapped in atomically, so concurrent
        searches never observe a half-built index.
        """
        try:
            records = self.vectorstore._collection.get(include=["documents", "metadatas"])
        except Exception as e:
            logger.warning("Could not rebuild BM25 index (collection may be empty): %s", e)
            self._reset_bm25()
            return

        corpus: List[List[str]] = []
        ids: List[str] = []
        token_sets: List[Set[str]] = []
        subjects: List[Set[str]] = []
        conditions: Set[str] = set()
        for cid, content, meta in zip(
            records.get("ids") or [], records.get("documents") or [], records.get("metadatas") or []
        ):
            meta = meta or {}
            tokens = self._tokenize(self._build_lexical_text(content or "", meta))
            corpus.append(tokens)
            ids.append(cid)
            token_sets.append({_stem(t) for t in tokens})
            subjects.append(
                _content_tokens(" ".join(str(meta.get(f, "")) for f in _SUBJECT_FIELDS))
            )
            for field in _SUBJECT_FIELDS:
                val = str(meta.get(field) or "").strip().lower()
                if val:
                    conditions.add(val)

        self._set_bm25(BM25Okapi(corpus) if any(corpus) else None, ids, token_sets, subjects, tuple(conditions))
        logger.info("BM25 index rebuilt with %d documents.", len(ids))

    def _bm25_search(
        self,
        query: str,
        top_n: int,
        allowed_ids: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float, bool]]:
        """
        BM25-ranked (id, score, subject_match) candidates.

        A chunk is returned only if it shares a meaningful (non-generic) query word;
        if the query has none, any shared word counts. subject_match is True when such
        a word appears in the chunk's condition/title, which is what lets a lexical hit
        enter the pool without vector support.
        """
        # Snapshot once. Rebuilds replace whole structures (never mutate them), so a snapshot
        # is always internally consistent even if a rebuild finishes mid-search.
        with self._bm25_lock:
            bm25, ids = self.bm25, self.bm25_ids
            token_sets, subjects = self.bm25_tokens, self.bm25_subjects

        tokens = self._tokenize(query)
        if bm25 is None or not tokens or top_n <= 0:
            return []

        content = _content_tokens(query)
        needed = content or {_stem(t) for t in tokens}
        scores = bm25.get_scores(tokens)

        results = []
        for i in np.argsort(-scores, kind="stable"):
            i = int(i)
            cid = ids[i]
            if not needed & token_sets[i]:
                continue
            if allowed_ids is not None and cid not in allowed_ids:
                continue
            results.append((cid, float(scores[i]), bool(content & subjects[i])))
            if len(results) >= top_n:
                break
        return results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_filter(
        where: Optional[Dict[str, Any]],
        filter: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """
        Accept `where` or `filter` (aliases) and return a Chroma-valid filter.
        Empty dicts mean "no filter"; multi-key dicts are wrapped in $and.
        """
        if where and filter and where != filter:
            raise ValueError("Pass either `where` or `filter`, not both.")
        active = where or filter
        if not active:
            return None
        if len(active) > 1 and not any(str(key).startswith("$") for key in active):
            return {"$and": [{key: value} for key, value in active.items()]}
        return active

    @staticmethod
    def _is_blank(chunk: Dict) -> bool:
        """Single definition of a blank chunk, shared by add_documents and replace_source."""
        content = chunk.get("content")
        return not isinstance(content, str) or not content.strip()

    @staticmethod
    def _select_mmr_indices(
        embeddings: np.ndarray,
        relevance: np.ndarray,
        k: int,
        lambda_mult: float,
    ) -> List[int]:
        """MMR over candidates: `relevance` (e.g. normalized RRF) vs. embedding-cosine redundancy."""
        vecs = np.atleast_2d(np.asarray(embeddings, dtype=np.float32))
        vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)

        selected: List[int] = []
        remaining = list(range(len(vecs)))
        while remaining and len(selected) < k:
            if selected:
                redundancy = (vecs[remaining] @ vecs[selected].T).max(axis=1)
                mmr = lambda_mult * relevance[remaining] - (1 - lambda_mult) * redundancy
                best = remaining[int(np.argmax(mmr))]
            else:
                best = remaining[int(np.argmax(relevance[remaining]))]
            selected.append(best)
            remaining.remove(best)
        return selected

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------
    def add_documents(self, formatted_chunks: List[Dict], _refresh_bm25: bool = True) -> bool:
        """Upserts chunk dicts into ChromaDB (by id) and refreshes the BM25 index."""
        if not formatted_chunks:
            logger.warning("Empty chunk list received.")
            return False

        # Blank chunks only add noise to retrieval, so skip them.
        usable = [c for c in formatted_chunks if not self._is_blank(c)]
        if len(usable) < len(formatted_chunks):
            logger.warning(f"Skipped {len(formatted_chunks) - len(usable)} blank chunk(s) before insertion.")
        if not usable:
            return False

        try:
            self.vectorstore.add_texts(
                texts=[c['content'] for c in usable],
                metadatas=[c['metadata'] for c in usable],
                ids=[c['id'] for c in usable],
            )
            logger.info(f"Successfully inserted {len(usable)} nodes into Vector DB.")
            if _refresh_bm25:
                self._rebuild_bm25_index()
            return True
        except Exception as e:
            logger.error(f"❌ Failed inserting chunks: {e}")
            return False

    def replace_source(self, source_path: str, formatted_chunks: List[Dict]) -> int:
        """
        Upserts one source file's chunks, then deletes ids that source no longer produces.
        Upserts first, so a failure never leaves a source empty. Returns stale chunks removed.
        """
        # add_documents() skips blank chunks, so a blank replacement whose id already exists would
        # leave the OLD version in place (its id counts as "kept"). Reject instead of guessing.
        if any(self._is_blank(c) for c in formatted_chunks):
            raise ValueError("Replacement contains blank chunks; fix the source before replacing it.")

        new_ids = {c['id'] for c in formatted_chunks}
        if not new_ids:
            raise ValueError("Cannot replace a source with zero chunks.")
        if len(new_ids) != len(formatted_chunks):
            raise ValueError("Duplicate chunk IDs detected in replacement payload.")
        if any(c['metadata'].get('source_path') != source_path for c in formatted_chunks):
            raise ValueError(f"All chunks must carry source_path={source_path!r}.")

        try:
            if not self.add_documents(formatted_chunks, _refresh_bm25=False):
                raise RuntimeError("Upsert failed; existing chunks left untouched.")
            existing = self.vectorstore.get(where={"source_path": source_path}, include=[])["ids"]
            stale = [i for i in existing if i not in new_ids]
            if stale:
                self.vectorstore.delete(ids=stale)
                logger.info("Removed %d stale chunks for source '%s'.", len(stale), source_path)
        finally:
            self._rebuild_bm25_index()  # always leave the index consistent with Chroma
        return len(stale)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def similarity_search(
        self,
        query: str,
        k: int = 3,
        score_threshold: float = 0.55,
        where: Optional[Dict[str, Any]] = None,
        filter: Optional[Dict[str, Any]] = None,
        raise_on_error: bool = False,
    ) -> List[Document]:
        """Vector-only search enforcing a raw distance threshold (lower is closer)."""
        if not query or not query.strip():
            logger.warning("⚠️ Empty query provided")
            return []

        active_filter = self._resolve_filter(where, filter)

        try:
            search_kwargs = {"query": query, "k": k}
            if active_filter:
                search_kwargs["filter"] = active_filter

            results_with_scores = self.vectorstore.similarity_search_with_score(**search_kwargs)

            valid_docs = []
            for doc, score in results_with_scores:
                logger.info(f"🎯 Chunk match candidate distance score: {score:.4f} for {doc.metadata.get('condition', 'unknown')}")
                if score <= score_threshold:
                    doc.metadata["score"] = round(float(score), 4)
                    valid_docs.append(doc)

            logger.info(f"🔍 Validated {len(valid_docs)}/{len(results_with_scores)} chunks above confidence requirements.")
            return valid_docs

        except Exception as e:
            logger.exception(f"❌ Search error occurred: {e}")
            if raise_on_error:
                raise RetrievalError(f"Search failed: {e}") from e
            return []

    def hybrid_search(
        self,
        query: str,
        k: int = 3,
        score_threshold: float = 0.65,
        lambda_mult: float = 0.7,
        where: Optional[Dict[str, Any]] = None,
        filter: Optional[Dict[str, Any]] = None,
        raise_on_error: bool = False,
        rrf_k: int = 60,
    ) -> List[Document]:
        """
        True hybrid retrieval: BGE vectors + BM25 -> RRF -> RRF-aware MMR.

        Pool admission:
          - vector candidates must be within `score_threshold` (distance, lower is closer);
          - BM25 candidates enter only if they are also vector candidates, or their
            condition/title shares a non-generic word with the query (subject gate).
        Results carry metadata["score"] (vector distance, when present) and
        metadata["bm25_score"] (when BM25 matched); a result with no "score" is lexical-only.
        Raises ValueError for invalid rrf_k, lambda_mult, score_threshold or conflicting where/filter.
        """
        if not query or not query.strip() or k <= 0:
            return []

        # Caller errors raise (outside the try below); backend failures follow raise_on_error.
        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than 0.")
        if not 0.0 <= lambda_mult <= 1.0:
            raise ValueError("lambda_mult must be between 0 and 1.")
        if not score_threshold >= 0:  # also rejects NaN
            raise ValueError("score_threshold must be a non-negative number.")

        active_filter = self._resolve_filter(where, filter)

        try:
            collection = self.vectorstore._collection
            query_vec = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
            fetch_k = max(k * 4, 20)

            # 1. Vector candidates within the distance threshold
            query_args = {
                "query_embeddings": [query_vec.tolist()],
                "n_results": fetch_k,
                "include": ["documents", "metadatas", "embeddings", "distances"],
            }
            if active_filter:
                query_args["where"] = active_filter
            raw = collection.query(**query_args)

            pool: Dict[str, Dict[str, Any]] = {}
            rows = zip(
                _first_row(raw, "ids"), _first_row(raw, "documents"), _first_row(raw, "metadatas"),
                _first_row(raw, "embeddings"), _first_row(raw, "distances"),
            )
            for rank, (cid, doc, meta, emb, dist) in enumerate(rows, start=1):
                if float(dist) <= score_threshold:
                    pool[cid] = {"content": doc, "metadata": meta or {}, "embedding": emb,
                                 "distance": float(dist), "vector_rank": rank}

            # 2. BM25 candidates: kept if vector-supported or subject-matched
            allowed = set(collection.get(where=active_filter, include=[])["ids"]) if active_filter else None
            bm25_hits: Dict[str, Tuple[int, float]] = {}
            for rank, (cid, score, subject_match) in enumerate(self._bm25_search(query, fetch_k, allowed), start=1):
                if cid in pool or subject_match:
                    bm25_hits[cid] = (rank, score)

            # 3. Fetch content/embeddings for lexical-only candidates (one call)
            lexical_only = [cid for cid in bm25_hits if cid not in pool]
            if lexical_only:
                got = collection.get(ids=lexical_only, include=["documents", "metadatas", "embeddings"])
                embs = got.get("embeddings")
                for cid, doc, meta, emb in zip(got["ids"], got["documents"], got["metadatas"],
                                               embs if embs is not None else []):
                    pool[cid] = {"content": doc, "metadata": meta or {}, "embedding": emb,
                                 "distance": None, "vector_rank": None}

            if not pool:
                logger.info("ℹ️ Hybrid Search: no candidate passed the vector threshold or the subject gate.")
                return []

            # 4. Reciprocal Rank Fusion
            for cid, cand in pool.items():
                rrf = 1.0 / (rrf_k + cand["vector_rank"]) if cand["vector_rank"] else 0.0
                if cid in bm25_hits:
                    rank, bm25_score = bm25_hits[cid]
                    rrf += 1.0 / (rrf_k + rank)
                    cand["bm25_score"] = round(bm25_score, 4)
                cand["rrf_score"] = rrf
            fused = sorted(pool.items(), key=lambda item: item[1]["rrf_score"], reverse=True)

            # 5. RRF-aware MMR
            rrf_arr = np.asarray([c["rrf_score"] for _, c in fused], dtype=np.float32)
            spread = rrf_arr.max() - rrf_arr.min()
            relevance = (rrf_arr - rrf_arr.min()) / spread if spread > 0 else np.ones_like(rrf_arr)
            picked = self._select_mmr_indices(
                np.asarray([c["embedding"] for _, c in fused], dtype=np.float32),
                relevance, min(k, len(fused)), lambda_mult,
            )

            # 6. Output
            results = []
            for idx in picked:
                cid, cand = fused[idx]
                metadata = dict(cand["metadata"])
                metadata["_chunk_id"] = cid
                metadata["rrf_score"] = round(cand["rrf_score"], 6)
                if cand["distance"] is not None:
                    metadata["score"] = round(cand["distance"], 4)
                if "bm25_score" in cand:
                    metadata["bm25_score"] = cand["bm25_score"]
                results.append(Document(page_content=cand["content"], metadata=metadata))

            logger.info(
                "🔍 Hybrid search returned %d results (%d fused: %d vector, %d lexical-only).",
                len(results), len(fused), len(fused) - len(lexical_only), len(lexical_only),
            )
            return results

        except Exception as e:
            logger.exception(f"❌ Hybrid search error: {e}")
            if raise_on_error:
                raise RetrievalError(f"Hybrid search failed: {e}") from e
            return []

    # Admin
    def get_collection_stats(self) -> Dict:
        """Returns runtime statistics via native client checks."""
        try:
            collection = self.client.get_collection(name=self.collection_name)
            return {
                "name": self.collection_name,
                "count": collection.count(),
                "metadata": collection.metadata or {},
                "embedding_model": self.embedding_model,
                "bm25_indexed_chunks": len(self.bm25_ids),
            }
        except Exception as e:
            logger.error(f"❌ Error getting stats: {e}")
            return {
                "name": self.collection_name,
                "count": 0,
                "metadata": {},
                "embedding_model": self.embedding_model,
                "bm25_indexed_chunks": 0,
            }

    def clear_all(self) -> bool:
        """Clear all documents from the collection and reset the BM25 index."""
        try:
            with self._rebuild_lock:  # an in-flight rebuild must not republish pre-clear data
                self.client.delete_collection(self.collection_name)
                self._init_collection()
                self._reset_bm25()
            logger.info("🗑️ Cleared all documents and reset BM25 index.")
            return True
        except Exception as e:
            logger.error(f"❌ Error clearing collection: {e}")
            return False