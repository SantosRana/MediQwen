# tests/unit/test_vector_store.py
"""
Deterministic unit tests for src/rag/vector_store.py:
- MedicalChunk transformation
- Persistent collection & BM25 index lifecycle / list_conditions() sync
- Ingestion (add_documents, replace_source) and validation guards
- Filter normalization (_resolve_filter)
- Vector similarity_search thresholds and RetrievalError propagation
- BM25 lexical search and subject-gate rules
- Hybrid RRF + MMR fusion, lexical-only admission, and diversification
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional
import numpy as np
import pytest
from langchain_core.documents import Document

import rag.vector_store as vs_mod
from rag.vector_store import (
    MedicalVectorStore,
    RetrievalError,
    transform_kb_chunks_to_docs,
)


# ---------------------------------------------------------------------------
# In-memory Chroma & Embeddings Fakes (zero disk I/O, deterministic vectors)
# ---------------------------------------------------------------------------

def _matches_where(meta: Dict[str, Any], where: Optional[Dict[str, Any]]) -> bool:
    if not where:
        return True
    if "$and" in where:
        return all(_matches_where(meta, clause) for clause in where["$and"])
    if "$or" in where:
        return any(_matches_where(meta, clause) for clause in where["$or"])
    for key, expected in where.items():
        if meta.get(key) != expected:
            return False
    return True


class FakeEmbeddings:
    """Deterministic unit-vector embedder keyed by configurable phrase map."""

    def __init__(self, vectors: Optional[Dict[str, List[float]]] = None, dim: int = 4):
        self.vectors = {
            k.lower(): np.asarray(v, dtype=np.float32)
            for k, v in (vectors or {}).items()
        }
        self.dim = dim

    def _vec(self, text: str) -> List[float]:
        key = (text or "").strip().lower()
        if key in self.vectors:
            v = self.vectors[key]
        else:
            v = np.zeros(self.dim, dtype=np.float32)
            v[0] = 1.0
        norm = float(np.linalg.norm(v))
        return (v / max(norm, 1e-12)).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self._vec(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._vec(t) for t in texts]


class FakeCollection:
    """In-memory Chroma collection supporting get, query, upsert, delete, and count."""

    def __init__(self, name: str, embeddings: FakeEmbeddings):
        self.name = name
        self.embeddings = embeddings
        self.metadata = {"hnsw:space": "cosine"}
        self.records: Dict[str, Dict[str, Any]] = {}

    def count(self) -> int:
        return len(self.records)

    def upsert(
        self,
        ids: List[str],
        documents: List[str],
        metadatas: List[Dict[str, Any]],
        embeddings: Optional[List[List[float]]] = None,
    ) -> None:
        embs = (
            embeddings
            if embeddings is not None
            else self.embeddings.embed_documents(documents)
        )
        for cid, doc, meta, emb in zip(ids, documents, metadatas, embs):
            self.records[cid] = {
                "document": doc,
                "metadata": dict(meta or {}),
                "embedding": list(emb),
            }

    def get(
        self,
        ids: Optional[List[str]] = None,
        where: Optional[Dict[str, Any]] = None,
        include: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        include = include if include is not None else ["documents", "metadatas"]
        selected_ids: List[str] = []
        if ids is not None:
            for cid in ids:
                if cid in self.records and _matches_where(
                    self.records[cid]["metadata"], where
                ):
                    selected_ids.append(cid)
        else:
            for cid, rec in self.records.items():
                if _matches_where(rec["metadata"], where):
                    selected_ids.append(cid)

        out: Dict[str, Any] = {"ids": selected_ids}
        if "documents" in include:
            out["documents"] = [self.records[cid]["document"] for cid in selected_ids]
        if "metadatas" in include:
            out["metadatas"] = [
                dict(self.records[cid]["metadata"]) for cid in selected_ids
            ]
        if "embeddings" in include:
            out["embeddings"] = [
                list(self.records[cid]["embedding"]) for cid in selected_ids
            ]
        return out

    def delete(self, ids: List[str]) -> None:
        for cid in ids:
            self.records.pop(cid, None)

    def query(
        self,
        query_embeddings: List[List[float]],
        n_results: int = 10,
        include: Optional[List[str]] = None,
        where: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        include = (
            include if include is not None else ["documents", "metadatas", "distances"]
        )
        q = np.asarray(query_embeddings[0], dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-12)

        scored = []
        for cid, rec in self.records.items():
            if not _matches_where(rec["metadata"], where):
                continue
            emb = np.asarray(rec["embedding"], dtype=np.float32)
            emb = emb / max(float(np.linalg.norm(emb)), 1e-12)
            dist = float(1.0 - float(np.dot(q, emb)))
            scored.append((dist, cid, rec))

        scored.sort(key=lambda item: item[0])
        top = scored[:n_results]

        out: Dict[str, Any] = {"ids": [[cid for _, cid, _ in top]]}
        if "documents" in include:
            out["documents"] = [[rec["document"] for _, _, rec in top]]
        if "metadatas" in include:
            out["metadatas"] = [[dict(rec["metadata"]) for _, _, rec in top]]
        if "embeddings" in include:
            out["embeddings"] = [[list(rec["embedding"]) for _, _, rec in top]]
        if "distances" in include:
            out["distances"] = [[dist for dist, _, _ in top]]
        return out


class FakePersistentClient:
    """In-memory chromadb.PersistentClient drop-in."""

    def __init__(
        self,
        path: str,
        collections: Dict[str, FakeCollection],
        embeddings: FakeEmbeddings,
    ):
        self.path = path
        self._collections = collections
        self._embeddings = embeddings

    def get_or_create_collection(self, name: str) -> FakeCollection:
        if name not in self._collections:
            self._collections[name] = FakeCollection(
                name=name, embeddings=self._embeddings
            )
        return self._collections[name]

    def get_collection(self, name: str) -> FakeCollection:
        if name not in self._collections:
            raise KeyError(f"Collection {name} does not exist")
        return self._collections[name]

    def delete_collection(self, name: str) -> None:
        self._collections.pop(name, None)


class FakeChromaWrapper:
    """In-memory LangChain Chroma wrapper backed by FakeCollection."""

    def __init__(
        self,
        client: FakePersistentClient,
        collection_name: str,
        embedding_function: FakeEmbeddings,
    ):
        self.client = client
        self.collection_name = collection_name
        self.embedding_function = embedding_function
        self._collection = client.get_or_create_collection(collection_name)

    def add_texts(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None,
    ) -> List[str]:
        metas = metadatas or [{} for _ in texts]
        chunk_ids = ids or [f"id_{i}" for i in range(len(texts))]
        self._collection.upsert(ids=chunk_ids, documents=texts, metadatas=metas)
        return chunk_ids

    def get(
        self,
        ids: Optional[List[str]] = None,
        where: Optional[Dict[str, Any]] = None,
        include: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        return self._collection.get(ids=ids, where=where, include=include)

    def delete(self, ids: List[str]) -> None:
        self._collection.delete(ids=ids)

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 3,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[tuple[Document, float]]:
        q_emb = self.embedding_function.embed_query(query)
        raw = self._collection.query(
            query_embeddings=[q_emb],
            n_results=k,
            include=["documents", "metadatas", "distances"],
            where=filter,
        )
        results = []
        for doc, meta, dist in zip(
            raw["documents"][0], raw["metadatas"][0], raw["distances"][0]
        ):
            results.append((Document(page_content=doc, metadata=meta), float(dist)))
        return results


@pytest.fixture
def make_store(monkeypatch):
    """Factory creating an isolated MedicalVectorStore backed by FakePersistentClient."""
    shared_collections: Dict[str, FakeCollection] = {}

    def _build(
        vectors: Optional[Dict[str, List[float]]] = None,
        seed_chunks: Optional[List[Dict[str, Any]]] = None,
    ) -> MedicalVectorStore:
        fake_emb = FakeEmbeddings(vectors=vectors)

        monkeypatch.setattr(
            vs_mod.chromadb,
            "PersistentClient",
            lambda path: FakePersistentClient(path, shared_collections, fake_emb),
        )
        monkeypatch.setattr(vs_mod, "Chroma", FakeChromaWrapper)

        if seed_chunks:
            col = FakeCollection(
                name=vs_mod.CHROMA_COLLECTION_NAME, embeddings=fake_emb
            )
            col.upsert(
                ids=[c["id"] for c in seed_chunks],
                documents=[c["content"] for c in seed_chunks],
                metadatas=[c["metadata"] for c in seed_chunks],
                embeddings=[c["embedding"] for c in seed_chunks]
                if all("embedding" in c for c in seed_chunks)
                else None,
            )
            shared_collections[vs_mod.CHROMA_COLLECTION_NAME] = col

        return MedicalVectorStore(embeddings=fake_emb)

    return _build


# ---------------------------------------------------------------------------
# 1. MedicalChunk Transformation
# ---------------------------------------------------------------------------

def test_transform_kb_chunks_to_docs_preserves_metadata_and_raw_text():
    @dataclass
    class DummyChunk:
        chunk_id: str
        text: str
        metadata: Dict[str, Any] = field(default_factory=dict)
        raw_text: str = ""

    orig_meta = {"condition": "angina", "section_header": "Symptoms"}
    chunk = DummyChunk(
        chunk_id="angina_01",
        text="Context: Angina | Symptoms\nChest pain or tightness.",
        metadata=orig_meta,
        raw_text="Chest pain or tightness.",
    )

    docs = transform_kb_chunks_to_docs([chunk])
    assert len(docs) == 1
    assert docs[0]["id"] == "angina_01"
    assert docs[0]["content"] == chunk.text
    assert docs[0]["metadata"]["condition"] == "angina"
    assert docs[0]["metadata"]["raw_text"] == "Chest pain or tightness."
    assert "raw_text" not in orig_meta


# ---------------------------------------------------------------------------
# 2. Initialization, list_conditions(), Stats & clear_all()
# ---------------------------------------------------------------------------

def test_list_conditions_syncs_on_init_add_and_clear(make_store):
    seed = [
        {
            "id": "c1",
            "content": "Angina causes chest discomfort.",
            "metadata": {"condition": "Angina", "title": "Angina Pectoris"},
        },
        {
            "id": "c2",
            "content": "Gout causes joint pain.",
            "metadata": {"condition": "Gout", "title": "Gout"},
        },
    ]
    store = make_store(seed_chunks=seed)

    assert store.list_conditions() == ["angina", "angina pectoris", "gout"]

    ok = store.add_documents(
        [
            {
                "id": "c3",
                "content": "Urticaria causes raised itchy wheals.",
                "metadata": {"condition": "Urticaria", "title": "Hives"},
            }
        ]
    )
    assert ok is True
    assert store.list_conditions() == [
        "angina",
        "angina pectoris",
        "gout",
        "hives",
        "urticaria",
    ]

    stats = store.get_collection_stats()
    assert stats["count"] == 3
    assert stats["bm25_indexed_chunks"] == 3

    assert store.clear_all() is True
    assert store.list_conditions() == []
    assert store.bm25 is None


def test_ensure_bm25_fresh_rebuilds_when_dirty(make_store):
    store = make_store(
        seed_chunks=[
            {
                "id": "c1",
                "content": "Initial chunk about asthma.",
                "metadata": {"condition": "asthma"},
            }
        ]
    )
    assert store.list_conditions() == ["asthma"]

    store.vectorstore.add_texts(
        texts=["New chunk about eczema."],
        metadatas=[{"condition": "eczema"}],
        ids=["c2"],
    )
    store._bm25_dirty = True

    assert store.list_conditions() == ["asthma", "eczema"]
    assert store._bm25_dirty is False


# ---------------------------------------------------------------------------
# 3. Ingestion: add_documents & replace_source
# ---------------------------------------------------------------------------

def test_add_documents_skips_blank_chunks_and_rejects_all_blank(make_store):
    store = make_store()

    assert store.add_documents([]) is False
    assert store.add_documents([{"id": "b1", "content": "   ", "metadata": {}}]) is False

    added = store.add_documents(
        [
            {"id": "b1", "content": "", "metadata": {"condition": "ignored"}},
            {
                "id": "v1",
                "content": "Valid migraine guidance.",
                "metadata": {"condition": "migraine"},
            },
        ]
    )
    assert added is True
    assert store.bm25_ids == ["v1"]
    assert store.list_conditions() == ["migraine"]


def test_replace_source_upserts_and_removes_stale_chunks_only_for_target_source(make_store):
    store = make_store(
        seed_chunks=[
            {
                "id": "angina_old_1",
                "content": "Old angina chunk 1",
                "metadata": {"condition": "angina", "source_path": "docs/angina.md"},
            },
            {
                "id": "angina_old_2",
                "content": "Old angina chunk 2",
                "metadata": {"condition": "angina", "source_path": "docs/angina.md"},
            },
            {
                "id": "gout_keep_1",
                "content": "Unrelated gout chunk",
                "metadata": {"condition": "gout", "source_path": "docs/gout.md"},
            },
        ]
    )

    removed = store.replace_source(
        "docs/angina.md",
        [
            {
                "id": "angina_old_1",
                "content": "Updated angina chunk 1",
                "metadata": {"condition": "angina", "source_path": "docs/angina.md"},
            },
            {
                "id": "angina_new_3",
                "content": "New angina chunk 3",
                "metadata": {"condition": "angina", "source_path": "docs/angina.md"},
            },
        ],
    )

    assert removed == 1
    assert set(store.bm25_ids) == {"angina_old_1", "angina_new_3", "gout_keep_1"}


@pytest.mark.parametrize(
    "chunks,err_msg",
    [
        ([], "zero chunks"),
        (
            [{"id": "1", "content": "   ", "metadata": {"source_path": "a.md"}}],
            "blank chunks",
        ),
        (
            [
                {"id": "dup", "content": "One", "metadata": {"source_path": "a.md"}},
                {"id": "dup", "content": "Two", "metadata": {"source_path": "a.md"}},
            ],
            "Duplicate chunk IDs",
        ),
        (
            [{"id": "1", "content": "One", "metadata": {"source_path": "other.md"}}],
            "source_path='a.md'",
        ),
    ],
)
def test_replace_source_validation_errors(make_store, chunks, err_msg):
    store = make_store()
    with pytest.raises(ValueError, match=err_msg):
        store.replace_source("a.md", chunks)


# ---------------------------------------------------------------------------
# 4. Filter Resolution (_resolve_filter)
# ---------------------------------------------------------------------------

def test_resolve_filter_handles_aliases_single_multi_and_conflict():
    assert MedicalVectorStore._resolve_filter(None, None) is None
    assert MedicalVectorStore._resolve_filter({}, {}) is None
    assert MedicalVectorStore._resolve_filter({"condition": "gout"}, None) == {
        "condition": "gout"
    }
    assert MedicalVectorStore._resolve_filter(None, {"condition": "gout"}) == {
        "condition": "gout"
    }

    multi = MedicalVectorStore._resolve_filter(
        {"condition": "gout", "category": "clinical"}, None
    )
    assert multi == {"$and": [{"condition": "gout"}, {"category": "clinical"}]}

    operator_dict = {"$or": [{"condition": "gout"}, {"condition": "pseudogout"}]}
    assert MedicalVectorStore._resolve_filter(operator_dict, None) == operator_dict

    with pytest.raises(ValueError, match="either `where` or `filter`"):
        MedicalVectorStore._resolve_filter(
            {"condition": "gout"}, {"condition": "angina"}
        )


# ---------------------------------------------------------------------------
# 5. Vector-Only similarity_search
# ---------------------------------------------------------------------------

def test_similarity_search_threshold_and_error_handling(make_store, monkeypatch):
    store = make_store(
        vectors={"angina symptoms": [1.0, 0.0, 0.0, 0.0]},
        seed_chunks=[
            {
                "id": "c_close",
                "content": "Angina causes chest pain.",
                "metadata": {"condition": "angina"},
                "embedding": [0.9, math.sqrt(1 - 0.9**2), 0.0, 0.0],
            },
            {
                "id": "c_far",
                "content": "Unrelated topic.",
                "metadata": {"condition": "other"},
                "embedding": [0.0, 1.0, 0.0, 0.0],
            },
        ],
    )

    assert store.similarity_search("   ") == []

    docs = store.similarity_search("angina symptoms", k=3, score_threshold=0.55)
    assert len(docs) == 1
    assert docs[0].metadata["condition"] == "angina"
    assert docs[0].metadata["score"] == pytest.approx(0.1, abs=1e-3)

    monkeypatch.setattr(
        store.vectorstore,
        "similarity_search_with_score",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("DB offline")),
    )
    assert store.similarity_search("angina symptoms", raise_on_error=False) == []
    with pytest.raises(RetrievalError, match="Search failed"):
        store.similarity_search("angina symptoms", raise_on_error=True)


# ---------------------------------------------------------------------------
# 6. BM25 Lexical Search & Subject Gate
# ---------------------------------------------------------------------------

def test_bm25_search_subject_match_flag_and_generic_token_filter(make_store):
    store = make_store(
        seed_chunks=[
            {
                "id": "doc_subject",
                "content": "Acute gout management uses NSAIDs or colchicine.",
                "metadata": {"condition": "gout", "title": "Gout Treatment"},
            },
            {
                "id": "doc_body_only",
                "content": "Unlike gout, osteoarthritis is a degenerative joint condition.",
                "metadata": {"condition": "osteoarthritis", "title": "Osteoarthritis"},
            },
            {
                "id": "doc_unrelated",
                "content": "Dietary fiber supports digestive health.",
                "metadata": {"condition": "fiber", "title": "Dietary Fiber"},
            },
        ]
    )

    hits = store._bm25_search("gout treatment", top_n=5)
    by_id = {cid: (score, subj_match) for cid, score, subj_match in hits}

    assert "doc_subject" in by_id
    assert by_id["doc_subject"][1] is True

    assert "doc_body_only" in by_id
    assert by_id["doc_body_only"][1] is False

    assert "doc_unrelated" not in by_id

    # Query with ONLY generic words ("symptoms treatment"): _bm25_search falls back to
    # stemmed overlap (matching "Treatment" in doc_subject's title), while subject_match
    # stays False so hybrid_search will not admit it without vector support.
    generic_hits = store._bm25_search("symptoms treatment", top_n=5)
    assert len(generic_hits) == 1
    assert generic_hits[0][0] == "doc_subject"
    assert generic_hits[0][2] is False

# ---------------------------------------------------------------------------
# 7. Hybrid Search: Subject Gate, RRF Fusion, MMR Diversity & Validation
# ---------------------------------------------------------------------------

def test_hybrid_search_parameter_validation(make_store):
    store = make_store()

    assert store.hybrid_search("", k=3) == []
    assert store.hybrid_search("angina", k=0) == []

    with pytest.raises(ValueError, match="rrf_k"):
        store.hybrid_search("angina", rrf_k=0)
    with pytest.raises(ValueError, match="lambda_mult"):
        store.hybrid_search("angina", lambda_mult=1.5)
    with pytest.raises(ValueError, match="score_threshold"):
        store.hybrid_search("angina", score_threshold=-0.1)
    with pytest.raises(ValueError, match="score_threshold"):
        store.hybrid_search("angina", score_threshold=float("nan"))


def test_hybrid_search_subject_gate_admits_lexical_subject_but_blocks_body_only_lexical(
    make_store,
):
    store = make_store(
        vectors={"colchicine dosing": [1.0, 0.0, 0.0, 0.0]},
        seed_chunks=[
            {
                "id": "c_subj",
                "content": "Colchicine dosing for acute flares requires renal adjustment.",
                "metadata": {"condition": "colchicine", "title": "Colchicine"},
                "embedding": [0.0, 1.0, 0.0, 0.0],
            },
            {
                "id": "c_body",
                "content": "Pericarditis therapy may include colchicine alongside aspirin.",
                "metadata": {"condition": "pericarditis", "title": "Pericarditis"},
                "embedding": [0.0, 1.0, 0.0, 0.0],
            },
        ],
    )

    results = store.hybrid_search("colchicine dosing", k=3, score_threshold=0.65)
    assert len(results) == 1
    assert results[0].metadata["_chunk_id"] == "c_subj"
    assert "bm25_score" in results[0].metadata
    assert "score" not in results[0].metadata


def test_hybrid_search_rrf_boosts_dual_hit_above_vector_only(make_store):
    store = make_store(
        vectors={"angina": [1.0, 0.0, 0.0, 0.0]},
        seed_chunks=[
            {
                "id": "c_vec_only",
                "content": "Myocardial ischemia reduces oxygen delivery to heart muscle.",
                "metadata": {"condition": "ischemia", "title": "Cardiac Ischemia"},
                "embedding": [0.85, math.sqrt(1 - 0.85**2), 0.0, 0.0],
            },
            {
                "id": "c_dual",
                "content": "Angina causes chest pressure triggered by exertion.",
                "metadata": {"condition": "angina", "title": "Angina"},
                "embedding": [0.75, math.sqrt(1 - 0.75**2), 0.0, 0.0],
            },
        ],
    )

    results = store.hybrid_search("angina", k=2, score_threshold=0.65, lambda_mult=1.0)
    assert [r.metadata["_chunk_id"] for r in results] == ["c_dual", "c_vec_only"]
    assert results[0].metadata["rrf_score"] > results[1].metadata["rrf_score"]
    assert "score" in results[0].metadata and "bm25_score" in results[0].metadata
    assert "score" in results[1].metadata and "bm25_score" not in results[1].metadata


def test_hybrid_search_mmr_diversifies_near_duplicate_embeddings(make_store):
    store = make_store(
        vectors={"angina management": [1.0, 0.0, 0.0, 0.0]},
        seed_chunks=[
            {
                "id": "c1",
                "content": "Angina management with sublingual nitroglycerin.",
                "metadata": {"condition": "angina"},
                "embedding": [0.95, math.sqrt(1 - 0.95**2), 0.0, 0.0],
            },
            {
                "id": "c2",
                "content": "Angina management using sublingual nitroglycerin tablets.",
                "metadata": {"condition": "angina"},
                "embedding": [0.94, math.sqrt(1 - 0.94**2), 0.0, 0.0],
            },
            {
                "id": "c3",
                "content": "Angina management via lifestyle modification and beta-blocker therapy.",
                "metadata": {"condition": "angina"},
                "embedding": [0.88, 0.0, math.sqrt(1 - 0.88**2), 0.0],
            },
            {
                "id": "c4",
                "content": "Angina diagnostic exercise stress testing overview.",
                "metadata": {"condition": "angina"},
                "embedding": [0.70, math.sqrt(1 - 0.70**2), 0.0, 0.0],
            },
        ],
    )

    diverse = store.hybrid_search(
        "angina management", k=2, score_threshold=0.65, lambda_mult=0.25
    )
    assert [r.metadata["_chunk_id"] for r in diverse] == ["c1", "c3"]

    pure_relevance = store.hybrid_search(
        "angina management", k=2, score_threshold=0.65, lambda_mult=1.0
    )
    assert [r.metadata["_chunk_id"] for r in pure_relevance] == ["c1", "c2"]

def test_hybrid_search_metadata_filter_and_error_handling(make_store, monkeypatch):
    store = make_store(
        vectors={"vitamin d": [1.0, 0.0, 0.0, 0.0]},
        seed_chunks=[
            {
                "id": "nut_1",
                "content": "Vitamin D dietary intake and fortified foods.",
                "metadata": {"condition": "vitamin d", "category": "nutrition"},
                "embedding": [0.9, math.sqrt(1 - 0.9**2), 0.0, 0.0],
            },
            {
                "id": "clin_1",
                "content": "Vitamin D deficiency clinical bone assessment.",
                "metadata": {"condition": "vitamin d", "category": "clinical"},
                "embedding": [0.92, math.sqrt(1 - 0.92**2), 0.0, 0.0],
            },
        ],
    )

    filtered = store.hybrid_search(
        "vitamin d",
        k=3,
        where={"category": "nutrition"},
    )
    assert [r.metadata["_chunk_id"] for r in filtered] == ["nut_1"]

    monkeypatch.setattr(
        store.embeddings,
        "embed_query",
        lambda q: (_ for _ in ()).throw(RuntimeError("Embedding crash")),
    )
    assert store.hybrid_search("vitamin d", raise_on_error=False) == []
    with pytest.raises(RetrievalError, match="Hybrid search failed"):
        store.hybrid_search("vitamin d", raise_on_error=True)