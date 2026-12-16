# 🩺 MediQwen: Edge Multimodal Clinical AI

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20FSM-orange.svg)](https://github.com/langchain-ai/langgraph)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20Inference-black.svg)](https://ollama.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20UI-FF4B4B.svg)](https://streamlit.io/)

MediQwen is a **privacy-first, edge-oriented clinical AI research prototype** powered by **Qwen 3.5**, **Ollama**, and **LangGraph**. It accepts text and clinical images, applies safety and risk checks, and can retrieve supporting information from a local medical knowledge base.

> **Project status:** Research and educational prototype and not a medical device. It does not diagnose conditions or replace qualified medical professionals.

---

## Overview

Access to qualified healthcare professionals, diagnostic resources, and reliable internet connectivity can be limited in remote and low-resource regions, including rural Himalayan communities in Nepal. MediQwen **could help address some access and information gaps** by bringing locally executed AI-assisted triage and clinical information support to edge hardware.

The core language-model inference runs locally through Ollama. The workflow combines deterministic state transitions, text-and-image handling, BGE-based scope classification for text-only requests, risk assessment, retrieval-augmented generation (RAG), and safety guardrails.

MediQwen supports two operating modes:

- **Offline mode:** Uses the local model and local knowledge base. No web search is attempted. If relevant local evidence is unavailable, the system should communicate that limitation rather than invent supporting information.
- **Online mode:** Can use configured, allowlisted web sources as a retrieval fallback when local evidence is insufficient. Search queries and page requests are sent to external services, so online mode should be used only when that external access is acceptable.

The project is designed to keep patient prompts and images within the local inference pipeline. This does not mean every operation in online mode is fully local: online retrieval necessarily involves external network requests.

## Features

- 🔒 **Local LLM inference:** Runs Qwen 3.5 through Ollama eliminating dependency on hosted LLM APIs.
- 🧠 **LangGraph finite-state workflow:**  Uses explicit routing and stateful dialogue handling for multi-turn conversations.
- 📚 **Hybrid Local RAG:** Combines BAAI/bge-large-en-v1.5 embeddings, ChromaDB, and BM25-based retrieval with Reciprocal Rank Fusion (RRF) to retrieve relevant evidence from a locally stored medical knowledge base.
- 📷 **Text-and-image clinical input:**  Processes clinical images through normalization, aspect-ratio-preserving resizing, and PNG/Base64 preparation for the local vision-language model.
- 🎯 **Semantic Scope Classification:**  Uses BGE embedding similarity and contextual follow-up handling to classify requests into MEDICAL, NUTRITION, CASUAL, and OUT_OF_SCOPE categories.
- 🚨 **Semantic Risk Classification:**  Reuses the BGE embedding model to classify clinical queries across five risk levels: EMERGENCY, HIGH, MEDIUM, LOW, and EDUCATIONAL.
-  🔤 **Fuzzy typo clarification:**  Matches misspelled clinical or nutrition terms against indexed knowledge-base conditions and confirms user intent before running retrieval or generation.
- 🌐 **Optional trusted web fallback:**  In online mode, searches configured medical or nutrition sources when local retrieval is insufficient.
-✅ **Evidence Validation:**  Checks retrieved passages for relevance and sufficient supporting evidence before generation, helping reduce unsupported responses.
- 🧩 **Stage-specific Markdown skills:**  Dynamically loads modular prompt instructions to govern tone, triage structure, and grounding rules.
- ⚡ **Local Web-content caching:**  Stores eligible retrieved web content locally to reduce repeated retrieval work.
- 🛡️ **Layered Safety Arthictecture:**  Applies input guardrails, clinical risk classification, emergency escalation, and controlled refusal paths.
- 📊 **Streamlit interface and FastAPI backend:**  Provides an interactive dashboard and an API server.
- 🧪 **Evaluation and regression tooling:**  Includes unit and graph integration tests, classifier evaluation notebooks, error analysis, regression testing, and a LangSmith-connected benchmark workflow.


---

## System Architecture

```mermaid
flowchart TD
    A(["User Input<br/>Text and/or Image"])

    subgraph S1["1. Input Processing & Routing"]
        DM["Dialogue Manager<br/>FSM & Input Guardrails"]
        MMP["Multimodal Processor<br/>Image Normalization & Base64"]

        A --> DM
        DM -->|Blocked| REF["Safe Refusal"]
        DM -->|Chat| GEN["Local Qwen Generator"]
        DM -->|Clinical Text| CLF["Risk Classifier"]
        DM -->|Image Input| MMP
        MMP --> CLF
    end

    subgraph S2["2. Clinical Analysis"]
        VSE["Stage 1: Visual Subject Extractor"]
        CLF -->|Text: No Retrieval| GEN
        CLF -->|Text: Retrieval Required| RET["Evidence Retrieval"]
        CLF -->|Image Attached| VSE

        VSE -->|Non-medical Image| REF
        VSE -->|Visual-only: No Retrieval| GEN
        VSE -->|Medical / Uncertain: Retrieval Required| RET
    end

    subgraph S3["3. Evidence Retrieval & Validation"]
        RET["Local Hybrid Retriever<br/>ChromaDB + BM25"]
        WEB["Allowlisted Web Fallback<br/>Evidence Validation"]

        RET -->|Trusted Local Evidence<br/>or Offline Partial Evidence| GEN
        RET -->|Missing / Unverified<br/>Online Mode| WEB
        RET -->|Offline Miss<br/>Multimodal or Emergency| GEN
        RET -->|Offline Miss<br/>Non-emergency Text| REF

        WEB -->|Verified Context<br/>Multimodal or Emergency| GEN
        WEB -->|Unverified<br/>Non-emergency Text| REF
    end

    subgraph S4["4. Response Generation"]
        GEN["Local Qwen 3.5 via Ollama<br/>Evidence-Grounded Generation"]
        OUT(["Final Response"])
        GEN --> OUT
        REF --> OUT
    end

    classDef input fill:#e8f0fe,stroke:#4285f4,color:#174ea6
    classDef process fill:#e8f5e9,stroke:#43a047,color:#1b5e20
    classDef retrieval fill:#fff3e0,stroke:#fb8c00,color:#8a4b08
    classDef output fill:#ede7f6,stroke:#7e57c2,color:#4527a0
    classDef safety fill:#fce8e6,stroke:#e53935,color:#b71c1c

    class A input
    class DM,MMP,CLF,VSE process
    class RET,WEB retrieval
    class GEN,OUT output
    class REF safety
```


---

## ⚙️ Processing Pipeline

### 1. Dialogue Management and Input Safety

Every request first passes through shared input guardrails and the dialogue manager, which determine whether and how the request should proceed.

- **Input Safety:** Blocked or unsafe requests follow a controlled refusal path.
- **Text-Only Routing:** Safe text requests proceed through scope classification, typo clarification, and dialogue-context resolution.
- **Multimodal Routing:** Requests containing an image enter the dedicated image-processing branch.
- **Context Continuity:** Relevant follow-up questions retain the active `clinical_subject` to maintain conversational context.
- **Context Reset:** New, unrelated requests clear stale clinical context to prevent information from previous topics from affecting subsequent interactions.

### 2. BGE Scope Classification and Typo Clarification

For safe text-only requests, `BGEScopeClassifier` (`src/classifier/scope_classifier.py`) encodes the query using `BAAI/bge-large-en-v1.5` and compares it against predefined intent prototypes. A contextual gating layer (`classify_scope_with_gate`) then determines the final routing decision.

The classifier supports four scope categories:

- `MEDICAL`
- `NUTRITION`
- `CASUAL`
- `OUT_OF_SCOPE`

Before retrieval or generation, the gating layer also handles:

- **Typo and Ambiguity Clarification:** Detects potentially misspelled medical or nutrition terms and ambiguous inputs, asking for clarification before proceeding with knowledge-base retrieval or response generation.
- **Context Continuity:** Resolves relevant follow-up questions using the active clinical subject while ensuring explicit technical, casual, or out-of-scope requests take precedence over stale clinical context.

Image-containing requests follow the dedicated multimodal branch rather than this text-only BGE scope classification step.

### 3. BGE Clinical Risk Assessment

The clinical risk classifier (`src/classifier/risk_classifier.py`) reuses the same `BAAI/bge-large-en-v1.5` embedding model to assess clinical queries across five risk levels:

| Example request | Illustrative risk level |
|---|---|
| "What is high blood pressure?" | `EDUCATIONAL` |
| "He has a small wound." | `LOW` |
| "I have a rash." | `MEDIUM` |
| "My rash is spreading rapidly with a fever." | `HIGH` |
| "I have crushing chest pain." | `EMERGENCY` |

- **Emergency Escalation:** `EMERGENCY` classifications immediately activate emergency guidance, which remains available even if visual processing or evidence retrieval fails.
- **Risk-Based Response Handling:** `HIGH`, `MEDIUM`, `LOW`, and `EDUCATIONAL` classifications determine the level of caution, escalation prompts, and response framing used during generation.

### 4. Multimodal Processing

When an image is attached, the multimodal branch coordinates visual assessment, retrieval decisions, and local vision-language generation.

- **Context Isolation:** Clears stale clinical subjects when entering `multimodal_triage`, unless the user explicitly refers to a finding from a previous turn.
- **Image Normalization:** Validates and resizes images while preserving their original aspect ratios.
- **Payload Preparation:** Converts processed images into PNG/Base64 payloads for local Ollama inference.
- **Stage-1 Visual Screening:** Uses the local vision-language model to classify images as medical, non-medical, or uncertain, and extract tentative visual observations.
- **Intent-Based Retrieval:** Uses `multimodal_intent.py` to distinguish visual-only requests from clinical information requests and determine whether retrieval is necessary.
- **User Hypothesis Precedence:** Prioritizes explicit condition hypotheses in the user's query over tentative visual labels when selecting the retrieval subject, including compound questions.
- **Subject Reconciliation:** Uses `SUBJECT_ALIAS_GROUPS` to reconcile clinical and common terms (e.g., "hives" and "urticaria") across visual observations, user queries, and retrieved evidence.
- **Visual Uncertainty Handling:** Keeps tentative visual observations separate from retrieval subjects and never treats extracted labels as confirmed diagnoses.
- **Graceful Evidence Fallback:** If local retrieval and optional web search fail to provide sufficient evidence, continues to multimodal generation with an explicit evidence limitation rather than failing closed.
- **Skill-Guided Generation:** Uses the local Qwen model guided by `multimodal_triage.md` to interpret the original image, user query, visual observations, and available medical evidence while communicating uncertainty and avoiding definitive image-based diagnoses.
- **Direct Visual Generation:** When retrieval is unnecessary, proceeds directly to cautious image-based observation generation.

### 5. Retrieval-Augmented Generation (RAG)

MediQwen uses a local, privacy-first Retrieval-Augmented Generation (RAG) pipeline to support clinical responses with relevant information from a curated medical knowledge base.

The retrieval architecture combines dense semantic search using BGE embeddings with BM25 lexical search, followed by Reciprocal Rank Fusion (RRF) and Maximal Marginal Relevance (MMR) to combine and diversify retrieved passages.

The pipeline consists of two main stages: **offline knowledge-base preparation and indexing** and **runtime hybrid retrieval**.

#### 5.1 Knowledge-Base Preparation and Indexing

Medical reference documents are processed and indexed before runtime:

1. **Document Preparation:** Medical references are normalized into clean Markdown while preserving section hierarchies and heading context.
2. **Semantic Chunking:** Documents are divided into focused passages with unique SHA-256 identifiers, contextual headers, and descriptive metadata.
3. **Embedding Generation:** `BAAI/bge-large-en-v1.5` generates 1024-dimensional embeddings locally, using automatic hardware acceleration (`auto` device selection).
4. **Persistent Storage:** Text chunks, embeddings, and source metadata are stored in ChromaDB's local `medical_kb` collection.

#### 5.2 Context-Aware Query Resolution

MediQwen centralizes query preparation through a dedicated `QueryIntent` engine (`src/tools/helpers.py`).

- **Subject Tracking:** Resolves context-dependent follow-up questions using the active `clinical_subject` (e.g., *"How is it treated at home?"* → `"urticaria treatment"`).
- **Visual Alignment:** Uses tentative subjects extracted during multimodal processing to establish the initial `clinical_subject` for subsequent clinical retrieval.
- **Scope Filtering:** Clears query intent for non-medical and out-of-scope requests, preventing stale context from influencing subsequent retrieval.

#### 5.3 Hybrid Retrieval: BGE + BM25 + RRF + MMR

The `MedicalVectorStore.hybrid_search()` method implements a multi-stage retrieval strategy:

1. **Dense Semantic Search (BGE + ChromaDB):** Retrieves semantically relevant candidates using normalized query embeddings. Candidate retrieval uses an adaptive pool size ($\max(k \times 4, 20)$) and a distance threshold ($d \leq 0.65$), where lower distances indicate greater similarity.
2. **Lexical Search (BM25):** Searches an in-memory BM25 index built from the persistent ChromaDB collection to capture exact clinical terminology. A subject-matching gate checks candidate chunk titles and condition metadata to reduce irrelevant matches.
3. **Reciprocal Rank Fusion (RRF):** Combines dense and lexical rankings using reciprocal rank scores (`rrf_k = 60`), avoiding direct comparisons between incompatible vector distances and BM25 scores.
4. **Maximal Marginal Relevance (MMR):** Re-ranks fused candidates using embedding similarity (`lambda_mult = 0.7`) to reduce redundant passages while improving evidence diversity.

The final retrieval payload contains the top candidate passages (`k=3` by default), along with source metadata such as vector distance, BM25 score, RRF rank, and chunk identifiers.

#### 5.4 Local Retrieval Miss Handling and Emergency Override

When local retrieval returns no candidates that satisfy the configured distance threshold, MediQwen determines the next step based on runtime mode and clinical risk level.

- **Online Mode:** Routes the request to the trusted web fallback stage (Section 6) before evidence validation.
- **Offline Mode:** Disables external searches and routes the request to a controlled limitation or refusal response, informing the user that relevant offline references are unavailable.
- **Emergency Override:** Acute `EMERGENCY` classifications (e.g., stroke indicators or anaphylaxis) activate emergency guidance independently of retrieval success, ensuring that missing evidence does not suppress critical safety instructions.

#### 5.5 Why This Architecture Matters

- **Offline-First Resilience:** Local BGE embeddings, persistent ChromaDB storage, and in-memory BM25 search support retrieval without cloud dependencies.
- **Shared Encoder Efficiency:** Reusing `BAAI/bge-large-en-v1.5` across scope classification, risk classification, and dense retrieval avoids maintaining separate embedding models.
- **Complementary Retrieval:** Dense search captures semantic meaning, while BM25 improves matching of exact clinical terms and medication names.
- **Rank Fusion and Diversification:** RRF combines different retrieval rankings, while MMR reduces redundant passages in the final context.
- **Stateful Context Management:** Centralized `QueryIntent` handling keeps follow-up questions and image-assisted retrieval aligned with the active clinical subject.
- **Source Traceability:** Retrieved passages retain source information and metadata, including organization and trust scores, to support evidence attribution.

> **Disclaimer:** MediQwen is a research and educational prototype, not a diagnostic system or production-ready medical device. Retrieval can improve access to supporting medical references but does not guarantee clinical accuracy or replace professional medical evaluation.

### 6. Optional Web Fallback and Caching

When local retrieval does not provide sufficient relevant evidence, MediQwen can optionally use trusted web sources in online mode.

- **Online Retrieval:** `MedicalWebScraper` performs isolated, per-domain searches across configured clinical (`nhs.uk`, `who.int`, `mayoclinic.org`) and nutrition (`healthline.com`, `hsph.harvard.edu`, `webmd.com`) sources. It validates redirected URLs and HTML content before preparing the retrieved information as runtime Markdown context.
- **Offline Handling:** No external web searches are performed. If local evidence is insufficient, MediQwen returns a controlled limitation or fallback response.
- **Local Web Caching:** Eligible retrieved content is cleaned, structured, filtered, and cached locally to reduce repeated searches and retrieval overhead.

Allowlisting helps restrict retrieval to selected sources but does not guarantee that every page is accurate, current, accessible, or appropriate for a particular clinical question. Retrieved content still undergoes evidence validation before generation.

### 7. Evidence Validation

Before retrieved context reaches the language model, passages from either local hybrid search or the web fallback pass through an evidence validation stage.

- **Relevance Assessment:** Evaluates passage relevance, ranking, and alignment with the resolved clinical query.
- **Evidence Filtering:** Filters out weak, unrelated, or insufficiently supported passages before generation.
- **Insufficient Evidence Handling:** Routes requests to a controlled limitation or refusal response when retrieved passages do not meet the required evidence threshold, helping prevent unsupported clinical claims.

### 8. Stage-Specific Skill Selection and Response Generation

The generation node (`src/agent/nodes/generation.py`) uses `src/agent/skills_loader.py` to load the appropriate Markdown skill from `config/skills/` based on the active route and risk level.

The selected skill guides local Qwen 3.5 (via Ollama) in generating responses using the resolved query, validated evidence, risk metadata, and image payload (if present).

Generated responses then pass through output safety guardrails (`src/safety/guardrails.py`) to help ensure they:

- Remain grounded in validated evidence.
- Communicate uncertainty and avoid unsupported diagnoses.
- Preserve emergency guidance.
- Clearly state when supporting evidence is unavailable.
- Encourage appropriate professional assessment and emergency care.

---
```
MediQwen/
│
├── app/
│   ├── api_server.py                   # FastAPI endpoints for inference, health checks, and session handling
│   └── streamlit_interface.py          # Local web UI for interactive text and image medical queries
│
├── config/
│   ├── __init__.py                     # Exposes configuration constants at package level
│   ├── settings.py                     # Central paths, model names, thresholds, keyword sets, and regexes
│   └── skills/
│       ├── casual_chat.md              # Prompt instructions for non-clinical conversational replies
│       ├── clinical_triage.md          # Prompt instructions for symptom assessment and care guidance
│       ├── multimodal_triage.md        # Prompt instructions for image-assisted dermatology/visual triage
│       └── evidence_synthesis.md       # Prompt instructions for grounded RAG answer synthesis
│
├── chroma_db/                          # Persistent ChromaDB vector store directory (populated by Notebook 1)
│
├── data/
│   ├── knowledge_base/                 # Curated clinical and nutrition source documents
│   └── test_assets/                    # Sample images and fixtures for multimodal testing
│
├── src/
│   ├── agent/
│   │   ├── __init__.py                 # Exports compiled LangGraph agent entrypoints
│   │   ├── graph.py                    # Defines LangGraph state machine nodes and conditional routing edges
│   │   ├── state.py                    # TypedDict schema for conversation state, risk, scope, and evidence
│   │   ├── skills_loader.py            # Loads stage-specific Markdown skill prompts from config/skills/
│   │   └── nodes/
│   │       ├── __init__.py             # Re-exports graph node callables for graph assembly
│   │       ├── _shared.py              # Lazy singletons for embeddings, classifiers, vector store, and tools
│   │       ├── classification.py       # Scope gating, clinical risk triage, subject resolution, and clarification
│   │       ├── dialogue_manager.py     # Node 1 FSM for safety boundaries, multimodal context, and routing state
│   │       ├── image.py                # Image preprocessing and Stage-1 tentative visual subject extraction
│   │       ├── retrieval.py            # Executes local hybrid search, evidence validation, and web fallback
│   │       └── generation.py           # Synthesizes grounded responses, safe refusals, and output safety checks
│   │
│   ├── classifier/
│   │   ├── __init__.py                 # Exports risk and scope classifiers and public routing gates
│   │   ├── base.py                     # Shared BGE prototype embedding, cosine scoring, and margin base class
│   │   ├── risk_classifier.py          # Emergency rules + BGE semantic clinical risk triage
│   │   └── scope_classifier.py         # Domain routing (MEDICAL/NUTRITION/CASUAL/OOS) + follow-up detection
│   │
│   ├── models/
│   │   ├── __init__.py                 # Exports embedding loaders and vector helpers
│   │   └── embeddings.py               # Shared BAAI/bge-large-en-v1.5 loader and L2 normalization utility
│   │
│   ├── rag/
│   │   ├── __init__.py                 # Exports RAG ingestion, storage, and validation interfaces
│   │   ├── vector_store.py             # ChromaDB + BM25 hybrid retrieval with RRF, MMR, and condition cache
│   │   ├── knowledge_base.py           # Parses and chunks raw medical documents into MedicalChunk records
│   │   └── evidence_validator.py       # Verifies chunk subject/header coverage (SUFFICIENT/PARTIAL/INSUFFICIENT)
│   │
│   ├── safety/
│   │   ├── __init__.py                 # Exports input/output safety guardrail functions
│   │   └── guardrails.py               # Regex/policy checks for prompt injection, self-harm, and unsafe advice
│   │
│   ├── tools/
│   │   ├── __init__.py                 # Exports shared NLP, intent, clarification, and scraping helpers
│   │   ├── text_utils.py               # NFKC normalization, stemming, tokenizers, keyword & host matchers
│   │   ├── intent_resolver.py          # Extracts query intents/locations and builds local/web search queries
│   │   ├── multimodal_intent.py        # Visual observation gating, proposed-condition extraction, and alias rules
│   │   ├── subject_clarifier.py        # Harvests fuzzy KB typo suggestions and classifies user confirmations
│   │   └── web_scraper.py              # Whitelisted medical/nutrition web search and HTML-to-Markdown scraper
│   │
│   └── preprocessing/
│       ├── __init__.py                 # Exports image preprocessing utilities
│       └── image_processor.py          # Validates, resizes, and encodes uploaded images for multimodal inference
│
├── tests/
│   ├── benchmark/
│   │   ├── __init__.py                 # Benchmark package marker
│   │   └── evaluate_pipeline.py        # 16-scenario end-to-end latency, grounding, and routing benchmark runner
│   │
│   ├── integration/
│   │   ├── __init__.py                 # Integration test package marker
│   │   └── test_graph.py               # Full multi-turn LangGraph execution and routing integration tests
│   │
│   └── unit/
│       ├── __init__.py                 # Unit test package marker
│       ├── test_agent_nodes.py         # Dialogue manager FSM, Stage-1 vision, web cache gating, and generation tests
│       ├── test_api_server.py          # FastAPI request validation, status codes, and payload schema tests
│       ├── test_guardrails.py          # Input/output safety filter and obfuscation bypass tests
│       ├── test_evidence_validation.py # Subject rank gating, header regex matching, and SUFFICIENT/PARTIAL logic
│       ├── test_graph_routing.py       # Conditional edge routing across scope, risk, clarification, and fallback
│       ├── test_typo_clarification.py  # Fuzzy KB condition matching, ambiguity handling, and reply classification
│       ├── test_intent_resolver.py     # Intent extraction, location formatting, pronoun merge, and multimodal gating
│       ├── test_text_utils.py          # Input normalization, stemming, phrase keyword matching, and host checks
│       ├── test_vector_store.py        # Hybrid RRF/MMR fusion, BM25 subject gate, and list_conditions() sync
│       └── test_web_scraper.py         # Post-redirect domain guard, Content-Type filtering, and section chunking
│
├── notebooks/
│   ├── 01_ingestion_and_retrieval.ipynb # Knowledge-base ingestion, chunking, indexing, and retrieval validation
│   ├── 02_agent_nodes_validation.ipynb # Interactive validation of LangGraph node transitions
│   ├── 03_scope_classifier.ipynb       # Prototype tuning and confusion matrix for BGEScopeClassifier
│   ├── 04_risk_classifier.ipynb        # Emergency rule and prototype evaluation for RiskClassifier
│   └── 05_quality_evaluation.ipynb     # End-to-end response quality and grounding evaluation
│
├── Modelfile                           # Ollama model definition and inference parameters
├── requirements.txt                    # Pinned Python dependencies
├── .env                                # Local environment variables and API/runtime overrides
├── pyproject.toml                      # Build configuration, pytest paths, and linter settings
└── README.md                           # Architecture overview, setup steps, and usage guide

```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/SantosRana/MediQwen.git
cd MediQwen
```

### 2. Create and activate a virtual environment

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies and the local package

```bash
pip install -r requirements.txt
pip install -e .
```

### 4. Install and start Ollama

Install Ollama for your operating system and ensure its local service is running.

### 5. Create the MediQwen model

```bash
ollama create mediqwen:latest -f Modelfile
```

---

## Run the Application

### Ingest the Knowledge base (Required first-time setup)

Before starting the FastAPI server or Streamlit interface, you must run notebooks/01_ingestion_and_retrieval.ipynb top-to-bottom. This notebook parses the medical and nutrition documents in data/knowledge_base/, generates BAAI/bge-large-en-v1.5 embeddings, and populates the persistent ChromaDB store (chroma_db/). Without running Notebook 1 first, local vector and BM25 retrieval will have no indexed documents.

### Start the FastAPI backend

```bash
python -m uvicorn app.api_server:server --reload --port 8000
```

### Launch the Streamlit interface

```bash
streamlit run app/streamlit_interface.py
```

---

## Testing and Evaluation

### Run unit and integration tests

```bash
pytest tests/unit tests/integration -v
```

### Run the evaluation pipeline

```bash
python tests/benchmark/evaluate_pipeline.py
```

`tests/benchmark/evaluate_pipeline.py` is also imported and evaluated from `notebooks/04_quality_evaluation.ipynb` for interactive diagnostics and report generation.

The deterministic unit and integration suites mock external HTTP, DDGS, and LLM calls to test core component boundaries:

- **Safety & Routing:** Input/output guardrails, Dialogue Manager state transitions, LangGraph edge routing, multi-turn state, fallbacks, and emergency escalation (`test_guardrails.py`, `test_agent_nodes.py` `test_graph_routing.py`, `test_graph.py`).
- **Query, Multimodal & Clarification:** Text normalization, follow-up subject resolution, and fuzzy typo confirmation (`test_text_utils.py`, `test_intent_resolver.py`, `test_typo_clarification.py`).
- **RAG & Web Fallback:** Hybrid RRF/MMR retrieval, BM25 gating, evidence validation, and post-redirect web scraping (`test_vector_store.py`, `test_evidence_validation.py`, `test_web_scraper.py`).
- **API Layer:** FastAPI request validation and response schemas (`test_api_server.py`).


### Interactive notebooks

- **`01_ingestion_and_retrieval.ipynb`:** Knowledge-base preparation, document chunking, embedding, ChromaDB indexing, retrieval checks and evidence validation.
- **`02_agent_nodes_validation.ipynb`:** Agent-node validation, multimodal triage, web fallback, offline fallback, and safety-path checks.
- **`03_scope_classifier.ipynb`:** BGE scope-classifier analysis, threshold tuning, and decision-gate evaluation.
- **`04_risk_classifier.ipynb`:** Emergency rule verification and five-tier semantic prototype evaluation for RiskClassifier
- **`05_quality_evaluation.ipynb`:** Guardrail diagnostics, risk triage evaluation, multimodal checks, and benchmark execution.

---

## Evaluation Snapshot

The following figures are reported from the project's evaluation runs; they are experimental results, not a guarantee of clinical performance.

### BGE Scope Classifier Evaluation

**300 benchmark queries (270 labeled + 30 ambiguous/no-context)**

- **Combined benchmark score:** 98.33% (295 / 300).
- **Labeled scope accuracy (n=270):** 98.15% with gating (265 / 270) vs. 94.44% raw BGE (255 / 270) — Macro F1: 0.9821, Weighted F1: 0.9815.
- **Query breakdown:** 98.50% on standalone queries (197 / 200) and 97.14% on contextual follow-ups (68 / 70).
- **Latency (n=300):** 53.20 ms mean (p50: 50.78 ms, p95: 64.87 ms).

### BGE Clinical Risk Classifier Evaluation

**100 stratified clinical queries (20 per tier: EMERGENCY, HIGH, MEDIUM, LOW, EDUCATIONAL)**

- **Risk triage accuracy (n=100):** 93.00% with gating (93 / 100) vs. 83.00% raw BGE (83 / 100) — Macro F1: 0.9293 (non-overlapping n=84: 92.86% gated vs. 80.95% raw BGE).
- **Query breakdown:** 92.68% on standalone queries (76 / 82), 90.91% on contextual/worsening queries (10 / 11).

### LangGraph Pipeline and Regression Evaluation

- **Reported evaluator result:** 16 / 16 regression scenarios passed.
- **Layer 1 guardrail interception:** reported below 10 ms in the evaluated setup.
- **Cached web-RAG latency:** approximately 140 ms in the evaluated setup.

Performance depends on hardware, model configuration, cache state, and external service availability. These measurements should be reproduced in the target environment before being used as deployment claims.

---

## Demo

A recorded demonstration of the Streamlit interface:

- [View MediQwen Demo](https://drive.google.com/file/d/1qt0OnYEFg6C8uda7JebMu3XLEUIoeBm0/preview)

---

## Technology Stack

| Component | Technology |
|---|---|
| Vision-language model | Qwen 3.5 |
| Agent framework | LangGraph |
| Vector database | ChromaDB |
| Embedding model | BAAI/bge-large-en-v1.5 |
| Local inference | Ollama |
| User interface | Streamlit |
| API | FastAPI |
| Evaluation | LangSmith |
| Language | Python 3.10+ |

---

## Privacy

MediQwen is designed to support local processing:

- **Local inference:** Prompts and image inputs are sent to the locally running Ollama model rather than a hosted LLM API.
- **Local retrieval:** The medical knowledge base and ChromaDB vector store are maintained locally.
- **Offline operation:** When offline mode is selected, web retrieval is not used.
- **Online retrieval:** Online mode sends search queries and page requests to external services. Avoid online mode when that external access is not acceptable for the data being processed.

Local model inference should not be interpreted as a guarantee that every application component, log, or optional online operation is automatically private. Review configuration, logging, network behavior, and data handling before using real patient information.

---

## Disclaimer

MediQwen is intended for **research and educational purposes only**.

It is **not a medical device**, does **not provide a medical diagnosis**, and is **not a substitute for professional medical advice, diagnosis, or treatment**. It must not be relied upon for emergency decision-making. Users should contact local emergency services for urgent or life-threatening situations and consult qualified healthcare professionals for clinical decisions.

---

## Future Work

- Expand the offline medical knowledge base and improve coverage.
- Strengthen semantic safety and prompt-injection detection beyond fixed patterns.
- Improve multimodal clinical reasoning and uncertainty communication.
- Improve retrieval evaluation, evidence ranking, and source-quality assessment.
- Add multilingual query and response support.
- Optimize deployment for lower-power edge hardware.
- Explore human-in-the-loop clinical review workflows.
- Expand unit, integration, and regression coverage across web retrieval, RAG, and multimodal processing.
