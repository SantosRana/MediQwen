# 🩺 MediQwen: Edge Multimodal Clinical AI

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20FSM-orange.svg)](https://github.com/langchain-ai/langgraph)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20Inference-black.svg)](https://ollama.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20UI-FF4B4B.svg)](https://streamlit.io/)

MediQwen is a **privacy-first, edge-oriented clinical AI research prototype** powered by **Qwen 3.5**, **Ollama**, and **LangGraph**. It accepts text and clinical images, applies safety and risk checks, and can retrieve supporting information from a local medical knowledge base.

> **Project status:** Research and educational prototype — not production-ready and not a medical device. It does not diagnose conditions or replace qualified medical professionals.

---

## Overview

Access to qualified healthcare professionals, diagnostic resources, and reliable internet connectivity can be limited in remote and low-resource regions, including rural Himalayan communities in Nepal. MediQwen **could help address some access and information gaps** by bringing locally executed AI-assisted triage and clinical information support to edge hardware.

The core language-model inference runs locally through Ollama. The workflow combines deterministic state transitions, text-and-image handling, BGE-based scope classification for text-only requests, risk assessment, retrieval-augmented generation (RAG), and safety guardrails.

MediQwen supports two operating modes:

- **Offline mode:** Uses the local model and local knowledge base. No web search is attempted. If relevant local evidence is unavailable, the system should communicate that limitation rather than invent supporting information.
- **Online mode:** Can use configured, allowlisted web sources as a retrieval fallback when local evidence is insufficient. Search queries and page requests are sent to external services, so online mode should be used only when that external access is acceptable.

The project is designed to keep patient prompts and images within the local inference pipeline. This does not mean every operation in online mode is fully local: online retrieval necessarily involves external network requests.

## Features

- 🔒 **Local LLM inference:** Runs Qwen 3.5 through Ollama rather than a hosted LLM API.
- 🧠 **LangGraph finite-state workflow:** Uses explicit routing and stateful dialogue handling for multi-turn conversations.
- 🎯 **BGE scope classification:** Classifies text-only requests into `MEDICAL`, `NUTRITION`, `CASUAL`, or `OUT_OF_SCOPE`, with contextual handling for follow-up questions.
- 📷 **Text-and-image clinical input:** Processes clinical images through normalization, aspect-ratio-preserving resizing, and PNG/Base64 preparation for the local vision-language model.
- 📚 **Local RAG:** Uses `BAAI/bge-large-en-v1.5` embeddings and ChromaDB for retrieval from a locally stored medical knowledge base.
- 🌐 **Optional trusted web fallback:** In online mode, searches configured medical or nutrition sources when local retrieval is insufficient.
- ⚡ **Web-content caching:** Stores eligible retrieved web content locally to reduce repeated retrieval work.
- 🛡️ **Layered safety and risk handling:** Applies input guardrails, clinical risk classification, emergency escalation, and controlled refusal paths.
- 📊 **Streamlit interface and FastAPI backend:** Provides an interactive dashboard and an API server.
- 🧪 **Evaluation and regression tooling:** Includes unit tests, graph integration tests, and a LangSmith-connected evaluation/benchmark workflow.

---

## System Architecture

```mermaid
flowchart TD
    A[User text and/or image] --> B[Input guardrails]

    B -->|Blocked| R[Safe refusal]
    B -->|Text only| D[Dialogue manager and scope classifier]
    B -->|Image attached| E[Multimodal processing]

    D -->|Out of scope| R
    D -->|Casual| G[Local Qwen generator]
    D -->|Medical or nutrition| F[Risk assessment]

    E --> F
    F --> H{Retrieval required?}

    H -->|No| G
    H -->|Yes| I[Retrieval query preparation]

    I --> J[Local ChromaDB knowledge base]
    J -->|Relevant evidence| G
    J -->|Insufficient evidence, online| K[Allowlisted web fallback]
    J -->|Insufficient evidence, offline| L[Offline limitation response]

    K --> G
    G --> M[Final response]
    R --> M
    L --> M
```

Emergency handling is a priority and should not depend on successful image interpretation or successful retrieval. Emergency guidance can be included alongside relevant retrieved information; retrieval failure must not suppress the emergency message.

---

## Processing Pipeline

### 1. Dialogue Management and Input Safety

Every request first passes through the shared input guardrails and dialogue manager.

- Blocked or unsafe input follows a controlled refusal path.
- Text-only requests continue through scope classification and dialogue-context resolution.
- Requests containing an image enter the dedicated multimodal branch.
- Relevant follow-up questions can preserve an active `clinical_subject`.
- A new, unrelated request should not inherit stale clinical context.

### 2. BGE Scope Classification

For safe text-only requests, the `BGEScopeClassifier` compares the query with prototype intent embeddings and resolves ambiguous cases using dialogue context.

The scope labels are:

- `MEDICAL`
- `NUTRITION`
- `CASUAL`
- `OUT_OF_SCOPE`

An explicit technical or programming request should take precedence over stale clinical context. Image-containing requests follow the multimodal branch rather than this text-only BGE classification step.

### 3. Clinical Risk Assessment

The risk classifier assigns one of four levels:

| Example request | Illustrative risk level |
|---|---|
| "What is a rash?" | `LOW` |
| "I have a rash." | `MEDIUM` |
| "My rash is spreading." | `HIGH` |
| "I have crushing chest pain." | `EMERGENCY` |

Emergency-risk cases receive emergency guidance. The emergency path must remain active even if visual processing or retrieval fails.

### 4. Multimodal Processing

When an image is attached, the multimodal branch prepares it for local vision-language inference.

- Normalize and resize the image while preserving its aspect ratio.
- Convert the processed image into a PNG/Base64 payload.
- When a clinical follow-up requires retrieval, use a tentative visual subject to help formulate the retrieval query.
- Treat visual labels as retrieval aids, not confirmed diagnoses.
- If visual extraction is uncertain or fails, do not invent a subject; use the original user query where appropriate.
- If retrieval is not required, proceed to cautious visual-observation generation.

### 5. Retrieval-Augmented Generation (RAG)

MediQwen uses a local, privacy-first Retrieval-Augmented Generation (RAG) pipeline to ground responses in a curated medical knowledge base. It combines dense semantic search with BM25 lexical retrieval, followed by reciprocal rank fusion and result diversification, to retrieve relevant clinical passages before response generation.

The pipeline operates across two main stages: **offline knowledge-base indexing** and **runtime hybrid retrieval**.

#### 5.1 Knowledge-Base Preparation & Indexing

Medical reference documents are prepared and indexed prior to runtime:

1. **Structured Documents:** Medical references are normalized into clean Markdown, preserving section hierarchies and heading context.
2. **Semantic Chunking:** Documents are divided into focused passages with unique SHA-256 hash identifiers, context headers, and rich metadata.
3. **Embedding Generation:** `BAAI/bge-large-en-v1.5` (`1024-d`) generates dense embeddings locally, utilizing automatic hardware acceleration (`auto` device selection).
4. **Persistent Storage:** Chunks, embeddings, and source metadata are persisted in ChromaDB's local `medical_kb` collection.

#### 5.2 Context-Aware Query Resolution

MediQwen centralizes query preparation using a dedicated `QueryIntent` engine (`src/tools/helpers.py`):

* **Subject Tracking:** Resolves context-dependent follow-up questions using the active `clinical_subject` (e.g., *"How is it treated at home?"* → `"urticaria treatment"`).
* **Visual Alignment:** Tentative subjects extracted during Stage 1 image processing establish the initial `clinical_subject` for Stage 2 clinical retrieval.
* **Scope Filtering:** Non-medical and out-of-scope requests clear the query intent state, preventing memory corruption and suppressing unnecessary vector lookups.

#### 5.3 Hybrid Retrieval: BGE + BM25 + RRF + MMR

The `MedicalVectorStore.hybrid_search()` method executes a multi-stage retrieval strategy:

1. **Dense Semantic Search (BGE + ChromaDB):** Fetches semantically relevant candidates using normalized vector embeddings. Candidate retrieval uses an adaptive pool size ($\max(k \times 4, 20)$) with a strict distance threshold ($d \le 0.65$; lower values indicate higher similarity).
2. **Lexical Keyword Search (BM25):** Searches an in-memory BM25 index built directly from the persistent ChromaDB collection to capture exact clinical terms. A subject-matching gate validates lexical candidates against chunk title and condition metadata to filter noise.
3. **Reciprocal Rank Fusion (RRF):** Merges dense and lexical rankings using reciprocal rank scores ($rrf\_k = 60$), bypassing direct comparison of incompatible vector distances and BM25 scores.
4. **Maximal Marginal Relevance (MMR):** Re-ranks the fused candidates using embedding similarity ($\lambda_{mult} = 0.7$) to reduce redundant passages while maximizing evidence diversity.

The final payload is limited to the top candidate passages ($k=3$ by default) and retains source metadata including vector distance, BM25 score, RRF rank, and chunk identifiers.

#### 5.4 Web Fallback & Emergency Handling

When local retrieval yields zero candidates clearing the distance threshold, MediQwen adapts based on runtime state:

* **Online Mode:** `MedicalWebScraper` initiates an isolated, per-domain search across whitelisted clinical (`nhs.uk`, `who.int`, `mayoclinic.org`) or nutrition (`healthline.com`, `hsph.harvard.edu`, `webmd.com`) domains, validating redirected URLs and HTML content before formatting runtime Markdown context.
* **Offline Mode:** External web lookups are suppressed. MediQwen delegates execution to the safe refusal node, clearly informing the user that verified offline references are unavailable.
* **Emergency Override:** Acute emergency classifications (e.g., stroke indicators, anaphylaxis) trigger non-blocking emergency banners immediately, ensuring safety guidance remains active regardless of retrieval status.

#### 5.5 Why This Architecture Matters

* **Offline-First Resilience:** Local BGE embeddings, persistent ChromaDB storage, and in-memory BM25 search run completely offline without cloud dependencies.
* **Complementary Search Coverage:** Dense retrieval captures contextual intent, while BM25 guarantees exact matching for complex clinical terms and drug names.
* **Rank Fusion & Diversification:** RRF smoothly combines disparate scoring models, while MMR eliminates redundant chunks from the LLM prompt context window.
* **Stateful Context Memory:** Single-source `QueryIntent` preservation keeps follow-up dialogue and image-assisted workflows accurately targeted.
* **Source Traceability:** Every retrieved chunk carries explicit organization and trust score metadata for accurate prompt attribution.

> **Disclaimer:** MediQwen is a research and educational prototype, not a diagnostic system or production-ready medical device. Retrieval improves access to supporting references but does not guarantee clinical correctness or replace professional medical evaluation..

### 6. Optional Web Fallback

When local retrieval does not provide sufficient relevant evidence:

- **Online mode:** The scraper can search configured allowlisted sources, such as NHS, WHO, Mayo Clinic, and configured nutrition references.
- **Offline mode:** No web search is attempted. If local evidence is insufficient, MediQwen returns a limitation/fallback response.
- Retrieved web content can be cleaned, structured, filtered, and cached locally.

Allowlisting is a source-selection control, not a guarantee that every page is accurate, current, accessible, or suitable for a particular clinical question. Retrieved material still requires careful interpretation.

### 7. Response Generation

The local model generates a response using the available query, image payload (if present), retrieved context, and risk information.

The intended behavior is to:

- Ground clinical explanations in available retrieved evidence.
- Communicate uncertainty and avoid presenting image observations as confirmed diagnoses.
- Preserve emergency guidance.
- State when relevant evidence is unavailable.
- Encourage appropriate professional assessment and emergency care.

---
```
MediQwen/
│
├── app/
│   ├── api_server.py                  # FastAPI endpoints for inference, health checks, and session handling
│   └── streamlit_interface.py         # Local web UI for interactive text and image medical queries
│
├── config/
│   ├── __init__.py                    # Exposes configuration constants at package level
│   ├── settings.py                    # Central paths, model names, thresholds, keyword sets, and regexes
│   └── skills/
│       ├── casual_chat.md             # Prompt instructions for non-clinical conversational replies
│       ├── clinical_triage.md         # Prompt instructions for symptom assessment and care guidance
│       ├── multimodal_triage.md       # Prompt instructions for image-assisted dermatology/visual triage
│       └── evidence_synthesis.md      # Prompt instructions for grounded RAG answer synthesis
│
├── chroma_db/                         # Persistent ChromaDB vector store directory
│
├── data/
│   ├── knowledge_base/                # Curated clinical and nutrition source documents
│   └── test_assets/                   # Sample images and fixtures for multimodal testing
│
├── src/
│   ├── agent/
│   │   ├── __init__.py                # Exports compiled LangGraph agent entrypoints
│   │   ├── graph.py                   # Defines LangGraph state machine nodes and conditional routing edges
│   │   ├── state.py                   # TypedDict schema for conversation state, risk, scope, and evidence
│   │   ├── skills_loader.py           # Loads stage-specific Markdown skill prompts from config/skills/
│   │   └── nodes/
│   │       ├── __init__.py            # Re-exports graph node callables for graph assembly
│   │       ├── _shared.py             # Lazy singletons for embeddings, classifiers, vector store, and LLM
│   │       ├── classification.py      # Runs input guardrails, scope routing, and clinical risk triage
│   │       ├── retrieval.py           # Executes local hybrid search, evidence validation, and web fallback
│   │       └── generation.py          # Synthesizes grounded responses and applies output safety checks
│   │
│   ├── classifier/
│   │   ├── __init__.py                # Exports risk and scope classifiers and public routing gates
│   │   ├── base.py                    # Shared BGE prototype embedding, cosine scoring, and margin base class
│   │   ├── risk_classifier.py         # Emergency rules + BGE semantic clinical risk triage
│   │   └── scope_classifier.py        # Domain routing (MEDICAL/NUTRITION/CASUAL/OOS) + follow-up detection
│   │
│   ├── models/
│   │   ├── __init__.py                # Exports embedding loaders and vector helpers
│   │   └── embeddings.py              # Shared BAAI/bge-large-en-v1.5 loader and L2 normalization utility
│   │
│   ├── rag/
│   │   ├── __init__.py                # Exports RAG ingestion, storage, and validation interfaces
│   │   ├── vector_store.py            # ChromaDB + BM25 hybrid retrieval with RRF, MMR, and condition cache
│   │   ├── knowledge_base.py          # Parses and chunks raw medical documents into MedicalChunk records
│   │   └── evidence_validator.py      # Verifies chunk subject/header coverage (SUFFICIENT/PARTIAL/INSUFFICIENT)
│   │
│   ├── safety/
│   │   ├── __init__.py                # Exports input/output safety guardrail functions
│   │   └── guardrails.py              # Regex/policy checks for prompt injection, self-harm, and unsafe advice
│   │
│   ├── tools/
│   │   ├── __init__.py                # Exports shared NLP, intent, clarification, and scraping helpers
│   │   ├── text_utils.py              # NFKC normalization, stemming, tokenizers, keyword & host matchers
│   │   ├── intent_resolver.py         # Extracts query intents/locations and builds local/web search queries
│   │   ├── subject_clarifier.py       # Harvests fuzzy KB typo suggestions and classifies user confirmations
│   │   └── web_scraper.py             # Whitelisted medical/nutrition web search and HTML-to-Markdown scraper
│   │
│   └── preprocessing/
│       ├── __init__.py                # Exports image preprocessing utilities
│       └── image_processor.py         # Validates, resizes, and encodes uploaded images for multimodal inference
│
├── tests/
│   ├── benchmark/
│   │   ├── __init__.py                # Benchmark package marker
│   │   └── evaluate_pipeline.py       # End-to-end latency, grounding, and retrieval quality benchmark runner
│   │
│   ├── integration/
│   │   ├── __init__.py                # Integration test package marker
│   │   └── test_graph.py              # Full multi-turn LangGraph execution tests with mocked LLM/tools
│   │
│   └── unit/
│       ├── __init__.py                # Unit test package marker
│       ├── test_api_server.py         # FastAPI request validation, status codes, and payload schema tests
│       ├── test_guardrails.py         # Input/output safety filter and obfuscation bypass tests
│       ├── test_evidence_validation.py # Subject rank gating, header regex matching, and SUFFICIENT/PARTIAL logic
│       ├── test_graph_routing.py      # Conditional edge routing across scope, risk, clarification, and fallback
│       ├── test_typo_clarification.py # Fuzzy KB condition matching, ambiguity handling, and reply classification
│       ├── test_intent_resolver.py    # Intent extraction, location formatting, pronoun merge, and web queries
│       ├── test_text_utils.py         # Input normalization, stemming, phrase keyword matching, and host checks
│       ├── test_vector_store.py       # Hybrid RRF/MMR fusion, BM25 subject gate, and list_conditions() sync
│       └── test_web_scraper.py        # Post-redirect domain guard, Content-Type filtering, and section chunking
│
├── notebooks/
│   ├── 01_knowledge_base.ipynb        # Knowledge base ingestion and chunking exploration
│   ├── 02_agent_nodes_validation.ipynb # Interactive validation of LangGraph node transitions
│   ├── 03_scope_classifier.ipynb      # Prototype tuning and confusion matrix for BGEScopeClassifier
│   ├── 04_risk_classifier.ipynb       # Emergency rule and prototype evaluation for RiskClassifier
│   └── 05_quality_evaluation.ipynb    # End-to-end response quality and grounding evaluation
│
├── Modelfile                          # Ollama model definition and inference parameters
├── requirements.txt                   # Pinned Python dependencies
├── .env                               # Local environment variables and API/runtime overrides
├── pyproject.toml                     # Build configuration, pytest paths, and linter settings
└── README.md                          # Architecture overview, setup steps, and usage guide

```

The test directory above reflects the test files currently documented in this project. Additional focused unit and integration tests for web scraping, query normalization, retrieval helpers, and multimodal processing are planned as part of the next testing phase.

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

The test suite is being expanded to cover the main component boundaries and failure paths, including:

- Web scraper behavior, trusted-domain validation, and HTML extraction.
- Follow-up query normalization and clinical-subject preservation.
- Retrieval filtering, ranking, deduplication, and source interleaving.
- Image validation, resizing, and Base64 payload preparation.
- Online fallback, offline behavior, and emergency-path regression cases.

Tests that require external services or live network access should be kept separate from deterministic unit tests. Normal unit-test runs should use mocks for DDGS, HTTP requests, model calls, and other external dependencies wherever practical.

### Interactive notebooks

- **`01_knowledge_base.ipynb`:** Knowledge-base preparation, document chunking, embedding, ChromaDB indexing, and retrieval checks.
- **`02_agent_nodes_validation.ipynb`:** Agent-node validation, multimodal triage, web fallback, offline fallback, and safety-path checks.
- **`03_scope_classifier.ipynb`:** BGE scope-classifier analysis, threshold tuning, and decision-gate evaluation.
- **`04_quality_evaluation.ipynb`:** Guardrail diagnostics, risk triage evaluation, multimodal checks, and benchmark execution.

---

## Evaluation Snapshot

The following figures are reported from the project's evaluation runs; they are experimental results, not a guarantee of clinical performance.

### BGE Scope Classifier Evaluation

**140 test queries**

- **Overall classification accuracy:** 92.86% (130 / 140).
- **`OUT_OF_SCOPE`:** 1.00 precision, 0.90 recall, 0.95 F1.
- **`NUTRITION`:** 0.91 precision, 1.00 recall, 0.95 F1.
- **`CASUAL`:** 0.83 precision, 1.00 recall, 0.91 F1.
- **`MEDICAL`:** 0.97 precision, 0.85 recall, 0.91 F1.

### LangGraph Pipeline and Regression Evaluation

- **Reported evaluator result:** 11 / 11 regression scenarios passed.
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
