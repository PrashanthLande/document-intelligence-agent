# Document Intelligence Agent

An agentic document intelligence system for understanding documents, retrieving relevant evidence, and answering questions with source-level provenance.

## Overview

The goal of this project is to build a document-grounded AI system that can answer questions from user-provided documents while identifying where the answer came from.

The system is designed to support documents such as:

- PDFs
- Scanned documents
- Images
- DOCX
- PPTX
- Other structured or unstructured document formats

The system should return not only an answer, but also relevant source information such as:

- Document name
- Page number
- Section
- Paragraph
- Table
- Source location / provenance

## Getting Started

### Prerequisites

| Requirement | Needed for |
| --- | --- |
| [uv](https://docs.astral.sh/uv/) | Installing dependencies and running commands; it also installs Python 3.12 if missing |
| 16 GB RAM | The local language model (Qwen3-1.7B) uses about 8 GB on CPU, briefly 13 GB while loading |
| Internet access on first run | Downloading about 5 GB of models into `~/.cache` |
| [Docker Engine](https://docs.docker.com/engine/install/) with Docker Compose v2 | Only for running every component as a service (`compose.yaml`); the images take about 17 GB |
| CPU with x86-64-v3 instructions (AVX2 and FMA) | Only for the docling-serve image |
| GPU | Only for the `vlm` parser pipeline |

Python packages are declared in `pyproject.toml` and locked in `uv.lock`; `uv sync` installs them.

### Installation

```bash
uv sync
```

### Quick Start

```bash
uv run document-intelligence-agent report.pdf
```

The first run downloads the models. See [Command Line](#command-line) for more, and [Running Every Component as a Service](#running-every-component-as-a-service) for the Docker setup.

## Architecture

The current document intelligence pipeline follows a deterministic retrieval-augmented generation flow:

```text
                    Document
                       │
                       ▼
                ┌─────────────┐
                │   Docling   │
                └──────┬──────┘
                       │
                       ▼
              Structured Document
                       │
                       ▼
                ┌─────────────┐
                │   Chunking  │
                └──────┬──────┘
                       │
                       ▼
             Provenance-aware Chunks
                       │
                       ▼
                ┌─────────────┐
                │  Embeddings │
                └──────┬──────┘
                       │
                       ▼
                ┌─────────────┐
                │   Qdrant    │
                └──────┬──────┘
                       │
                       ▼
                  Retrieval
                       │
                       ▼
                  Reranking
                       │
                       ▼
                Relevant Evidence
                       │
                       ▼
                     RAG
                       │
                       ▼
              Grounded Answer
                       │
                       ▼
             Answer + Provenance
````

The components are intentionally separated so that each part can be understood, tested, and replaced independently.

An orchestration layer may be introduced later if the system develops requirements such as branching workflows, iterative retrieval, query rewriting, tool usage, stateful execution, or human-in-the-loop interactions. No orchestration framework is required by the current deterministic pipeline.

## Core Components

### Document Ingestion

Docling processes supported documents and converts them into a structured document representation while preserving available document structure and provenance.

The `[parser]` section of `settings.toml` chooses where and how documents are converted:

| Setting | Values |
| --- | --- |
| `backend` | `local` (in-process) or `docling_serve` (a separate [docling-serve](https://github.com/docling-project/docling-serve) service at `url`) |
| `pipeline` | `standard` (layout model + OCR, fast on CPU) or `vlm` (one vision-language model reads each page; needs a GPU) |
| `vlm_preset` | Docling VLM preset, default `granite_docling_v2_500m` |
| `timeout_seconds` | How long to wait for docling-serve, default 600; raise it for long documents or slow servers |

The `vlm` pipeline with `backend = "local"` needs the optional dependencies: `uv sync --extra vlm`. To run docling-serve:

```bash
docker run -p 5001:5001 quay.io/docling-project/docling-serve-cpu
PARSER__BACKEND=docling_serve uv run python app.py
```

### Chunking

The structured document is converted into retrieval-ready, provenance-aware chunks.

Chunks retain information such as:

* Document
* Page
* Section
* Item type
* Source location
* Bounding box
* Character span

Chunks follow the document structure and are sized in tokens of the embedding model (`[embedding] model`), up to `[chunking] max_tokens`, so nothing is cut off when embedded. If the embedding model isn't on Hugging Face, e.g. an OpenAI model, set `[chunking] tokenizer` to a Hugging Face model with a similar tokenizer; token counts are then approximate, so keep `max_tokens` well below the model's limit. Each chunk is embedded together with its heading path. Tables are represented as "row, column = value" text with their caption, while retaining their source provenance.

### Embeddings

Document chunks are converted into vector representations.

The same embedding model is used to represent user queries so that semantic similarity can be measured between queries and document chunks.

The `[embedding]` section of `settings.toml` chooses where the model runs:

| Setting | Values |
| --- | --- |
| `backend` | `local` (in-process with Sentence Transformers) or `openai_compatible` (any server with the OpenAI Embeddings API at `base_url`, e.g. [Text Embeddings Inference](https://github.com/huggingface/text-embeddings-inference), vLLM, Ollama or OpenAI) |
| `model` | Embedding model, default `sentence-transformers/all-MiniLM-L6-v2`; also the chunker's tokenizer |
| `batch_size` | Texts per request to the server, default 32 (TEI's default limit) |

The API key, if the server needs one, goes in `.env` as `EMBEDDING__API_KEY`. To run Text Embeddings Inference:

```bash
docker run -p 8080:80 ghcr.io/huggingface/text-embeddings-inference:cpu-1.10 --model-id sentence-transformers/all-MiniLM-L6-v2
EMBEDDING__BACKEND=openai_compatible EMBEDDING__BASE_URL=http://localhost:8080/v1 uv run python app.py
```

### Vector Store

Qdrant stores each chunk with its provenance and two vectors: the embedding, for matching by meaning, and a BM25 keyword vector, for exact words such as names, numbers and codes. A search runs both and merges the two rankings with Reciprocal Rank Fusion.

The `[vector_store]` section of `settings.toml` sets `location`: `:memory:` (in-process, lost on restart) or the URL of a Qdrant server, and `collection`, the name of the collection the pipeline uses (default `documents`). The API key for Qdrant Cloud goes in `.env` as `VECTOR_STORE__API_KEY`. To run a Qdrant server:

```bash
docker run -p 6333:6333 qdrant/qdrant
VECTOR_STORE__LOCATION=http://localhost:6333 uv run python app.py
```

### Retrieval

A user query is embedded and used to retrieve potentially relevant document chunks from the vector store.

Only the documents the user has selected are searched. `[retrieval] top_k` (default 20) sets how many candidates are passed on to reranking.

### Reranking

Retrieved candidates are reranked using a cross-encoder so that the most relevant evidence can be selected for answer generation.

The `[reranking]` section of `settings.toml` chooses where the model runs:

| Setting | Values |
| --- | --- |
| `backend` | `local` (in-process with Sentence Transformers) or `tei` (a [Text Embeddings Inference](https://github.com/huggingface/text-embeddings-inference) server at `base_url`) |
| `model` | Cross-encoder for the `local` backend, default `cross-encoder/ms-marco-MiniLM-L-6-v2`; a TEI server is started with its model |
| `top_k` | Chunks passed to the language model as evidence, default 3 |
| `batch_size` | Texts per request to the server, default 32 (TEI's default limit) |

The API key, if the server needs one, goes in `.env` as `RERANKING__API_KEY`. To run Text Embeddings Inference:

```bash
docker run -p 8081:80 ghcr.io/huggingface/text-embeddings-inference:cpu-1.10 --model-id cross-encoder/ms-marco-MiniLM-L-6-v2
RERANKING__BACKEND=tei RERANKING__BASE_URL=http://localhost:8081 uv run python app.py
```

### RAG

The highest-ranked evidence is provided to the language model as context.

The generation step is instructed to:

* Use only the supplied document evidence
* Avoid unsupported information
* Reply "The available document evidence is insufficient." when the evidence doesn't answer the question; such a reply has no citations
* Cite the evidence behind each statement as `[1]`, `[2]`, ...

Each citation number points to an evidence chunk with its document, page, section and bounding box. Numbers that match no evidence are removed from the answer.

### Pipeline

`rag/pipeline.py` connects the components. `build_pipeline` creates all of them from the settings:

```python
from pathlib import Path

from document_intelligence_agent.config import Settings
from document_intelligence_agent.rag.pipeline import build_pipeline

pipeline = build_pipeline(Settings())
pipeline.index(Path("report.pdf"))
answer = pipeline.answer("What OCR engine does Docling use?")

print(answer.text)
for number in answer.citations:
    chunk = answer.evidence[number - 1].chunk
    print(number, chunk.document_id, chunk.page_numbers, chunk.section)
```

### Command Line

`document-intelligence-agent` indexes the given files, then answers questions about them until you type `exit` or `quit`. It uses the same pipeline and `settings.toml` as the rest of the project:

```bash
uv run document-intelligence-agent report.pdf slides.pptx
```

```text
Question (type exit to quit): What OCR engine does Docling use?

Docling uses EasyOCR as its default OCR engine [1].

Sources:
  [1] docling_technical_report.pdf, page 4, section OCR
```

With the default in-memory vector store, every run indexes the files again.

### Provenance

Provenance is a core design requirement.

The system preserves source information through the retrieval pipeline so that an answer can be traced back to the originating document content.

The intended provenance information includes:

* Document
* Page
* Section
* Item type
* Bounding box
* Character span

This provides the foundation for a future evidence viewer that can identify the relevant region of the original document.

### Running Every Component as a Service

`compose.yaml` starts each component as its own service: docling-serve, Text Embeddings Inference for embeddings and for reranking, a Qdrant server, and Ollama for the language model. `settings.production.toml` points the pipeline at them; the code is the same as in the in-process setup.

```bash
docker compose up -d
docker compose exec llm ollama pull qwen3:1.7b-q8_0
SETTINGS_FILE=settings.production.toml uv run document-intelligence-agent report.pdf
```

The docling-serve image needs a CPU with x86-64-v3 instructions (AVX2 and FMA); some virtual machines hide them.

### Document Formats

Tested with PDF, scanned PDF, PNG, PPTX and DOCX. Answers from PDFs, scans, images and slides cite the page or slide and the location on it; DOCX files have no fixed pages, so their citations give the section only.

## Design Principles

### Separation of Concerns

Each component has a focused responsibility.

```text
Ingestion      → document processing
Chunking       → retrieval-ready representation
Embeddings     → vector representation
Vector Store   → vector persistence and search
Retrieval      → candidate evidence selection
Reranking      → relevance refinement
RAG            → grounded answer generation
```

Components should not depend unnecessarily on presentation or orchestration concerns.

### Technology Follows Requirements

Libraries and frameworks are introduced when they solve an actual system requirement.

The architecture therefore does not require an agent framework merely because the project is described as agentic.

If future requirements introduce complex workflow orchestration, an orchestration framework can be evaluated at that point.

### Provenance First

Retrieval quality alone is not sufficient.

The system must retain enough information to explain where retrieved evidence originated in the source document.

### Independently Testable Components

Each component should be independently understandable and testable before being composed into the larger system.

## Technology Stack

| Component           | Technology                            |
| ------------------- | ------------------------------------- |
| Document Processing | Docling, in-process or docling-serve, standard or VLM pipeline, chosen by config |
| Chunking            | Docling HybridChunker, mapped to provenance-aware chunks |
| Embeddings          | Sentence Transformers (local) or any OpenAI-compatible API such as TEI, chosen by config |
| Vector Database     | Qdrant, in-process or server, hybrid search (embeddings + BM25, fused by RRF) |
| Retrieval           | Custom retrieval component            |
| Reranking           | Sentence Transformers CrossEncoder (local) or a TEI server, chosen by config |
| RAG                 | Transformers (local) or any OpenAI-compatible API, chosen by config |
| Language            | Python                                |
| UI / API            | Planned                               |
| Orchestration       | To be evaluated based on requirements |

## Project Structure

```text
src/
└── document_intelligence_agent/
    ├── cli.py
    ├── config.py
    ├── factory.py
    ├── ingestion/
    │   └── loader.py
    ├── chunking/
    │   └── chunker.py
    ├── embeddings/
    │   └── embedder.py
    ├── vector_store/
    │   └── qdrant_store.py
    ├── retrieval/
    │   └── retriever.py
    ├── reranking/
    │   └── reranker.py
    └── rag/
        ├── llm.py
        ├── generator.py
        └── pipeline.py
settings.toml
```

## Configuration

| File | Committed | Holds |
| --- | --- | --- |
| `settings.toml` | yes | All non-secret settings, one section per component |
| `.env` | no | Secrets, e.g. `GENERATOR__API_KEY` (see `.env.example`) |

Precedence, highest first: environment variables, `.env`, `settings.toml`, defaults in code. Any setting can be overridden with an environment variable named `SECTION__KEY`:

```bash
GENERATOR__BACKEND=openai_compatible GENERATOR__MODEL=gpt-5.6-luna uv run python app.py
```

`SETTINGS_FILE=settings.production.toml` selects another settings file; the app stops if it doesn't exist. Misspelled keys and invalid values stop the app at startup with a validation error.

## Testing

The project uses `pytest` for component and integration testing.

Tests cover the document intelligence pipeline at multiple levels, including:

* Document ingestion
* Chunking
* Embeddings
* Vector storage
* Retrieval
* Reranking
* RAG generation
* End-to-end RAG execution

Each component has its own test file and can be tested alone, e.g. `uv run pytest tests/test_reranker.py`. `tests/test_full_pipeline.py` runs every real component, including the language model, on a real document.

Test documents are not included in the repository.

Place local test documents in:

```text
tests/fixtures/
```

## Development Philosophy

The system is developed incrementally, with each component being implemented and tested before being composed with the next part of the pipeline.

The architecture is intentionally designed so that individual technologies can be evaluated and replaced as requirements and evaluation results evolve.

