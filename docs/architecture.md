# Architecture

This document explains how the pipeline works, what data it passes from one step to the next, and why it is built this way.

## Overview

The pipeline has two paths. Indexing turns a document into searchable chunks; answering turns a question into an answer with citations.

```mermaid
flowchart TB
    subgraph Indexing
        D[Document] --> L[Loader<br>Docling] --> C[Chunker] --> E[Embedder] --> V[(Vector store<br>Qdrant)]
    end
    subgraph Answering
        Q[Question] --> R[Retriever<br>top 20, hybrid search] --> RR[Reranker<br>top 3] --> G[Generator<br>answer with citations]
    end
    V --> R
```

`rag/pipeline.py` connects the components in `RAGPipeline`, with two methods: `index(path)` and `answer(question)`. `build_pipeline(settings)` creates every component from the settings. The command-line tool (`cli.py`) and the prototype UI (`app.py`) both call the pipeline; neither contains pipeline logic.

## Components

Each component has one job and its own tests. Where a component can run either inside the Python process or as a separate service, both implementations share one interface, and the settings choose between them.

| Component | Module | In-process | As a service |
| --- | --- | --- | --- |
| Loader | `ingestion/loader.py` | Docling `DocumentConverter` | [docling-serve](https://github.com/docling-project/docling-serve) |
| Chunker | `chunking/chunker.py` | Docling `HybridChunker` | (in-process only) |
| Embedder | `embeddings/embedder.py` | Sentence Transformers | Any OpenAI-compatible embeddings API, e.g. [TEI](https://github.com/huggingface/text-embeddings-inference) |
| Vector store | `vector_store/qdrant_store.py` | Qdrant in memory | Qdrant server or Qdrant Cloud |
| Retriever | `retrieval/retriever.py` | Embeds the question and searches the store | (uses the vector store) |
| Reranker | `reranking/reranker.py` | Sentence Transformers `CrossEncoder` | TEI `/rerank` API |
| Language model | `rag/llm.py` | Hugging Face Transformers | Any OpenAI-compatible chat API, e.g. Ollama, vLLM, OpenAI |
| Generator | `rag/generator.py` | Builds the prompt and parses the citations | (uses the language model) |

`factory.py` builds the embedder, vector store client, reranker and language model from their settings sections.

### Loader

Docling converts a file into a `DoclingDocument`: text items, headings, tables and pictures, each with its page and bounding box. PDFs, scans and images go through layout analysis and OCR; DOCX and PPTX are read from their structure. If a conversion succeeds only partly, for example when some pages fail, the loader logs a warning with Docling's error messages and keeps the converted pages.

### Chunker

The chunker splits the document along its structure: small items under the same headings are merged, and anything longer than `max_tokens` is split. Chunk size is measured with the embedding model's own tokenizer, so no chunk is cut off when it is embedded. Tables become "row, column = value" text with their caption. Each chunk is embedded together with its headings, so a paragraph under the heading "OCR" is found by searches about OCR even if the paragraph itself rarely uses the word.

### Vector store and retrieval

Each chunk is stored with two vectors: its embedding, which matches by meaning, and a BM25 keyword vector, which matches exact words such as names, numbers and codes. A search runs both and merges the two rankings with Reciprocal Rank Fusion. The retriever passes the best 20 chunks to the reranker, searching only the documents the caller selects.

### Reranker

A cross-encoder reads the question and each candidate chunk together and scores how well the chunk answers the question. This is slower than comparing embeddings, which is why it only rescores the 20 retrieved candidates. The best 3 become the evidence for the answer.

### Generator

The generator numbers the evidence `[1]`, `[2]`, `[3]` and asks the language model to answer from it alone, ending each sentence that uses evidence with its number. It then checks the reply:

- `[1, 2]` is rewritten as `[1][2]`, and numbers that match no evidence are removed.
- Bracketed numbers inside the evidence itself, such as a paper's reference `[13]`, are rewritten as `(13)` in the prompt, so they cannot be mistaken for citations.
- If the evidence doesn't answer the question, the model replies with one fixed sentence, "The available document evidence is insufficient.", and the generator removes any citation from it.
- If the search finds nothing, the pipeline returns that sentence without calling the language model.

## Data Passed Between Components

`Chunk` (`chunking/chunker.py`) is what the vector store keeps and what evidence refers to:

| Field | Meaning |
| --- | --- |
| `text` | The chunk's text |
| `document_id` | The document it came from; the file name by default |
| `page_numbers` | Pages the chunk spans; empty for formats without pages, such as DOCX |
| `section` | The nearest heading |
| `headings` | The headings the chunk falls under, as Docling detects them |
| `item_types` | Docling item types in the chunk, e.g. `text`, `table`, `list_item` |
| `provenance` | One entry per source item: see below |
| `embedding_text` | Headings plus text: what gets embedded |

Each provenance entry locates one source item:

| Key | Meaning |
| --- | --- |
| `page` | Page number, starting at 1 |
| `bbox` | `left`, `top`, `right`, `bottom` of the item on the page, in PDF points |
| `coord_origin` | Where the coordinates start: `BOTTOMLEFT` for PDFs (y grows upwards) |
| `charspan` | Character range of the item's own text that this location covers |
| `text_offset` | Where the item's text starts in the chunk's text |

To highlight an item on a rendered page, convert the bounding box to image coordinates: multiply by the render scale, and for `BOTTOMLEFT` flip the y values (`page_height - y`).

The retriever and reranker return `RetrievedChunk(chunk, score)`. The pipeline returns `Answer(text, evidence, citations)`, where `citations` are 1-based positions in `evidence`.

## Design Decisions

**Same code in-process and as services.** Each component that can run remotely has an interface (a Python `Protocol`) with one in-process and one remote implementation. Switching is a settings change, so the setup that runs on a laptop is the setup that runs in production, and whether documents leave the machine is a configuration choice, not a code change.

**Open protocols for remote services.** The embedder and the language model speak the OpenAI API, which TEI, vLLM, Ollama, OpenAI and many others implement. One implementation therefore covers many providers.

**No orchestration framework.** The pipeline is a fixed sequence of steps, so plain Python is enough and keeps every step visible. A framework such as LangGraph becomes worthwhile when the flow needs branching, retries or several retrieval rounds.

**Docling for parsing.** It keeps document structure (headings, tables, reading order) and the page and bounding box of every item, which the citations depend on. It reads many formats with one API and is available as a library and as a service.

**Qdrant for search.** It offers hybrid search (embeddings plus BM25, fused by Reciprocal Rank Fusion) in its open-source version, in memory and as a server, behind one client API.

**Deterministic answers.** The language model always picks the most likely next word (no sampling, temperature 0 for remote models), so the same question over the same documents gives the same answer, which makes behaviour reproducible and testable.

**Prompt shaped for small models.** The question comes after the evidence. With the question first, Qwen3-1.7B often replied that the evidence was insufficient even when it contained the answer.

## Limitations

- Answer quality is not measured yet.
- With the default in-memory vector store, documents are indexed again on every run.
- DOCX citations give the section only, because DOCX has no fixed pages.
- A table's caption is included in the table chunk's text but has no bounding box of its own.
- The services in `compose.yaml` have no authentication; they are bound to `127.0.0.1` for that reason.
