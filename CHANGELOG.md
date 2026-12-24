# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Removed

- The Gradio prototype UI (`app.py`) and the `gradio` dependency. A new interface is planned.

## [0.1.0] - 2026-12-24

First release.

### Added

- Pipeline from document to cited answer: parsing with Docling, structure-aware chunking, embeddings, hybrid search in Qdrant (embeddings and BM25), cross-encoder reranking, and answers that cite their evidence as `[n]` with document, page, section and bounding box.
- Formats: PDF, scanned PDF, images, PPTX and DOCX.
- Every component runs in-process or as a service, chosen in the settings: docling-serve, Text Embeddings Inference, a Qdrant server, and any OpenAI-compatible language model server.
- `compose.yaml` and `settings.production.toml` to run every component as a service.
- `document-intelligence-agent` command-line tool.
- A fixed reply, without citations, when the documents don't answer the question.
- Tests for each component and an end-to-end test on a real document.

[Unreleased]: https://github.com/PrashanthLande/document-intelligence-agent/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/PrashanthLande/document-intelligence-agent/releases/tag/v0.1.0
