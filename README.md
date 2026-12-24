# Document Intelligence Agent

Ask questions about your documents and get answers that cite the document, page and location they came from.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)

```text
$ uv run document-intelligence-agent docling_technical_report.pdf
Indexed docling_technical_report.pdf: 50 chunks.

Question (type exit to quit): What OCR engine does Docling use?

Docling uses EasyOCR as its default OCR engine [1].

Sources:
  [1] docling_technical_report.pdf, page 4, section OCR

Question (type exit to quit): Who is the CEO of IBM?

The available document evidence is insufficient.
```

## What It Does

- **Cited answers:** every statement in an answer cites its evidence as `[n]`. Each citation carries the document, page, section and the bounding box of the passage on the page. When the documents don't answer a question, it says so instead of guessing.
- **One pipeline, in-process or as services:** every component (parser, embeddings, vector store, reranker, language model) runs inside the Python process or as its own service, chosen in a settings file. The code is the same either way.
- **Many formats:** PDF, scanned PDF, images, PPTX and DOCX, parsed with [Docling](https://github.com/docling-project/docling).
- **Tested component by component:** each component has its own tests; an end-to-end test runs every real component on a real document.

```mermaid
flowchart LR
    D[Document] --> P[Parse<br>Docling] --> C[Chunk] --> E[Embed] --> V[(Qdrant<br>hybrid search)]
    Q[Question] --> R[Retrieve 20] --> RR[Rerank to 3] --> G[Answer with<br>citations]
    V --> R
```

## Quick Start

Requirements: [uv](https://docs.astral.sh/uv/), 16 GB RAM and about 12 GB of disk (6 GB for the Python environment, 5 GB for models). The first run downloads the models and takes a few minutes.

```bash
git clone https://github.com/PrashanthLande/document-intelligence-agent.git
cd document-intelligence-agent
uv sync
uv run document-intelligence-agent path/to/report.pdf
```

Type a question at the prompt, and `exit` to quit. Several files can be given at once.

To run every component as its own service with Docker, see [Deployment](docs/deployment.md).

## Use It from Python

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
    print(number, chunk.document_id, chunk.page_numbers, chunk.section, chunk.provenance[0]["bbox"])
```

## Documentation

- [Architecture](docs/architecture.md): how the pipeline works, the data it passes along, and why it is built this way.
- [Configuration](docs/configuration.md): every setting, and how to switch a component between in-process and a service.
- [Deployment](docs/deployment.md): running every component as a service with Docker Compose.
- [Contributing](CONTRIBUTING.md): development setup and tests.
- [Changelog](CHANGELOG.md)

## Project Status

Version 0.1: the pipeline works end to end, in-process and as services. Today it is a deterministic pipeline; agentic features are planned.

Not yet:

- **Answer quality is not measured.** An evaluation of retrieval and answers comes next.
- **No web interface for the evidence.** `app.py` is an early Gradio prototype; a new interface will show the cited passage highlighted on its page.
- DOCX files have no fixed pages, so their citations give the section only.
- A table's caption is part of the table's text but has no bounding box of its own.

## License

[MIT](LICENSE)
