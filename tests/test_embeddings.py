import json
from pathlib import Path

import httpx2
import numpy as np
from openai import OpenAI

from document_intelligence_agent.chunking.chunker import DocumentChunker
from document_intelligence_agent.config import ChunkingSettings, EmbeddingSettings
from document_intelligence_agent.embeddings.embedder import OpenAICompatibleEmbedder
from document_intelligence_agent.factory import build_embedder

FIXTURE = Path("tests/fixtures/docling_technical_report.pdf")


def test_document_embeddings(document):
    chunks = DocumentChunker(ChunkingSettings(), EmbeddingSettings().model).chunk(
        document,
        document_id=FIXTURE.name,
    )

    embedder = build_embedder(EmbeddingSettings())
    embeddings = embedder.embed_chunks(chunks)

    assert len(embeddings) == len(chunks)
    assert len(embeddings) > 0
    assert len(embeddings[0]) == 384


def test_openai_compatible_embedder_batches_and_normalizes(document):
    chunks = DocumentChunker(ChunkingSettings(), EmbeddingSettings().model).chunk(
        document,
        document_id=FIXTURE.name,
    )
    request_sizes: list[int] = []

    def server(request: httpx2.Request) -> httpx2.Response:
        texts = json.loads(request.content)["input"]
        request_sizes.append(len(texts))
        data = [
            {"object": "embedding", "index": index, "embedding": [3.0, 4.0]}
            for index in range(len(texts))
        ]
        return httpx2.Response(200, json={
            "object": "list",
            "data": data,
            "model": "test",
            "usage": {"prompt_tokens": 0, "total_tokens": 0},
        })

    embedder = OpenAICompatibleEmbedder("test", batch_size=16)
    embedder.client = OpenAI(
        api_key="not-set",
        http_client=httpx2.Client(transport=httpx2.MockTransport(server)),
    )

    embeddings = embedder.embed_chunks(chunks)

    assert len(chunks) > 16
    assert sum(request_sizes) == len(chunks)
    assert max(request_sizes) == 16
    assert np.allclose(embeddings, [[0.6, 0.8]] * len(chunks))
