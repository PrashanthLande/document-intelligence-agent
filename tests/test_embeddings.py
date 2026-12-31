import json

import httpx2
import numpy as np
from openai import OpenAI

from document_intelligence_agent.chunking.chunker import Chunk
from document_intelligence_agent.config import EmbeddingSettings
from document_intelligence_agent.embeddings.embedder import OpenAICompatibleEmbedder
from document_intelligence_agent.factory import build_embedder


def make_chunk(text: str) -> Chunk:
    return Chunk(text, "a.pdf", [1], None, ["text"], [], [], embedding_text=text, position=0)


def test_local_embedder_places_related_texts_closer():
    embedder = build_embedder(EmbeddingSettings())

    vectors = np.array(embedder.embed_chunks([
        make_chunk("Bananas are rich in potassium."),
        make_chunk("The engine reads text from scanned pages."),
    ]))
    unrelated, related = vectors @ np.array(embedder.embed_query("Which OCR engine is used?"))

    assert vectors.shape == (2, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
    assert related > unrelated


def test_openai_compatible_embedder_batches_and_normalizes():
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

    embedder = OpenAICompatibleEmbedder("test", batch_size=2)
    embedder.client = OpenAI(
        api_key="not-set",
        http_client=httpx2.Client(transport=httpx2.MockTransport(server)),
    )

    embeddings = embedder.embed_chunks([make_chunk("a"), make_chunk("b"), make_chunk("c")])

    assert request_sizes == [2, 1]
    assert np.allclose(embeddings, [[0.6, 0.8]] * 3)
