from typing import Protocol

import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from document_intelligence_agent.chunking.chunker import Chunk


class Embedder(Protocol):
    """Turns chunks and queries into normalized vectors."""

    def embed_chunks(self, chunks: list[Chunk]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str) -> None:
        self.model = SentenceTransformer(model_name)

    def embed_chunks(self, chunks: list[Chunk]) -> list[list[float]]:
        texts = [chunk.embedding_text for chunk in chunks]
        return self.model.encode_document(texts, normalize_embeddings=True).tolist()

    def embed_query(self, query: str) -> list[float]:
        return self.model.encode_query(query, normalize_embeddings=True).tolist()


class OpenAICompatibleEmbedder:
    """Call any server that speaks the OpenAI Embeddings API.

    Covers OpenAI itself, Hugging Face TEI, vLLM, Ollama and Infinity.
    """

    def __init__(
            self,
            model_name: str,
            base_url: str | None = None,
            api_key: str | None = None,
            batch_size: int = 32,
    ) -> None:
        # Local servers usually need no key, but the client requires one.
        self.client = OpenAI(base_url=base_url, api_key=api_key or "not-set")
        self.model_name = model_name
        self.batch_size = batch_size

    def embed_chunks(self, chunks: list[Chunk]) -> list[list[float]]:
        texts = [chunk.embedding_text for chunk in chunks]
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            embeddings += self._embed(texts[start:start + self.batch_size])
        return embeddings

    def embed_query(self, query: str) -> list[float]:
        return self._embed([query])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(
            model=self.model_name,
            input=texts,
            encoding_format="float",
        )
        items = sorted(response.data, key=lambda item: item.index)
        vectors = np.array([item.embedding for item in items])
        return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).tolist()
