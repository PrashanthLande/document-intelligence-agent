from dataclasses import replace
from typing import Protocol

import httpx2
from opentelemetry import trace
from sentence_transformers import CrossEncoder

from document_intelligence_agent.retrieval.retriever import RetrievedChunk


class Reranker(Protocol):
    """Rescores retrieved chunks against the query and keeps the best ones."""

    def rerank(self, query: str, results: list[RetrievedChunk]) -> list[RetrievedChunk]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str, top_k: int) -> None:
        self.model = CrossEncoder(model_name)
        self.top_k = top_k

    def rerank(self, query: str, results: list[RetrievedChunk]) -> list[RetrievedChunk]:
        scores = self.model.predict([(query, result.chunk.text) for result in results])
        return _best(results, [float(score) for score in scores], self.top_k)


class TEIReranker:
    """Call the /rerank API of a Hugging Face Text Embeddings Inference server."""

    def __init__(
            self,
            base_url: str,
            top_k: int,
            api_key: str | None = None,
            batch_size: int = 32,
    ) -> None:
        self.client = httpx2.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else None,
            timeout=60,
        )
        self.top_k = top_k
        self.batch_size = batch_size

    def rerank(self, query: str, results: list[RetrievedChunk]) -> list[RetrievedChunk]:
        texts = [result.chunk.text for result in results]
        scores: list[float] = []
        for start in range(0, len(texts), self.batch_size):
            scores += self._score(query, texts[start:start + self.batch_size])
        return _best(results, scores, self.top_k)

    def _score(self, query: str, texts: list[str]) -> list[float]:
        response = self.client.post("/rerank", json={"query": query, "texts": texts})
        response.raise_for_status()
        # The server returns the texts sorted by score, not in request order.
        ranks = sorted(response.json(), key=lambda rank: rank["index"])
        return [rank["score"] for rank in ranks]


def _best(
        results: list[RetrievedChunk],
        scores: list[float],
        top_k: int,
) -> list[RetrievedChunk]:
    # All scores, in input order: what a trace needs to show what was dropped.
    trace.get_current_span().set_attribute("app.rerank.all_scores", scores)
    rescored = [
        replace(result, score=score)
        for result, score in zip(results, scores, strict=True)
    ]
    return sorted(rescored, key=lambda result: result.score, reverse=True)[:top_k]
