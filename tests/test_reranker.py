import json

import httpx2

from document_intelligence_agent.chunking.chunker import Chunk
from document_intelligence_agent.config import RerankingSettings
from document_intelligence_agent.factory import build_reranker
from document_intelligence_agent.reranking.reranker import TEIReranker
from document_intelligence_agent.retrieval.retriever import RetrievedChunk


def make_results(*texts: str) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(Chunk(text, "a.pdf", [1], None, ["text"], [], [], text, position), score=0.5)
        for position, text in enumerate(texts)
    ]


def test_local_reranker_puts_the_relevant_chunk_first():
    results = make_results(
        "The weather forecast predicts rain tomorrow.",
        "Bananas are rich in potassium.",
        "Docling is a toolkit that converts documents.",
    )

    reranked = build_reranker(RerankingSettings(top_k=2)).rerank("What is Docling?", results)

    assert len(reranked) == 2
    assert reranked[0].chunk is results[2].chunk
    assert reranked[0].score > reranked[1].score


def test_local_reranker_accepts_no_results():
    assert build_reranker(RerankingSettings()).rerank("What is Docling?", []) == []


def test_tei_reranker_matches_scores_to_chunks_across_batches():
    scores = {"low": 0.1, "high": 0.9, "middle": 0.5}
    batches: list[list[str]] = []

    def server(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        assert request.url.path == "/rerank"
        assert body["query"] == "question"
        batches.append(body["texts"])
        ranks = [{"index": i, "score": scores[text]} for i, text in enumerate(body["texts"])]
        return httpx2.Response(200, json=sorted(ranks, key=lambda rank: -rank["score"]))

    reranker = TEIReranker("http://tei", top_k=2, batch_size=2)
    reranker.client = httpx2.Client(
        base_url="http://tei",
        transport=httpx2.MockTransport(server),
    )

    reranked = reranker.rerank("question", make_results("low", "high", "middle"))

    assert batches == [["low", "high"], ["middle"]]
    assert [(result.chunk.text, result.score) for result in reranked] == [("high", 0.9), ("middle", 0.5)]


def test_build_tei_reranker_from_settings():
    reranker = build_reranker(
        RerankingSettings(backend="tei", base_url="http://localhost:8081", api_key="secret", top_k=4)
    )

    assert isinstance(reranker, TEIReranker)
    assert reranker.top_k == 4
    assert reranker.client.base_url == "http://localhost:8081"
    assert reranker.client.headers["Authorization"] == "Bearer secret"
