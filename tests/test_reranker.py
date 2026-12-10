from document_intelligence_agent.chunking.chunker import Chunk
from document_intelligence_agent.reranking.reranker import (
    DocumentReranker,
)
from document_intelligence_agent.retrieval.retriever import RetrievedChunk


def make_chunk(text: str) -> Chunk:
    return Chunk(text, "a.pdf", [1], None, ["text"], [], [], text)


def test_reranker():
    results = [
        RetrievedChunk(make_chunk("Docling is a document understanding toolkit."), 0.5),
        RetrievedChunk(make_chunk("The weather forecast predicts rain tomorrow."), 0.4),
        RetrievedChunk(make_chunk("Docling supports document parsing and understanding."), 0.6),
    ]

    reranker = DocumentReranker()

    reranked = reranker.rerank(
        query="What is Docling?",
        results=results,
        top_k=2,
    )

    assert len(reranked) == 2
    assert reranked[0].score >= reranked[1].score

    print("\n--- Reranked results ---")

    for i, result in enumerate(reranked, start=1):
        print(f"\nResult {i}")
        print(f"Rerank score: {result.score}")
        print(f"Text: {result.chunk.text}")