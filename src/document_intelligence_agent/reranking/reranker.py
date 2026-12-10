from dataclasses import replace

from sentence_transformers import CrossEncoder

from document_intelligence_agent.retrieval.retriever import RetrievedChunk


class DocumentReranker:
    """Rerank retrieved document chunks using a cross-encoder."""

    def __init__(
            self,
            model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self.model = CrossEncoder(model_name)

    def rerank(
            self,
            query: str,
            results: list[RetrievedChunk],
            top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Rerank retrieval results for a query."""
        scores = self.model.predict([(query, result.chunk.text) for result in results])

        reranked = [
            replace(result, score=float(score))
            for result, score in zip(results, scores)
        ]
        reranked.sort(key=lambda result: result.score, reverse=True)

        return reranked[:top_k]
