from typing import Any

from document_intelligence_agent.embeddings.embedder import Embedder
from document_intelligence_agent.vector_store.qdrant_store import QdrantVectorStore


class Retriever:
    """Retrieve relevant document chunks for a query."""

    def __init__(
            self,
            embedder: Embedder,
            vector_store: QdrantVectorStore,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(
            self,
            query: str,
            top_k: int = 5,
            document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve the top-k chunks relevant to a query.

        If `document_ids` is given, only those documents are searched.
        """
        query_embedding = self.embedder.embed_query(query)

        hits = self.vector_store.search(
            query=query,
            query_embedding=query_embedding,
            top_k=top_k,
            document_ids=document_ids,
        )

        return [
            {"text": payload["text"], "metadata": payload, "score": score}
            for payload, score in hits
        ]