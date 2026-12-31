from dataclasses import dataclass

from document_intelligence_agent.chunking.chunker import Chunk
from document_intelligence_agent.embeddings.embedder import Embedder
from document_intelligence_agent.tracing import EMBEDDING, SPAN_KIND, tracer
from document_intelligence_agent.vector_store.qdrant_store import QdrantVectorStore


@dataclass
class RetrievedChunk:
    chunk: Chunk
    # Relevance from the latest stage: retrieval, then reranking. Higher is better.
    score: float


class Retriever:
    def __init__(
            self,
            embedder: Embedder,
            vector_store: QdrantVectorStore,
            top_k: int,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.top_k = top_k

    def retrieve(self, query: str, document_ids: list[str] | None = None) -> list[RetrievedChunk]:
        """If `document_ids` is given, only those documents are searched."""
        with tracer.start_as_current_span("embed_query") as span:
            span.set_attribute(SPAN_KIND, EMBEDDING)
            query_embedding = self.embedder.embed_query(query)

        hits = self.vector_store.search(
            query=query,
            query_embedding=query_embedding,
            top_k=self.top_k,
            document_ids=document_ids,
        )
        return [RetrievedChunk(chunk, score) for chunk, score in hits]
