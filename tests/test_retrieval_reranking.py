from pathlib import Path

from document_intelligence_agent.chunking.chunker import DocumentChunker
from document_intelligence_agent.config import (
    ChunkingSettings,
    EmbeddingSettings,
    VectorStoreSettings,
)
from document_intelligence_agent.factory import build_embedder, build_qdrant_client
from document_intelligence_agent.reranking.reranker import (
    DocumentReranker,
)
from document_intelligence_agent.retrieval.retriever import Retriever
from document_intelligence_agent.vector_store.qdrant_store import QdrantVectorStore

FIXTURE = Path("tests/fixtures/docling_technical_report.pdf")


def test_retrieval_and_reranking(document):
    # 1. Load document

    # 2. Create provenance-aware chunks
    chunks = DocumentChunker(ChunkingSettings(), EmbeddingSettings().model).chunk(
        document,
        document_id=FIXTURE.name,
    )

    # 3. Generate embeddings
    embedder = build_embedder(EmbeddingSettings())

    embeddings = embedder.embed_chunks(chunks)

    # 4. Store chunks and embeddings
    store = QdrantVectorStore(build_qdrant_client(VectorStoreSettings()), "test_retrieval_reranking")

    store.add(
        chunks=chunks,
        embeddings=embeddings,
    )

    # 5. Retrieve initial candidates
    retriever = Retriever(embedder, store, top_k=5)

    query = "What is Docling?"

    results = retriever.retrieve(query)

    assert len(results) == 5

    # 6. Rerank retrieved candidates
    reranker = DocumentReranker()

    reranked = reranker.rerank(
        query=query,
        results=results,
        top_k=3,
    )

    # 7. Validate reranked results
    assert len(reranked) == 3

    assert all(result.chunk.text for result in reranked)

    # Higher rerank score means higher relevance.
    assert reranked[0].score >= reranked[1].score >= reranked[2].score
