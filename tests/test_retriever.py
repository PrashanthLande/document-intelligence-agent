from pathlib import Path

from document_intelligence_agent.chunking.chunker import DocumentChunker
from document_intelligence_agent.config import (
    ChunkingSettings,
    EmbeddingSettings,
    VectorStoreSettings,
)
from document_intelligence_agent.factory import build_embedder, build_qdrant_client
from document_intelligence_agent.retrieval.retriever import Retriever
from document_intelligence_agent.vector_store.qdrant_store import QdrantVectorStore

FIXTURE = Path("tests/fixtures/docling_technical_report.pdf")


def test_retriever(document):
    chunks = DocumentChunker(ChunkingSettings(), EmbeddingSettings().model).chunk(
        document,
        document_id=FIXTURE.name,
    )

    embedder = build_embedder(EmbeddingSettings())

    embeddings = embedder.embed_chunks(chunks)

    store = QdrantVectorStore(build_qdrant_client(VectorStoreSettings()), "test_retriever")

    store.add(
        chunks=chunks,
        embeddings=embeddings,
    )

    retriever = Retriever(
        embedder=embedder,
        vector_store=store,
    )

    results = retriever.retrieve(
        query="What is Docling?",
        top_k=3,
    )

    assert len(results) == 3

    assert results[0]["text"]
    assert results[0]["metadata"]
    assert results[0]["score"] is not None
