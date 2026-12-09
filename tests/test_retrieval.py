from pathlib import Path

from document_intelligence_agent.chunking.chunker import DocumentChunker
from document_intelligence_agent.config import ChunkingSettings, EmbeddingSettings
from document_intelligence_agent.embeddings.embedder import DocumentEmbedder
from document_intelligence_agent.retrieval.retriever import Retriever
from document_intelligence_agent.vector_store.chroma_store import (
    ChromaVectorStore,
)

FIXTURE = Path("tests/fixtures/docling_technical_report.pdf")


def test_vector_retrieval(document):
    chunks = DocumentChunker(ChunkingSettings(), EmbeddingSettings().model).chunk(
        document,
        document_id=FIXTURE.name,
    )

    embedder = DocumentEmbedder(EmbeddingSettings())
    embeddings = embedder.embed_chunks(chunks)

    store = ChromaVectorStore(
        collection_name="test_retrieval",
    )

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

    for result in results:
        assert result["id"]
        assert result["text"]
        assert result["metadata"]
        assert "distance" in result
