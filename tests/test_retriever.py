from dataclasses import replace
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


def test_retriever_finds_relevant_chunks_in_selected_documents(document):
    chunks = DocumentChunker(ChunkingSettings(), EmbeddingSettings().model).chunk(
        document,
        document_id=FIXTURE.name,
    )
    copies = [replace(chunk, document_id="copy.pdf") for chunk in chunks]
    embedder = build_embedder(EmbeddingSettings())
    store = QdrantVectorStore(build_qdrant_client(VectorStoreSettings()), "test")
    store.add(chunks, embedder.embed_chunks(chunks))
    store.add(copies, embedder.embed_chunks(copies))

    results = Retriever(embedder, store, top_k=5).retrieve(
        "What OCR engine does Docling use?",
        document_ids=[FIXTURE.name],
    )

    assert len(results) == 5
    assert {result.chunk.document_id for result in results} == {FIXTURE.name}
    assert results[0].chunk.section == "OCR"
    assert [result.score for result in results] == sorted((result.score for result in results), reverse=True)
