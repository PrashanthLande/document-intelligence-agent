import uuid
from pathlib import Path

from document_intelligence_agent.chunking.chunker import DocumentChunker
from document_intelligence_agent.config import Settings
from document_intelligence_agent.embeddings.embedder import Embedder
from document_intelligence_agent.factory import (
    build_embedder,
    build_generator,
    build_qdrant_client,
    build_reranker,
)
from document_intelligence_agent.ingestion.loader import DocumentLoader
from document_intelligence_agent.rag.generator import Answer, RAGGenerator
from document_intelligence_agent.reranking.reranker import Reranker
from document_intelligence_agent.retrieval.retriever import Retriever
from document_intelligence_agent.vector_store.qdrant_store import QdrantVectorStore

NO_EVIDENCE_ANSWER = "The available document evidence is insufficient."


class RAGPipeline:
    """Index documents, then answer questions about them."""

    def __init__(
            self,
            loader: DocumentLoader,
            chunker: DocumentChunker,
            embedder: Embedder,
            vector_store: QdrantVectorStore,
            retriever: Retriever,
            reranker: Reranker,
            generator: RAGGenerator,
    ) -> None:
        self.loader = loader
        self.chunker = chunker
        self.embedder = embedder
        self.vector_store = vector_store
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator

    def index(self, path: Path, document_id: str | None = None) -> int:
        """Returns the number of chunks stored. `document_id` defaults to the
        file name; indexing the same ID again replaces the document."""
        document_id = document_id or path.name
        chunks = self.chunker.chunk(self.loader.load(path), document_id)

        if not chunks:
            raise ValueError(f"No text found in {path.name}.")

        embeddings = self.embedder.embed_chunks(chunks)
        self.vector_store.delete_document(document_id)
        self.vector_store.add(chunks, embeddings)
        return len(chunks)

    def answer(self, query: str, document_ids: list[str] | None = None) -> Answer:
        """If `document_ids` is given, only those documents are searched."""
        retrieved = self.retriever.retrieve(query, document_ids)

        if not retrieved:
            # Without evidence the LLM could only make an answer up.
            return Answer(NO_EVIDENCE_ANSWER, [], [])

        return self.generator.generate(query, self.reranker.rerank(query, retrieved))


def build_pipeline(settings: Settings, collection_name: str | None = None) -> RAGPipeline:
    """Without a collection name, a new empty collection is used."""
    embedder = build_embedder(settings.embedding)
    vector_store = QdrantVectorStore(
        build_qdrant_client(settings.vector_store),
        collection_name or f"documents-{uuid.uuid4().hex}",
    )

    return RAGPipeline(
        loader=DocumentLoader(settings.parser),
        chunker=DocumentChunker(settings.chunking, settings.embedding.model),
        embedder=embedder,
        vector_store=vector_store,
        retriever=Retriever(embedder, vector_store, settings.retrieval.top_k),
        reranker=build_reranker(settings.reranking),
        generator=RAGGenerator(build_generator(settings.generator)),
    )
