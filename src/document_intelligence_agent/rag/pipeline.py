import json
from pathlib import Path

from openinference.semconv.trace import RerankerAttributes, SpanAttributes

from document_intelligence_agent.chunking.chunker import Chunk, DocumentChunker
from document_intelligence_agent.config import Settings
from document_intelligence_agent.embeddings.embedder import Embedder
from document_intelligence_agent.factory import (
    build_embedder,
    build_generator,
    build_qdrant_client,
    build_reranker,
)
from document_intelligence_agent.ingestion.loader import DocumentLoader
from document_intelligence_agent.rag.generator import NO_EVIDENCE_ANSWER, Answer, RAGGenerator
from document_intelligence_agent.reranking.reranker import Reranker
from document_intelligence_agent.retrieval.retriever import Retriever
from document_intelligence_agent.tracing import (
    CHAIN,
    EMBEDDING,
    INPUT,
    OUTPUT,
    RERANKER,
    RETRIEVER,
    SETTINGS,
    SPAN_KIND,
    chunk_id,
    documents,
    record_content,
    settings_json,
    tracer,
)
from document_intelligence_agent.vector_store.qdrant_store import QdrantVectorStore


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

        with tracer.start_as_current_span("index_document") as span:
            span.set_attributes({
                SPAN_KIND: CHAIN,
                SETTINGS: settings_json(),
                "app.document_id": document_id,
            })

            with tracer.start_as_current_span("parse") as parse_span:
                parse_span.set_attribute(SPAN_KIND, CHAIN)
                document = self.loader.load(path)

            with tracer.start_as_current_span("chunk") as chunk_span:
                chunks = self.chunker.chunk(document, document_id)
                chunk_span.set_attributes({SPAN_KIND: CHAIN, "app.chunk_count": len(chunks)})
                if chunk_span.is_recording():
                    chunk_span.set_attribute("app.chunks", _chunks_json(chunks))

            if not chunks:
                raise ValueError(f"No text found in {path.name}.")

            with tracer.start_as_current_span("embed_chunks") as embed_span:
                embed_span.set_attribute(SPAN_KIND, EMBEDDING)
                embeddings = self.embedder.embed_chunks(chunks)

            with tracer.start_as_current_span("store") as store_span:
                store_span.set_attribute(SPAN_KIND, CHAIN)
                self.vector_store.delete_document(document_id)
                self.vector_store.add(chunks, embeddings)

            span.set_attribute("app.chunk_count", len(chunks))
            return len(chunks)

    def answer(self, query: str, document_ids: list[str] | None = None) -> Answer:
        """If `document_ids` is given, only those documents are searched."""
        with tracer.start_as_current_span("answer") as span:
            span.set_attributes({
                SPAN_KIND: CHAIN,
                SETTINGS: settings_json(),
                "app.document_ids": document_ids or [],
            })
            if record_content():
                span.set_attribute(INPUT, query)

            with tracer.start_as_current_span("search") as search_span:
                retrieved = self.retriever.retrieve(query, document_ids)
                search_span.set_attributes({SPAN_KIND: RETRIEVER, "app.top_k": self.retriever.top_k})
                if search_span.is_recording():
                    search_span.set_attributes(documents(SpanAttributes.RETRIEVAL_DOCUMENTS, retrieved))

            if not retrieved:
                # Without evidence the LLM could only make an answer up.
                answer = Answer(NO_EVIDENCE_ANSWER, [], [])
            else:
                with tracer.start_as_current_span("rerank") as rerank_span:
                    evidence = self.reranker.rerank(query, retrieved)
                    rerank_span.set_attribute(SPAN_KIND, RERANKER)
                    if rerank_span.is_recording():
                        rerank_span.set_attributes(
                            documents(RerankerAttributes.RERANKER_INPUT_DOCUMENTS, retrieved)
                            | documents(RerankerAttributes.RERANKER_OUTPUT_DOCUMENTS, evidence)
                        )

                with tracer.start_as_current_span("generate") as generate_span:
                    generate_span.set_attribute(SPAN_KIND, CHAIN)
                    answer = self.generator.generate(query, evidence)

            span.set_attributes({
                "app.refused": answer.text == NO_EVIDENCE_ANSWER,
                "app.citations": answer.citations,
                "app.cited_chunks": [chunk_id(answer.evidence[n - 1].chunk) for n in answer.citations],
            })
            if record_content():
                span.set_attribute(OUTPUT, answer.text)

            return answer


def build_pipeline(settings: Settings) -> RAGPipeline:
    with tracer.start_as_current_span("startup") as span:
        span.set_attribute(SPAN_KIND, CHAIN)

        with tracer.start_as_current_span("load_embedder"):
            embedder = build_embedder(settings.embedding)

        with tracer.start_as_current_span("load_chunker"):
            chunker = DocumentChunker(settings.chunking, settings.embedding.model)

        with tracer.start_as_current_span("load_reranker"):
            reranker = build_reranker(settings.reranking)

        with tracer.start_as_current_span("load_llm"):
            generator = RAGGenerator(build_generator(settings.generator))

        vector_store = QdrantVectorStore(
            build_qdrant_client(settings.vector_store),
            settings.vector_store.collection,
        )

        return RAGPipeline(
            loader=DocumentLoader(settings.parser),
            chunker=chunker,
            embedder=embedder,
            vector_store=vector_store,
            retriever=Retriever(embedder, vector_store, settings.retrieval.top_k),
            reranker=reranker,
            generator=generator,
        )


def _chunks_json(chunks: list[Chunk]) -> str:
    """One attribute for all chunks instead of thousands."""
    return json.dumps([
        {
            "id": chunk_id(chunk),
            "pages": chunk.page_numbers,
            "section": chunk.section,
            "headings": chunk.headings,
            "item_types": chunk.item_types,
        }
        | ({"text": chunk.text} if record_content() else {})
        for chunk in chunks
    ])
