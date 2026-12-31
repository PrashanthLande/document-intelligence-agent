from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from document_intelligence_agent.chunking.chunker import Chunk
from document_intelligence_agent.rag.generator import RAGGenerator
from document_intelligence_agent.rag.pipeline import RAGPipeline
from document_intelligence_agent.retrieval.retriever import Retriever
from document_intelligence_agent.vector_store.qdrant_store import QdrantVectorStore


class FakeLoader:
    """The "document" is the list of texts registered for the file name."""

    def __init__(self) -> None:
        self.files: dict[str, list[str]] = {}

    def load(self, path: Path) -> list[str]:
        return self.files[path.name]


class FakeChunker:
    def chunk(self, document: list[str], document_id: str) -> list[Chunk]:
        return [
            Chunk(text, document_id, [1], None, ["text"], [], [], text, position)
            for position, text in enumerate(document)
        ]


class FakeEmbedder:
    def embed_chunks(self, chunks: list[Chunk]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in chunks]

    def embed_query(self, query: str) -> list[float]:
        return [1.0, 0.0]


class FakeReranker:
    def rerank(self, query, results):
        return sorted(results, key=lambda result: result.chunk.text)


class FakeLLM:
    def __init__(self) -> None:
        self.called = False

    def generate(self, prompt: str) -> str:
        self.called = True
        return "Answer [1]."


@pytest.fixture
def pipeline() -> RAGPipeline:
    embedder = FakeEmbedder()
    store = QdrantVectorStore(QdrantClient(location=":memory:"), "test")
    return RAGPipeline(
        FakeLoader(),
        FakeChunker(),
        embedder,
        store,
        Retriever(embedder, store, top_k=10),
        FakeReranker(),
        RAGGenerator(FakeLLM()),
    )


def evidence_texts(pipeline: RAGPipeline, document_ids: list[str] | None = None) -> list[str]:
    return [result.chunk.text for result in pipeline.answer("question", document_ids).evidence]


def test_answer_uses_reranked_evidence_from_the_selected_documents(pipeline):
    pipeline.loader.files = {"a.pdf": ["a2", "a1"], "b.pdf": ["b1"]}

    assert pipeline.index(Path("a.pdf")) == 2
    assert pipeline.index(Path("b.pdf"), document_id="renamed.pdf") == 1

    assert pipeline.answer("question").text == "Answer [1]."
    assert evidence_texts(pipeline) == ["a1", "a2", "b1"]
    assert evidence_texts(pipeline, ["renamed.pdf"]) == ["b1"]


def test_indexing_a_document_again_replaces_it(pipeline):
    pipeline.loader.files = {"a.pdf": ["old 1", "old 2"]}
    pipeline.index(Path("a.pdf"))
    pipeline.loader.files = {"a.pdf": ["new"]}
    pipeline.index(Path("a.pdf"))

    assert evidence_texts(pipeline) == ["new"]


def test_question_without_evidence_is_not_sent_to_the_llm(pipeline):
    answer = pipeline.answer("question")

    assert answer.text == "The available document evidence is insufficient."
    assert answer.evidence == []
    assert not pipeline.generator.llm.called


def test_document_without_text_is_rejected(pipeline):
    pipeline.loader.files = {"blank.pdf": []}

    with pytest.raises(ValueError, match="blank.pdf"):
        pipeline.index(Path("blank.pdf"))
