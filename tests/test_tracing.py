import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from qdrant_client import QdrantClient

from document_intelligence_agent.chunking.chunker import Chunk
from document_intelligence_agent.config import (
    GeneratorSettings,
    ParserSettings,
    RerankingSettings,
    Settings,
    TracingSettings,
    VectorStoreSettings,
)
from document_intelligence_agent.ingestion.loader import DocumentLoader
from document_intelligence_agent.rag import pipeline as pipeline_module
from document_intelligence_agent.rag.generator import RAGGenerator
from document_intelligence_agent.rag.pipeline import RAGPipeline, build_pipeline
from document_intelligence_agent.reranking.reranker import _best
from document_intelligence_agent.retrieval.retriever import Retriever
from document_intelligence_agent.tracing import (
    SPAN_LIMITS,
    build_tracer_provider,
    configure_tracing,
    tracer,
)
from document_intelligence_agent.vector_store.qdrant_store import QdrantVectorStore

CHUNK_COUNT = 120  # over OpenTelemetry's default limit of 128 attributes once listed
SEARCH_TOP_K = 100


class FakeLoader:
    def load(self, path: Path) -> list[str]:
        return [f"chunk {number}" for number in range(CHUNK_COUNT)]


class FakeChunker:
    def chunk(self, document: list[str], document_id: str) -> list[Chunk]:
        return [
            Chunk(text, document_id, [1], "Intro", ["text"], [], ["Intro"], text, position)
            for position, text in enumerate(document)
        ]


class FakeEmbedder:
    def embed_chunks(self, chunks: list[Chunk]) -> list[list[float]]:
        return [[1.0, float(chunk.position)] for chunk in chunks]

    def embed_query(self, query: str) -> list[float]:
        return [1.0, 0.0]


class FakeReranker:
    def rerank(self, query, results):
        return _best(results, [float(number) for number in range(len(results))], top_k=3)


class FakeLLM:
    def generate(self, prompt: str) -> str:
        return "Answer [1]."


@pytest.fixture(scope="module")
def exporter() -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    provider = TracerProvider(span_limits=SPAN_LIMITS)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    configure_tracing(Settings(tracing=TracingSettings()))
    return exporter


@pytest.fixture
def spans(exporter) -> dict:
    """Index a document and answer one question; spans by name."""
    exporter.clear()
    embedder = FakeEmbedder()
    store = QdrantVectorStore(QdrantClient(location=":memory:"), "test")
    pipeline = RAGPipeline(
        FakeLoader(),
        FakeChunker(),
        embedder,
        store,
        Retriever(embedder, store, top_k=SEARCH_TOP_K),
        FakeReranker(),
        RAGGenerator(FakeLLM()),
    )
    pipeline.index(Path("a.pdf"))
    pipeline.answer("question")
    return {span.name: span for span in exporter.get_finished_spans()}


@pytest.fixture
def without_content():
    configure_tracing(Settings(tracing=TracingSettings(record_content=False)))
    yield
    configure_tracing(Settings(tracing=TracingSettings()))


def document_count(span, prefix: str) -> int:
    return sum(key.startswith(prefix) and key.endswith(".document.id") for key in span.attributes)


def test_every_stage_is_traced_under_its_parent(spans):
    def parent(name: str) -> str:
        return next(s.name for s in spans.values() if s.context.span_id == spans[name].parent.span_id)

    for name in ["parse", "chunk", "embed_chunks", "store"]:
        assert parent(name) == "index_document"
    for name in ["search", "rerank", "generate"]:
        assert parent(name) == "answer"
    assert parent("embed_query") == "search"
    assert parent("llm") == "generate"


def test_nothing_is_dropped_from_long_lists(spans):
    chunks = json.loads(spans["chunk"].attributes["app.chunks"])
    search, rerank = spans["search"], spans["rerank"]

    assert all(span.dropped_attributes == 0 for span in spans.values())
    assert [chunk["id"] for chunk in chunks] == [f"a.pdf#{n}" for n in range(CHUNK_COUNT)]
    assert len(search.attributes) > 128
    assert document_count(search, "retrieval.documents") == SEARCH_TOP_K
    assert document_count(rerank, "reranker.input_documents") == SEARCH_TOP_K
    assert document_count(rerank, "reranker.output_documents") == 3
    assert len(rerank.attributes["app.rerank.all_scores"]) == SEARCH_TOP_K


def test_viewers_can_tell_each_step_apart(spans):
    kinds = {name: span.attributes["openinference.span.kind"] for name, span in spans.items()}
    metadata = json.loads(spans["search"].attributes["retrieval.documents.0.document.metadata"])

    assert kinds == {
        "index_document": "CHAIN", "parse": "CHAIN", "chunk": "CHAIN", "embed_chunks": "EMBEDDING",
        "store": "CHAIN", "answer": "CHAIN", "search": "RETRIEVER", "embed_query": "EMBEDDING",
        "rerank": "RERANKER", "generate": "CHAIN", "llm": "LLM",
    }
    assert metadata == {"document_id": "a.pdf", "pages": [1], "section": "Intro"}


def test_answer_and_prompt_are_recorded(spans):
    answer, llm = spans["answer"].attributes, spans["llm"].attributes

    assert answer["input.value"] == "question"
    assert answer["output.value"] == "Answer [1]."
    assert answer["app.refused"] is False
    assert list(answer["app.cited_chunks"]) == [spans["rerank"].attributes["reranker.output_documents.0.document.id"]]
    assert "question" in llm["input.value"]
    assert llm["output.value"] == "Answer [1]."


def test_record_content_false_leaves_text_out(without_content, spans):
    keys = [key for span in spans.values() for key in span.attributes]
    chunks = json.loads(spans["chunk"].attributes["app.chunks"])

    assert not [key for key in keys if key in ("input.value", "output.value") or key.endswith(".content")]
    assert all("text" not in chunk for chunk in chunks)
    assert spans["search"].attributes["retrieval.documents.0.document.score"] > 0


def test_otlp_receives_every_attribute(spans):
    received: list[bytes] = []

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Receiver)
    threading.Thread(target=server.handle_request, daemon=True).start()
    OTLPSpanExporter(endpoint=f"http://127.0.0.1:{server.server_port}/v1/traces").export(
        list(spans.values()),
    )
    server.server_close()

    request = ExportTraceServiceRequest.FromString(received[0])
    sent = {
        span.name: span
        for resource_spans in request.resource_spans
        for scope_spans in resource_spans.scope_spans
        for span in scope_spans.spans
    }
    for name, span in spans.items():
        assert len(sent[name].attributes) == len(span.attributes)
        assert sent[name].dropped_attributes_count == 0


def test_file_exporter_writes_one_json_line_per_span(tmp_path):
    path = tmp_path / "new_folder" / "traces.jsonl"
    provider = build_tracer_provider(Settings(tracing=TracingSettings(exporter="file", file_path=path)))

    with provider.get_tracer("test").start_as_current_span("outer"):
        with provider.get_tracer("test").start_as_current_span("inner") as span:
            span.set_attributes({f"key{number}": number for number in range(200)})
    provider.shutdown()

    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["name"] for line in lines] == ["inner", "outer"]
    assert len(lines[0]["attributes"]) == 200
    assert lines[0]["resource"]["attributes"]["openinference.project.name"] == "document-intelligence-agent"
    assert "app.settings" not in lines[0]["resource"]["attributes"]


def test_off_sets_up_nothing():
    assert build_tracer_provider(Settings(tracing=TracingSettings())) is None


@pytest.mark.parametrize(("endpoint", "warned"), [
    ("http://localhost:6006/v1/traces", False),
    ("http://127.0.0.1:5000/v1/traces", False),
    ("https://cloud.example.com/v1/traces", True),
])
def test_warns_when_traces_leave_this_machine(caplog, endpoint, warned):
    settings = Settings(tracing=TracingSettings(exporter="otlp", endpoint=endpoint))

    with caplog.at_level(logging.WARNING):
        build_tracer_provider(settings).shutdown()

    assert ("not on this machine" in caplog.text) is warned


def test_settings_are_on_each_root_span_only(spans):
    roots = {name for name, span in spans.items() if span.parent is None}

    assert roots == {"index_document", "answer"}
    for name, span in spans.items():
        assert ("app.settings" in span.attributes) is (name in roots)
    assert json.loads(spans["answer"].attributes["app.settings"])["retrieval"]["top_k"] == 20


@pytest.fixture
def with_secrets():
    configure_tracing(Settings(
        generator=GeneratorSettings(base_url="http://user:url-password@host:8000/v1", api_key="api-key-1"),
        reranking=RerankingSettings(api_key="api-key-2"),
        vector_store=VectorStoreSettings(location="https://qdrant:url-password-2@db.example.com:6333", api_key="api-key-3"),
        tracing=TracingSettings(endpoint="http://u:url-password-3@localhost:6006/v1/traces", headers={"authorization": "api-key-4"}),
    ))
    yield
    configure_tracing(Settings(tracing=TracingSettings()))


def test_no_secret_or_url_password_is_traced(with_secrets, spans):
    written = "".join(span.to_json() for span in spans.values())
    settings = json.loads(spans["answer"].attributes["app.settings"])

    for secret in ["url-password", "api-key-"]:
        assert secret not in written
    assert settings["generator"]["base_url"] == "http://user:***@host:8000/v1"
    assert settings["vector_store"]["location"] == "https://qdrant:***@db.example.com:6333"


def test_warning_hides_the_endpoint_password(caplog):
    settings = Settings(tracing=TracingSettings(exporter="otlp", endpoint="https://u:url-password@cloud.example.com/v1/traces"))

    with caplog.at_level(logging.WARNING):
        build_tracer_provider(settings).shutdown()

    assert "u:***@cloud.example.com" in caplog.text
    assert "url-password" not in caplog.text


def test_loader_records_status_and_page_text(exporter):
    exporter.clear()
    with tracer.start_as_current_span("parse"):
        document = DocumentLoader(ParserSettings()).load(Path("tests/fixtures/docling_technical_report.pdf"))
    [span] = exporter.get_finished_spans()
    pages = json.loads(span.attributes["app.pages"])

    assert span.attributes["app.parse.status"] == "success"
    assert span.attributes["app.page_count"] == len(document.pages)
    assert "Docling Technical Report" in pages["1"]


def test_startup_traces_each_model_load(exporter, monkeypatch):
    monkeypatch.setattr(pipeline_module, "build_embedder", lambda settings: FakeEmbedder())
    monkeypatch.setattr(pipeline_module, "build_reranker", lambda settings: FakeReranker())
    monkeypatch.setattr(pipeline_module, "build_generator", lambda settings: FakeLLM())
    exporter.clear()

    build_pipeline(Settings())
    spans = {span.name: span for span in exporter.get_finished_spans()}
    startup = spans["startup"].context.span_id

    for name in ["load_embedder", "load_chunker", "load_reranker", "load_llm"]:
        assert spans[name].parent.span_id == startup
