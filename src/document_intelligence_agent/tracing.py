"""Span attribute names follow OpenInference, so trace viewers show passages as documents."""

import atexit
import ipaddress
import json
import logging
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse, urlsplit

from openinference.semconv.resource import ResourceAttributes
from openinference.semconv.trace import DocumentAttributes, OpenInferenceSpanKindValues, SpanAttributes
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)

from document_intelligence_agent.config import Settings, TracingSettings

logger = logging.getLogger(__name__)

tracer = trace.get_tracer("document_intelligence_agent")

# OpenTelemetry keeps 128 attributes per span by default and drops the rest
# without an error; a search span lists every passage's attributes.
SPAN_LIMITS = SpanLimits(max_attributes=SpanLimits.UNSET, max_span_attributes=SpanLimits.UNSET)

SERVICE_NAME = "document-intelligence-agent"
SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
INPUT = SpanAttributes.INPUT_VALUE
OUTPUT = SpanAttributes.OUTPUT_VALUE
CHAIN = OpenInferenceSpanKindValues.CHAIN.value
EMBEDDING = OpenInferenceSpanKindValues.EMBEDDING.value
LLM = OpenInferenceSpanKindValues.LLM.value
RERANKER = OpenInferenceSpanKindValues.RERANKER.value
RETRIEVER = OpenInferenceSpanKindValues.RETRIEVER.value
# On the root span of each trace: Phoenix and MLflow drop resource attributes.
SETTINGS = "app.settings"

_record_content = True
_settings_json = ""


def configure_tracing(settings: Settings) -> None:
    global _record_content, _settings_json
    _record_content = settings.tracing.record_content
    _settings_json = masked_settings(settings)
    provider = build_tracer_provider(settings)

    if provider is not None:
        trace.set_tracer_provider(provider)
        atexit.register(provider.shutdown)


def build_tracer_provider(settings: Settings) -> TracerProvider | None:
    tracing = settings.tracing

    if tracing.exporter == "off":
        return None

    provider = TracerProvider(
        resource=Resource.create({
            "service.name": SERVICE_NAME,
            # Without it Phoenix files traces under its "default" project.
            ResourceAttributes.PROJECT_NAME: SERVICE_NAME,
        }),
        span_limits=SPAN_LIMITS,
    )
    provider.add_span_processor(_span_processor(tracing))
    return provider


def record_content() -> bool:
    return _record_content


def settings_json() -> str:
    return _settings_json


def masked_settings(settings: Settings) -> str:
    # model_dump masks SecretStr fields, but not a password inside a URL.
    return json.dumps({
        name: {key: _mask_url_password(value) if isinstance(value, str) else value
               for key, value in section.items()}
        for name, section in settings.model_dump(mode="json").items()
    })


def documents(prefix: str, results: Sequence[Any]) -> dict[str, Any]:
    """OpenInference document attributes for RetrievedChunks, in rank order."""
    attributes: dict[str, Any] = {}

    for index, result in enumerate(results):
        chunk = result.chunk
        key = f"{prefix}.{index}"
        attributes[f"{key}.{DocumentAttributes.DOCUMENT_ID}"] = chunk_id(chunk)
        attributes[f"{key}.{DocumentAttributes.DOCUMENT_SCORE}"] = result.score
        attributes[f"{key}.{DocumentAttributes.DOCUMENT_METADATA}"] = json.dumps({
            "document_id": chunk.document_id,
            "pages": chunk.page_numbers,
            "section": chunk.section,
        })
        if _record_content:
            attributes[f"{key}.{DocumentAttributes.DOCUMENT_CONTENT}"] = chunk.text

    return attributes


def chunk_id(chunk: Any) -> str:
    return f"{chunk.document_id}#{chunk.position}"


def _span_processor(tracing: TracingSettings) -> SimpleSpanProcessor | BatchSpanProcessor:
    if tracing.exporter == "file":
        tracing.file_path.parent.mkdir(parents=True, exist_ok=True)
        out = tracing.file_path.open("a", encoding="utf-8")
        atexit.register(out.close)  # runs after the provider's shutdown
        return SimpleSpanProcessor(
            ConsoleSpanExporter(out=out, formatter=lambda span: span.to_json(indent=None) + "\n"),
        )

    if not _is_local(tracing.endpoint):
        logger.warning(
            "Traces go to %s, which is not on this machine%s.",
            _mask_url_password(tracing.endpoint),
            "; they include document text (set record_content = false to leave it out)"
            if tracing.record_content else "",
        )

    return BatchSpanProcessor(
        OTLPSpanExporter(
            endpoint=tracing.endpoint,
            headers={name: value.get_secret_value() for name, value in tracing.headers.items()},
        ),
    )


def _is_local(url: str) -> bool:
    host = urlparse(url).hostname or ""

    if host == "localhost":
        return True

    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _mask_url_password(url: str) -> str:
    parts = urlsplit(url)

    if not parts.password:
        return url

    host = parts.netloc.rpartition("@")[2]
    return parts._replace(netloc=f"{parts.username}:***@{host}").geturl()
