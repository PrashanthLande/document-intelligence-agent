import json
import logging
from pathlib import Path

from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import (
    ProcessingPipeline,
    VlmConvertOptions,
    VlmPipelineOptions,
)
from docling.datamodel.service.options import ConvertDocumentsOptions
from docling.document_converter import (
    DocumentConverter,
    ImageFormatOption,
    PdfFormatOption,
)
from docling.pipeline.vlm_pipeline import VlmPipeline
from docling.service_client import DoclingServiceClient
from docling_core.types.doc import DoclingDocument
from opentelemetry import trace

from document_intelligence_agent.config import ParserSettings
from document_intelligence_agent.tracing import record_content

logger = logging.getLogger(__name__)


class DocumentLoader:
    def __init__(self, settings: ParserSettings) -> None:
        self.converter = (
            _local_converter(settings)
            if settings.backend == "local"
            else _docling_serve_client(settings)
        )

    def load(self, source: str | Path) -> DoclingDocument:
        # Failed conversions raise; partial ones, e.g. with some pages
        # unreadable, return what could be converted.
        result = self.converter.convert(source)

        if result.status != ConversionStatus.SUCCESS:
            logger.warning(
                "%s was only partly converted (%s): %s",
                source,
                result.status.value,
                "; ".join(error.error_message for error in result.errors),
            )

        span = trace.get_current_span()
        if span.is_recording():
            span.set_attributes({
                "app.parse.status": result.status.value,
                "app.parse.errors": [error.error_message for error in result.errors],
                "app.page_count": len(result.document.pages),
            })
            if record_content():
                # To tell text misread from the PDF from text lost in chunking.
                span.set_attribute("app.pages", json.dumps({
                    page: result.document.export_to_markdown(page_no=page)
                    for page in result.document.pages
                }))

        return result.document


def _local_converter(settings: ParserSettings) -> DocumentConverter:
    if settings.pipeline == "standard":
        return DocumentConverter()

    pipeline_options = VlmPipelineOptions(
        vlm_options=VlmConvertOptions.from_preset(settings.vlm_preset)
    )

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=VlmPipeline,
                pipeline_options=pipeline_options,
            ),
            InputFormat.IMAGE: ImageFormatOption(
                pipeline_cls=VlmPipeline,
                pipeline_options=pipeline_options,
            ),
        }
    )


def _docling_serve_client(settings: ParserSettings) -> DoclingServiceClient:
    options = ConvertDocumentsOptions(
        pipeline=ProcessingPipeline(settings.pipeline),
        vlm_pipeline_preset=(
            settings.vlm_preset if settings.pipeline == "vlm" else None
        ),
    )

    return DoclingServiceClient(
        url=settings.url,
        options=options,
        job_timeout=settings.timeout_seconds,
    )
