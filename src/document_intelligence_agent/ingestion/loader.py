from pathlib import Path

from docling.datamodel.base_models import InputFormat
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

from document_intelligence_agent.config import ParserSettings


class DocumentLoader:
    def __init__(self, settings: ParserSettings) -> None:
        self.converter = (
            _local_converter(settings)
            if settings.backend == "local"
            else _docling_serve_client(settings)
        )

    def load(self, source: str | Path) -> DoclingDocument:
        return self.converter.convert(source).document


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
