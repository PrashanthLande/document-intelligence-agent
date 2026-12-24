from types import SimpleNamespace

from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import VlmConvertOptions, VlmPipelineOptions
from docling.document_converter import DocumentConverter
from docling.pipeline.vlm_pipeline import VlmPipeline
from docling_core.types.doc import DoclingDocument

from document_intelligence_agent.config import ParserSettings
from document_intelligence_agent.ingestion.loader import DocumentLoader


def test_load_document(document):
    # `document` is the fixture PDF converted by DocumentLoader (conftest.py).
    assert isinstance(document, DoclingDocument)
    assert len(document.pages) > 0


def test_partial_conversion_is_logged(caplog):
    error = SimpleNamespace(error_message="page 3 failed")
    result = SimpleNamespace(status=ConversionStatus.PARTIAL_SUCCESS, errors=[error], document="document")
    loader = DocumentLoader(ParserSettings())
    loader.converter = SimpleNamespace(convert=lambda source: result)

    assert loader.load("a.pdf") == "document"
    assert "a.pdf was only partly converted (partial_success): page 3 failed" in caplog.text


def test_vlm_pipeline_uses_configured_preset():
    loader = DocumentLoader(
        ParserSettings(pipeline="vlm", vlm_preset="granite_docling_v2_2b")
    )

    assert isinstance(loader.converter, DocumentConverter)
    for input_format in (InputFormat.PDF, InputFormat.IMAGE):
        format_options = loader.converter.format_to_options[input_format]
        assert format_options.pipeline_cls is VlmPipeline
        assert isinstance(format_options.pipeline_options, VlmPipelineOptions)
        assert format_options.pipeline_options.vlm_options == (
            VlmConvertOptions.from_preset("granite_docling_v2_2b")
        )
