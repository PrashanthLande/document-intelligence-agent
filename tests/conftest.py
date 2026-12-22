from pathlib import Path

import pytest
from docling_core.types.doc import DoclingDocument

FIXTURE = Path("tests/fixtures/docling_technical_report.pdf")


@pytest.fixture(scope="session")
def document() -> DoclingDocument:
    """The fixture PDF, converted once per test run (about a minute)."""
    # Imported here so tests that don't parse documents start faster.
    from document_intelligence_agent.config import ParserSettings
    from document_intelligence_agent.ingestion.loader import DocumentLoader

    return DocumentLoader(ParserSettings()).load(FIXTURE)
