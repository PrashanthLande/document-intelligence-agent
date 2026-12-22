"""Real document in, cited answer out, with every real component from settings.toml."""

from pathlib import Path

from document_intelligence_agent.config import Settings
from document_intelligence_agent.rag.pipeline import build_pipeline

FIXTURE = Path("tests/fixtures/docling_technical_report.pdf")


def test_question_is_answered_with_page_and_location():
    pipeline = build_pipeline(Settings())
    pipeline.index(FIXTURE)

    answer = pipeline.answer("What OCR engine does Docling use?")

    assert "EasyOCR" in answer.text
    assert answer.citations

    cited = answer.evidence[answer.citations[0] - 1].chunk
    assert cited.document_id == FIXTURE.name
    assert cited.section == "OCR"
    assert cited.page_numbers
    assert cited.provenance[0]["bbox"]
