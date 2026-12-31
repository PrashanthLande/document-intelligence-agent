from pathlib import Path

import pytest
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
    TableCell,
    TableData,
)

from document_intelligence_agent.chunking.chunker import Chunk, DocumentChunker
from document_intelligence_agent.config import ChunkingSettings, EmbeddingSettings

FIXTURE = Path("tests/fixtures/docling_technical_report.pdf")

# all-MiniLM-L6-v2's input limit, including its special tokens.
EMBEDDING_MODEL_LIMIT = 256


@pytest.fixture(scope="module")
def chunker() -> DocumentChunker:
    return DocumentChunker(ChunkingSettings(), EmbeddingSettings().model)


@pytest.fixture(scope="module")
def chunks(chunker, document) -> list[Chunk]:
    return chunker.chunk(document, document_id=FIXTURE.name)


def test_tokenizer_setting_replaces_the_embedding_model():
    # An OpenAI model name has no Hugging Face tokenizer.
    chunker = DocumentChunker(
        ChunkingSettings(tokenizer=EmbeddingSettings().model),
        "text-embedding-3-small",
    )

    assert chunker.tokenizer.name_or_path == EmbeddingSettings().model


def test_document_chunking(chunks):
    assert chunks
    assert any(chunk.section for chunk in chunks)

    first = chunks[0]

    assert first.text
    assert first.document_id == FIXTURE.name
    assert first.page_numbers
    assert first.item_types
    assert first.provenance


def test_positions_number_chunks_in_document_order(chunks):
    assert [chunk.position for chunk in chunks] == list(range(len(chunks)))


def test_section_is_the_nearest_heading(chunks):
    for chunk in chunks:
        if chunk.headings:
            assert chunk.section == chunk.headings[-1]
        else:
            assert chunk.section is None


def test_embedding_text_adds_headings_to_text(chunks):
    for chunk in chunks:
        assert chunk.embedding_text.endswith(chunk.text)

        for heading in chunk.headings:
            assert heading in chunk.embedding_text


def test_chunks_fit_the_embedding_model(chunker, chunks):
    for chunk in chunks:
        token_count = len(chunker.tokenizer(chunk.embedding_text)["input_ids"])

        assert token_count <= EMBEDDING_MODEL_LIMIT


def test_short_items_are_merged(chunks):
    assert any(len(chunk.provenance) > 1 for chunk in chunks)


def test_chunk_table_items(chunks):
    table_chunks = [chunk for chunk in chunks if "table" in chunk.item_types]

    assert table_chunks
    assert all(chunk.text for chunk in table_chunks)
    assert all(chunk.page_numbers for chunk in table_chunks)
    assert all(chunk.provenance for chunk in table_chunks)


def test_table_cells_keep_their_headers(chunks):
    """Tables become "row, column = value" text, with the caption kept."""
    table_text = "\n".join(
        chunk.text for chunk in chunks if "table" in chunk.item_types
    )

    assert "Apple M3 Max, native backend.Mem = 6.20 GB" in table_text
    assert "Table 1: Runtime characteristics" in table_text


def test_provenance_offsets_point_into_text(chunks):
    for chunk in chunks:
        for entry in chunk.provenance:
            assert 0 <= entry["text_offset"] < len(chunk.text)


def test_provenance_offsets_locate_each_item(chunker):
    first = "The first paragraph."
    second = "The second paragraph."

    document = DoclingDocument(name="two-paragraphs")
    page = document.add_page(page_no=1, size=Size(width=100, height=100))

    for text in (first, second):
        document.add_text(
            label=DocItemLabel.TEXT,
            text=text,
            prov=ProvenanceItem(
                page_no=page.page_no,
                bbox=BoundingBox(l=0, t=10, r=100, b=0),
                charspan=(0, len(text)),
            ),
        )

    [chunk] = chunker.chunk(document, document_id="two-paragraphs.pdf")
    offsets = [entry["text_offset"] for entry in chunk.provenance]

    assert offsets == [chunk.text.index(first), chunk.text.index(second)]


def test_long_captioned_table_with_a_pipe_keeps_all_rows(chunker):
    rows = [["Station", "Upper"]] + [[str(i), f"{i}.22"] for i in range(1, 61)]
    # OCR can read a ruled table line as a pipe.
    rows[5][1] += "|"

    document = DoclingDocument(name="pipe-table")
    caption = document.add_text(label=DocItemLabel.CAPTION, text="Table 1")
    cells = [
        TableCell(
            text=text,
            column_header=r == 0,
            start_row_offset_idx=r,
            end_row_offset_idx=r + 1,
            start_col_offset_idx=c,
            end_col_offset_idx=c + 1,
        )
        for r, row in enumerate(rows)
        for c, text in enumerate(row)
    ]
    document.add_table(
        data=TableData(table_cells=cells, num_rows=len(rows), num_cols=2),
        caption=caption,
    )

    chunks = chunker.chunk(document, document_id="pipe-table.pdf")
    # A row can be cut across two chunks, so compare without spacing.
    text = "".join("".join(chunk.text.split()) for chunk in chunks)

    assert len(chunks) > 1
    for i in range(1, 61):
        assert f"{i},Upper={i}.22" in text
