from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docling_core.transforms.chunker import DocChunk
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import (
    HuggingFaceTokenizer,
)
from docling_core.types.doc import DocItem, DoclingDocument

# Characters used to locate an item inside a chunk when its full text
# isn't there, e.g. a long paragraph split across two chunks.
OFFSET_PREFIX_CHARS = 40


@dataclass
class Chunk:
    text: str
    document_id: str
    page_numbers: list[int]
    section: str | None
    item_types: list[str]
    provenance: list[dict[str, Any]]
    # Heading path from the top of the document, e.g. ["3 Pipeline", "OCR"].
    headings: list[str]
    # Headings plus text: what gets embedded, so a chunk knows its context.
    embedding_text: str


class DocumentChunker:
    """Create provenance-aware chunks from a DoclingDocument.

    Uses Docling's HybridChunker: chunks follow the document structure,
    small items under the same headings are merged, and anything over the
    token limit is split. Sizes are counted with the embedding model's own
    tokenizer. Tables become "row, column = value" text with their caption.

    The default limit leaves room within all-MiniLM-L6-v2's 256 tokens for
    the 2 special tokens it adds and for the few tokens HybridChunker can
    overshoot by when it adds headings.
    """

    def __init__(
            self,
            tokenizer_model: str = "sentence-transformers/all-MiniLM-L6-v2",
            max_tokens: int = 248,
    ) -> None:
        self.max_tokens = max_tokens
        tokenizer = HuggingFaceTokenizer.from_pretrained(
            model_name=tokenizer_model,
            max_tokens=max_tokens,
        )
        self.tokenizer = tokenizer.get_tokenizer()
        self._chunker = HybridChunker(tokenizer=tokenizer)

    def chunk(
            self,
            document: DoclingDocument,
            document_id: str | Path,
    ) -> list[Chunk]:
        chunks: list[Chunk] = []

        for base_chunk in self._chunker.chunk(document):
            # chunk() is typed as BaseChunk but yields DocChunk, which has
            # the headings and doc_items we need.
            docling_chunk = DocChunk.model_validate(base_chunk)
            text = docling_chunk.text
            headings = docling_chunk.meta.headings or []
            provenance: list[dict[str, Any]] = []
            item_types: list[str] = []

            for item in docling_chunk.meta.doc_items:
                if item.label.value not in item_types:
                    item_types.append(item.label.value)

                text_offset = self._text_offset(text, item, document)

                for prov in item.prov:
                    provenance.append(
                        {
                            "page": prov.page_no,
                            "bbox": {
                                "left": prov.bbox.l,
                                "top": prov.bbox.t,
                                "right": prov.bbox.r,
                                "bottom": prov.bbox.b,
                            },
                            "coord_origin": prov.bbox.coord_origin.value,
                            "charspan": prov.charspan,
                            # Start of this item's text within the chunk text.
                            "text_offset": text_offset,
                        }
                    )

            chunks.append(
                Chunk(
                    text=text,
                    document_id=str(document_id),
                    page_numbers=sorted({entry["page"] for entry in provenance}),
                    section=headings[-1] if headings else None,
                    item_types=item_types,
                    provenance=provenance,
                    headings=headings,
                    embedding_text=self._chunker.contextualize(docling_chunk),
                )
            )

        return chunks

    def _text_offset(
            self,
            chunk_text: str,
            item: DocItem,
            document: DoclingDocument,
    ) -> int:
        """Find where an item's text starts in the chunk, or 0 if it can't be found."""
        # HybridChunker rebuilds items as plain DocItem, which drops their text,
        # so read it from the document. Tables and pictures have no text.
        item_text = getattr(item.get_ref().resolve(document), "text", "")

        for candidate in (item_text, item_text[:OFFSET_PREFIX_CHARS]):
            if candidate and (offset := chunk_text.find(candidate)) >= 0:
                return offset

        return 0
