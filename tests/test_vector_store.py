from qdrant_client import QdrantClient

from document_intelligence_agent.chunking.chunker import Chunk
from document_intelligence_agent.vector_store.qdrant_store import QdrantVectorStore


def make_store() -> QdrantVectorStore:
    return QdrantVectorStore(QdrantClient(location=":memory:"), "test")


def stored_payloads(store: QdrantVectorStore) -> list[dict]:
    points, _ = store.client.scroll(store.collection_name, limit=1000)
    return [point.payload or {} for point in points]


def make_chunk(document_id: str, text: str) -> Chunk:
    return Chunk(
        text=text,
        document_id=document_id,
        page_numbers=[1],
        section=None,
        item_types=["text"],
        provenance=[],
        headings=[],
        embedding_text=text,
        position=0,
    )


def make_two_document_store() -> QdrantVectorStore:
    store = make_store()
    store.add(
        chunks=[
            make_chunk("a.pdf", "first chunk of a"),
            make_chunk("a.pdf", "second chunk of a"),
            make_chunk("b.pdf", "only chunk of b"),
        ],
        embeddings=[[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]],
    )
    return store


def result_document_ids(hits) -> set[str]:
    return {chunk.document_id for chunk, _ in hits}


def test_search_returns_the_chunk_unchanged():
    chunk = Chunk(
        text="Docling reads PDFs.",
        document_id="a.pdf",
        page_numbers=[1, 2],
        section="Intro",
        item_types=["text"],
        provenance=[{
            "page": 1,
            "bbox": {"left": 10.5, "top": 40.0, "right": 100.0, "bottom": 20.0},
            "coord_origin": "BOTTOMLEFT",
            "charspan": [0, 19],
            "text_offset": 0,
        }],
        headings=["Report", "Intro"],
        embedding_text="Intro\nDocling reads PDFs.",
        position=3,
    )
    store = make_store()
    store.add([chunk], [[1.0, 0.0]])

    [(found, _)] = store.search("Docling", [1.0, 0.0], top_k=1)

    assert found == chunk


def test_search_without_filter_searches_all_documents():
    hits = make_two_document_store().search("chunk", [1.0, 0.0], top_k=3)

    assert result_document_ids(hits) == {"a.pdf", "b.pdf"}


def test_search_filters_by_document_ids():
    hits = make_two_document_store().search("chunk", [1.0, 0.0], top_k=3, document_ids=["b.pdf"])

    assert result_document_ids(hits) == {"b.pdf"}
    assert len(hits) == 1


def test_delete_document_removes_only_its_chunks():
    store = make_two_document_store()

    store.delete_document("a.pdf")

    assert {payload["document_id"] for payload in stored_payloads(store)} == {"b.pdf"}


def test_delete_document_before_anything_is_stored_does_nothing():
    make_store().delete_document("a.pdf")


def test_search_before_anything_is_stored_finds_nothing():
    assert make_store().search("question", [1.0, 0.0], top_k=3) == []


def test_search_finds_exact_keyword_that_embedding_ranks_last():
    store = make_store()
    store.add(
        chunks=[
            make_chunk("a.pdf", "the service starts normally"),
            make_chunk("a.pdf", "startup takes a few seconds"),
            make_chunk("a.pdf", "error XJ-42 means the license expired"),
        ],
        embeddings=[[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]],
    )

    hits = store.search("what does XJ-42 mean", [1.0, 0.0], top_k=2)

    assert "error XJ-42 means the license expired" in {chunk.text for chunk, _ in hits}
