from document_intelligence_agent.chunking.chunker import Chunk
from document_intelligence_agent.retrieval.retriever import RetrievedChunk, Retriever


class FakeEmbedder:
    def embed_query(self, query: str) -> list[float]:
        return [float(len(query))]


class FakeStore:
    def __init__(self, hits: list[tuple[Chunk, float]]) -> None:
        self.hits = hits
        self.request: dict = {}

    def search(self, **request) -> list[tuple[Chunk, float]]:
        self.request = request
        return self.hits


def test_retriever_searches_with_the_embedded_query():
    chunk = Chunk("text", "a.pdf", [1], None, ["text"], [], [], "text", 0)
    store = FakeStore([(chunk, 0.7)])

    results = Retriever(FakeEmbedder(), store, top_k=5).retrieve("four", document_ids=["a.pdf"])

    assert results == [RetrievedChunk(chunk, 0.7)]
    assert store.request == {
        "query": "four",
        "query_embedding": [4.0],
        "top_k": 5,
        "document_ids": ["a.pdf"],
    }
