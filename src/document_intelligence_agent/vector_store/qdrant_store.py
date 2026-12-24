import os
import uuid
from dataclasses import asdict
from pathlib import Path

from qdrant_client import QdrantClient, models

from document_intelligence_agent.chunking.chunker import Chunk

BM25_MODEL = "Qdrant/bm25"
# fastembed, which runs the BM25 model, caches it in /tmp by default, where a
# reboot deletes it and the next start needs the internet.
BM25_CACHE_DIR = os.environ.get("FASTEMBED_CACHE_PATH", str(Path.home() / ".cache" / "fastembed"))


class QdrantVectorStore:
    """Hybrid search: embedding similarity and BM25 keyword match, fused by
    Reciprocal Rank Fusion."""

    def __init__(self, client: QdrantClient, collection_name: str) -> None:
        self.client = client
        self.collection_name = collection_name

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")

        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                self.collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=len(embeddings[0]),
                        distance=models.Distance.COSINE,
                    ),
                },
                sparse_vectors_config={
                    "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF),
                },
            )

        self.client.upsert(
            self.collection_name,
            points=[
                models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk.document_id}:{index}")),
                    vector={
                        "dense": embedding,
                        "bm25": _bm25(chunk.embedding_text),
                    },
                    payload=asdict(chunk),
                )
                for index, (chunk, embedding) in enumerate(zip(chunks, embeddings))
            ],
        )

    def delete_document(self, document_id: str) -> None:
        if not self.client.collection_exists(self.collection_name):
            return

        self.client.delete(
            self.collection_name,
            points_selector=models.FilterSelector(filter=_documents_filter([document_id])),
        )

    def search(
            self,
            query: str,
            query_embedding: list[float],
            top_k: int,
            document_ids: list[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Returns (chunk, score) pairs, best first. If `document_ids` is
        given, only those documents are searched."""
        if not self.client.collection_exists(self.collection_name):
            return []

        points = self.client.query_points(
            self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=query_embedding,
                    using="dense",
                    limit=top_k,
                ),
                models.Prefetch(
                    query=_bm25(query),
                    using="bm25",
                    limit=top_k,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=_documents_filter(document_ids) if document_ids is not None else None,
            limit=top_k,
            with_payload=True,
        ).points
        return [(Chunk(**(point.payload or {})), point.score) for point in points]


def _bm25(text: str) -> models.Document:
    return models.Document(text=text, model=BM25_MODEL, options={"cache_dir": BM25_CACHE_DIR})


def _documents_filter(document_ids: list[str]) -> models.Filter:
    return models.Filter(
        must=[models.FieldCondition(key="document_id", match=models.MatchAny(any=document_ids))],
    )
