from sentence_transformers import SentenceTransformer

from document_intelligence_agent.chunking.chunker import Chunk
from document_intelligence_agent.config import EmbeddingSettings


class DocumentEmbedder:
    """Generate embeddings for document chunks."""

    def __init__(self, settings: EmbeddingSettings) -> None:
        self.model = SentenceTransformer(settings.model)

    def embed_chunks(self, chunks: list[Chunk]) -> list[list[float]]:
        """Generate one normalized embedding vector for each chunk.

        Embeds the chunk's headings together with its text.
        """
        texts = [chunk.embedding_text for chunk in chunks]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Generate one normalized embedding vector for a query."""
        return self.model.encode(
            query,
            normalize_embeddings=True,
        ).tolist()
