"""Build pipeline components from settings."""

from pydantic import SecretStr
from qdrant_client import QdrantClient

from document_intelligence_agent.config import (
    EmbeddingSettings,
    GeneratorSettings,
    RerankingSettings,
    VectorStoreSettings,
)
from document_intelligence_agent.embeddings.embedder import (
    Embedder,
    OpenAICompatibleEmbedder,
    SentenceTransformerEmbedder,
)
from document_intelligence_agent.rag.llm import (
    Generator,
    OpenAICompatibleGenerator,
    TransformersGenerator,
)
from document_intelligence_agent.reranking.reranker import (
    CrossEncoderReranker,
    Reranker,
    TEIReranker,
)


def build_embedder(settings: EmbeddingSettings) -> Embedder:
    if settings.backend == "local":
        return SentenceTransformerEmbedder(settings.model)

    return OpenAICompatibleEmbedder(
        model_name=settings.model,
        base_url=settings.base_url,
        api_key=_secret(settings.api_key),
        batch_size=settings.batch_size,
    )


def build_qdrant_client(settings: VectorStoreSettings) -> QdrantClient:
    return QdrantClient(location=settings.location, api_key=_secret(settings.api_key))


def build_reranker(settings: RerankingSettings) -> Reranker:
    if settings.backend == "local":
        return CrossEncoderReranker(settings.model, settings.top_k)

    return TEIReranker(
        base_url=settings.base_url,
        top_k=settings.top_k,
        api_key=_secret(settings.api_key),
        batch_size=settings.batch_size,
    )


def build_generator(settings: GeneratorSettings) -> Generator:
    """Create the LLM backend named in the settings."""
    if settings.backend == "transformers":
        return TransformersGenerator(
            model_name=settings.model,
            max_new_tokens=settings.max_new_tokens,
        )

    return OpenAICompatibleGenerator(
        model_name=settings.model,
        base_url=settings.base_url,
        api_key=_secret(settings.api_key),
        reasoning_effort=settings.reasoning_effort,
        temperature=settings.temperature,
    )


def _secret(value: SecretStr | None) -> str | None:
    return value.get_secret_value() if value else None
