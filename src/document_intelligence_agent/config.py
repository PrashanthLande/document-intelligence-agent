"""Settings from settings.toml, .env and environment variables.

Precedence: environment variables > .env > secret files > settings.toml > defaults.
"""

import os
from pathlib import Path
from typing import Literal

from openai.types.shared import ReasoningEffort
from pydantic import BaseModel, ConfigDict, SecretStr
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

DEFAULT_SETTINGS_FILE = "settings.toml"


class SettingsSection(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AppSettings(SettingsSection):
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class ParserSettings(SettingsSection):
    backend: Literal["local", "docling_serve"] = "local"
    pipeline: Literal["standard", "vlm"] = "standard"
    # vlm only.
    vlm_preset: str = "granite_docling_v2_500m"
    # docling_serve only.
    url: str = "http://localhost:5001"
    timeout_seconds: float = 600


class ChunkingSettings(SettingsSection):
    # Must fit the embedding model's input limit, leaving room for its
    # special tokens and the few tokens HybridChunker can overshoot by.
    max_tokens: int = 248
    # Hugging Face model whose tokenizer measures chunks. None means the
    # embedding model, which must then be on Hugging Face.
    tokenizer: str | None = None


class EmbeddingSettings(SettingsSection):
    backend: Literal["local", "openai_compatible"] = "local"
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # openai_compatible only. None means api.openai.com.
    base_url: str | None = None
    api_key: SecretStr | None = None
    batch_size: int = 32


class VectorStoreSettings(SettingsSection):
    # ":memory:" (in-process) or a Qdrant server URL.
    location: str = ":memory:"
    collection: str = "documents"
    # Qdrant Cloud only.
    api_key: SecretStr | None = None


class RetrievalSettings(SettingsSection):
    # Candidates passed to the reranker.
    top_k: int = 20


class RerankingSettings(SettingsSection):
    backend: Literal["local", "tei"] = "local"
    # local only; a TEI server is started with its model.
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # Chunks passed to the LLM as evidence.
    top_k: int = 3
    # tei only.
    base_url: str = "http://localhost:8081"
    api_key: SecretStr | None = None
    batch_size: int = 32


class GeneratorSettings(SettingsSection):
    backend: Literal["transformers", "openai_compatible"] = "transformers"
    model: str = "Qwen/Qwen3-1.7B"
    # openai_compatible only. None means api.openai.com.
    base_url: str | None = None
    api_key: SecretStr | None = None
    # openai_compatible only. None means the server's default; "none" turns
    # off thinking, as the transformers backend always does.
    reasoning_effort: ReasoningEffort = None
    # openai_compatible only. 0 gives the same answer to the same question,
    # as the transformers backend always does. None means the server's
    # default; some models, e.g. OpenAI reasoning models, accept only that.
    temperature: float | None = 0
    # transformers only.
    max_new_tokens: int = 512


class TracingSettings(SettingsSection):
    exporter: Literal["off", "file", "otlp"] = "off"
    # file only; one JSON line per span, appended.
    file_path: Path = Path("traces.jsonl")
    # otlp only: an OTLP/HTTP traces endpoint.
    endpoint: str = "http://localhost:6006/v1/traces"
    # otlp only, e.g. an API key or {"x-mlflow-experiment-id": "1"}.
    headers: dict[str, SecretStr] = {}
    # False leaves document text, questions, prompts and answers out of traces.
    record_content: bool = True


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore",
    )

    app: AppSettings = AppSettings()
    parser: ParserSettings = ParserSettings()
    chunking: ChunkingSettings = ChunkingSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    vector_store: VectorStoreSettings = VectorStoreSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    reranking: RerankingSettings = RerankingSettings()
    generator: GeneratorSettings = GeneratorSettings()
    tracing: TracingSettings = TracingSettings()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        settings_file = os.environ.get("SETTINGS_FILE")

        # A missing file would otherwise silently mean all defaults.
        if settings_file and not Path(settings_file).is_file():
            raise FileNotFoundError(f"SETTINGS_FILE not found: {settings_file}")

        toml_settings = TomlConfigSettingsSource(
            settings_cls,
            toml_file=settings_file or DEFAULT_SETTINGS_FILE,
        )

        return (
            init_settings,
            env_settings,
            dotenv_settings,
            file_secret_settings,
            toml_settings,
        )
