"""Settings from settings.toml, .env and environment variables.

Precedence: environment variables > .env > secret files > settings.toml > defaults.
"""

import os
from typing import Literal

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


class GeneratorSettings(SettingsSection):
    backend: Literal["transformers", "openai_compatible"] = "transformers"
    model: str = "Qwen/Qwen3-1.7B"
    # openai_compatible only. None means api.openai.com.
    base_url: str | None = None
    api_key: SecretStr | None = None
    # transformers only.
    max_new_tokens: int = 512


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore",
    )

    app: AppSettings = AppSettings()
    generator: GeneratorSettings = GeneratorSettings()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        toml_settings = TomlConfigSettingsSource(
            settings_cls,
            toml_file=os.environ.get("SETTINGS_FILE", DEFAULT_SETTINGS_FILE),
        )

        return (
            init_settings,
            env_settings,
            dotenv_settings,
            file_secret_settings,
            toml_settings,
        )
