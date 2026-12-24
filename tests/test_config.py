import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from document_intelligence_agent.config import Settings

PROJECT_SETTINGS_FILE = Path("settings.toml").resolve()


@pytest.fixture
def isolated_dir(tmp_path, monkeypatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SETTINGS_FILE", raising=False)

    for name in list(os.environ):
        if name.startswith(
            tuple(f"{section.upper()}__" for section in Settings.model_fields)
        ):
            monkeypatch.delenv(name)

    return tmp_path


def test_project_settings_file_is_valid(isolated_dir, monkeypatch):
    monkeypatch.setenv("SETTINGS_FILE", str(PROJECT_SETTINGS_FILE))

    assert Settings().generator.backend == "transformers"


def test_precedence(isolated_dir, monkeypatch):
    (isolated_dir / "settings.toml").write_text('[generator]\nmodel = "from-toml"\n')
    assert Settings().generator.model == "from-toml"

    (isolated_dir / ".env").write_text("GENERATOR__MODEL=from-dotenv\n")
    assert Settings().generator.model == "from-dotenv"

    monkeypatch.setenv("GENERATOR__MODEL", "from-env")
    assert Settings().generator.model == "from-env"


def test_misspelled_key_is_rejected(isolated_dir):
    (isolated_dir / "settings.toml").write_text('[generator]\nmodle = "typo"\n')

    with pytest.raises(ValidationError, match="modle"):
        Settings()


def test_missing_settings_file_is_rejected(isolated_dir, monkeypatch):
    monkeypatch.setenv("SETTINGS_FILE", "setings.production.toml")

    with pytest.raises(FileNotFoundError, match="setings.production.toml"):
        Settings()


def test_settings_file_variable_selects_another_file(isolated_dir, monkeypatch):
    (isolated_dir / "production.toml").write_text(
        '[generator]\nbackend = "openai_compatible"\n'
    )
    monkeypatch.setenv("SETTINGS_FILE", "production.toml")

    assert Settings().generator.backend == "openai_compatible"
