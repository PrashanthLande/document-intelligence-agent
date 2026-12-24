# Contributing

Contributions are welcome. For anything larger than a small fix, please open an issue first to agree on the approach.

## Setup

Requirements: [uv](https://docs.astral.sh/uv/), 16 GB RAM and about 12 GB of disk.

```bash
git clone https://github.com/PrashanthLande/document-intelligence-agent.git
cd document-intelligence-agent
uv sync
```

Several tests use the Docling Technical Report, which is not in the repository. Download it once:

```bash
mkdir -p tests/fixtures
curl -L -o tests/fixtures/docling_technical_report.pdf https://arxiv.org/pdf/2408.09869v5
```

## Tests

```bash
uv run python -m pytest -q                        # everything, a few minutes on CPU
uv run python -m pytest -q tests/test_reranker.py # one component
```

Each component has its own test file and is tested alone, with small inputs or stand-ins for the other components. `tests/test_full_pipeline.py` runs every real component, including the language model, on the report. To run it against the services in `compose.yaml`:

```bash
SETTINGS_FILE=settings.production.toml uv run python -m pytest -q tests/test_full_pipeline.py
```

## How the Code Is Organized

See [Architecture](docs/architecture.md). In short: one folder per component under `src/document_intelligence_agent/`; a component that can run remotely has an interface with an in-process and a remote implementation, chosen in `factory.py` from the settings.

## Making a Change

- Change one component at a time, with its tests.
- A new setting goes in `config.py`, `settings.toml` (with a short comment) and [Configuration](docs/configuration.md).
- Prefer clear names over comments; comment only what the code cannot say, such as why.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `perf:`, `test:`, `docs:`.
- Add a line to the `Unreleased` section of [CHANGELOG.md](CHANGELOG.md) for anything a user would notice.
