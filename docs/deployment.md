# Deployment

`compose.yaml` runs every component as its own service, and `settings.production.toml` points the pipeline at them. The pipeline code is the same as in the in-process setup; only the settings differ.

| Service | Runs | Address |
| --- | --- | --- |
| `docling-serve` | Document conversion ([docling-serve](https://github.com/docling-project/docling-serve)) | `localhost:5001` |
| `embeddings` | Embeddings ([Text Embeddings Inference](https://github.com/huggingface/text-embeddings-inference)) | `localhost:8080` |
| `reranker` | Reranking (Text Embeddings Inference) | `localhost:8081` |
| `qdrant` | Vector store ([Qdrant](https://qdrant.tech/)) | `localhost:6333` |
| `llm` | Language model ([Ollama](https://ollama.com/)) | `localhost:11434` |

## Requirements

- [Docker Engine](https://docs.docker.com/engine/install/) with Docker Compose v2
- About 17 GB of disk for the images, plus 2 GB for the language model
- A CPU with x86-64-v3 instructions (AVX2 and FMA) for the docling-serve image. Some virtual machines hide them; the container then exits with "CPU does not support x86-64-v3".

Everything runs on CPU; no GPU is needed.

## Start

```bash
docker compose up -d
docker compose exec llm ollama pull qwen3:1.7b-q8_0
docker compose ps
```

The first start downloads the images; the TEI services also download their models, so give them a minute before the first request. Ollama starts without a model: the `pull` command downloads the one named under `[generator]` in `settings.production.toml`, once.

Then run the pipeline against the services:

```bash
SETTINGS_FILE=settings.production.toml uv run document-intelligence-agent report.pdf
```

Documents stay in the Qdrant service between runs, in the collection named under `[vector_store]`. Indexing a file again replaces it.

## Check the Services

```bash
curl localhost:5001/health
curl localhost:8080/health
curl localhost:8081/health
curl localhost:6333/healthz
curl localhost:11434/api/version
```

If one fails, read its log, e.g. `docker compose logs embeddings`. The full test also runs against the services:

```bash
SETTINGS_FILE=settings.production.toml uv run python -m pytest tests/test_full_pipeline.py
```

## Stop

```bash
docker compose stop      # keep containers, models and data
docker compose down      # remove containers, keep models and data
docker compose down -v   # remove everything, including models and stored documents
```

## Security

None of the services has a password, so `compose.yaml` binds every port to `127.0.0.1`: only programs on the same machine can reach them. Docker sets its own firewall rules, so a host firewall such as `ufw` does not protect ports that are published to all addresses. Before exposing a service to a network, put authentication in front of it.

## Choosing Models

- **Embeddings and reranker:** the model each TEI service loads is set in `compose.yaml` (`--model-id`). The embedding model must match `[embedding] model` in the settings, which also selects the chunker's tokenizer.
- **Language model:** `qwen3:1.7b-q8_0` is the 8-bit version of the model the in-process setup uses, and gave the same answers in testing. The smaller 4-bit default, `qwen3:1.7b`, cited the wrong evidence in testing.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| docling-serve exits with "CPU does not support x86-64-v3" | The CPU, or the virtual machine, lacks AVX2 or FMA. Run docling-serve on another machine, or use `PARSER__BACKEND=local`. |
| "Loading weights" appears although every component should be remote | A setting overrides the settings file: check `.env` and environment variables (see [Configuration](configuration.md#precedence)). |
| Answers differ between runs | `[generator] temperature` is unset; set it to `0`. |
| The language model returns an error about the model | The model isn't pulled into Ollama yet: run the `ollama pull` command above. |
