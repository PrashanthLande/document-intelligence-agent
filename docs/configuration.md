# Configuration

All settings live in `settings.toml`, one section per component. Secrets such as API keys go in `.env`, which is not committed; `.env.example` lists them.

## Precedence

Highest first:

1. Environment variables, named `SECTION__KEY`, e.g. `GENERATOR__MODEL=qwen3:8b`
2. `.env`
3. The settings file
4. Defaults in `config.py`

`SETTINGS_FILE` selects another settings file, e.g. `SETTINGS_FILE=settings.production.toml`. Keep only secrets in `.env`: any other setting there overrides every settings file, including the one `SETTINGS_FILE` selects.

The app stops at startup if a key is misspelled, a value is invalid, or the file `SETTINGS_FILE` names doesn't exist.

## Settings Files

| File | Use |
| --- | --- |
| `settings.toml` | Default: every component in-process |
| `settings.production.toml` | Every component as a service, as started by `compose.yaml` (see [Deployment](deployment.md)) |

## Settings

### `[app]`

| Key | Default | Meaning |
| --- | --- | --- |
| `log_level` | `INFO` | Log level of this project's own messages: `DEBUG`, `INFO`, `WARNING` or `ERROR` |

### `[parser]`

| Key | Default | Meaning |
| --- | --- | --- |
| `backend` | `local` | `local` (Docling in-process) or `docling_serve` (a docling-serve service at `url`) |
| `pipeline` | `standard` | `standard` (layout model and OCR, fast on CPU) or `vlm` (one vision-language model reads each page; needs a GPU) |
| `vlm_preset` | `granite_docling_v2_500m` | Docling VLM preset, for `pipeline = "vlm"` |
| `url` | `http://localhost:5001` | docling-serve address |
| `timeout_seconds` | `600` | How long to wait for docling-serve; raise it for long documents |

The `vlm` pipeline with `backend = "local"` needs the optional dependencies: `uv sync --extra vlm`.

### `[chunking]`

| Key | Default | Meaning |
| --- | --- | --- |
| `max_tokens` | `248` | Maximum chunk size in tokens. Must fit the embedding model's input, leaving room for its special tokens: all-MiniLM-L6-v2 takes 256 including 2 special tokens. |
| `tokenizer` | the embedding model | Hugging Face model whose tokenizer measures chunks. Set it when the embedding model isn't on Hugging Face, e.g. an OpenAI model; counts are then approximate, so keep `max_tokens` well below the model's limit. |

### `[embedding]`

| Key | Default | Meaning |
| --- | --- | --- |
| `backend` | `local` | `local` (Sentence Transformers in-process) or `openai_compatible` (any server with the OpenAI embeddings API, e.g. TEI, vLLM, Ollama, OpenAI) |
| `model` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model; also the chunker's tokenizer unless `[chunking] tokenizer` is set |
| `base_url` | OpenAI | Server address for `openai_compatible`, e.g. `http://localhost:8080/v1` |
| `batch_size` | `32` | Texts per request; must not exceed the server's limit (TEI's default is 32) |
| `api_key` | none | In `.env` as `EMBEDDING__API_KEY` |

Changing the embedding model requires indexing the documents again.

### `[vector_store]`

| Key | Default | Meaning |
| --- | --- | --- |
| `location` | `:memory:` | `:memory:` (in-process, lost when the process ends) or a Qdrant server URL, e.g. `http://localhost:6333` |
| `collection` | `documents` | Collection the pipeline stores chunks in |
| `api_key` | none | Qdrant Cloud only; in `.env` as `VECTOR_STORE__API_KEY` |

### `[retrieval]`

| Key | Default | Meaning |
| --- | --- | --- |
| `top_k` | `20` | Candidates passed from search to the reranker |

### `[reranking]`

| Key | Default | Meaning |
| --- | --- | --- |
| `backend` | `local` | `local` (Sentence Transformers `CrossEncoder` in-process) or `tei` (a TEI server's `/rerank` API) |
| `model` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder for `local`; a TEI server is started with its own model |
| `top_k` | `3` | Chunks passed to the language model as evidence |
| `base_url` | `http://localhost:8081` | TEI server address |
| `batch_size` | `32` | Texts per request to TEI |
| `api_key` | none | In `.env` as `RERANKING__API_KEY` |

### `[generator]`

| Key | Default | Meaning |
| --- | --- | --- |
| `backend` | `transformers` | `transformers` (Hugging Face model in-process) or `openai_compatible` (any server with the OpenAI chat API, e.g. Ollama, vLLM, OpenAI) |
| `model` | `Qwen/Qwen3-1.7B` | Model name: a Hugging Face model for `transformers`, the server's model name for `openai_compatible` |
| `base_url` | OpenAI | Server address for `openai_compatible`, e.g. `http://localhost:11434/v1` |
| `reasoning_effort` | server default | `openai_compatible` only. `none` turns off a reasoning model's thinking, as the `transformers` backend always does |
| `temperature` | `0` | `openai_compatible` only. `0` gives the same answer to the same question. Leave it unset for models that accept only their default, e.g. OpenAI reasoning models |
| `max_new_tokens` | `512` | `transformers` only: maximum answer length in tokens |
| `api_key` | none | In `.env` as `GENERATOR__API_KEY` |

On CPU, the `transformers` backend loads the model as float32: several times faster than bfloat16 on most CPUs, at twice the memory (about 8 GB for Qwen3-1.7B).

## Examples

Use OpenAI for answers, everything else in-process (`.env` holds `GENERATOR__API_KEY`):

```bash
GENERATOR__BACKEND=openai_compatible GENERATOR__MODEL=gpt-5.6-luna uv run document-intelligence-agent report.pdf
```

Keep indexed documents between runs with a Qdrant server:

```bash
docker run -p 127.0.0.1:6333:6333 qdrant/qdrant
VECTOR_STORE__LOCATION=http://localhost:6333 uv run document-intelligence-agent report.pdf
```
