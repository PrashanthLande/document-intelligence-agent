"""Command line: index documents, then answer questions about them."""

import argparse
import logging
from pathlib import Path

from document_intelligence_agent.config import Settings
from document_intelligence_agent.rag.generator import Answer
from document_intelligence_agent.rag.pipeline import build_pipeline
from document_intelligence_agent.tracing import configure_tracing

QUIT_WORDS = {"exit", "quit"}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Answer questions about documents, citing the pages the answers come from.",
    )
    parser.add_argument("files", nargs="+", type=Path, help="documents to ask about")
    files: list[Path] = parser.parse_args(argv).files

    for path in files:
        if not path.is_file():
            parser.error(f"file not found: {path}")

    # Each document is identified by its file name.
    names = [path.name for path in files]
    for name in names:
        if names.count(name) > 1:
            parser.error(f"two files are named {name}")

    settings = Settings()
    logging.basicConfig()  # other libraries: warnings and errors only
    logging.getLogger("document_intelligence_agent").setLevel(settings.app.log_level)
    configure_tracing(settings)
    pipeline = build_pipeline(settings)

    for path in files:
        print(f"Indexing {path.name}...")
        try:
            print(f"Indexed {path.name}: {pipeline.index(path)} chunks.")
        except Exception as error:
            print(f"Could not read {path.name}: {error}")

    while True:
        try:
            question = input("\nQuestion (type exit to quit): ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl+D or Ctrl+C
            print()
            break

        if question.lower() in QUIT_WORDS:
            break

        if question:
            print_answer(pipeline.answer(question))


def print_answer(answer: Answer) -> None:
    print(f"\n{answer.text}")

    if answer.citations:
        print("\nSources:")

    for number in answer.citations:
        chunk = answer.evidence[number - 1].chunk
        pages = ", ".join(str(page) for page in chunk.page_numbers) or "unknown"
        section = f", section {chunk.section}" if chunk.section else ""
        print(f"  [{number}] {chunk.document_id}, page {pages}{section}")
