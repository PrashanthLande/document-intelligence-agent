import pytest

from document_intelligence_agent import cli
from document_intelligence_agent.chunking.chunker import Chunk
from document_intelligence_agent.rag.generator import Answer
from document_intelligence_agent.retrieval.retriever import RetrievedChunk


class FakePipeline:
    def __init__(self) -> None:
        self.indexed: list[str] = []
        self.questions: list[str] = []

    def index(self, path) -> int:
        if path.name == "blank.pdf":
            raise ValueError("No text found in blank.pdf.")
        self.indexed.append(path.name)
        return 7

    def answer(self, question: str) -> Answer:
        self.questions.append(question)
        chunk = Chunk("text", "a.pdf", [4, 5], "OCR", ["text"], [], [], "text", 0)
        return Answer("Docling uses EasyOCR [1].", [RetrievedChunk(chunk, 1.0)], [1])


@pytest.fixture
def pipeline(monkeypatch) -> FakePipeline:
    pipeline = FakePipeline()
    monkeypatch.setattr(cli, "build_pipeline", lambda settings: pipeline)
    return pipeline


def type_lines(monkeypatch, *lines: str) -> None:
    replies = iter(lines)
    monkeypatch.setattr("builtins.input", lambda prompt: next(replies))


def test_indexes_files_then_answers_with_sources(pipeline, monkeypatch, capsys, tmp_path):
    (tmp_path / "a.pdf").touch()
    (tmp_path / "blank.pdf").touch()
    type_lines(monkeypatch, "Which OCR engine?", "exit")

    cli.main([str(tmp_path / "a.pdf"), str(tmp_path / "blank.pdf")])

    output = capsys.readouterr().out
    assert pipeline.indexed == ["a.pdf"]
    assert pipeline.questions == ["Which OCR engine?"]
    assert "Indexed a.pdf: 7 chunks." in output
    assert "Could not read blank.pdf: No text found in blank.pdf." in output
    assert "Docling uses EasyOCR [1]." in output
    assert "  [1] a.pdf, page 4, 5, section OCR" in output


@pytest.mark.parametrize("quit_word", ["exit", "quit", "QUIT"])
def test_quit_word_ends_and_empty_lines_are_skipped(pipeline, monkeypatch, tmp_path, quit_word):
    (tmp_path / "a.pdf").touch()
    type_lines(monkeypatch, "", "Which OCR engine?", "  ", quit_word, "never asked")

    cli.main([str(tmp_path / "a.pdf")])

    assert pipeline.questions == ["Which OCR engine?"]


def test_ctrl_c_ends_without_error(pipeline, monkeypatch, tmp_path):
    (tmp_path / "a.pdf").touch()

    def press_ctrl_c(prompt):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", press_ctrl_c)

    cli.main([str(tmp_path / "a.pdf")])

    assert pipeline.questions == []


def test_missing_file_stops_before_indexing(pipeline, capsys):
    with pytest.raises(SystemExit):
        cli.main(["missing.pdf"])

    assert "file not found: missing.pdf" in capsys.readouterr().err
    assert pipeline.indexed == []


def test_two_files_with_the_same_name_are_rejected(pipeline, capsys, tmp_path):
    for folder in ("x", "y"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "a.pdf").touch()

    with pytest.raises(SystemExit):
        cli.main([str(tmp_path / "x" / "a.pdf"), str(tmp_path / "y" / "a.pdf")])

    assert "two files are named a.pdf" in capsys.readouterr().err
