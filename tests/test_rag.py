from document_intelligence_agent.chunking.chunker import Chunk
from document_intelligence_agent.rag.generator import RAGGenerator
from document_intelligence_agent.retrieval.retriever import RetrievedChunk


class FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompt = ""

    def generate(self, prompt: str) -> str:
        self.prompt = prompt
        return self.reply


def make_evidence(*texts: str) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(Chunk(text, "a.pdf", [3, 4], "Intro", ["text"], [], ["Intro"], text, position), 1.0)
        for position, text in enumerate(texts)
    ]


def test_prompt_contains_question_and_numbered_evidence():
    llm = FakeLLM("")

    RAGGenerator(llm).generate("What is Docling?", make_evidence("Docling is a toolkit.", "It reads PDFs."))

    assert "What is Docling?" in llm.prompt
    assert "[1]\nDocument: a.pdf\nPage: 3, 4\nSection: Intro\n\nText:\nDocling is a toolkit." in llm.prompt
    assert "[2]\nDocument: a.pdf" in llm.prompt


def test_references_inside_the_document_cannot_be_mistaken_for_citations():
    llm = FakeLLM("")

    RAGGenerator(llm).generate("question", make_evidence("TableFormer [13, 9] reads tables."))

    assert "TableFormer (13, 9) reads tables." in llm.prompt


def test_answer_lists_the_evidence_it_cites():
    evidence = make_evidence("one", "two", "three")

    answer = RAGGenerator(FakeLLM("B [3]. A [1]. B again [3].")).generate("question", evidence)

    assert answer.text == "B [3]. A [1]. B again [3]."
    assert answer.citations == [3, 1]
    assert answer.evidence == evidence


def test_refusal_has_no_citations():
    evidence = make_evidence("one", "two")

    answer = RAGGenerator(FakeLLM("The available document evidence is insufficient. [2]")).generate("question", evidence)

    assert answer.text == "The available document evidence is insufficient."
    assert answer.citations == []


def test_citations_are_normalized_and_unknown_ones_removed():
    answer = RAGGenerator(FakeLLM("A [1, 2]. B [7]. C [2, 9].")).generate("question", make_evidence("one", "two"))

    assert answer.text == "A [1][2]. B. C [2]."
    assert answer.citations == [1, 2]
