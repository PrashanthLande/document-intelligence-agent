import re
from dataclasses import dataclass

from document_intelligence_agent.rag.llm import Generator
from document_intelligence_agent.retrieval.retriever import RetrievedChunk
from document_intelligence_agent.tracing import INPUT, LLM, OUTPUT, SPAN_KIND, record_content, tracer

# "[1]" or "[1, 2]"
CITATION = re.compile(r" ?\[(\d+(?:\s*,\s*\d+)*)\]")

NO_EVIDENCE_ANSWER = "The available document evidence is insufficient."


@dataclass
class Answer:
    # Cites evidence as [n], where n is a 1-based position in `evidence`.
    text: str
    evidence: list[RetrievedChunk]
    # The cited positions, in order of first appearance.
    citations: list[int]


class RAGGenerator:
    """Answers a question from evidence, citing the evidence it used."""

    def __init__(self, llm: Generator) -> None:
        self.llm = llm

    def generate(self, query: str, evidence: list[RetrievedChunk]) -> Answer:
        prompt = _build_prompt(query, evidence)

        with tracer.start_as_current_span("llm") as span:
            span.set_attribute(SPAN_KIND, LLM)
            reply = self.llm.generate(prompt)
            if record_content():
                span.set_attributes({INPUT: prompt, OUTPUT: reply})

        # Small models sometimes cite evidence even when refusing.
        if reply.startswith(NO_EVIDENCE_ANSWER):
            return Answer(NO_EVIDENCE_ANSWER, evidence, [])

        text, citations = _parse_citations(reply, len(evidence))
        return Answer(text, evidence, citations)


def _build_prompt(query: str, evidence: list[RetrievedChunk]) -> str:
    context = "\n\n".join(
        _format_evidence(number, result) for number, result in enumerate(evidence, start=1)
    )

    # The question goes last: with it first, small models such as Qwen3-1.7B
    # wrongly reply that the evidence is insufficient.
    return f"""
Document evidence:
{context}

Answer the user's question using only the document evidence above.

Do not invent facts or information that is not supported by the evidence.

End every sentence that uses the evidence with the number of that evidence
in square brackets, for example: The sky is blue [1].

If none of the evidence answers the question, reply only with:
{NO_EVIDENCE_ANSWER}

User question:
{query}
""".strip()


def _format_evidence(number: int, result: RetrievedChunk) -> str:
    chunk = result.chunk
    pages = ", ".join(str(page) for page in chunk.page_numbers) or "unknown"
    # A document's own references, e.g. "[13]", would look like our citations.
    text = CITATION.sub(r" (\1)", chunk.text)

    return f"""
[{number}]
Document: {chunk.document_id}
Page: {pages}
Section: {chunk.section or "unknown"}

Text:
{text}
""".strip()


def _parse_citations(reply: str, evidence_count: int) -> tuple[str, list[int]]:
    """Write "[1, 2]" as "[1][2]" and drop numbers that match no evidence."""
    citations: list[int] = []

    def keep_valid(match: re.Match[str]) -> str:
        numbers = [int(number) for number in match[1].split(",")]
        valid = [number for number in numbers if 1 <= number <= evidence_count]
        citations.extend(valid)
        return " " + "".join(f"[{number}]" for number in valid) if valid else ""

    text = CITATION.sub(keep_valid, reply).strip()
    return text, list(dict.fromkeys(citations))
