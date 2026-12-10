from typing import Any

from document_intelligence_agent.rag.llm import Generator
from document_intelligence_agent.retrieval.retriever import RetrievedChunk


class RAGGenerator:
    """Generate grounded answers from retrieved document evidence.

    Builds the prompt and the source list; the LLM backend is injected.
    """

    def __init__(self, llm: Generator) -> None:
        self.llm = llm

    def generate(
            self,
            query: str,
            evidence: list[RetrievedChunk],
    ) -> dict[str, Any]:
        """Generate a grounded answer and return its source evidence."""

        context_parts = []

        for index, result in enumerate(evidence, start=1):
            chunk = result.chunk

            context_parts.append(
                f"""
Evidence {index}
Document: {chunk.document_id}
Page: {", ".join(str(page) for page in chunk.page_numbers) or "unknown"}
Section: {chunk.section or "unknown"}

Text:
{chunk.text}
""".strip()
            )

        context = "\n\n".join(context_parts)

        prompt = f"""
Answer the user's question using only the provided document evidence.

If the evidence does not contain enough information to answer the
question, say that the available document evidence is insufficient.

Do not invent facts or information that is not supported by the evidence.

Do not mention evidence numbers in the answer.

User question:
{query}

Document evidence:
{context}
""".strip()

        answer = self.llm.generate(prompt)

        sources = []

        for result in evidence:
            chunk = result.chunk

            sources.append(
                {
                    "document_id": chunk.document_id,
                    "page_numbers": chunk.page_numbers,
                    "section": chunk.section,
                    "item_types": chunk.item_types,
                    "provenance": chunk.provenance,
                }
            )

        return {
            "answer": answer,
            "sources": sources,
        }