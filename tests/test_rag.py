from document_intelligence_agent.chunking.chunker import Chunk
from document_intelligence_agent.rag.generator import RAGGenerator
from document_intelligence_agent.retrieval.retriever import RetrievedChunk


def test_rag_generator(fake_llm):
    generator = RAGGenerator(llm=fake_llm)

    text = "Docling is a document processing framework."
    chunk = Chunk(
        text=text,
        document_id="example.pdf",
        page_numbers=[1],
        section="Introduction",
        item_types=["text"],
        provenance=[{"page": 1, "bbox": {"left": 10, "top": 20, "right": 100, "bottom": 40}, "coord_origin": "BOTTOMLEFT", "charspan": [0, 10]}],
        headings=["Introduction"],
        embedding_text=text,
    )
    evidence = [RetrievedChunk(chunk, 1.0)]
    result = generator.generate(
        query="What is Docling?",
        evidence=evidence,
    )

    assert result["answer"] == "Docling converts documents."

    # The prompt sent to the LLM carries the question and the evidence.
    assert len(fake_llm.prompts) == 1
    assert "What is Docling?" in fake_llm.prompts[0]
    assert "Docling is a document processing framework." in fake_llm.prompts[0]
    assert "Page: 1\n" in fake_llm.prompts[0]

    assert result["sources"]
    assert len(result["sources"]) == 1

    source = result["sources"][0]

    assert source["document_id"] == "example.pdf"
    assert source["page_numbers"] == [1]
    assert source["section"] == "Introduction"
    assert source["provenance"] == chunk.provenance