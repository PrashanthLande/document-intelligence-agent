from document_intelligence_agent.config import GeneratorSettings
from document_intelligence_agent.factory import build_generator
from document_intelligence_agent.rag.llm import OpenAICompatibleGenerator


def test_build_openai_compatible_generator():
    # Creating the client makes no network call.
    generator = build_generator(
        GeneratorSettings(
            backend="openai_compatible",
            model="qwen3:1.7b",
            base_url="http://localhost:11434/v1",
            reasoning_effort="none",
        )
    )

    assert isinstance(generator, OpenAICompatibleGenerator)
    assert generator.model_name == "qwen3:1.7b"
    assert str(generator.client.base_url) == "http://localhost:11434/v1/"
    assert generator.reasoning_effort == "none"
    assert generator.temperature == 0
