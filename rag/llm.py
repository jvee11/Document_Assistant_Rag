from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from rag.config import OPENAI_API_KEY


def get_llm(provider: str, model_name: str, temperature: float = 0.2) -> BaseChatModel:
    """Factory for OpenAI or local Ollama (Llama) chat models."""
    if provider == "openai":
        if not OPENAI_API_KEY:
            raise ValueError(
                "OpenAI API key not found. Set OPENAI_API_KEY in your .env file."
            )
        return ChatOpenAI(
            model=model_name,
            temperature=temperature,
            api_key=OPENAI_API_KEY,
            streaming=True,
        )

    if provider == "ollama":
        return ChatOllama(
            model=model_name,
            temperature=temperature,
        )

    raise ValueError(f"Unsupported LLM provider: {provider}")
