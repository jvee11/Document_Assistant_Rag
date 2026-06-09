from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings

from rag.config import HUGGINGFACE_EMBEDDING_MODEL, OPENAI_API_KEY


def get_embeddings(provider: str = "openai") -> Embeddings:
    """Return embedding model for the selected provider."""
    if provider == "openai":
        if not OPENAI_API_KEY:
            raise ValueError(
                "OpenAI API key not found. Set OPENAI_API_KEY in your .env file."
            )
        return OpenAIEmbeddings(model="text-embedding-3-small", api_key=OPENAI_API_KEY)

    return HuggingFaceEmbeddings(
        model_name=HUGGINGFACE_EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
