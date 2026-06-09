from pathlib import Path
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag.config import RETRIEVAL_K, VECTOR_STORE_DIR


def build_vector_store(
    documents: List[Document], embeddings: Embeddings
) -> FAISS:
    """Create a FAISS index from document chunks."""
    return FAISS.from_documents(documents, embeddings)


def save_vector_store(vector_store: FAISS, name: str = "default") -> Path:
    """Persist FAISS index to disk."""
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    path = VECTOR_STORE_DIR / name
    vector_store.save_local(str(path))
    return path


def load_vector_store(name: str, embeddings: Embeddings) -> Optional[FAISS]:
    """Load a persisted FAISS index."""
    path = VECTOR_STORE_DIR / name
    if not path.exists():
        return None
    return FAISS.load_local(
        str(path),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def get_retriever(vector_store: FAISS, k: int = RETRIEVAL_K):
    """Return a retriever for semantic search."""
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
