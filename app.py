import streamlit as st
from dotenv import load_dotenv

from rag.chain import RAGPipeline
from rag.config import OLLAMA_MODELS, OPENAI_MODELS, RETRIEVAL_K
from rag.document_loader import load_and_chunk_documents
from rag.embeddings import get_embeddings
from rag.llm import get_llm
from rag.vector_store import build_vector_store, get_retriever

load_dotenv()

st.set_page_config(
    page_title="Document Assistant | RAG",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header { font-size: 2.2rem; font-weight: 700; margin-bottom: 0.25rem; }
    .sub-header { color: #6b7280; margin-bottom: 1.5rem; }
    .source-box {
        background: #f8fafc;
        border-left: 4px solid #3b82f6;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
        font-size: 0.9rem;
    }
    .source-label { font-weight: 600; color: #1e40af; }
    .stat-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 12px;
        text-align: center;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def init_session_state():
    defaults = {
        "messages": [],
        "vector_store": None,
        "pipeline": None,
        "documents_indexed": False,
        "chunk_count": 0,
        "file_names": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_source_citations(sources):
    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)} chunks retrieved)", expanded=False):
        for i, doc in enumerate(sources, 1):
            source_name = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", None)
            page_info = f" — Page {page + 1}" if page is not None else ""
            st.markdown(
                f'<div class="source-box">'
                f'<span class="source-label">[{i}] {source_name}{page_info}</span><br>'
                f'{doc.page_content[:500]}{"..." if len(doc.page_content) > 500 else ""}'
                f"</div>",
                unsafe_allow_html=True,
            )


def build_pipeline(llm_provider, llm_model, embedding_provider):
    if st.session_state.vector_store is None:
        return None

    embeddings = get_embeddings(embedding_provider)
    retriever = get_retriever(st.session_state.vector_store, k=RETRIEVAL_K)
    llm = get_llm(llm_provider, llm_model)
    return RAGPipeline(llm=llm, retriever=retriever)


def index_documents(uploaded_files, embedding_provider):
    with st.spinner("Processing documents — chunking and building vector index..."):
        chunks = load_and_chunk_documents(uploaded_files)
        if not chunks:
            st.error("No content could be extracted from the uploaded files.")
            return False

        embeddings = get_embeddings(embedding_provider)
        st.session_state.vector_store = build_vector_store(chunks, embeddings)
        st.session_state.chunk_count = len(chunks)
        st.session_state.file_names = [f.name for f in uploaded_files]
        st.session_state.documents_indexed = True
        st.session_state.messages = []
        st.session_state.pipeline = None
        return True


def main():
    init_session_state()

    st.markdown('<p class="main-header">📄 LLM-Powered Document Assistant</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Upload documents, ask questions, and get answers with source citations — powered by RAG.</p>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("⚙️ Configuration")

        llm_provider = st.selectbox(
            "LLM Provider",
            ["openai", "ollama"],
            format_func=lambda x: "OpenAI (API)" if x == "openai" else "Ollama (Local Llama)",
        )

        if llm_provider == "openai":
            llm_model = st.selectbox("Model", OPENAI_MODELS)
            embedding_provider = "openai"
            st.caption("Uses OpenAI embeddings + chat model (requires API key).")
        else:
            llm_model = st.selectbox("Model", OLLAMA_MODELS)
            embedding_provider = st.selectbox(
                "Embeddings",
                ["huggingface", "openai"],
                format_func=lambda x: "HuggingFace (Local)" if x == "huggingface" else "OpenAI (API)",
            )
            st.caption("Run `ollama pull llama3.2` before using local models.")

        st.divider()
        st.header("📁 Document Upload")
        uploaded_files = st.file_uploader(
            "Upload PDF, TXT, or DOCX files",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
        )

        if st.button("🔍 Index Documents", type="primary", use_container_width=True):
            if not uploaded_files:
                st.warning("Please upload at least one document.")
            else:
                if index_documents(uploaded_files, embedding_provider):
                    st.success(f"Indexed {st.session_state.chunk_count} chunks!")

        if st.session_state.documents_indexed:
            st.divider()
            st.markdown("**Index Status**")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Chunks", st.session_state.chunk_count)
            with col2:
                st.metric("Files", len(st.session_state.file_names))

            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()

            if st.button("♻️ Reset Index", use_container_width=True):
                st.session_state.vector_store = None
                st.session_state.pipeline = None
                st.session_state.documents_indexed = False
                st.session_state.messages = []
                st.session_state.chunk_count = 0
                st.session_state.file_names = []
                st.rerun()

    if not st.session_state.documents_indexed:
        st.info("👈 Upload documents in the sidebar and click **Index Documents** to get started.")

        st.markdown("### How it works")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown("**1. Upload**")
            st.caption("PDF, TXT, or DOCX files")
        with col2:
            st.markdown("**2. Chunk & Embed**")
            st.caption("Split text and create vectors")
        with col3:
            st.markdown("**3. Store in FAISS**")
            st.caption("Fast semantic search index")
        with col4:
            st.markdown("**4. Query**")
            st.caption("Ask questions with citations")
        return

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                render_source_citations(message["sources"])

    if prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                pipeline = build_pipeline(llm_provider, llm_model, embedding_provider)
                if pipeline is None:
                    st.error("Vector store not available. Please re-index your documents.")
                    return

                chat_history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[:-1]
                ]

                if llm_provider == "openai":
                    response_placeholder = st.empty()
                    full_response = ""
                    sources = []

                    result = pipeline.query(prompt, chat_history)
                    full_response, sources = result

                    response_placeholder.markdown(full_response)
                else:
                    with st.spinner("Generating response..."):
                        full_response, sources = pipeline.query(prompt, chat_history)
                    st.markdown(full_response)

                render_source_citations(sources)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": full_response,
                        "sources": sources,
                    }
                )

            except Exception as exc:
                error_msg = f"Error: {exc}"
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg}
                )


if __name__ == "__main__":
    main()
