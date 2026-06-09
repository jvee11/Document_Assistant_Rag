# LLM-Powered Document Assistant (RAG)

A Retrieval-Augmented Generation (RAG) application that lets you upload documents, ask questions in natural language, and receive answers with source citations.

## Tech Stack

- **Python** — core language
- **LangChain** — RAG pipeline orchestration
- **FAISS** — vector storage and semantic search
- **Streamlit** — interactive web interface
- **OpenAI** — API-based embeddings and chat models
- **Ollama / Llama** — local open-source LLM support

## Features

- Document upload (PDF, TXT, DOCX)
- Automatic chunking and embedding
- FAISS vector index for fast semantic retrieval
- Conversational querying with chat history
- Source citation with retrieved chunk previews
- Switch between OpenAI and local Llama (via Ollama) models
- Compare API-based vs open-source model responses

## Project Structure

```
Rag_project/
├── app.py                  # Streamlit UI
├── rag/
│   ├── chain.py            # RAG pipeline with conversational retrieval
│   ├── config.py           # Settings and constants
│   ├── document_loader.py  # Document loading and chunking
│   ├── embeddings.py       # OpenAI / HuggingFace embeddings
│   ├── llm.py              # OpenAI / Ollama LLM factory
│   └── vector_store.py     # FAISS index management
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

### 1. Create a virtual environment

```bash
cd Rag_project
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment

```bash
copy .env.example .env   # Windows
# cp .env.example .env  # macOS / Linux
```

Add your OpenAI API key to `.env`:

```
OPENAI_API_KEY=sk-your-key-here
```

### 4. (Optional) Set up Ollama for local Llama models

1. Install [Ollama](https://ollama.com/)
2. Pull a model:

```bash
ollama pull llama3.2
```

3. In the app sidebar, select **Ollama (Local Llama)** as the LLM provider.

## Run the App

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Usage

1. **Upload** one or more documents (PDF, TXT, DOCX) in the sidebar.
2. Click **Index Documents** to chunk, embed, and store them in FAISS.
3. **Ask questions** in the chat — the assistant retrieves relevant chunks and generates answers.
4. Expand **Sources** under each answer to see which document chunks were used.
5. Switch between **OpenAI** and **Ollama** in the sidebar to compare model responses.

## How the RAG Pipeline Works

```
Upload → Load & Chunk → Embed → FAISS Index
                                      ↓
User Question → History-Aware Retriever → Semantic Search
                                      ↓
                              Retrieved Context + LLM → Answer + Citations
```

## License

MIT
