# AI Knowledge Base (RAG with LangChain, ChromaDB & Gemini)

A Retrieval-Augmented Generation (RAG) application built with LangChain, ChromaDB, Streamlit, and Google Gemini. It lets you ingest local PDF documents, upload new PDFs from the UI, ask grounded questions with multi-turn follow-up context, and inspect cited source pages and snippets.

## Features

- **PDF Ingestion & Live Upload:** Index PDFs from `./docs` via `ingest.py` or upload new PDFs directly from the Streamlit sidebar.
- **Grounded Answers & Source Citations:** Answers are restricted to retrieved document chunks with expandable source cards showing the file name, page number, and text snippet.
- **Multi-Turn Follow-Up Support:** Reformulates follow-up questions using recent chat history before retrieving context from ChromaDB.
- **Zero-Infrastructure Vector Store:** Uses a local persistent ChromaDB directory (`./chroma_db`) and Google Gemini free-tier models.

## Project Structure

```text
rag-knowledge-base/
├── docs/              # Source PDF files
├── chroma_db/         # Persistent local vector database (generated)
├── .env               # Local environment variables (git-ignored)
├── .env.example       # Template for required environment variables
├── .gitignore         # Git ignore rules
├── requirements.txt   # Python dependencies
├── ingest.py          # Batch CLI script to chunk and index PDFs in ./docs
└── app.py             # Streamlit chat interface and sidebar document manager