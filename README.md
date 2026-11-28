<img width="1531" height="822" alt="Screenshot 2026-11-28 101615" src="https://github.com/user-attachments/assets/5f82f3cb-cf9c-458d-bfba-f59edba83f48" />
# AI Knowledge Base (RAG with LangChain, ChromaDB & Gemini)

A Retrieval-Augmented Generation (RAG) web app built with LangChain, ChromaDB, Streamlit, and Google Gemini. It indexes local PDF files, supports uploading new PDFs from the sidebar, answers questions grounded in retrieved chunks with page citations, and handles multi-turn follow-up questions.

## Features

- **PDF Ingestion & Sidebar Upload:** Batch-index PDFs in `./docs` via `ingest.py` or upload PDFs directly in the Streamlit UI.
- **Grounded Answers & Citations:** Restricts answers to retrieved document context and displays expandable source citations with file names, page numbers, and snippets.
- **Multi-Turn Follow-Ups:** Reformulates follow-up questions using recent chat history before querying the vector store.
- **Local Vector Store:** Persists embeddings locally in `./chroma_db` using ChromaDB and Google Gemini models.

## Tech Stack

- **Framework & Orchestration:** LangChain (`langchain`, `langchain-community`, `langchain-chroma`, `langchain-google-genai`, `langchain-text-splitters`)
- **Vector Database:** ChromaDB
- **Frontend:** Streamlit
- **Embeddings & LLM:** Google Gemini (`models/gemini-embedding-001` and Gemini chat models)

## Project Structure

```text
rag-knowledge-base/
├── docs/              # Source PDF documents
├── chroma_db/         # Local persistent ChromaDB storage (generated)
├── .env               # Local environment variables (not committed)
├── .env.example       # Example environment variable template
├── .gitignore         # Ignored files and folders
├── requirements.txt   # Python package dependencies
├── ingest.py          # Script to load, chunk, embed, and index PDFs in ./docs
└── app.py             # Streamlit application with sidebar uploader, memory, and citations

 rather than full words or coherent sentences.
