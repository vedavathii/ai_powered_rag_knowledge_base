## Project Overview

This project is an AI-powered Retrieval-Augmented Generation (RAG) knowledge base built with **Python**, **LangChain**, and **ChromaDB**. It ingests PDF documents—such as research papers or reference documents—into a persistent local vector store and answers user questions using retrieved context and source citations through a chat interface.

### Key Capabilities
- **Document Ingestion (`ingest.py`):** Loads PDF files, splits text into manageable chunks, generates embeddings, and stores them locally in ChromaDB (`chroma_db/`).
- **Grounded Q&A & Citations (`app.py`):** Retrieves relevant document chunks for a user query and generates answers grounded in the source material with citations.
- **Clean Repository Hygiene (`.gitignore`):** Keeps local secrets (`.env`), virtual environments (`venv/`), and generated vector databases (`chroma_db/`) excluded from Git.