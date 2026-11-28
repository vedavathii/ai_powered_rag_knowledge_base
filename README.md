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
```

# Assignment 2: Character-Level Bigram Language Model

An end-to-end PyTorch implementation of a character-level bigram language model trained on public-domain text, run on Google Colab.

## Overview

This project walks through the foundational pipeline of character-level language modeling:

1. **Dataset Preparation:** Loads a public-domain text corpus (`tiny_shakespeare.txt`, with an automatic fallback excerpt if network access is unavailable).
2. **Character Vocabulary:** Extracts unique characters to build `stoi` (string-to-index) and `itos` (index-to-string) mappings.
3. **Encoding & Decoding:** Converts raw strings into integer token sequences and decodes token lists back into text.
4. **Train / Validation Split:** Splits encoded tokens into training (90%) and validation (10%) sets and samples fixed-length context batches.
5. **Bigram Training & Loss Logging:** Trains an `nn.Embedding(vocab_size, vocab_size)` lookup model using cross-entropy loss and records training/validation losses across steps.
6. **Before vs. After Generation:** Generates character sequences before and after training to observe how bigram probabilities change.

## How to Run on Google Colab

1. Open [Google Colab](https://colab.research.google.com/) and create a **New notebook**.
2. *(Optional)* Go to **Runtime > Change runtime type** and select **T4 GPU**.
3. Paste the training script into a code cell and run it (`Shift + Enter`).
4. *(Optional)* Add a second code cell using `matplotlib` to plot `loss_history` (`step`, `train_loss`, `val_loss`).
5. Save your notebook via **File > Save** or **File > Download > Download .ipynb**.

## Expected Results & Notes on Output

* **Loss Reduction:** Cross-entropy loss starts near the theoretical random baseline ($\approx \ln(V)$, around `4.17` for a 65-character vocabulary) and decreases during training toward roughly `2.45–2.60` depending on the dataset and steps.
* **Why Generated Text Looks Like Gibberish:** A bigram model predicts the next character from **only the single preceding character**. Without multi-token context or self-attention, it captures local character pairs, spaces, and line breaks rather than full words or coherent sentences.
