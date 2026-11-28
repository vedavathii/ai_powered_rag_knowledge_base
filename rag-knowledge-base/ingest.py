import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

DOCS_DIR = "./docs"
CHROMA_DIR = "./chroma_db"

def ingest_documents():
    if not os.path.exists(DOCS_DIR) or not os.listdir(DOCS_DIR):
        print(f"No PDFs found in '{DOCS_DIR}'. Please add PDF files and try again.")
        return

    print("1. Loading PDF documents...")
    loader = PyPDFDirectoryLoader(DOCS_DIR)
    raw_docs = loader.load()
    print(f"Loaded {len(raw_docs)} total pages.")

    print("2. Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(raw_docs)
    print(f"Created {len(chunks)} text chunks.")

    print("3. Generating embeddings and persisting to ChromaDB...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )
    print(f"Success! Vector database saved to '{CHROMA_DIR}'.")

if __name__ == "__main__":
    ingest_documents()
    