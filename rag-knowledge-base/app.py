import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

DOCS_DIR = "./docs"
CHROMA_DIR = "./chroma_db"
os.makedirs(DOCS_DIR, exist_ok=True)

st.set_page_config(page_title="Knowledge Base Assistant", page_icon="📚", layout="wide")
st.title("📚 AI Knowledge Base")
st.caption("Upload PDFs in the sidebar and ask multi-turn questions with grounded source citations.")

def get_embeddings():
    return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

def index_uploaded_files(uploaded_files):
    """Save uploaded PDFs to ./docs, split into chunks, and add to ChromaDB."""
    all_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    )

    for uploaded_file in uploaded_files:
        file_path = os.path.join(DOCS_DIR, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        loader = PyPDFLoader(file_path)
        raw_docs = loader.load()
        chunks = text_splitter.split_documents(raw_docs)
        all_chunks.extend(chunks)

    if all_chunks:
        vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=get_embeddings()
        )
        vectorstore.add_documents(all_chunks)
    return len(all_chunks)

# --- SIDEBAR: PDF UPLOADER & KNOWLEDGE BASE STATUS ---
with st.sidebar:
    st.header("📄 Document Manager")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files and st.button("Index Uploaded PDFs", type="primary"):
        with st.spinner("Processing and indexing PDFs..."):
            num_chunks = index_uploaded_files(uploaded_files)
            st.cache_resource.clear()
            st.success(f"Added {num_chunks} chunks from {len(uploaded_files)} file(s)!")

    st.divider()
    st.subheader("Indexed Files in ./docs")
    existing_pdfs = [f for f in os.listdir(DOCS_DIR) if f.lower().endswith(".pdf")]
    if existing_pdfs:
        for pdf in existing_pdfs:
            st.markdown(f"- `{pdf}`")
    else:
        st.caption("No PDFs uploaded yet.")

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# --- RAG CHAIN WITH CONVERSATION MEMORY ---
@st.cache_resource
def load_rag_chain():
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=get_embeddings()
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0,
        max_retries=1,
        timeout=30,
    )

    # 1. Contextualize follow-up questions using chat history
    contextualize_prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "Given a chat history and the latest user question which might reference "
            "context in the chat history, formulate a standalone question that can be "
            "understood without the chat history. Do NOT answer the question—just "
            "reformulate it if needed, otherwise return it as is."
        )),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ])
    contextualize_chain = contextualize_prompt | llm | StrOutputParser()

    def get_standalone_question(inputs):
        if inputs.get("chat_history"):
            return contextualize_chain.invoke(inputs)
        return inputs["question"]

    # 2. Grounded QA prompt
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are a precise knowledge base assistant. Answer the user's question "
            "using ONLY the provided context below. If the answer cannot be found in "
            "the context, explicitly state: 'I do not have enough information in the "
            "provided documents to answer this question.' Do not extrapolate or use outside knowledge.\n\n"
            "Context:\n{context}"
        )),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ])

    def format_docs(docs):
        return "\n\n---\n\n".join(
            f"[Source: {os.path.basename(doc.metadata.get('source', 'Unknown'))}, "
            f"Page {doc.metadata.get('page', 0) + 1}]\n{doc.page_content}"
            for doc in docs
        )

    rag_chain = (
        RunnablePassthrough.assign(standalone_question=get_standalone_question)
        .assign(context=lambda x: retriever.invoke(x["standalone_question"]))
        .assign(answer=(
            RunnablePassthrough.assign(context=lambda x: format_docs(x["context"]))
            | qa_prompt
            | llm
            | StrOutputParser()
        ))
    )
    return rag_chain

if not os.path.exists(CHROMA_DIR):
    st.info("👈 Upload one or more PDFs in the sidebar and click **Index Uploaded PDFs** to get started.")
    st.stop()

rag_chain = load_rag_chain()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("View Cited Sources"):
                for idx, src in enumerate(msg["sources"], 1):
                    st.markdown(f"**{idx}. {src['file']} (Page {src['page']})**")
                    st.caption(src["snippet"])

# Handle user input
if query := st.chat_input("Ask a question or follow-up about your documents..."):
    # Build LangChain message history from recent turns (last 6 messages)
    chat_history = []
    for m in st.session_state.messages[-6:]:
        if m["role"] == "user":
            chat_history.append(HumanMessage(content=m["content"]))
        elif m["role"] == "assistant":
            chat_history.append(AIMessage(content=m["content"]))

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            try:
                result = rag_chain.invoke({
                    "question": query,
                    "chat_history": chat_history
                })
                answer = result["answer"]
                retrieved_docs = result["context"]

                st.markdown(answer)

                sources = []
                seen = set()
                for doc in retrieved_docs:
                    file_name = os.path.basename(doc.metadata.get("source", "Unknown"))
                    page_num = doc.metadata.get("page", 0) + 1
                    key = (file_name, page_num)
                    if key not in seen:
                        seen.add(key)
                        sources.append({
                            "file": file_name,
                            "page": page_num,
                            "snippet": doc.page_content[:300] + "..."
                        })

                if sources:
                    with st.expander("View Cited Sources"):
                        for idx, src in enumerate(sources, 1):
                            st.markdown(f"**{idx}. {src['file']} (Page {src['page']})**")
                            st.caption(src["snippet"])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })
            except Exception as e:
                st.error(f"Error generating response: {e}")