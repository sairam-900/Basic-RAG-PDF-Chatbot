
from io import BytesIO
import os

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM

st.title("Basic RAG Chatbot")

pdf = st.file_uploader("Upload your PDF", type="pdf")


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
    )


@st.cache_resource
def get_llm() -> OllamaLLM:
    try:
        base_url = st.secrets.get("OLLAMA_BASE_URL")
    except StreamlitSecretNotFoundError:
        base_url = None
    base_url = base_url or os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434",
    )
    return OllamaLLM(model="llama3.2", base_url=base_url)


@st.cache_resource(show_spinner="Creating search index...")
def create_vector_store(text: str) -> FAISS:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = splitter.split_text(text)
    return FAISS.from_texts(chunks, get_embeddings())


@st.cache_data(show_spinner="Reading PDF...")
def extract_pdf_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(BytesIO(pdf_bytes))
    return "\n".join(
        page.extract_text() or ""
        for page in reader.pages
    )


if pdf:
    text = extract_pdf_text(pdf.getvalue())

    if not text.strip():
        st.error("No readable text found in PDF.")
        st.stop()

    vector_store = create_vector_store(text)
    st.success("PDF processed successfully!")

    with st.form("question_form"):
        question = st.text_input("Ask your question")
        submitted = st.form_submit_button("Get Answer")

    if submitted and question.strip():
        docs = vector_store.similarity_search(question, k=3)
        context = "\n\n".join(doc.page_content for doc in docs)
        prompt = f"""
Use only this context to answer. If the answer is missing, say:
"Information not found in the document."

Context: {context}
Question: {question}
Answer:
"""

        st.subheader("Answer")
        try:
            with st.chat_message("assistant"):
                st.write_stream(get_llm().stream(prompt))
        except Exception as exc:
            st.error(f"Unable to generate an answer: {exc}")

        with st.expander("Retrieved Context"):
            st.write(context)
