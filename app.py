# app.py
import streamlit as st
from utils import load_pdf, chunk_text, create_vector_store, retrieve, load_llm, generate_answer, update_memory, memory

st.set_page_config(page_title="RAG Chatbot", layout="wide")
st.title("📄 RAG Chatbot with Memory - PDF Q&A")

# Upload PDF
uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")

if uploaded_file:
    # Save uploaded file to /data/
    with open(f"data/{uploaded_file.name}", "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Load PDF
    text = load_pdf(f"data/{uploaded_file.name}")
    chunks = chunk_text(text)
    index, embeddings, embed_model = create_vector_store(chunks)
    tokenizer, llm = load_llm()

    # Store in session state
    st.session_state.index = index
    st.session_state.chunks = chunks
    st.session_state.embed_model = embed_model
    st.session_state.tokenizer = tokenizer
    st.session_state.llm = llm

if "index" in st.session_state:
    query = st.text_input("Ask a question about the PDF:")

    if query:
        docs = retrieve(query, st.session_state.index, st.session_state.embed_model, st.session_state.chunks)
        answer = generate_answer(query, docs, st.session_state.tokenizer, st.session_state.llm)
        update_memory(query, answer)

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Retrieved Chunks")
        for doc in docs:
            st.write(f"- {doc}")
