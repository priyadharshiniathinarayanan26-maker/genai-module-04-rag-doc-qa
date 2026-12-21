import os
import math
import io
import streamlit as st
from pypdf import PdfReader
from google import genai
from google.genai import types

st.set_page_config(page_title="RAG Doc Q&A", page_icon="📄")
st.title("📄 Chat With Your Documents (RAG)")

api_key = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", "")
if not api_key:
    st.error("GEMINI_API_KEY missing. Add it in Streamlit Secrets or environment variables.")
    st.stop()

client = genai.Client(api_key=api_key)

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += max(1, chunk_size - overlap)
    return chunks

def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

def extract_text(uploaded_file):
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return uploaded_file.getvalue().decode("utf-8", errors="ignore")

if "chunks" not in st.session_state:
    st.session_state.chunks = []
    st.session_state.embeddings = []
    st.session_state.doc_name = ""

uploaded = st.file_uploader("Upload a PDF or TXT document", type=["pdf", "txt"])
if uploaded and st.button("Index Document"):
    with st.spinner("Chunking & creating embeddings..."):
        raw_text = extract_text(uploaded)
        chunks = chunk_text(raw_text)
        if not chunks:
            st.warning("Could not extract text from the file.")
        else:
            embeddings = []
            for ch in chunks:
                emb = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=ch,
                )
                embeddings.append(emb.embeddings[0].values)
            st.session_state.chunks = chunks
            st.session_state.embeddings = embeddings
            st.session_state.doc_name = uploaded.name
            st.success(f"Indexed {len(chunks)} chunks from {uploaded.name}!")

question = st.text_input("Ask a question from your document:")
if question and st.session_state.chunks:
    with st.spinner("Retrieving relevant context & generating answer..."):
        q_emb = client.models.embed_content(
            model="gemini-embedding-001",
            contents=question,
        ).embeddings[0].values

        scored = [
            (cosine_similarity(q_emb, emb), ch)
            for emb, ch in zip(st.session_state.embeddings, st.session_state.chunks)
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        top_chunks = [ch for _, ch in scored[:3]]
        context = "\n\n---\n\n".join(top_chunks)

        prompt = f"""Answer the question strictly using the context below. If the answer is not in the context, say "Not found in the document."

Context:
{context}

Question: {question}
"""
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2),
        )
        st.markdown("### Answer")
        st.write(resp.text)

        with st.expander("Retrieved Context Chunks"):
            for i, ch in enumerate(top_chunks, 1):
                st.markdown(f"**Chunk {i}:** {ch}")
