"""
RAG Document Q&A
Upload a PDF, ask questions, get answers grounded in the document with sources.

Stack (all free):
- Embeddings: sentence-transformers (runs locally, no API key)
- Vector search: FAISS
- Answer generation: Google Gemini (free tier)
- UI: Streamlit
"""

import os
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import google.generativeai as genai

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
EMBED_MODEL = "all-MiniLM-L6-v2"   # small, fast, free, local
CHUNK_SIZE = 500                    # characters per chunk
CHUNK_OVERLAP = 100                 # overlap so context isn't cut mid-thought
TOP_K = 4                          # how many chunks to retrieve per question


# ---------------------------------------------------------------------------
# Core RAG functions
# ---------------------------------------------------------------------------
@st.cache_resource
def load_embedder():
    """Load the local embedding model once and cache it."""
    return SentenceTransformer(EMBED_MODEL)


def extract_text(pdf_file):
    """Pull all text out of an uploaded PDF."""
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text() or ""
        text += page_text + "\n"
    return text


def chunk_text(text):
    """Split text into overlapping chunks so retrieval has clean context."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def build_index(chunks, embedder):
    """Embed all chunks and build a FAISS index for fast similarity search."""
    embeddings = embedder.encode(chunks, show_progress_bar=False)
    embeddings = np.array(embeddings).astype("float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index


def retrieve(question, chunks, index, embedder, k=TOP_K):
    """Find the k most relevant chunks for a question."""
    q_emb = embedder.encode([question]).astype("float32")
    distances, indices = index.search(q_emb, k)
    return [chunks[i] for i in indices[0]]


def generate_answer(question, context_chunks, api_key):
    """Ask Gemini to answer using ONLY the retrieved context."""
    genai.configure(api_key=api_key)

    # Auto-pick a model this key can actually use (names change over time).
    preferred = ["gemini-flash-latest", "gemini-3.5-flash", "gemini-3.6-flash",
                 "gemini-2.0-flash", "gemini-flash-lite-latest"]
    available = []
    for m in genai.list_models():
        if "generateContent" in m.supported_generation_methods:
            available.append(m.name.replace("models/", ""))

    model_name = next((p for p in preferred if p in available), None)
    if model_name is None:
        # fall back to the first available flash model, else any available
        model_name = next((a for a in available if "flash" in a), None) or available[0]

    model = genai.GenerativeModel(model_name)

    context = "\n\n---\n\n".join(
        f"[Source {i+1}]\n{chunk}" for i, chunk in enumerate(context_chunks)
    )

    prompt = f"""You are a helpful assistant answering questions about a document.
Use ONLY the context below to answer. If the answer is not in the context,
say "I couldn't find that in the document." Cite the source numbers you used.

Context:
{context}

Question: {question}

Answer:"""

    response = model.generate_content(prompt)
    return response.text


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="RAG Document Q&A", page_icon="📄")
st.title("📄 RAG Document Q&A")
st.caption("Upload a PDF, ask questions, get answers grounded in the document.")

# API key: from Streamlit secrets, env var, or a sidebar input
def get_secret_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return None

api_key = get_secret_key() or os.environ.get("GEMINI_API_KEY")

with st.sidebar:
    st.header("Setup")
    if not api_key:
        api_key = st.text_input("Gemini API key", type="password",
                                help="Free key from aistudio.google.com/apikey")
    st.markdown("Get a free key at [Google AI Studio](https://aistudio.google.com/apikey).")

uploaded = st.file_uploader("Upload a PDF", type="pdf")

if uploaded:
    embedder = load_embedder()

    # Build the index once per uploaded file (cached in session state)
    if st.session_state.get("filename") != uploaded.name:
        with st.spinner("Reading and indexing the document..."):
            text = extract_text(uploaded)
            chunks = chunk_text(text)
            index = build_index(chunks, embedder)
            st.session_state.chunks = chunks
            st.session_state.index = index
            st.session_state.filename = uploaded.name
        st.success(f"Indexed {len(chunks)} chunks from {uploaded.name}")

    question = st.text_input("Ask a question about the document:")

    if question:
        if not api_key:
            st.error("Please add your Gemini API key in the sidebar.")
        else:
            with st.spinner("Searching and answering..."):
                context = retrieve(
                    question,
                    st.session_state.chunks,
                    st.session_state.index,
                    embedder,
                )
                answer = generate_answer(question, context, api_key)

            st.markdown("### Answer")
            st.write(answer)

            with st.expander("Show retrieved sources"):
                for i, chunk in enumerate(context):
                    st.markdown(f"**Source {i+1}**")
                    st.write(chunk)
                    st.divider()
else:
    st.info("Upload a PDF to get started.")
