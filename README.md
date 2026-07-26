# RAG Document Q&A

A Retrieval-Augmented Generation (RAG) app: upload a PDF, ask questions in natural language, and get answers grounded in the document with cited sources.

## How it works

1. **Extract** text from the uploaded PDF.
2. **Chunk** the text into overlapping segments.
3. **Embed** each chunk locally with `sentence-transformers` (no API key needed).
4. **Index** the embeddings in a FAISS vector store for fast similarity search.
5. On each question, **retrieve** the most relevant chunks and pass them to **Google Gemini**, which generates an answer using only that context and cites its sources.

This keeps answers grounded in the document and avoids hallucination, the core idea behind RAG.

## Stack

- **Embeddings:** sentence-transformers (`all-MiniLM-L6-v2`), runs locally, free
- **Vector search:** FAISS
- **LLM:** Google Gemini (`gemini-1.5-flash`), free tier
- **UI:** Streamlit

## Setup

```bash
pip install -r requirements.txt
```

Get a free Gemini API key at https://aistudio.google.com/apikey

Then run:

```bash
export GEMINI_API_KEY=your_key_here   # or paste it in the app sidebar
streamlit run app.py
```

Open the URL Streamlit prints (usually http://localhost:8501), upload a PDF, and start asking questions.

## Possible extensions

- Support multiple documents at once
- Swap in a persistent vector DB (Chroma, Qdrant)
- Add conversation memory for follow-up questions
- Re-ranking retrieved chunks for higher precision
