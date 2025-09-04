import os
import fitz  # PyMuPDF
import faiss
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer
import requests
import time

# ------------------------
# 1. Config
# ------------------------
HF_TOKEN = os.getenv("HUGGINGFACE_API_KEY", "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")  # Replace if not using env
MODEL_ID = "mistralai/Mixtral-8x7B-Instruct-v0.1"
HF_API_URL = f"https://api-inference.huggingface.co/models/{MODEL_ID}"
HEADERS = {"Authorization": f"Bearer {HF_TOKEN}"}

# Initialize embedding model
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# ------------------------
# 2. Cached responses
# ------------------------
cache = {}  # simple in-memory cache: {query: answer}


# ------------------------
# 3. PDF Text Extraction
# ------------------------
def extract_text_from_pdf(pdf_file):
    text = ""
    with fitz.open(stream=pdf_file.read(), filetype="pdf") as doc:
        for page in doc:
            text += page.get_text("text")
    return text


# ------------------------
# 4. Chunking
# ------------------------
def chunk_text(text, chunk_size=250, overlap=50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


# ------------------------
# 5. Build FAISS index
# ------------------------
def build_faiss_index(chunks):
    if not chunks:
        return None, None
    embeddings = embed_model.encode(chunks, convert_to_numpy=True)
    if embeddings.ndim == 1:
        embeddings = np.expand_dims(embeddings, axis=0)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index, embeddings


# ------------------------
# 6. Retrieve Top-1 Chunk
# ------------------------
def retrieve_chunks(query, chunks, index, embeddings, top_k=1):
    query_vec = embed_model.encode([query], convert_to_numpy=True)
    D, I = index.search(query_vec, top_k)
    return [chunks[i] for i in I[0]]


# ------------------------
# 7. Extract Top-1 Sentence
# ------------------------
def extract_top_sentence(chunk, query):
    """
    Returns the single most relevant sentence from the chunk
    containing any word from the query.
    """
    sentences = chunk.split(". ")
    query_words = [w.lower() for w in query.split()]
    for sentence in sentences:
        if any(word in sentence.lower() for word in query_words):
            return sentence.strip()
    # fallback: return first sentence
    return sentences[0].strip() if sentences else ""


# ------------------------
# 8. Query Mixtral via Requests with Cache
# ------------------------
def ask_mixtral(context, question, retries=3):
    # Check cache first
    cache_key = f"{question}||{context}"
    if cache_key in cache:
        return cache[cache_key]

    prompt = f"""
You are StudyMate, an academic assistant.
Use the context below to answer the question concisely.

Context:
{context}

Question: {question}
"""

    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 10,  # extremely short for fastest response
            "temperature": 0.5,
            "do_sample": True
        }
    }

    for attempt in range(retries):
        try:
            response = requests.post(HF_API_URL, headers=HEADERS, json=payload, timeout=120)
            response.raise_for_status()
            data = response.json()
            if isinstance(data, list) and len(data) > 0:
                answer = data[0].get("generated_text", "No answer generated.")
                cache[cache_key] = answer  # store in cache
                return answer
            return "No answer generated."
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))  # exponential backoff
                continue
            return f"Error calling Mixtral: {str(e)}"


# ------------------------
# 9. Streamlit UI
# ------------------------
st.set_page_config(page_title="StudyMate", layout="wide")
st.title("📘 StudyMate - AI StudyMate (High-Speed Mode)")

uploaded_files = st.file_uploader(
    "Upload one or more PDFs",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:
    all_text = ""
    for pdf in uploaded_files:
        all_text += extract_text_from_pdf(pdf)

    chunks = chunk_text(all_text, chunk_size=250, overlap=50)
    index, embeddings = build_faiss_index(chunks)

    if index is None:
        st.error("❌ No text could be extracted from the uploaded PDFs.")
    else:
        st.success("✅ PDFs processed and indexed. Ask a question below:")

        query = st.text_input("Ask a question:")

        if query:
            retrieved = retrieve_chunks(query, chunks, index, embeddings, top_k=1)
            context_sentence = extract_top_sentence(retrieved[0], query)

            with st.spinner("🤖 StudyMate is thinking..."):
                answer = ask_mixtral(context_sentence, query)

            st.markdown("### 📌 Answer")
            st.write(answer)

            with st.expander("🔎 Retrieved Context Sentence"):
                st.write(context_sentence)
