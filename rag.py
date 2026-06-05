import faiss
import numpy as np
from groq import Groq
from dotenv import load_dotenv
import os
import json
import csv
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import pickle

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY not found in environment")

client = Groq(api_key=api_key)

# ─────────────────────────────────────────────────────────────
# Storage paths
# ─────────────────────────────────────────────────────────────
STORAGE_ROOT     = os.getenv("STORAGE_PATH", "").strip() or os.path.abspath(".")
SAVED_DIR        = os.path.join(STORAGE_ROOT, "saved")
LOCAL_MODEL_PATH = os.path.join(STORAGE_ROOT, "models", "all-MiniLM-L6-v2")
MODEL_NAME       = "all-MiniLM-L6-v2"
EMBEDDING_DIM    = 384

os.makedirs(SAVED_DIR, exist_ok=True)
os.makedirs(os.path.dirname(LOCAL_MODEL_PATH), exist_ok=True)

# ── Load embedding model ──────────────────────────────────────
if os.path.exists(LOCAL_MODEL_PATH):
    print(f"Loading model from: {LOCAL_MODEL_PATH}")
    embed_model = SentenceTransformer(LOCAL_MODEL_PATH)
else:
    print(f"Downloading embedding model '{MODEL_NAME}'…")
    embed_model = SentenceTransformer(MODEL_NAME)
    embed_model.save(LOCAL_MODEL_PATH)
    print(f"Model saved to: {LOCAL_MODEL_PATH}")


# ─────────────────────────────────────────────────────────────
# 📄 File parsers — Feature 3: multi-file type support
# ─────────────────────────────────────────────────────────────

def extract_text_from_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    return "".join(
        p.extract_text() + "\n" for p in reader.pages if p.extract_text()
    )


def extract_text_from_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def extract_text_from_docx(file_path: str) -> str:
    from docx import Document
    doc  = Document(file_path)
    text = "\n".join(para.text for para in doc.paragraphs if para.text.strip())
    return text


def extract_text_from_csv(file_path: str) -> str:
    rows = []
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for row in reader:
            rows.append(", ".join(row))
    return "\n".join(rows)


# Dispatcher — picks the right parser based on file extension
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx", ".csv"}

def extract_text(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(file_path)
    elif ext == ".txt":
        return extract_text_from_txt(file_path)
    elif ext == ".docx":
        return extract_text_from_docx(file_path)
    elif ext == ".csv":
        return extract_text_from_csv(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


# ─────────────────────────────────────────────────────────────
# ✂️ Overlapping chunking
# ─────────────────────────────────────────────────────────────

def chunk_text(text, chunk_size=100, overlap=20):
    words  = text.split()
    chunks = []
    start  = 0
    while start < len(words):
        chunk = " ".join(words[start : start + chunk_size])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


# ─────────────────────────────────────────────────────────────
# 📂 Per-user index helpers
# ─────────────────────────────────────────────────────────────

def get_user_paths(user_id: int):
    return {
        "index":      os.path.join(SAVED_DIR, f"user_{user_id}_index.bin"),
        "chunks":     os.path.join(SAVED_DIR, f"user_{user_id}_chunks.pkl"),
        "pdf_map":    os.path.join(SAVED_DIR, f"user_{user_id}_pdf_map.pkl"),
        # Feature 2: maps chunk index → source filename
        "source_map": os.path.join(SAVED_DIR, f"user_{user_id}_source_map.pkl"),
    }


def load_user_index(user_id: int):
    paths = get_user_paths(user_id)

    if os.path.exists(paths["index"]) and os.path.exists(paths["chunks"]):
        index = faiss.read_index(paths["index"])

        with open(paths["chunks"], "rb") as f:
            chunks = pickle.load(f)

        chunk_pdf_map = (
            pickle.load(open(paths["pdf_map"], "rb"))
            if os.path.exists(paths["pdf_map"])
            else [-1] * len(chunks)
        )

        # Feature 2: load source filename map
        source_map = (
            pickle.load(open(paths["source_map"], "rb"))
            if os.path.exists(paths["source_map"])
            else ["Unknown"] * len(chunks)
        )
    else:
        index         = faiss.IndexFlatL2(EMBEDDING_DIM)
        chunks        = []
        chunk_pdf_map = []
        source_map    = []

    return index, chunks, chunk_pdf_map, source_map


def save_user_index(user_id: int, index, chunks, chunk_pdf_map, source_map):
    paths = get_user_paths(user_id)
    faiss.write_index(index, paths["index"])
    with open(paths["chunks"],     "wb") as f: pickle.dump(chunks,        f)
    with open(paths["pdf_map"],    "wb") as f: pickle.dump(chunk_pdf_map, f)
    with open(paths["source_map"], "wb") as f: pickle.dump(source_map,    f)


# ─────────────────────────────────────────────────────────────
# 🔍 Retrieval — Feature 2: also returns source filenames
# ─────────────────────────────────────────────────────────────

def retrieve(query: str, user_id: int, k: int = 5):
    """
    Returns list of dicts: [{ "text": "...", "source": "filename.pdf" }, ...]
    """
    index, chunks, _, source_map = load_user_index(user_id)

    if index.ntotal == 0:
        return []

    query_vector = np.array(
        embed_model.encode([query], normalize_embeddings=True)
    ).astype("float32")

    actual_k           = min(k, index.ntotal)
    distances, indices = index.search(query_vector, actual_k)

    results = []
    for i in indices[0]:
        if i < len(chunks):
            results.append({
                "text":   chunks[i],
                "source": source_map[i] if i < len(source_map) else "Unknown",
            })
    return results


# ─────────────────────────────────────────────────────────────
# 🤖 Stream answer — Feature 2: yields sources after [DONE]
# ─────────────────────────────────────────────────────────────

def stream_answer(query: str, history: list, user_id: int):
    """
    Yields JSON-encoded tokens for streaming, then a special
    SOURCES payload so the frontend can show where info came from.
    """
    retrieved    = retrieve(query, user_id)
    context_text = "\n\n".join(r["text"] for r in retrieved) if retrieved else "No documents uploaded yet."

    # Unique source filenames, preserving order
    seen    = set()
    sources = []
    for r in retrieved:
        if r["source"] not in seen:
            seen.add(r["source"])
            sources.append(r["source"])

    history_text = ""
    if history:
        for msg in history:
            label         = "User" if msg.role == "user" else "Zanbot"
            history_text += f"{label}: {msg.content}\n"

    prompt = f"""You are a helpful AI assistant called Zanbot.

Use the document context below to answer the question clearly.
If the answer is not in the context, use your general knowledge and say so.
Use the conversation history to understand follow-up questions.

Document Context:
{context_text}

Conversation History:
{history_text if history_text else "No previous messages."}

Current Question:
{query}
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        stream=True,
    )

    for chunk in response:
        token = chunk.choices[0].delta.content
        if token:
            yield json.dumps({"type": "token", "value": token})

    # After all tokens, send the source list so frontend can display it
    if sources and retrieved:
        yield json.dumps({"type": "sources", "value": sources})


# ─────────────────────────────────────────────────────────────
# 📄 Add file to user index — Feature 3: all supported types
# ─────────────────────────────────────────────────────────────

def add_file_to_index(file_path: str, user_id: int, doc_id: int) -> int:
    filename = os.path.basename(file_path)
    print(f"Processing file (user {user_id}, doc_id {doc_id}): {filename}")

    text = extract_text(file_path)

    if not text.strip():
        raise ValueError(f"No extractable text found in '{filename}'.")

    new_chunks  = chunk_text(text, chunk_size=100, overlap=20)
    new_vectors = np.array(
        embed_model.encode(new_chunks, normalize_embeddings=True)
    ).astype("float32")

    index, chunks, chunk_pdf_map, source_map = load_user_index(user_id)

    index.add(new_vectors)
    chunks.extend(new_chunks)
    chunk_pdf_map.extend([doc_id]   * len(new_chunks))
    source_map.extend([filename]    * len(new_chunks))   # Feature 2: tag source

    save_user_index(user_id, index, chunks, chunk_pdf_map, source_map)

    print(f"Indexed {len(new_chunks)} chunks from '{filename}'. Total: {len(chunks)}")
    return len(new_chunks)


# ─────────────────────────────────────────────────────────────
# 🗑️ Delete file from user index
# ─────────────────────────────────────────────────────────────

def delete_file_from_index(user_id: int, doc_id: int):
    print(f"Deleting doc_id {doc_id} for user {user_id}…")

    index, chunks, chunk_pdf_map, source_map = load_user_index(user_id)

    filtered       = [
        (c, p, s)
        for c, p, s in zip(chunks, chunk_pdf_map, source_map)
        if p != doc_id
    ]
    new_chunks     = [c for c, _, _ in filtered]
    new_chunk_map  = [p for _, p, _ in filtered]
    new_source_map = [s for _, _, s in filtered]

    new_index = faiss.IndexFlatL2(EMBEDDING_DIM)
    if new_chunks:
        new_vectors = np.array(
            embed_model.encode(new_chunks, normalize_embeddings=True)
        ).astype("float32")
        new_index.add(new_vectors)

    save_user_index(user_id, new_index, new_chunks, new_chunk_map, new_source_map)
    print(f"Done. Remaining chunks: {len(new_chunks)}")


# Keep old name as alias so nothing breaks
def add_pdf_to_index(file_path, user_id, pdf_id):
    return add_file_to_index(file_path, user_id, pdf_id)

def delete_pdf_from_index(user_id, pdf_id):
    return delete_file_from_index(user_id, pdf_id)