# Zanbot - LLM Powered RAG Chatbot

Zanbot is a Retrieval-Augmented Generation (RAG) chatbot that answers questions using a custom knowledge base.

## Features
- Semantic search using FAISS
- SentenceTransformers embeddings
- Groq LLM integration (Llama 3.1)
- FastAPI backend
- Modern chat UI

## Tech Stack
- Python
- FastAPI
- FAISS
- SentenceTransformers
- Groq API

## How it works
1. User asks a question
2. Query is converted to embeddings
3. FAISS retrieves relevant chunks
4. LLM generates answer using context

## Run locally
```bash
pip install -r requirements.txt
uvicorn app:app --reload