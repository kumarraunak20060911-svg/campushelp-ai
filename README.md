# CampusHelp AI

CampusHelp AI is a Retrieval-Augmented Generation (RAG) web application built for **Project Vectorforge** to answer student questions strictly from a local College Academic and Hostel Rulebook (`campus_handbook.txt`). It compares ungrounded generation (`No RAG`) against three retrieval strategies—**Keyword Search (BM25)**, **Semantic Search (ChromaDB + Hugging Face embeddings)**, and **Hybrid Search (Reciprocal Rank Fusion)**—served through a FastAPI backend and a Streamlit frontend.

## Project Structure

- `.streamlit/config.toml` — Streamlit theme configuration
- `.gitignore` — Excludes virtual environment, vector DB cache, and secrets
- `app.py` — Streamlit frontend UI
- `backend.py` — FastAPI server with `/ask` endpoint and grounded LLM prompting
- `campus_handbook.txt` — Local knowledge base (NITK Academic & Hostel Rulebook)
- `lab_log.md` — Search comparisons, stress-test notes, and Section II takeaways
- `requirements.txt` — Python dependencies
- `retriever.py` — Chunking, BM25 + ChromaDB indexing, and Keyword/Semantic/Hybrid search

## Setup & Local Run

1. Create and activate a virtual environment, then install dependencies:
   `python3 -m venv .venv && source .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt`
2. Export your Hugging Face token:
   `export HF_TOKEN="hf_your_token_here"`
3. Build and verify the indexes:
   `python retriever.py`
4. Start the FastAPI backend:
   `uvicorn backend:app --reload`
5. In a second terminal, start the Streamlit frontend:
   `source .venv/bin/activate && streamlit run app.py`
