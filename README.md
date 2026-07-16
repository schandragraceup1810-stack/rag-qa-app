# 📚 RAG Q&A — Ask Your Documents (FastAPI + pgvector + Claude)

A small, production-style **Retrieval-Augmented Generation** service: upload PDFs or text,
then ask questions in natural language. Answers are grounded in your documents using
semantic search over a **pgvector** database, with generation by **Anthropic Claude**.

Built to demonstrate a real LLM backend stack — not a toy notebook.

## ✨ Features
- **Semantic search** over your own documents (sentence-transformer embeddings + pgvector)
- **Grounded answers** with source snippets (reduces hallucination)
- **PDF & text ingestion** with automatic chunking
- **Clean REST API** (FastAPI) + a minimal web UI
- **Runs anywhere** — one `docker compose up` for Postgres/pgvector

## 🏗️ Architecture

```mermaid
flowchart LR
    A[User] -->|upload PDF/text| B[FastAPI /ingest]
    B --> C[Chunk + Embed<br/>sentence-transformers]
    C --> D[(PostgreSQL + pgvector)]
    A -->|ask question| E[FastAPI /ask]
    E --> F[Embed query]
    F --> D
    D -->|top-k chunks| G[Build prompt]
    G --> H[Anthropic Claude]
    H -->|grounded answer| A
```

## 🚀 Quick start

```bash
# 1. Start Postgres + pgvector
docker compose up -d

# 2. Install deps
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Add your Anthropic API key
cp .env.example .env      # then edit .env and paste your key

# 4. Run
uvicorn app.main:app --reload
```

Open **http://localhost:8000** — upload a PDF, ask a question.

## 🔌 API

| Method | Endpoint   | Description                          |
|--------|-----------|--------------------------------------|
| POST   | `/ingest` | Upload a PDF or paste text to index  |
| POST   | `/ask`    | Ask a question; returns answer + sources |
| GET    | `/health` | Health check                         |

Example:
```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?"}'
```

## 🧰 Tech stack
Python · FastAPI · PostgreSQL + pgvector · sentence-transformers · Anthropic Claude · Docker

## 📦 Deploy (free)
Deploy the API on **Railway** or **Render**, add a managed Postgres with the `pgvector`
extension, set `ANTHROPIC_API_KEY`, and you have a live demo link for your resume.

---
Built by Chandragrace S · [LinkedIn](#) · schandragraceup1810@gmail.com
