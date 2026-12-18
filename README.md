# Financial RAG Copilot

Full-stack RAG Document Copilot for querying SEC 10-K/10-Q filings with grounded answers, inline citations, hybrid search, and persistent chat history.

## Tech Stack

- **Backend:** Python, FastAPI, SQLAlchemy, Alembic (`uv`)
- **Frontend:** React, TypeScript, Vite, Tailwind CSS, shadcn/ui (`pnpm`)
- **Database & Retrieval:** Supabase Postgres (`pgvector` + Postgres Full-Text Search + RRF hybrid search)
- **Authentication:** Supabase Auth (Email)
- **LLM & Embeddings:** OpenAI
- **Deployment:** Railway

## Project Structure

```text
financial-rag-copilot/
├── backend/       # FastAPI service, models, migrations, RAG pipeline
├── frontend/      # React + TypeScript SPA (Vite)
├── data/          # SEC filing download and ingestion scripts
├── docs/          # Architecture notes and project specifications
├── .env.example   # Required environment variable template
└── README.md
```

## Getting Started

1. Copy `.env.example` to `.env` and fill in your credentials.
2. Backend setup: see `backend/` (`uv sync`).
3. Frontend setup: see `frontend/` (`pnpm install`).
