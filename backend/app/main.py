from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import select, text
from sqlalchemy.orm import Session
from app.models import Document
from app.config import settings
from app.database import get_db
from app.services.rag import answer_question

app = FastAPI(
    title="Financial RAG Copilot API",
    version="0.2.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.cors_origins.split(",")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    ticker: str | None = Field(default=None, description="Optional ticker filter, e.g. NVDA or APPL")
    top_k: int = Field(default=3, ge=1, le=10)

class Citations(BaseModel):
    source_number: int
    chunk_id: str
    ticker: str
    company_name: str
    filing_type: str
    fiscal_year: int
    section: str | None
    snippet: str
    rrf_score: float
    vector_rank: int | None
    fts_rank: int | None
class ChatResponse(BaseModel):
    answer: str
    citations: list[Citations]
@app.get("/documents")
def list_documents(db: Session = Depends(get_db)):
    docs = db.scalars(select(Document).order_by(Document.ticker,
Document.fiscal_year.desc())).all()
    return [
        {
            "id": str(d.id),
            "ticker": d.ticker,
            "company_name": d.company_name,
            "filing_type": d.filing_type,
            "fiscal_year": d.fiscal_year,
            "source_filename": d.source_filename,
        }
        for d in docs
    ]
@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, db: Session = Depends(get_db)):
    answer, citations = answer_question(
        db,
        request.question,
        ticker=request.ticker,
        top_k=request.top_k,
    )
    return ChatResponse(answer=answer, citations=citations) 