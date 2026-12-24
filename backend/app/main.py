import uuid
from datetime import datetime, timezone
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import select, text
from sqlalchemy.orm import Session
from app.auth import AuthUser, get_current_user
from app.config import settings
from app.database import get_db
from app.models import Conversation, Document, Message
from app.services.rag import answer_question
app = FastAPI(
    title="Financial RAG Copilot API",
    version="0.3.0",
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
    ticker: str | None = Field(default=None, description="Optional ticker filter, e.g. NVDA or AAPL")
    top_k: int = Field(default=4, ge=1, le=10)
    conversation_id: uuid.UUID | None = Field(default=None)
class Citation(BaseModel):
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
    conversation_id: str
    answer: str
    citations: list[Citation]
@app.get("/health")
def health_check(db: Session = Depends(get_db)):
    db.execute(text("SELECT 1"))
    return {
        "status": "ok",
        "service": "financial-rag-copilot",
        "database": "connected",
    }
@app.get("/documents")
def list_documents(db: Session = Depends(get_db)):
    docs = db.scalars(
        select(Document).order_by(Document.ticker, Document.fiscal_year.desc())
    ).all()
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
@app.get("/conversations")
def list_conversations(
    user: AuthUser = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    convs = db.scalars(
        select(Conversation)
        .where(Conversation.user_id == user.id)
        .order_by(Conversation.updated_at.desc())
    ).all()
    return [
        {
            "id": str(c.id),
            "title": c.title,
            "updated_at": c.updated_at.isoformat(),
        }
        for c in convs
    ]
@app.get("/conversations/{conversation_id}/messages")
def get_conversation_messages(
    conversation_id: uuid.UUID,
    user: AuthUser = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conv = db.scalar(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user.id,
        )
    )
    if not conv:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")

    return [
        {
            "id": str(m.id),
            "role": m.role,
            "content": m.content,
            "citations": m.citations or [],
            "created_at": m.created_at.isoformat(),
        }
        for m in conv.messages
    ]
@app.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(
    conversation_id: uuid.UUID,
    user: AuthUser = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conv = db.scalar(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user.id,
        )
    )
    if not conv:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")
    db.delete(conv)
    db.commit()
@app.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    user: AuthUser = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if request.conversation_id:
        conv = db.scalar(
            select(Conversation).where(
                Conversation.id == request.conversation_id,
                Conversation.user_id == user.id,
            )
        )
        if not conv:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")
    else:
        title = request.question[:60] + ("..." if len(request.question) > 60 else "")
        conv = Conversation(user_id=user.id, title=title)
        db.add(conv)
        db.flush()
    db.add(Message(conversation_id=conv.id, role="user", content=request.question))
    answer, citations = answer_question(
        db,
        request.question,
        ticker=request.ticker,
        top_k=request.top_k,
    )
    db.add(
        Message(
            conversation_id=conv.id,
            role="assistant",
            content=answer,
            citations=citations,
        )
    )
    conv.updated_at = datetime.now(timezone.utc)
    db.commit()
    return ChatResponse(
        conversation_id=str(conv.id),
        answer=answer,
        citations=citations,
    )