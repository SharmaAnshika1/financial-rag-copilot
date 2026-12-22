from openai import OpenAI
from sqlalchemy.orm import Session
from app.config import settings
from app.services.retrieval import RetrievedChunk, hybrid_search
CHAT_MODEL="gpt-4o-mini"
SYSTEM_PROMT="""You are a senior financial analyst assistant analyzing SEC filings.
Answer the user's question strictly using the numbered source excerpts provided below.

Rules:
1. Cite every factual claim inline using brackets like [1] or [1][2].
2. Never invent numbers, dates, or facts not present in the sources.
3. If the provided sources do not contain enough information to answer, clearly say:
   "I could not find this information in the indexed SEC filings."
4. Keep the answer concise, structured, and accurate."""

def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        header = (
            f"[{idx}] {chunk.ticker} ({chunk.company_name})"
            f"{chunk.filing_type} FY{chunk.fiscal_year} - {chunk.section or 'General'}"
        )
        blocks.append(f"{header}\n{chunk.content}")
    return "\n\n--\n\n".join(blocks)
def answer_question(
    db: Session,
    question: str,
    *,
    ticker: str | None = None,
    top_k: int =3,
) -> tuple[str, list[dict]]:
    """Run Hybrid Search -> Grounded LLM Generation -> Return (answer, citations)."""
    chunks = hybrid_search(db, question, top_k=top_k, ticker=ticker)
    if not chunks:
        return "I could not find any relevant SEC filings for your question.", []
    context_str = format_context(chunks)
    client = OpenAI(api_key=settings.openai_api_key)
    completion = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMT},
            {
                "role": "user",
                "content": f"SEC Filing Sources:\n\n{context_str}\n\nQuestion: {question}",

            },
        ]
    )
    answer = completion.choices[0].message.content or ""
    citations = [
        {
            "source_number": idx,
            "chunk_id": c.chunk_id,
            "ticker": c.ticker,
            "company_name": c.company_name,
            "filing_type": c.filing_type,
            "fiscal_year": c.fiscal_year,
            "section": c.section,
            "snippet": c.content,
            "rrf_score": round(c.rrf_score, 5),
            "vector_rank": c.vector_rank,
            "fts_rank": c.fts_rank, 
        }
        for idx, c in enumerate(chunks, start=1)
    ]
    return answer, citations