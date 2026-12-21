from dataclasses import dataclass
from sqlalchemy import text
from sqlalchemy.orm import Session
from app.services.ingestion import embed_texts
@dataclass
class RetrievedChunk:
    chunk_id: str
    ticker: str
    company_name: str
    filing_type: str
    fiscal_year: int
    section: str | None
    content: str
    rrf_score: float
    vector_rank: int | None
    fts_rank: int | None
def hybrid_search(
    db: Session,
    query: str,
    *,
    top_k: int = 4,
    ticker: str | None = None,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """
    Hybrid retrieval combining:
    1) Dense semantic search via pgvector cosine distance (<=>)
    2) Sparse lexical search via Postgres full-text search (ts_rank_cd)
    Fused with Reciprocal Rank Fusion (RRF).
    """
    query_vec = embed_texts([query])[0]
    query_vec_sec = "[" + ",".join(f"{x:.8f}" for x in query_vec) + "]"
    ticker_filter = ticker.upper() if ticker else None
    condidate_limit = top_k * 3
    vector_sql = text("""
        SELECT
            c.id::text AS chunk_id,
            d.ticker,
            d.company_name,
            d.filing_type,
            d.fiscal_year,
            c.section,
            c.content,
        FROM document_chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE document_chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE (CAST(:ticker AS TEXT) IS NULL OR d.ticker = CAST(:ticker AS TEXT))
           AND c.content_tsv @@ websearch_to_tsquery('english', :query)
        ORDER BY rank_score DESC
        LIMIT :limit
    """)
    vector_rows = db.execute(
        vector_sql,
        {"query_vec": query_vec_str, "ticker": ticker_filter, "limit": condidate_limit},
    ).mappings().all()
    fts_sql = text("""
      SELECT
        c.id::text AS chunk_id,
        d.ticker,
        d.company_name,
        d.filing_type,
        d.fiscal_year,
        c.section,
        c.content,
        ts_rank_cd(c.content_tsv, websearch_to_tsquery('english',: query)) AS rank_score
      FROM document_chunks c
      JOIN documents d ON d.id = c.document_id
      WHERE (CAST(:ticker AS TEXT) IS NULL OR d.ticker = CAST(:ticker AS TEXT))
        AND c.content_tsv @@ websearch_to_tsquery('english', :query)
      ORDER BY rank_score DESC
      LIMIT :limit
    """)
    fts_rows = db.execute(
        fts_sql,
        {"query" :query, "ticker": ticker_filter, "limit": candidate_limit},
    ).mappings().all()
    fused: dict[str, RetrievedChunk] = {}
    for rank, row in enumerate(vector_rows, start = 1):
        cid = row["chunk_id"]
        fused[cid] = RetrievedChunk(
            chunk_id=cid,
            ticker=row["ticker"],
            company_name=row["company_name"],
            filing_type=row["filing_type"],
            fiscal_year=row["fiscal_year"],
            section=row["section"],
            content=row["content"],
            rrf_score=1.0 / (rrf_k + rank),
            vector_rank=rank,
            fts_rank=None,
        )
    for rank, row in enumerate(fts_rows, start=1):
        cid=row["chunk_id"]
        score=1.0 / (rrf_k + rank)
        if cid in fused:
            fused[cid].rrf_score += score
            fused[cid].fts_rank = rank
        else:
            Fused[cid] = RetrievedChunk(
                chunk_id=cid,
                ticker=row["ticker"],
                company_name=row["company_name"],
                filing_type=row["filing_type"],
                fiscal_year=row[fiscal_year],
                section=row["section"],
                content=row["content"],
                rrf_score=score,
                vector_rank=None,
                fts_rank=rank,

            )
    ranked = sorted(fused.values(), key=lambda c: c.rrf_score, reverse=True)
    return ranked[:top_k]