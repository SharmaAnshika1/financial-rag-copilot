from pathlib import Path
import tiktoken
from openai import OpenAI
from pypdf import PdfReader
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.config import settings
from app.models import Document, DocumentChunk
EMBENDING_MODEL = "text-embedding-3-small"
TOKENIZER = tiktoken.get_encoding("cl100k_base")
def chunk_text(
    text: str,
    chunk_size: int = 400,
    overlap: int = 60,
) -> list[tuple[str, int]]:
    """Split text into overlapping token-counted chunks: returns list of (chunk_str, token_count)."""
    tokens = TOKENIZER.encode(text)
    if not tokens:
        return []
    chunks: list[tuple[str, int]] = []
    step = chunk_size - overlap
    for start in range(0, len(tokens), step):
        window = tokens[start : start + chunk_size]
        chunk_str = TOKENIZER.decode(window).strip()
        if chunk_str:
            chunks.append((chunk_str, len(window)))
        if start + chunk_size >= len(tokens):
            break
    return chunks
def embed_texts(texts: list[str], batch_size: int = 64) -> list[list[float]]:
    """Generate embeddings in batches to reduce HTTP round-trips."""
    client = OpenAI(api_key = settings.openai_api_key)
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(
            model=EMBENDING_MODEL,
            input=batch,
        )
        all_embeddings.extend(item.embedding for item in response.data)
    return all_embeddings
def extract_text_from_pdf(pdf_path: Path) -> str:
    """Read all pages from a PDF filing into a single text string."""
    reader = PdfReader(str(pdf_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)
def ingest_document(
    db: Session,
    *,
    ticker: str,
    company_name: str,
    filing_type: str,
    fiscal_year: int,
    source_filename: str,
    sections: list[tuple[str, str]],
) -> Document:
    """
    Idempotently ingest a filing into Postgres.
    `sections` is a list of (section_name, section_text) tuples.
    """
    existing = db.scalar(
        select(Document).where(Document.source_filename == source_filename)
    )
    if existing:
        print(f"skipping {source_filename} (already ignested).")
        return existing
    chunk_records: list[tuple[str, str, int]] = []
    for section_name, section_text in sections:
        for content, tok_count in chunk_text(section_text):
            chunk_records.append((section_name, content, tok_count))
    embeddings = embed_texts([c[1] for c in chunk_records])
    doc = Document(
        ticker = ticker.upper(),
        company_name = company_name, 
        filing_type = filing_type,
        fiscal_year = fiscal_year,
        source_filename = source_filename,
    )
    db.add(doc)
    db.flush()
    total = len(chunk_records)
    print(f"Embeddings ready ({total} chunks). Saving to Supabase in batches...", flush=True)
    for idx, ((section_name, content, tok_count), vector) in enumerate(
        zip(chunk_records, embeddings)
    ):
        db.add(
            DocumentChunk(
            document_id=doc.id,
            chunk_index=idx,
            section=section_name,
            content=content,
            token_count=tok_count,
            embedding=vector
            )
        )
        if (idx + 1) % 10 == 0 or (idx + 1) == total:
            db.flush()
            print(f"  saved {idx + 1}/{total} chunks...", flush=True)
    db.commit()
    db.refresh(doc)
    print(f"Ingested {source_filename}: {len(chunk_records)} chunks saved.")
    return doc
