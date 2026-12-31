import gzip
import io
import json
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer

from app.services.embeddings import EMBEDDING_DIM, EMBEDDING_MODEL_NAME, LocalEmbedder
from app.services.sec import CompanyProfile
from app.services.sec_text import extract_filing_sections, fetch_filing_html

INDEX_SCHEMA_VERSION = 1
MAX_UPLOAD_COMPRESSED_BYTES = 25 * 1024 * 1024      # 25 MB max upload
MAX_UPLOAD_DECOMPRESSED_BYTES = 120 * 1024 * 1024   # 120 MB zip-bomb guard
MAX_CHUNKS_PER_FILING = 1200
MAX_CHUNK_TOKENS = 480                              # Strictly under BGE-small's 512-token limit
DEFAULT_CHUNK_TOKENS = 440
DEFAULT_OVERLAP_TOKENS = 60
ALLOWED_URL_PREFIX = "https://www.sec.gov/"

_WORD_RE = re.compile(r"[a-z0-9]+")


def tokenize_for_bm25(text: str) -> list[str]:
    """Simple alphanumeric tokenizer for BM25."""
    return _WORD_RE.findall(text.lower())


def chunk_section_text(
    text: str,
    tokenizer: Tokenizer,
    chunk_size: int = DEFAULT_CHUNK_TOKENS,
    overlap: int = DEFAULT_OVERLAP_TOKENS,
) -> list[tuple[str, int]]:
    """
    Split text using the embedding model's OWN tokenizer and character offsets so:
    1) Every chunk stays strictly under 480 BGE tokens (never silently truncated at 512).
    2) Original capitalization, punctuation, and financial table formatting are preserved intact.
    """
    if not text or not text.strip():
        return []

    chunk_size = min(chunk_size, MAX_CHUNK_TOKENS)
    overlap = min(overlap, chunk_size // 2)

    encoding = tokenizer.encode(text, add_special_tokens=False)
    offsets = encoding.offsets
    total_tokens = len(offsets)
    if total_tokens == 0:
        return []

    chunks: list[tuple[str, int]] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, total_tokens, step):
        end = min(start + chunk_size, total_tokens)
        start_char = offsets[start][0]
        end_char = offsets[end - 1][1]
        chunk_str = text[start_char:end_char].strip()
        if chunk_str:
            chunks.append((chunk_str, end - start))
        if end >= total_tokens:
            break
    return chunks


@dataclass
class IndexedFiling:
    cik: str
    ticker: str
    company_name: str
    form: str
    fiscal_year: int
    report_date: str
    accession_number: str
    url: str
    chunk_count: int


@dataclass
class IndexedChunk:
    chunk_id: str
    cik: str
    ticker: str
    company_name: str
    form: str
    fiscal_year: int
    report_date: str
    section: str
    url: str
    content: str
    embedding: list[float]


@dataclass
class SearchHit:
    chunk: IndexedChunk
    rrf_score: float
    vector_rank: int | None
    bm25_rank: int | None


@dataclass
class PersonalIndex:
    """Session-scoped, in-memory filing index owned strictly by one user session."""

    embedding_model: str = EMBEDDING_MODEL_NAME
    embedding_dim: int = EMBEDDING_DIM
    filings: list[IndexedFiling] = field(default_factory=list)
    chunks: list[IndexedChunk] = field(default_factory=list)
    downloaded: bool = False

    def has_filing(self, cik: str, accession_number: str) -> bool:
        return any(
            f.cik == cik and f.accession_number == accession_number for f in self.filings
        )

    def has_ticker(self, ticker: str) -> bool:
        t = ticker.upper()
        return any(f.ticker.upper() == t for f in self.filings)

    def tickers(self) -> list[str]:
        return sorted({f.ticker.upper() for f in self.filings})

    def remove_filing(self, cik: str, accession_number: str) -> bool:
        """Remove one filing and its chunks from the session index."""
        target_filing = next(
            (f for f in self.filings if f.cik == cik and f.accession_number == accession_number),
            None,
        )
        if target_filing is None:
            return False
        self.filings = [
            f for f in self.filings if not (f.cik == cik and f.accession_number == accession_number)
        ]
        self.chunks = [
            c
            for c in self.chunks
            if not (
                c.cik == target_filing.cik
                and c.form == target_filing.form
                and c.report_date == target_filing.report_date
            )
        ]
        self.downloaded = False
        return True


def merge_index(target: PersonalIndex, incoming: PersonalIndex) -> int:
    """
    Add filings and chunks from `incoming` into `target` without replacing existing ones.
    Returns the number of newly added filings.
    """
    if incoming.embedding_model != target.embedding_model or incoming.embedding_dim != target.embedding_dim:
        raise ValueError(
            f"Incompatible embedding model '{incoming.embedding_model}' (dim {incoming.embedding_dim})."
        )

    added_filings = 0
    for filing in incoming.filings:
        if target.has_filing(filing.cik, filing.accession_number):
            continue
        matching_chunks = [
            c
            for c in incoming.chunks
            if c.cik == filing.cik and c.form == filing.form and c.report_date == filing.report_date
        ]
        target.filings.append(filing)
        target.chunks.extend(matching_chunks)
        added_filings += 1

    if added_filings > 0:
        target.downloaded = False
    return added_filings


def index_company_filing(
    index: PersonalIndex,
    profile: CompanyProfile,
    embedder: LocalEmbedder,
    progress_cb: Callable[[str, float], None] | None = None,
) -> tuple[IndexedFiling, bool]:
    """
    Download, section-parse, BGE-token-chunk (<480 tokens), and locally embed a company's
    latest 10-K into `index`. Returns (IndexedFiling, newly_added).
    """
    if profile.status != "ok" or not profile.latest_10k:
        raise ValueError(profile.status_message or f"{profile.ticker} has no 10-K available.")

    f10k = profile.latest_10k
    accession = f10k["accession_number"]

    for existing in index.filings:
        if existing.cik == profile.cik and existing.accession_number == accession:
            return existing, False

    if progress_cb:
        progress_cb(f"Downloading {profile.ticker} {f10k['form']} from SEC.gov...", 0.15)
    html = fetch_filing_html(f10k["url"])

    if progress_cb:
        progress_cb(f"Parsing real 10-K sections & tables for {profile.ticker}...", 0.35)
    sections = extract_filing_sections(html)

    raw_chunks: list[tuple[str, str]] = []
    for sec_name, sec_text in sections:
        for content, _ in chunk_section_text(sec_text, embedder.chunk_tokenizer):
            raw_chunks.append((sec_name, content))
            if len(raw_chunks) >= MAX_CHUNKS_PER_FILING:
                break
        if len(raw_chunks) >= MAX_CHUNKS_PER_FILING:
            break

    if not raw_chunks:
        raise ValueError(f"Could not extract readable text from {profile.ticker}'s 10-K.")

    if progress_cb:
        progress_cb(f"Embedding {len(raw_chunks)} chunks locally ({embedder.model_name})...", 0.60)
    vectors = embedder.embed_passages([c[1] for c in raw_chunks])

    fy = f10k.get("fiscal_year") or 0
    report_date = f10k.get("report_date") or ""

    # Re-check right before mutating in case a concurrent click/sample-load already added this filing
    for existing in index.filings:
        if existing.cik == profile.cik and existing.accession_number == accession:
            return existing, False

    for i, ((sec_name, content), vec) in enumerate(zip(raw_chunks, vectors)):
        compact_vec = [round(float(x), 4) for x in vec.tolist()]
        index.chunks.append(
            IndexedChunk(
                chunk_id=f"{profile.ticker}_{fy}_{i}",
                cik=profile.cik,
                ticker=profile.ticker,
                company_name=profile.name,
                form=f10k["form"],
                fiscal_year=fy,
                report_date=report_date,
                section=sec_name,
                url=f10k["url"],
                content=content,
                embedding=compact_vec,
            )
        )

    filing = IndexedFiling(
        cik=profile.cik,
        ticker=profile.ticker,
        company_name=profile.name,
        form=f10k["form"],
        fiscal_year=fy,
        report_date=report_date,
        accession_number=accession,
        url=f10k["url"],
        chunk_count=len(raw_chunks),
    )
    index.filings.append(filing)
    index.downloaded = False

    if progress_cb:
        progress_cb(f"Indexed {profile.ticker} ({len(raw_chunks)} chunks ready).", 1.0)
    return filing, True


# --- Safe Portable Index Serialization & Streaming Validation (.json.gz, NEVER pickle) ---
def _validate_sec_url(url: str) -> str:
    if not isinstance(url, str) or not url.startswith(ALLOWED_URL_PREFIX):
        raise ValueError(f"Filing link must start with '{ALLOWED_URL_PREFIX}'.")
    return url


def _safe_decompress_bytes(
    raw_bytes: bytes,
    *,
    max_decompressed_bytes: int = MAX_UPLOAD_DECOMPRESSED_BYTES,
    chunk_read_size: int = 65536,
) -> bytes:
    """
    Stream-decompress gzip in small pieces and abort immediately if total bytes exceed
    `max_decompressed_bytes` (prevents zip-bomb memory exhaustion).
    """
    if raw_bytes[:2] != b"\x1f\x8b":
        if len(raw_bytes) > max_decompressed_bytes:
            raise ValueError("Index file exceeds maximum allowed size.")
        return raw_bytes

    out = bytearray()
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw_bytes), mode="rb") as gz:
            while True:
                piece = gz.read(chunk_read_size)
                if not piece:
                    break
                if len(out) + len(piece) > max_decompressed_bytes:
                    raise ValueError(
                        f"Decompressed index exceeds safety limit ({max_decompressed_bytes // (1024 * 1024)} MB)."
                    )
                out.extend(piece)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not decompress index file: {exc}") from exc

    return bytes(out)


def serialize_index(index: PersonalIndex) -> bytes:
    """Serialize PersonalIndex into a compact gzipped JSON file (never includes API keys)."""
    payload = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "embedding_model": index.embedding_model,
        "embedding_dim": index.embedding_dim,
        "filings": [
            {
                "cik": f.cik,
                "ticker": f.ticker,
                "company_name": f.company_name,
                "form": f.form,
                "fiscal_year": f.fiscal_year,
                "report_date": f.report_date,
                "accession_number": f.accession_number,
                "url": f.url,
                "chunk_count": f.chunk_count,
            }
            for f in index.filings
        ],
        "chunks": [
            {
                "chunk_id": c.chunk_id,
                "cik": c.cik,
                "ticker": c.ticker,
                "company_name": c.company_name,
                "form": c.form,
                "fiscal_year": c.fiscal_year,
                "report_date": c.report_date,
                "section": c.section,
                "url": c.url,
                "content": c.content,
                "embedding": c.embedding,
            }
            for c in index.chunks
        ],
    }
    raw_json = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return gzip.compress(raw_json, compresslevel=6)


def validate_and_load_index(
    raw_bytes: bytes,
    *,
    max_compressed_bytes: int = MAX_UPLOAD_COMPRESSED_BYTES,
    max_decompressed_bytes: int = MAX_UPLOAD_DECOMPRESSED_BYTES,
) -> PersonalIndex:
    """
    Safely validate size (streaming unzip), JSON schema, SEC.gov URLs, embedding dims,
    and exact chunk counts per filing before loading into session state.
    """
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(raw_bytes) > max_compressed_bytes:
        raise ValueError(f"Index file is too large (max {max_compressed_bytes // (1024 * 1024)} MB).")

    decompressed = _safe_decompress_bytes(
        raw_bytes, max_decompressed_bytes=max_decompressed_bytes
    )

    try:
        data = json.loads(decompressed.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Index file is not valid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Index root must be a JSON object.")
    if data.get("schema_version") != INDEX_SCHEMA_VERSION:
        raise ValueError(f"Unsupported index schema version: {data.get('schema_version')}.")
    if data.get("embedding_model") != EMBEDDING_MODEL_NAME:
        raise ValueError(
            f"Index uses embedding model '{data.get('embedding_model')}', "
            f"expected '{EMBEDDING_MODEL_NAME}'."
        )
    if data.get("embedding_dim") != EMBEDDING_DIM:
        raise ValueError(f"Unexpected embedding dimension: {data.get('embedding_dim')}.")

    raw_filings = data.get("filings")
    raw_chunks = data.get("chunks")
    if not isinstance(raw_filings, list) or not isinstance(raw_chunks, list):
        raise ValueError("Index must contain 'filings' and 'chunks' lists.")

    filings: list[IndexedFiling] = []
    expected_counts: dict[tuple[str, str], int] = {}
    for f in raw_filings:
        if not isinstance(f, dict):
            raise ValueError("Invalid filing entry in index.")
        url = _validate_sec_url(f.get("url", ""))
        filing = IndexedFiling(
            cik=str(f["cik"]),
            ticker=str(f["ticker"]),
            company_name=str(f["company_name"]),
            form=str(f["form"]),
            fiscal_year=int(f["fiscal_year"]),
            report_date=str(f["report_date"]),
            accession_number=str(f["accession_number"]),
            url=url,
            chunk_count=int(f["chunk_count"]),
        )
        filings.append(filing)
        key = (filing.cik, filing.url)
        expected_counts[key] = expected_counts.get(key, 0) + filing.chunk_count

    chunks: list[IndexedChunk] = []
    actual_counts: Counter[tuple[str, str]] = Counter()
    for c in raw_chunks:
        if not isinstance(c, dict):
            raise ValueError("Invalid chunk entry in index.")
        url = _validate_sec_url(c.get("url", ""))
        emb = c.get("embedding")
        if not isinstance(emb, list) or len(emb) != EMBEDDING_DIM:
            raise ValueError("Chunk embedding is missing or has wrong dimension.")
        chunk = IndexedChunk(
            chunk_id=str(c["chunk_id"]),
            cik=str(c["cik"]),
            ticker=str(c["ticker"]),
            company_name=str(c["company_name"]),
            form=str(c["form"]),
            fiscal_year=int(c["fiscal_year"]),
            report_date=str(c["report_date"]),
            section=str(c["section"]),
            url=url,
            content=str(c["content"]),
            embedding=[float(x) for x in emb],
        )
        chunks.append(chunk)
        actual_counts[(chunk.cik, chunk.url)] += 1

    # Verify declared chunk_count matches actual chunks for every filing (and no orphan chunks)
    if dict(actual_counts) != expected_counts:
        raise ValueError("Index chunk counts do not match the listed filings.")

    return PersonalIndex(
        embedding_model=EMBEDDING_MODEL_NAME,
        embedding_dim=EMBEDDING_DIM,
        filings=filings,
        chunks=chunks,
        downloaded=True,
    )


# --- In-Memory Hybrid Search (Dense Cosine + BM25 + Reciprocal Rank Fusion) ---
def hybrid_search_index(
    index: PersonalIndex,
    query: str,
    embedder: LocalEmbedder,
    *,
    top_k: int = 5,
    ticker: str | None = None,
    rrf_k: int = 60,
    mode: str = "hybrid",
) -> list[SearchHit]:
    """
    Search the user's in-memory PersonalIndex combining:
    1) Dense vector cosine similarity (numpy dot product over L2-normalized BGE vectors)
    2) Sparse lexical BM25 (rank_bm25.BM25Okapi over alphanumeric tokens)
    Fused via Reciprocal Rank Fusion (RRF).
    """
    candidates = (
        [c for c in index.chunks if c.ticker.upper() == ticker.upper()]
        if ticker
        else list(index.chunks)
    )
    if not candidates:
        return []

    n = len(candidates)
    pool_k = min(n, max(top_k * 4, 20))

    vector_ranks: dict[int, int] = {}
    if mode in ("hybrid", "vector"):
        matrix = np.asarray([c.embedding for c in candidates], dtype=np.float32)
        q_vec = embedder.embed_query(query)
        scores = matrix @ q_vec
        top_vec_idxs = np.argsort(scores)[::-1][:pool_k]
        for rank, idx in enumerate(top_vec_idxs, start=1):
            vector_ranks[int(idx)] = rank

    bm25_ranks: dict[int, int] = {}
    if mode in ("hybrid", "bm25"):
        tokenized_corpus = [tokenize_for_bm25(c.content) for c in candidates]
        query_tokens = tokenize_for_bm25(query)
        if query_tokens:
            bm25 = BM25Okapi(tokenized_corpus)
            bm25_scores = bm25.get_scores(query_tokens)
            ranked_bm25 = sorted(
                (i for i, s in enumerate(bm25_scores) if s > 0),
                key=lambda i: bm25_scores[i],
                reverse=True,
            )[:pool_k]
            for rank, idx in enumerate(ranked_bm25, start=1):
                bm25_ranks[idx] = rank

    all_idxs = set(vector_ranks) | set(bm25_ranks)
    hits: list[SearchHit] = []
    for idx in all_idxs:
        v_rank = vector_ranks.get(idx)
        b_rank = bm25_ranks.get(idx)
        rrf = 0.0
        if v_rank is not None:
            rrf += 1.0 / (rrf_k + v_rank)
        if b_rank is not None:
            rrf += 1.0 / (rrf_k + b_rank)
        hits.append(
            SearchHit(
                chunk=candidates[idx],
                rrf_score=rrf,
                vector_rank=v_rank,
                bm25_rank=b_rank,
            )
        )

    hits.sort(key=lambda h: h.rrf_score, reverse=True)
    return hits[:top_k]
