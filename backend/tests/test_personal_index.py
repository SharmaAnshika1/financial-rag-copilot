import gzip
import json

import pytest

from app.services.embeddings import EMBEDDING_DIM, EMBEDDING_MODEL_NAME, LocalEmbedder
from app.services.personal_index import (
    INDEX_SCHEMA_VERSION,
    MAX_CHUNK_TOKENS,
    IndexedChunk,
    IndexedFiling,
    PersonalIndex,
    chunk_section_text,
    merge_index,
    serialize_index,
    validate_and_load_index,
)


def _sample_valid_index(url: str = "https://www.sec.gov/Archives/edgar/data/1318605/test/tsla.htm") -> PersonalIndex:
    return PersonalIndex(
        filings=[
            IndexedFiling(
                cik="0001318605",
                ticker="TSLA",
                company_name="Tesla, Inc.",
                form="10-K",
                fiscal_year=2025,
                report_date="2025-12-31",
                accession_number="0001628280-26-003952",
                url=url,
                chunk_count=1,
            )
        ],
        chunks=[
            IndexedChunk(
                chunk_id="TSLA_2025_0",
                cik="0001318605",
                ticker="TSLA",
                company_name="Tesla, Inc.",
                form="10-K",
                fiscal_year=2025,
                report_date="2025-12-31",
                section="Item 7. Management's Discussion and Analysis (MD&A)",
                url=url,
                content="Automotive gross margin was 18.0%.",
                embedding=[0.0] * EMBEDDING_DIM,
            )
        ],
    )


def test_streaming_zip_bomb_is_rejected_before_full_decompression():
    # A small compressed payload that expands to 2 MB, tested against a 256 KB limit
    bomb = gzip.compress(b"A" * (2 * 1024 * 1024))
    assert len(bomb) < 10_000

    with pytest.raises(ValueError, match="safety limit"):
        validate_and_load_index(bomb, max_decompressed_bytes=256 * 1024)


def test_rejects_non_sec_gov_urls():
    bad_idx = _sample_valid_index(url="https://evil.example.com/phishing.htm")
    raw = serialize_index(bad_idx)

    with pytest.raises(ValueError, match="https://www.sec.gov/"):
        validate_and_load_index(raw)


def test_rejects_mismatched_chunk_counts():
    payload = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_dim": EMBEDDING_DIM,
        "filings": [
            {
                "cik": "0001318605",
                "ticker": "TSLA",
                "company_name": "Tesla, Inc.",
                "form": "10-K",
                "fiscal_year": 2025,
                "report_date": "2025-12-31",
                "accession_number": "0001628280-26-003952",
                "url": "https://www.sec.gov/Archives/edgar/data/1318605/test/tsla.htm",
                "chunk_count": 5,  # Claims 5 chunks, but only 1 chunk provided!
            }
        ],
        "chunks": [
            {
                "chunk_id": "TSLA_2025_0",
                "cik": "0001318605",
                "ticker": "TSLA",
                "company_name": "Tesla, Inc.",
                "form": "10-K",
                "fiscal_year": 2025,
                "report_date": "2025-12-31",
                "section": "Item 7",
                "url": "https://www.sec.gov/Archives/edgar/data/1318605/test/tsla.htm",
                "content": "Only one chunk exists.",
                "embedding": [0.0] * EMBEDDING_DIM,
            }
        ],
    }
    raw = gzip.compress(json.dumps(payload).encode("utf-8"))
    with pytest.raises(ValueError, match="chunk counts"):
        validate_and_load_index(raw)


def test_roundtrip_valid_index_succeeds():
    idx = _sample_valid_index()
    loaded = validate_and_load_index(serialize_index(idx))
    assert len(loaded.filings) == 1
    assert len(loaded.chunks) == 1
    assert loaded.filings[0].ticker == "TSLA"


def test_bge_tokenizer_chunking_stays_under_480_tokens_and_preserves_formatting():
    embedder = LocalEmbedder()
    # Dense financial table text that expands heavily in WordPiece tokenizers
    dense_table = "\n".join(
        f"Row {i} | Automotive Revenue | $94,830.50M | +18.0% | Model Y & Megapack"
        for i in range(120)
    )
    chunks = chunk_section_text(dense_table, embedder.chunk_tokenizer)
    assert len(chunks) >= 2
    for text_chunk, tok_count in chunks:
        actual = embedder.count_tokens(text_chunk)
        assert tok_count <= MAX_CHUNK_TOKENS
        assert actual <= MAX_CHUNK_TOKENS
        # Verify original capitalization & dollar sign are preserved (not WordPiece-decoded!)
        assert "$" in text_chunk or "Automotive" in text_chunk


def test_merge_index_adds_new_filings_without_replacing_existing():
    existing = _sample_valid_index()
    existing.downloaded = True

    incoming = PersonalIndex(
        filings=[
            # Duplicate TSLA filing should be skipped
            existing.filings[0],
            # New AAPL filing should be added without removing TSLA
            IndexedFiling(
                cik="0000320193",
                ticker="AAPL",
                company_name="Apple Inc.",
                form="10-K",
                fiscal_year=2026,
                report_date="2026-09-26",
                accession_number="0000320193-26-000100",
                url="https://www.sec.gov/Archives/edgar/data/320193/test/aapl.htm",
                chunk_count=1,
            ),
        ],
        chunks=[
            existing.chunks[0],
            IndexedChunk(
                chunk_id="AAPL_2026_0",
                cik="0000320193",
                ticker="AAPL",
                company_name="Apple Inc.",
                form="10-K",
                fiscal_year=2026,
                report_date="2026-09-26",
                section="Item 7. Management's Discussion and Analysis (MD&A)",
                url="https://www.sec.gov/Archives/edgar/data/320193/test/aapl.htm",
                content="Services revenue grew 14% year over year.",
                embedding=[0.0] * EMBEDDING_DIM,
            ),
        ],
    )

    added = merge_index(existing, incoming)
    assert added == 1
    assert existing.tickers() == ["AAPL", "TSLA"]
    assert len(existing.chunks) == 2
    assert existing.downloaded is False
