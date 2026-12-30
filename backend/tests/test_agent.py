import pytest

from app.services.agent import safe_calculate, verify_and_filter_citations


def test_verify_and_filter_citations_strips_fake_numbers_and_keeps_only_cited():
    all_sources = [
        {"source_number": 1, "ticker": "TSLA", "section": "SEC XBRL Company Facts"},
        {"source_number": 2, "ticker": "TSLA", "section": "Item 1. Business"},
        {"source_number": 3, "ticker": "TSLA", "section": "Item 7. MD&A"},
    ]
    raw_answer = "Tesla revenue was $94.83B [1] and margins rose on lower costs [3] [99] [0]."

    cleaned, cited = verify_and_filter_citations(raw_answer, all_sources)

    assert "[99]" not in cleaned
    assert "[0]" not in cleaned
    assert "[1]" in cleaned
    assert "[3]" in cleaned
    assert [c["source_number"] for c in cited] == [1, 3]


def test_safe_calculate_allows_arithmetic_and_blocks_code_injection():
    assert round(safe_calculate("((94.83 - 97.69) / 97.69) * 100"), 2) == -2.93
    assert safe_calculate("abs(-12.5) + round(3.6)") == 16.5

    with pytest.raises((ValueError, SyntaxError)):
        safe_calculate("__import__('os').system('echo pwned')")
