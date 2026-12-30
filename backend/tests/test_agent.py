import json
import pytest

from app.services.agent import (
    ToolExecutor,
    _format_history_content,
    _gemini_tool_declarations,
    safe_calculate,
    short_company_name,
    verify_and_filter_citations,
)
from app.services.personal_index import PersonalIndex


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


def test_short_company_name_and_history_chart_notes():
    assert short_company_name("Tesla, Inc.") == "Tesla"
    assert short_company_name("Rivian Automotive, Inc. / DE") == "Rivian Automotive"
    assert short_company_name("Johnson & Johnson") == "Johnson & Johnson"

    msg = {
        "role": "assistant",
        "content": "Here is Tesla's revenue.",
        "charts": [{"title": "Tesla revenue ($B)", "labels": ["FY2023", "FY2024", "FY2025"]}],
    }
    formatted = _format_history_content(msg)
    assert "Tesla revenue ($B)" in formatted
    assert "FY2025" in formatted


def test_gemini_tool_declarations_include_make_chart():
    decls = _gemini_tool_declarations()
    names = [d.name for d in decls]
    assert names == ["get_financials", "calculate", "search_filing", "make_chart"]


def test_tool_executor_make_chart_records_plain_step_and_blocks_fake_numbers():
    ex = ToolExecutor(
        directory=[],
        index=PersonalIndex(),
        embedder=None,  # Not needed for calculate / make_chart
        default_company={"cik": "0001318605", "ticker": "TSLA", "name": "Tesla, Inc."},
    )
    ex.allowed_numbers.extend([96.77, 97.69, 94.83])

    ok_out = json.loads(
        ex.execute(
            "make_chart",
            {
                "kind": "bar",
                "title": "Tesla revenue ($B)",
                "unit": "usd_billions",
                "labels": ["FY2023", "FY2024", "FY2025"],
                "series": [{"name": "Revenue", "values": [96.77, 97.69, 94.83]}],
            },
        )
    )
    assert ok_out["ok"] is True
    assert len(ex.charts) == 1
    assert ex.steps[-1]["tool"] == "make_chart"
    assert ex.steps[-1]["label"] == "Drew a chart"

    bad_out = json.loads(
        ex.execute(
            "make_chart",
            {
                "kind": "bar",
                "title": "Fake revenue ($B)",
                "unit": "usd_billions",
                "labels": ["FY2023", "FY2024"],
                "series": [{"name": "Revenue", "values": [96.77, 500.0]}],
            },
        )
    )
    assert bad_out["ok"] is False
    assert len(ex.charts) == 1
