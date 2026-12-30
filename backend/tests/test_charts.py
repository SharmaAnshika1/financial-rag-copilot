from app.services.charts import (
    build_echarts_option,
    chart_to_table_rows,
    extract_numbers_from_financials,
    validate_chart_spec,
)


def test_valid_bar_chart_uses_grey_earlier_blue_latest_and_starts_at_zero():
    allowed = [81.46, 96.77, 97.69, 94.83]
    spec = {
        "kind": "bar",
        "title": "Tesla annual revenue ($B)",
        "unit": "usd_billions",
        "labels": ["FY2023", "FY2024", "FY2025"],
        "series": [{"name": "Revenue", "values": [96.77, 97.69, 94.83]}],
    }
    ok, validated, reason = validate_chart_spec(spec, allowed)
    assert ok is True
    assert reason == "ok"
    assert validated is not None

    opt, zoom_note, alt_text = build_echarts_option(validated)
    assert opt["yAxis"]["min"] == 0
    assert zoom_note is None
    assert "Tesla annual revenue" in alt_text
    # Earlier bars grey, latest bar blue
    data_items = opt["series"][0]["data"]
    assert data_items[0]["itemStyle"]["color"] == "#94A3B8"
    assert data_items[1]["itemStyle"]["color"] == "#94A3B8"
    assert data_items[2]["itemStyle"]["color"] == "#1D4ED8"

    rows = chart_to_table_rows(validated)
    assert rows[-1]["Period"] == "FY2025"
    assert rows[-1]["Revenue"] == "$94.83B"


def test_valid_line_chart_zooms_with_note_and_preserves_missing_none():
    allowed = [18.2, 17.9, 18.0]
    spec = {
        "kind": "line",
        "title": "Gross margin (%)",
        "unit": "percent",
        "labels": ["FY2022", "FY2023", "FY2024", "FY2025"],
        "series": [{"name": "Gross margin", "values": [None, 18.2, 17.9, 18.0]}],
    }
    ok, validated, _ = validate_chart_spec(spec, allowed)
    assert ok is True
    assert validated is not None
    # Missing value must stay None, NEVER 0
    assert validated["series"][0]["values"][0] is None

    opt, zoom_note, _ = build_echarts_option(validated)
    assert opt["yAxis"].get("scale") is True
    assert opt["series"][0]["connectNulls"] is False
    assert zoom_note is not None and "does not start at zero" in zoom_note

    rows = chart_to_table_rows(validated)
    assert rows[0]["Gross margin"] == "Not reported"


def test_rejects_invented_number_not_in_tool_outputs():
    allowed = [96.77, 97.69, 94.83]
    spec = {
        "kind": "bar",
        "title": "Revenue ($B)",
        "unit": "usd_billions",
        "labels": ["FY2023", "FY2024", "FY2025"],
        "series": [{"name": "Revenue", "values": [96.77, 97.69, 145.00]}],
    }
    ok, validated, reason = validate_chart_spec(spec, allowed)
    assert ok is False
    assert validated is None
    assert "145.0" in reason


def test_rejects_uneven_series_lengths():
    allowed = [96.77, 97.69, 94.83]
    spec = {
        "kind": "bar",
        "title": "Revenue ($B)",
        "unit": "usd_billions",
        "labels": ["FY2023", "FY2024", "FY2025"],
        "series": [{"name": "Revenue", "values": [96.77, 97.69]}],
    }
    ok, validated, reason = validate_chart_spec(spec, allowed)
    assert ok is False
    assert validated is None
    assert "Lengths must match" in reason


def test_negative_values_like_rivian_preserve_sign_and_axis():
    payload = {
        "annual": [
            {"revenue_usd": 4_434_000_000, "net_income_usd": -5_432_000_000, "gross_margin_pct": -45.8},
            {"revenue_usd": 4_970_000_000, "net_income_usd": -4_746_000_000, "gross_margin_pct": -24.1},
        ]
    }
    allowed = extract_numbers_from_financials(payload)

    # Valid negative net income chart
    neg_spec = {
        "kind": "bar",
        "title": "Rivian net income ($B)",
        "unit": "usd_billions",
        "labels": ["FY2023", "FY2024"],
        "series": [{"name": "Net income", "values": [-5.43, -4.75]}],
    }
    ok, validated, _ = validate_chart_spec(neg_spec, allowed)
    assert ok is True
    assert validated is not None
    opt, _, _ = build_echarts_option(validated)
    # Negative bar chart must NOT clip bars at min=0
    assert "min" not in opt["yAxis"]
    rows = chart_to_table_rows(validated)
    assert rows[0]["Net income"] == "-$5.43B"

    # Flipping sign to positive +5.43 MUST be rejected
    flipped_spec = {
        "kind": "bar",
        "title": "Rivian net income ($B)",
        "unit": "usd_billions",
        "labels": ["FY2023", "FY2024"],
        "series": [{"name": "Net income", "values": [5.43, 4.75]}],
    }
    ok_flip, _, _ = validate_chart_spec(flipped_spec, allowed)
    assert ok_flip is False
