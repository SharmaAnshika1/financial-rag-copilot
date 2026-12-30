from datetime import date

from app.services.financials import (
    format_currency,
    format_percent,
    infer_fiscal_year,
    parse_company_financials,
)


def test_infer_fiscal_year_handles_early_january_52_week_calendar():
    # J&J FY2022 ended Jan 1, 2023 -> belongs to FY2022
    assert infer_fiscal_year(date(2023, 1, 1)) == 2022
    assert infer_fiscal_year(date(2023, 1, 7)) == 2022
    # Normal late-January (NVDA) and December (TSLA / JNJ FY2023)
    assert infer_fiscal_year(date(2026, 1, 25)) == 2026
    assert infer_fiscal_year(date(2023, 12, 31)) == 2023


def test_jnj_two_fiscal_year_ends_in_same_calendar_year_do_not_overwrite():
    mock_jnj_facts = {
        "entityName": "JOHNSON & JOHNSON",
        "facts": {
            "us-gaap": {
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-03",
                                "end": "2023-01-01",
                                "val": 79990000000,
                                "form": "10-K",
                                "filed": "2024-02-16",
                            },
                            {
                                "start": "2023-01-02",
                                "end": "2023-12-31",
                                "val": 85159000000,
                                "form": "10-K",
                                "filed": "2024-02-16",
                            },
                        ]
                    }
                },
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {
                                "start": "2022-01-03",
                                "end": "2023-01-01",
                                "val": 17941000000,
                                "form": "10-K",
                                "filed": "2024-02-16",
                            },
                            {
                                "start": "2023-01-02",
                                "end": "2023-12-31",
                                "val": 35153000000,
                                "form": "10-K",
                                "filed": "2024-02-16",
                            },
                        ]
                    }
                },
            }
        },
    }

    fin = parse_company_financials("0000200406", mock_jnj_facts)
    assert len(fin.annual) == 2
    assert fin.annual[0].fiscal_year == 2022
    assert fin.annual[0].period_end == "2023-01-01"
    assert fin.annual[0].revenue == 79990000000
    assert fin.annual[1].fiscal_year == 2023
    assert fin.annual[1].period_end == "2023-12-31"
    assert fin.annual[1].revenue == 85159000000


def test_gross_profit_fallback_and_not_reported_for_banks():
    mock_bank = {
        "entityName": "JPMORGAN CHASE & CO",
        "facts": {
            "us-gaap": {
                "RevenuesNetOfInterestExpense": {
                    "units": {
                        "USD": [
                            {
                                "start": "2024-01-01",
                                "end": "2024-12-31",
                                "val": 177556000000,
                                "form": "10-K",
                                "filed": "2025-02-14",
                            }
                        ]
                    }
                }
            }
        },
    }
    fin = parse_company_financials("0000019617", mock_bank)
    assert len(fin.annual) == 1
    assert fin.annual[0].gross_margin is None
    assert format_percent(fin.annual[0].gross_margin) == "Not reported"
    assert format_currency(fin.annual[0].revenue) == "$177.56B"
