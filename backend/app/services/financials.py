from dataclasses import dataclass
from datetime import date

from app.services.sec import sec_get_json

# Ordered US-GAAP XBRL tag fallbacks per metric (highest priority first).
REVENUE_TAGS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueGoodsNet",
    "RevenuesNetOfInterestExpense",
]

GROSS_PROFIT_TAGS = [
    "GrossProfit",
]

COST_OF_REVENUE_TAGS = [
    "CostOfGoodsAndServicesSold",
    "CostOfRevenue",
    "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization",
    "CostOfGoodsSold",
]

OPERATING_INCOME_TAGS = [
    "OperatingIncomeLoss",
]

NET_INCOME_TAGS = [
    "NetIncomeLoss",
    "ProfitLoss",
    "NetIncomeLossAvailableToCommonStockholdersBasic",
]


@dataclass
class MetricPoint:
    fiscal_year: int
    value: float
    start: str
    end: str
    filed: str
    form: str
    tag: str


@dataclass
class AnnualSummary:
    fiscal_year: int
    period_end: str
    revenue: float | None
    gross_profit: float | None
    gross_margin: float | None  # 0.0 to 1.0 (e.g., 0.180 = 18.0%)
    operating_income: float | None
    net_income: float | None


@dataclass
class CompanyFinancials:
    cik: str
    entity_name: str
    annual: list[AnnualSummary]  # Sorted oldest -> newest by period_end
    quarterly: list[dict]        # Recent 10-Q quarters


def _parse_iso(date_str: str | None) -> date | None:
    if not date_str or len(date_str) < 10:
        return None
    try:
        return date.fromisoformat(date_str[:10])
    except ValueError:
        return None


def infer_fiscal_year(end_d: date) -> int:
    """
    Derive the fiscal year label from a period's end date.
    A 52/53-week fiscal year ending in the first 7 days of January (e.g., JNJ's FY2022
    ending 2023-01-01) belongs to the prior calendar year so it never collides with FY2023
    ending 2023-12-31.
    """
    if end_d.month == 1 and end_d.day <= 7:
        return end_d.year - 1
    return end_d.year


def _extract_annual_series(us_gaap: dict, tags: list[str]) -> dict[str, MetricPoint]:
    """
    Extract one clean annual (10-K) value per full `period_end` date across ordered XBRL tags.

    Key XBRL rules handled here:
    1. Only keep true full-year durations (300-400 days) from 10-K / 10-K/A filings.
    2. Key by the full `end` ISO date (NOT calendar year alone!), so 52/53-week filers with
       two year-ends in one calendar year (e.g. JNJ: 2023-01-01 and 2023-12-31) never overwrite each other.
    3. Higher-priority tags take precedence; within the same tag, the newest `filed` date wins
       so restated comparative figures always match the latest 10-K.
    """
    by_end: dict[str, tuple[int, MetricPoint]] = {}  # end_iso -> (tag_priority, MetricPoint)

    for priority, tag in enumerate(tags):
        fact = us_gaap.get(tag)
        if not fact:
            continue
        usd_entries = fact.get("units", {}).get("USD", [])

        for entry in usd_entries:
            form = entry.get("form", "")
            if form not in ("10-K", "10-K/A"):
                continue

            start_d = _parse_iso(entry.get("start"))
            end_d = _parse_iso(entry.get("end"))
            val = entry.get("val")
            filed = entry.get("filed", "")
            if start_d is None or end_d is None or val is None:
                continue

            duration_days = (end_d - start_d).days
            if not (300 <= duration_days <= 400):
                continue

            end_iso = end_d.isoformat()
            point = MetricPoint(
                fiscal_year=infer_fiscal_year(end_d),
                value=float(val),
                start=start_d.isoformat(),
                end=end_iso,
                filed=filed,
                form=form,
                tag=tag,
            )

            existing = by_end.get(end_iso)
            if existing is None:
                by_end[end_iso] = (priority, point)
            else:
                prev_priority, prev_point = existing
                if priority < prev_priority or (
                    priority == prev_priority and point.filed > prev_point.filed
                ):
                    by_end[end_iso] = (priority, point)

    return {end_iso: pt for end_iso, (_, pt) in by_end.items()}


def _extract_quarterly_revenue(us_gaap: dict, tags: list[str], limit: int = 8) -> list[dict]:
    """Extract recent single-quarter (60-115 day) revenue figures from 10-Q filings."""
    by_end: dict[str, tuple[int, dict]] = {}

    for priority, tag in enumerate(tags):
        fact = us_gaap.get(tag)
        if not fact:
            continue
        for entry in fact.get("units", {}).get("USD", []):
            form = entry.get("form", "")
            if form not in ("10-Q", "10-Q/A"):
                continue
            start_d = _parse_iso(entry.get("start"))
            end_d = _parse_iso(entry.get("end"))
            val = entry.get("val")
            filed = entry.get("filed", "")
            if start_d is None or end_d is None or val is None:
                continue
            duration_days = (end_d - start_d).days
            if not (60 <= duration_days <= 115):
                continue

            end_iso = end_d.isoformat()
            rec = {
                "period_end": end_iso,
                "start": start_d.isoformat(),
                "revenue": float(val),
                "form": form,
                "filed": filed,
                "tag": tag,
            }
            existing = by_end.get(end_iso)
            if existing is None or priority < existing[0] or (
                priority == existing[0] and filed > existing[1]["filed"]
            ):
                by_end[end_iso] = (priority, rec)

    quarters = [rec for _, rec in by_end.values()]
    quarters.sort(key=lambda r: r["period_end"])
    return quarters[-limit:]


def parse_company_financials(cik: str, data: dict, years: int = 5) -> CompanyFinancials:
    """Pure parser (offline-testable) turning SEC companyfacts JSON into CompanyFinancials."""
    entity_name = data.get("entityName", "")
    us_gaap = data.get("facts", {}).get("us-gaap", {})

    rev_series = _extract_annual_series(us_gaap, REVENUE_TAGS)
    gp_series = _extract_annual_series(us_gaap, GROSS_PROFIT_TAGS)
    cost_series = _extract_annual_series(us_gaap, COST_OF_REVENUE_TAGS)
    op_series = _extract_annual_series(us_gaap, OPERATING_INCOME_TAGS)
    ni_series = _extract_annual_series(us_gaap, NET_INCOME_TAGS)

    all_ends = sorted(set(rev_series) | set(ni_series))
    recent_ends = all_ends[-years:]

    annual: list[AnnualSummary] = []
    for end_iso in recent_ends:
        rev_pt = rev_series.get(end_iso)
        gp_pt = gp_series.get(end_iso)
        cost_pt = cost_series.get(end_iso)
        op_pt = op_series.get(end_iso)
        ni_pt = ni_series.get(end_iso)

        rev_val = rev_pt.value if rev_pt else None
        gp_val = gp_pt.value if gp_pt else None
        if gp_val is None and rev_val is not None and cost_pt is not None:
            gp_val = rev_val - cost_pt.value

        gross_margin = (gp_val / rev_val) if (gp_val is not None and rev_val and rev_val > 0) else None
        ref_pt = rev_pt or ni_pt
        fy = ref_pt.fiscal_year if ref_pt else infer_fiscal_year(date.fromisoformat(end_iso))

        annual.append(
            AnnualSummary(
                fiscal_year=fy,
                period_end=end_iso,
                revenue=rev_val,
                gross_profit=gp_val,
                gross_margin=gross_margin,
                operating_income=op_pt.value if op_pt else None,
                net_income=ni_pt.value if ni_pt else None,
            )
        )

    quarterly = _extract_quarterly_revenue(us_gaap, REVENUE_TAGS)
    return CompanyFinancials(
        cik=cik,
        entity_name=entity_name,
        annual=annual,
        quarterly=quarterly,
    )


def fetch_company_financials(cik: str, years: int = 5) -> CompanyFinancials:
    """Fetch structured annual & quarterly XBRL financials from SEC EDGAR Company Facts API."""
    data = sec_get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json")
    return parse_company_financials(cik, data, years=years)


# --- Formatting Helpers (Pure Python — Zero LLM Math) ---
def format_currency(val: float | None) -> str:
    if val is None:
        return "Not reported"
    sign = "-" if val < 0 else ""
    abs_val = abs(val)
    if abs_val >= 1e9:
        return f"{sign}${abs_val / 1e9:,.2f}B"
    if abs_val >= 1e6:
        return f"{sign}${abs_val / 1e6:,.1f}M"
    return f"{sign}${abs_val:,.0f}"


def format_percent(val: float | None) -> str:
    if val is None:
        return "Not reported"
    return f"{val * 100:.1f}%"


def format_yoy_change(curr: float | None, prev: float | None) -> str | None:
    """Return '+15.1% on last year', or 'from -$4.75B last year' when prior period was negative."""
    if curr is None or prev is None or prev == 0:
        return None
    if prev < 0 or curr < 0:
        return f"from {format_currency(prev)} last year"
    pct = ((curr - prev) / abs(prev)) * 100
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.1f}% on last year"


def format_margin_delta(curr: float | None, prev: float | None) -> str | None:
    if curr is None or prev is None:
        return None
    pts = (curr - prev) * 100
    sign = "+" if pts >= 0 else ""
    return f"{sign}{pts:.1f} pts"
