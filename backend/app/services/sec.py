import os
import threading
import time
from dataclasses import dataclass

import httpx

SEC_CONTACT_EMAIL = os.getenv("SEC_CONTACT_EMAIL", "contact@filings-copilot.example").strip()

SEC_HEADERS = {
    "User-Agent": f"FilingsCopilot/1.0 ({SEC_CONTACT_EMAIL})",
    "Accept-Encoding": "gzip, deflate",
}

_sec_lock = threading.Lock()
_last_sec_call = 0.0


def _wait_for_sec_rate_limit() -> None:
    """Thread-safe SEC EDGAR rate limiter: enforces >=0.12s spacing (<10 req/s)."""
    global _last_sec_call
    with _sec_lock:
        elapsed = time.monotonic() - _last_sec_call
        if elapsed < 0.12:
            time.sleep(0.12 - elapsed)
        _last_sec_call = time.monotonic()


def sec_get_json(url: str, timeout: float = 20.0) -> dict:
    """Polite, thread-safe SEC EDGAR JSON GET helper."""
    _wait_for_sec_rate_limit()
    with httpx.Client(headers=SEC_HEADERS, timeout=timeout, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return resp.json()


def sec_get_text(url: str, timeout: float = 45.0) -> str:
    """Polite, thread-safe SEC EDGAR text/HTML GET helper (reuses the same rate-limit lock)."""
    _wait_for_sec_rate_limit()
    with httpx.Client(headers=SEC_HEADERS, timeout=timeout, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return resp.text


@dataclass
class CompanyRecord:
    cik: str       # 10-digit zero-padded CIK, e.g. "0001318605"
    ticker: str    # e.g. "TSLA"
    name: str      # e.g. "Tesla, Inc."


@dataclass
class CompanyProfile:
    cik: str
    ticker: str
    name: str
    status: str                  # "ok" | "foreign_20f" | "no_10k"
    status_message: str
    latest_10k: dict | None      # {"filing_date", "report_date", "fiscal_year", "url", ...}
    latest_10q: dict | None


def fetch_company_directory() -> list[CompanyRecord]:
    """Download SEC EDGAR's official ticker-to-CIK directory (~10,000+ issuers)."""
    data = sec_get_json("https://www.sec.gov/files/company_tickers.json")
    records: list[CompanyRecord] = []
    for item in data.values():
        records.append(
            CompanyRecord(
                cik=str(item["cik_str"]).zfill(10),
                ticker=str(item["ticker"]).upper(),
                name=str(item["title"]).strip(),
            )
        )
    return records


def search_companies(
    query: str,
    directory: list[CompanyRecord],
    limit: int = 8,
) -> list[CompanyRecord]:
    """Rank matches: exact ticker first, then ticker prefix, then company name match."""
    q = query.strip().lower()
    if not q:
        return []

    exact, prefix, name_match = [], [], []
    for rec in directory:
        t = rec.ticker.lower()
        n = rec.name.lower()
        if t == q:
            exact.append(rec)
        elif t.startswith(q):
            prefix.append(rec)
        elif q in n:
            name_match.append(rec)

    return (exact + prefix + name_match)[:limit]


def _build_filing_info(cik: str, recent: dict, idx: int) -> dict:
    accession = recent["accessionNumber"][idx]
    acc_no_hyphens = accession.replace("-", "")
    primary_doc = recent["primaryDocument"][idx]
    report_date = recent["reportDate"][idx] or ""
    filing_date = recent["filingDate"][idx] or ""
    fiscal_year = int(report_date[:4]) if len(report_date) >= 4 else None
    url = (
        f"https://www.sec.gov/Archives/edgar/data/"
        f"{int(cik)}/{acc_no_hyphens}/{primary_doc}"
    )
    return {
        "form": recent["form"][idx],
        "accession_number": accession,
        "primary_document": primary_doc,
        "filing_date": filing_date,
        "report_date": report_date,
        "fiscal_year": fiscal_year,
        "url": url,
    }


def fetch_company_profile(cik: str, ticker: str, name: str) -> CompanyProfile:
    """Fetch SEC submissions for a CIK, validate 10-K/10-Q eligibility, and build Latest 10-K link."""
    data = sec_get_json(f"https://data.sec.gov/submissions/CIK{cik}.json")
    official_name = data.get("name") or name
    recent = data.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])

    latest_10k = None
    latest_10q = None
    has_20f = False

    for i, form in enumerate(forms):
        if form == "10-K" and latest_10k is None:
            latest_10k = _build_filing_info(cik, recent, i)
        elif form == "10-Q" and latest_10q is None:
            latest_10q = _build_filing_info(cik, recent, i)
        elif form == "20-F":
            has_20f = True

    if latest_10k is not None:
        return CompanyProfile(
            cik=cik,
            ticker=ticker,
            name=official_name,
            status="ok",
            status_message="",
            latest_10k=latest_10k,
            latest_10q=latest_10q,
        )

    if has_20f:
        return CompanyProfile(
            cik=cik,
            ticker=ticker,
            name=official_name,
            status="foreign_20f",
            status_message=(
                f"{official_name}: This company files a 20-F, the form for foreign companies. "
                "Version 1 covers US 10-K and 10-Q filers only."
            ),
            latest_10k=None,
            latest_10q=None,
        )

    return CompanyProfile(
        cik=cik,
        ticker=ticker,
        name=official_name,
        status="no_10k",
        status_message=(
            f"{official_name}: This entity does not file a 10-K (it may be an ETF or fund). "
            "The app covers companies that file 10-K and 10-Q reports."
        ),
        latest_10k=None,
        latest_10q=None,
    )
