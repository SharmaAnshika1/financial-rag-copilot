import re
import time
from pathlib import Path 
import httpx
from bs4 import BeautifulSoup
from app.database import SessionLocal
from app.services.ingestion import ingest_document
SEC_HEADERS = {
    "User-Agent": "FinancialRAGCopilot/1.0 (sharmaanshika8824@gmail.com)",
    "Accept-Encoding": "gzip, deflate",
}
COMPANIES = [
    {"ticker": "AAPL", "company_name": "Apple Inc.", "cik": "0000320193"},
    {"ticker": "NVDA", "company_name": "NVIDIA Corporation", "cik": "0001045810"},
    {"ticker": "MSFT", "company_name": "Microsoft Corporation", "cik": "0000789019"}
]
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "filings"
DATA_DIR.mkdir(parents=True, exist_ok=True)
def fetch_latest_10k_metadata(client: httpx.Client, cik: str) -> dict:
    """Query SEC EDGAR submissions API and find the most recent 10-K filing."""
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    resp = client.get(url)
    resp.raise_for_status()
    recent = resp.json()["filings"]["recent"]
    for i, form in enumerate(recent["form"]):
        if form == "10-K":
            accession = recent["accessionNumber"][i]
            primary_doc = recent["primaryDocument"][i]
            report_date = recent["reportDate"][i]
            fiscal_year = int(report_date[:4])  if report_date else 2024
            return {
                "accession_no_hyphens": accession.replace("-", ""),
                "primary_doc": primary_doc,
                "fiscal_year": fiscal_year,
                "filing_date": recent["filingDate"][i],
            }
    raise ValueError(f"No 10-k filing found for CIK {cik}")
def html_to_clean_text(html: str, max_chars: int = 160_000) -> str:
    """Strip scripts/styles/tags from SEC HTML and normalize whitespace."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "ix:header", "ix:hidden"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    clean_lines = [line for line in lines if len(line) >= 25]
    cleaned = "\n".join(clean_lines)
    return cleaned[:max_chars]
def main():
    db = SessionLocal()
    try:
        with httpx.Client(headers=SEC_HEADERS, timeout=30.0, follow_redirects=True) as client:
            for company in COMPANIES:
                ticker = company["ticker"]
                cik = company["cik"]
                print(f"\nFetching latest 10-K for {ticker} ({company['company_name']})...")
                meta = fetch_latest_10k_metadata(client, cik)
                time.sleep(0.25)
                doc_url = (
                    f"https://www.sec.gov/Archives/edgar/data/"
                    f"{int(cik)}/{meta['accession_no_hyphens']}/{meta['primary_doc']}"
                )
                print(f"Downloading: {doc_url}")
                doc_resp = client.get(doc_url)
                doc_resp.raise_for_status()
                clean_text = html_to_clean_text(doc_resp.text)
                filename = f"{ticker.lower()}_10k_fy{meta['fiscal_year']}_edgar.txt"
                local_path = DATA_DIR / filename
                local_path.write_text(clean_text, encoding="utf-8")
                print(f"Saved cleaned text ({len(clean_text):,} chars) -> {local_path.name}")

                ingest_document(
                    db,
                    ticker=ticker,
                    company_name=company["company_name"],
                    filing_type="10-K",
                    fiscal_year=meta["fiscal_year"],
                    source_filename=filename,
                    sections=[("Full 10-K Filing (SEC EDGAR)", clean_text)],
                )
                time.sleep(0.25)
    finally:
        db.close()
if __name__ == "__main__":
    main()