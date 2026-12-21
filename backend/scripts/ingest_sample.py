from app.database import SessionLocal
from app.services.ingestion import ingest_document
SAMPLE_FILINGS = [
    {
        "ticker": "NVDA",
        "company_name": "NVIDIA Corporation",
        "filing_type": "10-K",
        "fiscal_year": 2025,
        "source_filename": "nvda_10k_fy2025_excerpt.txt",
        "sections": [
            (
                "Item 7 - Revenue & Data Center Performance",
                (
                    "For fiscal year 2025 ended January 26, 2025, NVIDIA reported total revenue of "
                    "$130.5 billion, up 114% from $60.9 billion in fiscal year 2024. Data Center "
                    "revenue reached a record $115.2 billion, growing 142% year-over-year, driven "
                    "by strong demand for Hopper and Blackwell GPU architectures used in large "
                    "language model training and inference. Gaming revenue was $11.4 billion, up 9% "
                    "year-over-year. GAAP gross margin for fiscal year 2025 was 75.0%, compared to "
                    "72.7% in fiscal year 2024, reflecting higher Data Center mix."
                ),
            ),
            (
                "Item 1A - Risk Factors",
                (
                    "Our supply chain relies heavily on third-party foundries, primarily TSMC, for "
                    "advanced wafer fabrication and CoWoS packaging capacity. Geopolitical tensions "
                    "or export control restrictions—particularly U.S. export licensing rules limiting "
                    "sales of high-performance GPUs to China—could materially reduce our addressable "
                    "market. Additionally, a significant portion of our Data Center revenue is "
                    "concentrated among a small number of hyperscale cloud service providers."
                ),
            ),
        ],
    },
    {
        "ticker": "AAPL",
        "company_name": "Apple Inc.",
        "filing_type": "10-K",
        "fiscal_year": 2024,
        "source_filename": "aapl_10k_fy2024_excerpt.txt",
        "sections": [
            (
                "Item 7 - Net Sales & Services Margin",
                (
                    "For fiscal year 2024 ended September 28, 2024, Apple reported total net sales "
                    "of $391.0 billion, up 2% from $383.3 billion in fiscal year 2023. Products "
                    "net sales were $294.9 billion (led by iPhone at $201.2 billion), while "
                    "Services net sales grew 13% year-over-year to a record $96.2 billion. "
                    "Company-wide gross margin expanded to 46.2%, supported by a high Services "
                    "gross margin of 73.9% compared to Products gross margin of 37.2%."
                ),
            ),
            (
                "Item 1A - Risk Factors",
                (
                    "Apple faces intense global competition across smartphones, personal computers, "
                    "and digital services, as well as ongoing regulatory scrutiny including the "
                    "European Union Digital Markets Act (DMA) and U.S. Department of Justice "
                    "antitrust litigation targeting App Store policies and ecosystem integration. "
                    "Substantially all final assembly is performed by manufacturing partners in "
                    "Asia, exposing operations to tariff and supply chain disruptions."
                ),
            ),
        ],
    },
]
def main():
    db = SessionLocal()
    try:
        for filing in SAMPLE_FILINGS:
            ingest_document(db, **filing)
    finally:
        db.close()
if __name__ == "__main__":
    main()