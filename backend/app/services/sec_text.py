import re

from bs4 import BeautifulSoup

from app.services.sec import sec_get_text

# Complete Form 10-K canonical section labels (Items 1 through 15)
ITEM_LABELS: dict[str, str] = {
    "1": "Item 1. Business",
    "1A": "Item 1A. Risk Factors",
    "1B": "Item 1B. Unresolved Staff Comments",
    "1C": "Item 1C. Cybersecurity",
    "2": "Item 2. Properties",
    "3": "Item 3. Legal Proceedings",
    "4": "Item 4. Mine Safety Disclosures",
    "5": "Item 5. Market for Common Equity",
    "6": "Item 6. Reserved",
    "7": "Item 7. Management's Discussion and Analysis (MD&A)",
    "7A": "Item 7A. Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Item 8. Financial Statements and Supplementary Data",
    "9": "Item 9. Changes in and Disagreements With Accountants",
    "9A": "Item 9A. Controls and Procedures",
    "9B": "Item 9B. Other Information",
    "9C": "Item 9C. Disclosure Regarding Foreign Jurisdictions That Prevent Inspections",
    "10": "Item 10. Directors, Executive Officers and Corporate Governance",
    "11": "Item 11. Executive Compensation",
    "12": "Item 12. Security Ownership of Certain Beneficial Owners and Management",
    "13": "Item 13. Certain Relationships and Related Transactions",
    "14": "Item 14. Principal Accountant Fees and Services",
    "15": "Item 15. Exhibits and Financial Statement Schedules",
}

# Matches standalone heading lines from Item 1 through Item 15 (including 1A-1C, 7A, 9A-9C)
_ITEM_HEADING_RE = re.compile(
    r"^(?:part\s+[ivx]+\s*[—\-–:]\s*)?item\s+(1[0-5]|1[abc]?|7a?|9[abc]?|[2-68])\b[\.\:\-\s]*(.*)$",
    re.IGNORECASE,
)


def fetch_filing_html(url: str) -> str:
    """Download the raw SEC filing HTML using the shared thread-safe SEC rate limiter."""
    return sec_get_text(url, timeout=45.0)


def html_to_clean_lines(html: str) -> list[str]:
    """
    Convert SEC 10-K/10-Q HTML into clean readable lines while PRESERVING financial tables
    and short numeric figures.
    """
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript", "ix:header", "ix:hidden"]):
        tag.decompose()

    for table in soup.find_all("table"):
        row_lines: list[str] = []
        for tr in table.find_all("tr"):
            cells = [
                re.sub(r"\s+", " ", td.get_text(" ", strip=True)).strip()
                for td in tr.find_all(["th", "td"])
            ]
            cells = [c for c in cells if c and c != "$"]
            if cells:
                row_lines.append(" | ".join(cells))
        table.replace_with("\n" + "\n".join(row_lines) + "\n")

    raw_text = soup.get_text(separator="\n")
    lines: list[str] = []
    for raw in raw_text.splitlines():
        cleaned = re.sub(r"\s+", " ", raw).strip()
        if len(cleaned) >= 2 and not re.fullmatch(r"[\-\—\_\=\.\,\|\s]+", cleaned):
            lines.append(cleaned)
    return lines


def extract_filing_sections(html: str) -> list[tuple[str, str]]:
    """
    Parse the FULL filing into real (section_name, section_text) tuples across Items 1-15,
    skipping Table of Contents stubs.
    """
    lines = html_to_clean_lines(html)
    if not lines:
        return []

    headings: list[tuple[int, str]] = []
    for idx, line in enumerate(lines):
        if len(line) > 140:
            continue
        match = _ITEM_HEADING_RE.match(line)
        if not match:
            continue
        if "|" in line and re.search(r"\|\s*\d+\s*$", line):
            continue
        item_key = match.group(1).upper()
        section_name = ITEM_LABELS.get(item_key, f"Item {item_key}")
        headings.append((idx, section_name))

    if not headings:
        return [("Filing Full Text", "\n".join(lines))]

    raw_sections: list[tuple[str, str]] = []

    if headings[0][0] > 0:
        preamble = "\n".join(lines[: headings[0][0]]).strip()
        if len(preamble) >= 200:
            raw_sections.append(("Filing Overview", preamble))

    for pos, (start_idx, sec_name) in enumerate(headings):
        end_idx = headings[pos + 1][0] if pos + 1 < len(headings) else len(lines)
        body = "\n".join(lines[start_idx:end_idx]).strip()
        if len(body) >= 250:
            raw_sections.append((sec_name, body))

    if not raw_sections:
        return [("Filing Full Text", "\n".join(lines))]

    merged: list[tuple[str, str]] = []
    for sec_name, body in raw_sections:
        if merged and merged[-1][0] == sec_name:
            merged[-1] = (sec_name, merged[-1][1] + "\n" + body)
        else:
            merged.append((sec_name, body))

    return merged
