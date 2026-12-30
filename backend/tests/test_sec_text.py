from app.services.sec_text import extract_filing_sections, html_to_clean_lines


def test_preserves_short_financial_table_figures():
    html = """
    <html><body>
      <table>
        <tr><th>Metric</th><th>FY2025</th><th>FY2024</th></tr>
        <tr><td>Revenue</td><td>$94.83B</td><td>$97.69B</td></tr>
        <tr><td>Margin</td><td>18.0%</td><td>17.9%</td></tr>
      </table>
    </body></html>
    """
    lines = html_to_clean_lines(html)
    joined = "\n".join(lines)
    assert "Revenue | $94.83B | $97.69B" in joined
    assert "Margin | 18.0% | 17.9%" in joined


def test_recognizes_late_10k_sections_items_9b_through_15():
    body = "Detailed disclosure text explaining corporate governance and schedules. " * 8
    html = f"""
    <html><body>
      <p>Item 9B. Other Information</p>
      <p>{body}</p>
      <p>Item 10. Directors, Executive Officers and Corporate Governance</p>
      <p>{body}</p>
      <p>Item 15. Exhibits and Financial Statement Schedules</p>
      <p>{body}</p>
    </body></html>
    """
    sections = extract_filing_sections(html)
    names = [name for name, _ in sections]
    assert "Item 9B. Other Information" in names
    assert "Item 10. Directors, Executive Officers and Corporate Governance" in names
    assert "Item 15. Exhibits and Financial Statement Schedules" in names
