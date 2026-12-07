"""Tests for HTML table URL import and SSRF guards."""

from __future__ import annotations

import pytest

from core.web_import import extract_html_table_from_url, parse_html_tables


def test_parse_html_tables_picks_largest_and_cleans_citations():
    html = """
    <html><body>
      <table>
        <tr><th>Note</th><th>Val</th></tr>
        <tr><td>small1</td><td>1</td></tr>
        <tr><td>small2</td><td>2</td></tr>
      </table>
      <table>
        <tr><th>Country[1]</th><th>GDP</th><th>Pop[2]</th></tr>
        <tr><td>Alpha</td><td>100</td><td>10</td></tr>
        <tr><td>Beta</td><td>200</td><td>20</td></tr>
        <tr><td>Gamma</td><td>300</td><td>30</td></tr>
      </table>
    </body></html>
    """
    tables = parse_html_tables(html)
    assert len(tables) == 2
    top = tables[0]
    assert list(top.columns) == ["Country", "GDP", "Pop"]
    assert len(top) == 3
    assert top.iloc[0]["Country"] == "Alpha"


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.com/data.csv",
        "http://localhost:8000/health",
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal",
    ],
)
def test_extract_html_table_rejects_unsafe_urls(bad_url: str):
    with pytest.raises(ValueError):
        extract_html_table_from_url(bad_url)
