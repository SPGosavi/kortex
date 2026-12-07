"""Extract HTML tables from public web URLs into clean CSV bytes.

Uses ``scrapling`` when installed, and falls back to ``urllib`` + stdlib
``HTMLParser`` in slim environments (e.g., 512 MB containers) so zero browser
binaries are required.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

__all__ = ["ExtractedWebTable", "extract_html_table_from_url", "parse_html_tables"]

_MAX_BYTES = 8 * 1024 * 1024
_TIMEOUT_SEC = 15
_USER_AGENT = "KortexBot/1.0 (+https://kortex-omega.vercel.app)"


@dataclass(frozen=True)
class ExtractedWebTable:
    filename: str
    csv_bytes: bytes
    row_count: int
    column_count: int
    table_index: int
    tables_found: int
    extractor: str


class _TableParser(HTMLParser):
    """Lightweight stdlib HTML table extractor (no lxml/bs4 required)."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._table_depth = 0
        self._current_table: list[list[str]] = []
        self._in_row = False
        self._current_row: list[str] = []
        self._in_cell = False
        self._cell_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "table":
            self._table_depth += 1
            if self._table_depth == 1:
                self._current_table = []
        elif self._table_depth == 1 and t == "tr":
            self._in_row = True
            self._current_row = []
        elif self._table_depth == 1 and self._in_row and t in ("td", "th"):
            self._in_cell = True
            self._cell_parts = []

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self._in_cell:
            text = re.sub(r"\s+", " ", "".join(self._cell_parts)).strip()
            self._current_row.append(text)
            self._in_cell = False
        elif t == "tr" and self._in_row:
            if any(cell for cell in self._current_row):
                self._current_table.append(self._current_row)
            self._in_row = False
        elif t == "table" and self._table_depth > 0:
            if self._table_depth == 1 and len(self._current_table) >= 2:
                self.tables.append(self._current_table)
            self._table_depth -= 1


def _rows_to_dataframe(rows: list[list[str]]) -> pd.DataFrame | None:
    if len(rows) < 2:
        return None
    width = max(len(r) for r in rows)
    if width < 2:
        return None
    header = rows[0] + [f"col_{i}" for i in range(len(rows[0]), width)]
    seen: dict[str, int] = {}
    clean_cols: list[str] = []
    for idx, raw in enumerate(header):
        base = re.sub(r"\[\d+\]", "", raw).strip() or f"col_{idx}"
        count = seen.get(base, 0)
        seen[base] = count + 1
        clean_cols.append(base if count == 0 else f"{base}_{count + 1}")

    body: list[list[str]] = []
    for row in rows[1:]:
        padded = row + [""] * (width - len(row))
        body.append([re.sub(r"\[\d+\]", "", cell).strip() for cell in padded[:width]])
    df = pd.DataFrame(body, columns=clean_cols)
    df = df.replace("", pd.NA).dropna(how="all")
    return df if len(df) >= 2 else None


def parse_html_tables(html: str) -> list[pd.DataFrame]:
    """Parse HTML string into candidate DataFrames sorted largest-first."""
    parser = _TableParser()
    parser.feed(html)
    frames: list[pd.DataFrame] = []
    for tbl in parser.tables:
        df = _rows_to_dataframe(tbl)
        if df is not None:
            frames.append(df)
    frames.sort(key=lambda d: len(d) * len(d.columns), reverse=True)
    return frames


def _validate_public_url(url: str) -> urllib.parse.ParseResult:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("URL must start with http:// or https://")

    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or host.endswith(".local"):
        raise ValueError("Private or loopback URLs are not allowed")

    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve host '{host}'") from exc

    for info in infos:
        addr = info[4][0]
        ip = ipaddress.ip_address(addr.split("%")[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValueError("Private or internal IP targets are not allowed")

    return parsed


def _fetch_html(url: str) -> tuple[str, str]:
    try:
        from scrapling.fetchers import Fetcher  # type: ignore[import-not-found]

        page: Any = Fetcher.get(url, stealthy_headers=True, timeout=_TIMEOUT_SEC)
        html = getattr(page, "html_content", None) or getattr(page, "text", None) or str(page)
        if html:
            return html, "scrapling"
    except ImportError:
        logger.debug("scrapling not installed; falling back to urllib")
    except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
        logger.debug("scrapling fetch failed (%s); falling back to urllib", exc)

    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=_TIMEOUT_SEC) as resp:
        raw = resp.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ValueError("Page exceeds 8 MB limit")
        charset = resp.headers.get_content_charset() or "utf-8"
        return raw.decode(charset, errors="replace"), "urllib"


def _suggest_filename(parsed: urllib.parse.ParseResult) -> str:
    segment = parsed.path.rstrip("/").split("/")[-1] or parsed.hostname or "web-table"
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", segment).strip("_")[:48] or "web_table"
    return f"{slug}.csv"


def extract_html_table_from_url(url: str, *, table_index: int = 0) -> ExtractedWebTable:
    """Fetch a public web page and convert its largest (or chosen) HTML table to CSV."""
    parsed = _validate_public_url(url)
    html, extractor = _fetch_html(parsed.geturl())
    tables = parse_html_tables(html)
    if not tables:
        raise ValueError("No structured HTML tables with at least 2 rows and 2 columns were found")
    idx = max(0, min(table_index, len(tables) - 1))
    df = tables[idx]
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return ExtractedWebTable(
        filename=_suggest_filename(parsed),
        csv_bytes=csv_bytes,
        row_count=len(df),
        column_count=len(df.columns),
        table_index=idx,
        tables_found=len(tables),
        extractor=extractor,
    )
