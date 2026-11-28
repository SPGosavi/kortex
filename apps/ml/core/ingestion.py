"""Ingestion adapters for CSV and Excel with encoding & delimiter sniffing."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pandas as pd

_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
_DELIMITERS = (",", ";", "\t", "|")


def _decode_bytes(data: bytes) -> tuple[str, str]:
    for enc in _ENCODINGS:
        try:
            return data.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace"), "latin-1"


def _sniff_delimiter(sample_text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(sample_text[:4096], delimiters="".join(_DELIMITERS))
        return dialect.delimiter
    except csv.Error:
        return ","


def load_csv_bytes(data: bytes) -> pd.DataFrame:
    """Load CSV bytes with automatic encoding and delimiter detection."""
    text, encoding = _decode_bytes(data)
    delimiter = _sniff_delimiter(text)
    return pd.read_csv(io.BytesIO(data), encoding=encoding, sep=delimiter)


def list_excel_sheets(data: bytes) -> list[str]:
    """Return sheet names in an Excel workbook."""
    with pd.ExcelFile(io.BytesIO(data)) as xf:
        return [str(s) for s in xf.sheet_names]


def load_excel_bytes(data: bytes, sheet_name: str | int = 0) -> pd.DataFrame:
    """Load a specific sheet from Excel bytes."""
    return pd.read_excel(io.BytesIO(data), sheet_name=sheet_name)


def load_tabular_file(path: Path | str, sheet_name: str | None = None) -> pd.DataFrame:
    """Load a CSV or Excel file from disk."""
    p = Path(path)
    raw = p.read_bytes()
    suffix = p.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return load_excel_bytes(raw, sheet_name=sheet_name if sheet_name is not None else 0)
    return load_csv_bytes(raw)
