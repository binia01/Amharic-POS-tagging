"""Small helpers for writing result tables as CSV and Markdown."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Union

import pandas as pd


def save_csv(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    """UTF-8 with a byte-order mark, so Excel shows Amharic correctly."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, encoding="utf-8-sig")


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    """Read a CSV written by save_csv.

    Also accepts a file that an editor has re-aligned (cells padded with spaces,
    e.g. Rainbow CSV's "Align" in VS Code). Without this, "count" would be read
    as " count" and the numbers as text.
    """
    df = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False,
                     na_values=["", "nan", "NaN"], skipinitialspace=True, **kwargs)
    return _strip_padding(df)


def _is_text(dtype) -> bool:
    """Text columns are "object" in pandas 2 and a string dtype in pandas 3."""
    return dtype == object or isinstance(dtype, pd.StringDtype)


def _strip_padding(df: pd.DataFrame) -> pd.DataFrame:
    """Remove spaces around headers and cells; padded numbers become numbers again."""
    names = []
    for i, c in enumerate(df.columns):
        c = c.strip() if isinstance(c, str) else c
        names.append(f"Unnamed: {i}" if c == "" else c)
    df.columns = names
    if isinstance(df.index.name, str):
        df.index.name = df.index.name.strip() or None
    if _is_text(df.index.dtype):
        df.index = df.index.map(lambda v: v.strip() if isinstance(v, str) else v)
    for col in df.columns:
        values = df[col]
        if not _is_text(values.dtype):
            continue
        if not values.map(lambda v: isinstance(v, str) and v != v.strip()).any():
            continue
        values = values.map(lambda v: v.strip() if isinstance(v, str) else v)
        values = values.mask(values.isin(["", "nan", "NaN"]))
        numeric = pd.to_numeric(values, errors="coerce")
        df[col] = numeric if numeric.notna().sum() == values.notna().sum() else values
    return df


def _cell(v, floatfmt: str) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isnan(v):
            return "n/a"
        return format(v, floatfmt)
    return str(v).replace("|", "\\|").replace("\n", " ")


def md_table(df: pd.DataFrame, floatfmt: str = ".4f", index: bool = False) -> str:
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(_cell(v, floatfmt) for v in row) + " |")
    return "\n".join(lines)


def pct(x: float) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.2f}%"


def write_md(path: Path, parts: Union[str, Iterable[str]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = parts if isinstance(parts, str) else "\n".join(parts)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
