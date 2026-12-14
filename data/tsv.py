"""
Plain tab-separated files without CSV quoting.

Tokens can be a bare double quote ("), which CSV writers would wrap in more
quotes. Tokens never contain tabs or newlines, so a plain split on tabs is
both simpler and lossless. Files are UTF-8; a byte-order mark (added by some
spreadsheet programs) and UTF-16 files saved by Excel are accepted on reading,
and spaces around cell values (added by editors that align columns) are removed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence


def write_tsv(path: Path, header: Sequence[str], rows: Iterable[Sequence]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\t".join(header) + "\n")
        for row in rows:
            fh.write("\t".join("" if v is None else str(v) for v in row) + "\n")


def _read_text(path: Path) -> str:
    data = Path(path).read_bytes()
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16")
    return data.decode("utf-8-sig")


def _unquote(field: str) -> str:
    if len(field) >= 2 and field[0] == field[-1] == '"':
        return field[1:-1].replace('""', '"')
    return field


def read_tsv(path: Path, *, expected_header: Sequence[str] = ()) -> List[Dict[str, str]]:
    lines = [ln for ln in _read_text(path).splitlines() if ln.strip()]
    if not lines:
        if expected_header:
            raise ValueError(f"{path}: empty file")
        return []
    header = [h.strip() for h in lines[0].split("\t")]
    if expected_header and header != list(expected_header):
        raise ValueError(f"{path}: expected columns {', '.join(expected_header)}")
    rows = []
    for line_number, ln in enumerate(lines[1:], 2):
        # Strip padding that editors add to line up columns; tokens never contain spaces.
        cells = [_unquote(c.strip()) for c in ln.split("\t")]
        if expected_header and len(cells) > len(header):
            raise ValueError(f"{path}: extra columns on row {line_number}")
        cells += [""] * (len(header) - len(cells))
        rows.append(dict(zip(header, cells)))
    return rows
