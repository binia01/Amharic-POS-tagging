"""Shared look and helpers for the Streamlit dashboard."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Iterable, Optional, Sequence

import pandas as pd
import streamlit as st

import config as C
from data.wic import TAG_DESCRIPTIONS
from pipeline.report import read_csv

# Tag families -> colours (background, text)
FAMILY = {
    "noun": ("#dcefe6", "#1f5a46"), "verb": ("#dde7f7", "#1e3f78"), "adj": ("#fbe7d3", "#8a4b12"),
    "pron": ("#ece1f5", "#5b2f80"), "num": ("#d8f0f1", "#1b5f63"), "adv": ("#f8dfe8", "#86304f"),
    "func": ("#e6e8ec", "#39414d"), "punc": ("#f1f1f1", "#6b6b6b"), "other": ("#fde2e1", "#8f2b25"),
}


def family(tag: str) -> str:
    if tag in ("N", "NP", "NC", "NPC"):
        return "noun"
    if tag in ("V", "VP", "VC", "VPC", "VREL", "VN", "AUX"):
        return "verb"
    if tag.startswith("ADJ"):
        return "adj"
    if tag.startswith("PRON"):
        return "pron"
    if tag.startswith("NUM"):
        return "num"
    if tag == "ADV":
        return "adv"
    if tag in ("PREP", "PREPC", "CONJ"):
        return "func"
    if tag == "PUNC":
        return "punc"
    return "other"


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Ethiopic:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, .stDataFrame, input, textarea {
  font-family: 'Inter', 'Noto Sans Ethiopic', 'Nyala', 'Ebrima', sans-serif;
}
.block-container { padding-top: 2rem; max-width: 1250px; }
section[data-testid="stSidebar"] { background: #f4f7f5; border-right: 1px solid #e3e9e5; }
.hero { padding: 1.4rem 1.6rem; border-radius: 16px; color: #fff;
  background: linear-gradient(120deg, #1f5a46 0%, #2f6f5e 55%, #c9a227 140%); margin-bottom: 1.2rem; }
.hero h1 { font-size: 1.75rem; margin: 0 0 .25rem 0; color: #fff; }
.hero p { margin: 0; opacity: .92; font-size: .98rem; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: .8rem; margin: .4rem 0 1.2rem; }
.card { background: #fff; border: 1px solid #e5ebe7; border-radius: 14px; padding: .85rem 1rem;
  box-shadow: 0 1px 2px rgba(16, 40, 30, .04); }
.card .label { font-size: .78rem; color: #5f6b66; text-transform: uppercase; letter-spacing: .04em; }
.card .value { font-size: 1.55rem; font-weight: 700; color: #17392e; margin-top: .15rem; }
.card .sub { font-size: .8rem; color: #7a8681; margin-top: .1rem; }
.tokens { display: flex; flex-wrap: wrap; gap: .45rem; margin: .6rem 0 1rem; }
.tok { display: inline-flex; flex-direction: column; align-items: center; padding: .45rem .65rem .35rem;
  border-radius: 10px; border: 1px solid rgba(0,0,0,.06); min-width: 3rem; }
.tok .w { font-family: 'Noto Sans Ethiopic', 'Nyala', 'Ebrima', sans-serif; font-size: 1.12rem; line-height: 1.3; }
.tok .t { font-size: .7rem; font-weight: 700; letter-spacing: .05em; margin-top: .1rem; }
.tok.unk { border: 2px dashed #b3261e; }
.legend { display: flex; flex-wrap: wrap; gap: .35rem; }
.pill { font-size: .72rem; font-weight: 600; padding: .15rem .5rem; border-radius: 999px; }
.note { background: #f7f9f8; border-left: 4px solid #2f6f5e; padding: .7rem .9rem; border-radius: 8px;
  color: #33413b; font-size: .92rem; margin: .4rem 0 1rem; }
h2, h3 { color: #17392e; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
                unsafe_allow_html=True)


def cards(items: Iterable[Sequence]) -> None:
    """items: (label, value, sub) tuples."""
    parts = []
    for item in items:
        label, value, sub = (list(item) + [""])[:3]
        parts.append(f'<div class="card"><div class="label">{html.escape(str(label))}</div>'
                     f'<div class="value">{html.escape(str(value))}</div>'
                     f'<div class="sub">{html.escape(str(sub))}</div></div>')
    st.markdown('<div class="cards">' + "".join(parts) + "</div>", unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def token_chips(words: Sequence[str], tags: Sequence[str], unknown: Optional[Sequence[bool]] = None) -> None:
    unknown = unknown or [False] * len(words)
    parts = []
    for w, t, u in zip(words, tags, unknown):
        bg, fg = FAMILY[family(t)]
        title = html.escape(f"{t}: {TAG_DESCRIPTIONS.get(t, '')}" + (" (unknown word → <UNK>)" if u else ""))
        parts.append(f'<span class="tok{" unk" if u else ""}" style="background:{bg};color:{fg}" title="{title}">'
                     f'<span class="w">{html.escape(w)}</span><span class="t">{html.escape(t)}</span></span>')
    st.markdown('<div class="tokens">' + "".join(parts) + "</div>", unsafe_allow_html=True)


def tag_legend() -> None:
    parts = []
    for t, d in TAG_DESCRIPTIONS.items():
        bg, fg = FAMILY[family(t)]
        parts.append(f'<span class="pill" style="background:{bg};color:{fg}" title="{html.escape(d)}">{t}</span>')
    st.markdown('<div class="legend">' + "".join(parts) + "</div>", unsafe_allow_html=True)


def pct(x) -> str:
    try:
        return f"{100 * float(x):.2f}%"
    except (TypeError, ValueError):
        return "n/a"


def missing(step: str) -> None:
    st.info(f"This page needs results that have not been generated yet. Run `python main.py {step}` "
            "(or `python main.py all`) and reload.")


@st.cache_data(show_spinner=False, ttl=60)
def load_csv(name: str, folder: str = "results", index_col=None) -> Optional[pd.DataFrame]:
    base = {"results": C.RESULTS_DIR, "model": C.MODEL_DIR, "gpac": C.GPAC_DIR}[folder]
    path = Path(base) / name
    if not path.exists():
        return None
    return read_csv(path, index_col=index_col)


def read_text(path: Path) -> Optional[str]:
    path = Path(path)
    return path.read_text(encoding="utf-8") if path.exists() else None
