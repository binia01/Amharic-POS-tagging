"""
Tokenisation and sentence-splitting rules shared by every part of the project.

The same functions are used to
  * re-tokenise WIC tokens during preprocessing (Task 1),
  * tokenise sentences typed into the tagger (Task 4), and
  * tokenise GPAC text (Task 6),
so training data and new text are always split the same way.

Rules
-----
1. Normalise the text: Unicode NFC; "፡፡" or "::" (often typed instead of the
   Ethiopic full stop) become "።"; Windows-1252 curly quotes that were
   mis-decoded into control characters (U+0093, U+0094) become '"'; any
   other control character is removed.
2. Split on whitespace.
3. "Hard" punctuation (Ethiopic ። ፣ ፤ ፥ ፦ ፧ ፨ ፡ and ASCII quotes, brackets,
   ! ? ;) is always its own token.
4. "Soft" punctuation (. , / - :) stays inside a token when it sits between
   two other characters, so numbers like 6.8, 1/1994, 1,298, abbreviations
   like ዓ.ም and hyphenated words like ጸረ-ዴሞክራሲ stay whole; at the start or
   end of a token it is split off.
5. A sentence ends after ። ? ! or ፧.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List

HARD_PUNCT = set("።፣፤፥፦፧፨፡\"'!?()[]{}«»“”‘’;")
SOFT_PUNCT = set(".,/-:")
PUNCT_CHARS = HARD_PUNCT | SOFT_PUNCT
SENTENCE_END = {"።", "?", "!", "፧"}

_CONTROL = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f]")
_HARD_SPLIT = re.compile("([" + re.escape("".join(sorted(HARD_PUNCT))) + "])")
_NUMBER = re.compile(r"^[0-9፩-፼]+([.,/][0-9፩-፼]+)*$")


def normalize(text: str) -> str:
    """Apply rule 1 to a string."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u0093", '"').replace("\u0094", '"')
    text = _CONTROL.sub("", text)
    text = text.replace("፡፡", "።").replace("::", "።")
    return text


def _split_soft(piece: str) -> List[str]:
    """Split leading/trailing soft punctuation off one whitespace-free piece."""
    if all(ch in SOFT_PUNCT for ch in piece):
        return [piece]
    start, end = 0, len(piece)
    while start < end and piece[start] in SOFT_PUNCT:
        start += 1
    while end > start and piece[end - 1] in SOFT_PUNCT:
        end -= 1
    out = []
    if start:
        out.append(piece[:start])
    out.append(piece[start:end])
    if end < len(piece):
        out.append(piece[end:])
    return out


def tokenize(text: str) -> List[str]:
    """Split text into tokens following rules 1-4."""
    tokens: List[str] = []
    for chunk in normalize(text).split():
        for piece in _HARD_SPLIT.split(chunk):
            if not piece:
                continue
            if piece in HARD_PUNCT:
                tokens.append(piece)
            else:
                tokens.extend(_split_soft(piece))
    return tokens


def split_sentences(tokens: List[str]) -> List[List[str]]:
    """Group tokens into sentences, ending each after ። ? ! or ፧ (rule 5)."""
    sentences, current = [], []
    for tok in tokens:
        current.append(tok)
        if tok in SENTENCE_END:
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return sentences


def tokenize_sentences(text: str) -> List[List[str]]:
    """Tokenise text and split it into sentences."""
    return split_sentences(tokenize(text))


def is_punct(token: str) -> bool:
    return bool(token) and all(ch in PUNCT_CHARS for ch in token)


def is_number(token: str) -> bool:
    return bool(_NUMBER.match(token))


def ethiopic_share(token_list: List[str]) -> float:
    """Share of letters in the tokens that are Ethiopic script (U+1200-U+137F)."""
    letters = [ch for tok in token_list for ch in tok if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for ch in letters if "ሀ" <= ch <= "፿") / len(letters)
