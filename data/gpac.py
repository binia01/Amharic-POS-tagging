"""
Task 6: pick sentences from the GPAC corpus.

GPAC.txt is about 1 GB of Amharic text on a single line, so it is never read
whole. Instead:

1. Choose GPAC_WINDOWS byte offsets uniformly at random across the file
   (fixed seed) and read GPAC_WINDOW_BYTES bytes at each one. Partial UTF-8
   characters at the window edges are discarded.
2. Normalise and tokenise each window with the same rules as WIC
   (data/tokenizer.py) and split it into sentences at ። ? ! ፧.
   ("፡፡", common in web text, is normalised to "።" first.)
3. Drop the first and last sentence of every window, because the window
   edges cut them.
4. Keep sentences that
     - end with sentence-final punctuation,
     - have GPAC_MIN_TOKENS..GPAC_MAX_TOKENS tokens,
     - are at least GPAC_MIN_ETHIOPIC Ethiopic script (drops English or
       mixed-script fragments), and
     - have not been kept already (exact duplicates removed).
5. Draw GPAC_N_SENTENCES of the kept sentences at random (fixed seed),
   keeping their order in the file.

Every count is returned so the selection can be documented in the report.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import List, Tuple

import numpy as np

from data.tokenizer import SENTENCE_END, ethiopic_share, tokenize_sentences
from data.tsv import read_tsv


def read_sample(path: Path, expected_size: int) -> List[List[str]]:
    """Read the shared tokenised sample without re-tokenising or renumbering it."""
    rows = read_tsv(path, expected_header=("sentence_id", "text"))
    if not rows or len(rows) != expected_size:
        raise ValueError(f"{path}: expected {expected_size} sentences, found {len(rows)}")
    sentences = []
    for sid, row in enumerate(rows, 1):
        words = row["text"].split(" ")
        if row["sentence_id"] != str(sid) or not all(words):
            raise ValueError(f"{path}: expected sentence {sid} with space-separated tokens on row {sid + 1}")
        sentences.append(words)
    return sentences


def manual_tokens(sentences, size, seed):
    """Use one deterministic draw for both sheet creation and evaluation."""
    rng = np.random.default_rng(seed + 2)
    ids = sorted(int(x) + 1 for x in rng.choice(len(sentences), size=min(size, len(sentences)), replace=False))
    return [(str(sid), str(i), word) for sid in ids
            for i, word in enumerate(sentences[sid - 1], 1)]


def read_annotation(path, expected, tagset):
    """Require complete aligned rows, even for an annotator who labels only a subset."""
    rows = read_tsv(path, expected_header=("sentence_id", "token_id", "word", "gold_tag"))
    if len(rows) != len(expected):
        raise ValueError(f"{path}: expected {len(expected)} tokens, found {len(rows)}. "
                         "Keep every row, including tokens with blank labels.")
    for line, (row, target) in enumerate(zip(rows, expected), 2):
        actual = (row["sentence_id"], row["token_id"], row["word"])
        if actual != target:
            raise ValueError(f"{path}, row {line}: expected (sentence, token, word) {target!r}, "
                             f"found {actual!r}. Restore the original token and row order.")
        tag = row["gold_tag"]
        if tag and tag not in tagset:
            raise ValueError(f"{path}, row {line}: invalid WIC tag {tag!r}")
    return rows


def extract_sentences(path: Path, n_sentences: int, n_windows: int, window_bytes: int,
                      min_tokens: int, max_tokens: int, min_ethiopic: float,
                      seed: int) -> Tuple[List[List[str]], dict]:
    path = Path(path)
    size = path.stat().st_size
    rng = np.random.default_rng(seed)
    n_windows = min(n_windows, max(1, size // window_bytes))
    offsets = sorted(int(o) for o in rng.choice(max(1, size - window_bytes), size=n_windows, replace=False))

    counts: "OrderedDict[str, int]" = OrderedDict(
        [("sentences found in the windows", 0),
         ("dropped: cut by a window edge", 0),
         ("dropped: no sentence-final punctuation", 0),
         (f"dropped: fewer than {min_tokens} tokens", 0),
         (f"dropped: more than {max_tokens} tokens", 0),
         (f"dropped: less than {min_ethiopic:.0%} Ethiopic letters", 0),
         ("dropped: exact duplicate", 0),
         ("kept as candidates", 0)])
    seen = set()
    candidates: List[Tuple[int, List[str]]] = []

    with open(path, "rb") as fh:
        for w, offset in enumerate(offsets):
            fh.seek(offset)
            text = fh.read(window_bytes).decode("utf-8", errors="ignore")
            sentences = tokenize_sentences(text)
            counts["sentences found in the windows"] += len(sentences)
            if len(sentences) <= 2:
                counts["dropped: cut by a window edge"] += len(sentences)
                continue
            counts["dropped: cut by a window edge"] += 2
            for sent in sentences[1:-1]:
                if sent[-1] not in SENTENCE_END:
                    counts["dropped: no sentence-final punctuation"] += 1
                elif len(sent) < min_tokens:
                    counts[f"dropped: fewer than {min_tokens} tokens"] += 1
                elif len(sent) > max_tokens:
                    counts[f"dropped: more than {max_tokens} tokens"] += 1
                elif ethiopic_share(sent) < min_ethiopic:
                    counts[f"dropped: less than {min_ethiopic:.0%} Ethiopic letters"] += 1
                else:
                    key = " ".join(sent)
                    if key in seen:
                        counts["dropped: exact duplicate"] += 1
                        continue
                    seen.add(key)
                    candidates.append((w, sent))
    counts["kept as candidates"] = len(candidates)

    take = min(n_sentences, len(candidates))
    picked = sorted(np.random.default_rng(seed + 1).choice(len(candidates), size=take, replace=False).tolist())
    selected = [candidates[i][1] for i in picked]

    report = {
        "file": str(path),
        "file_bytes": size,
        "seed": seed,
        "windows": n_windows,
        "window_bytes": window_bytes,
        "offsets": offsets,
        "counts": counts,
        "selected": len(selected),
    }
    return selected, report
