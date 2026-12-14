"""
Task 1: read the WIC corpus (wic.vert.gz) into sentence-level word/tag sequences.

WIC vertical format, as found in the LINDAT release (Rychly 2016)
-----------------------------------------------------------------
* One token per line, tab-separated:  word <TAB> POS tag <TAB> SERA transliteration
  Only the first two columns are used.
* <doc id="..."> starts an article. There is no </doc>: an article ends where
  the next one starts or at the end of the file. (1,065 articles.)
* <title> ... </title> wrap the headline, which is tagged like body text.
* <dateline place=".." month=".." date=".." /> is article metadata (no tokens).
* There are NO sentence tags. Sentences are recovered from sentence-final
  punctuation (። ? ! ፧); a headline and the end of an article also end one.
* Punctuation tokens are ordinary lines tagged PUNC.

Problems found in the file and how each is handled (all are counted in the log)
------------------------------------------------------------------------------
* 8 lines contain bytes that are not valid UTF-8, but only in the
  transliteration column, which is not used: decoded with replacement.
* Lines missing the POS tag (2 columns, the second being the transliteration):
  punctuation is tagged PUNC, numerals NUMCR, anything else is dropped.
* Empty tokens are dropped.
* Control characters left by Windows-1252 mis-decoding are removed, and the
  curly-quote ones become '"'.
* Tokens are re-tokenised with the shared rules in data/tokenizer.py, so that
  training data is split exactly like new text at tagging time:
    - multi-word tokens such as "ኪሎ ሜትር" (N) are split at the space and every
      piece keeps the original tag;
    - punctuation attached to a word ("ዲላ፣") is split off and tagged PUNC.
* Punctuation-only tokens with a non-PUNC tag are relabelled PUNC.
* Word tokens tagged PUNC (clear annotation errors such as a whole headline
  in one PUNC token) are dropped.
* Sentences made only of punctuation are dropped.
* The 31 original WIC tags are kept unchanged; no tags are merged or renamed.
"""

from __future__ import annotations

import gzip
import re
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from data.tokenizer import SENTENCE_END, is_number, is_punct, normalize, tokenize
from data.tsv import read_tsv, write_tsv

Sentence = List[Tuple[str, str]]          # [(word, tag), ...]

# The WIC tagset (Demeke & Getachew 2006) with short descriptions.
TAG_DESCRIPTIONS: "OrderedDict[str, str]" = OrderedDict([
    ("N", "Noun"),
    ("NP", "Noun with preposition"),
    ("NC", "Noun with conjunction"),
    ("NPC", "Noun with preposition and conjunction"),
    ("PRON", "Pronoun"),
    ("PRONP", "Pronoun with preposition"),
    ("PRONC", "Pronoun with conjunction"),
    ("PRONPC", "Pronoun with preposition and conjunction"),
    ("V", "Verb"),
    ("VP", "Verb with preposition"),
    ("VC", "Verb with conjunction"),
    ("VPC", "Verb with preposition and conjunction"),
    ("VREL", "Relative verb"),
    ("VN", "Verbal noun"),
    ("AUX", "Auxiliary verb"),
    ("ADJ", "Adjective"),
    ("ADJP", "Adjective with preposition"),
    ("ADJC", "Adjective with conjunction"),
    ("ADJPC", "Adjective with preposition and conjunction"),
    ("ADV", "Adverb"),
    ("NUMCR", "Cardinal number"),
    ("NUMOR", "Ordinal number"),
    ("NUMP", "Number with preposition"),
    ("NUMC", "Number with conjunction"),
    ("NUMPC", "Number with preposition and conjunction"),
    ("PREP", "Preposition"),
    ("PREPC", "Preposition with conjunction"),
    ("CONJ", "Conjunction"),
    ("INT", "Interjection"),
    ("PUNC", "Punctuation"),
    ("UNC", "Unclassified"),
])
WIC_TAGS = list(TAG_DESCRIPTIONS)


class PreprocessLog:
    """Counts every preprocessing decision that changes the corpus."""

    def __init__(self) -> None:
        self.counts: "OrderedDict[str, int]" = OrderedDict()
        self.examples: Dict[str, List[str]] = {}
        self.info: "OrderedDict[str, int]" = OrderedDict()   # what was read (not changes)

    def note(self, key: str, n: int = 1) -> None:
        self.info[key] = self.info.get(key, 0) + n

    def add(self, key: str, n: int = 1, example: Optional[str] = None) -> None:
        self.counts[key] = self.counts.get(key, 0) + n
        if example is not None:
            ex = self.examples.setdefault(key, [])
            if len(ex) < 5:
                ex.append(example)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [{"decision": k, "count": v,
              "examples": " | ".join(self.examples.get(k, []))}
             for k, v in self.counts.items()])


_DOC_ID = re.compile(r'id="([^"]*)"')
_MARKUP_NAME = re.compile(r"^<\s*(/?)\s*([A-Za-z]+)")


def _fix_missing_tag(word: str, log: PreprocessLog, line_no: int, raw: str) -> Optional[str]:
    """A line without a POS tag: infer it for punctuation and numerals, else drop."""
    compact = normalize(word).replace(" ", "")
    if compact and is_punct(compact):
        log.add("lines missing the POS tag: punctuation, tagged PUNC", example=f"line {line_no}: {raw!r}")
        return "PUNC"
    if compact and is_number(compact):
        log.add("lines missing the POS tag: numeral, tagged NUMCR", example=f"line {line_no}: {raw!r}")
        return "NUMCR"
    log.add("lines missing the POS tag: dropped", example=f"line {line_no}: {raw!r}")
    return None


def parse_wic(path: Path) -> Tuple[List[dict], PreprocessLog]:
    """Parse wic.vert.gz into articles of sentences.

    Returns (docs, log) where each doc is {"doc_id": str, "sentences": [Sentence, ...]}.
    """
    log = PreprocessLog()
    docs: List[dict] = []
    seen_ids: Counter = Counter()
    doc: Optional[dict] = None
    sent: Sentence = []

    def flush() -> None:
        nonlocal sent
        if sent:
            if all(is_punct(w) for w, _ in sent):
                log.add("punctuation-only sentences dropped", example=" ".join(w for w, _ in sent))
            else:
                doc["sentences"].append(sent)
        sent = []

    def append(word: str, tag: str) -> None:
        sent.append((word, tag))
        if word in SENTENCE_END:
            flush()

    with gzip.open(path, "rb") as fh:
        for line_no, raw_bytes in enumerate(fh, 1):
            try:
                line = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                line = raw_bytes.decode("utf-8", errors="replace")
                log.add("lines with invalid UTF-8 bytes (transliteration column only; not used)",
                        example=f"line {line_no}")
            line = line.rstrip("\r\n")
            if not line.strip():
                log.add("blank lines skipped")
                continue

            # ---- structural markup ----------------------------------------
            if line.startswith("<"):
                m = _MARKUP_NAME.match(line)
                closing, name = (m.group(1), m.group(2).lower()) if m else ("", "?")
                log.note(f"<{closing}{name}> lines")
                if name == "doc" and not closing:
                    if doc is not None:
                        flush()
                    m_id = _DOC_ID.search(line)
                    doc_id = m_id.group(1) if m_id else f"doc{len(docs) + 1}"
                    seen_ids[doc_id] += 1
                    if seen_ids[doc_id] > 1:
                        log.add("duplicate article ids made unique", example=doc_id)
                        doc_id = f"{doc_id}#{seen_ids[doc_id]}"
                    doc = {"doc_id": doc_id, "sentences": []}
                    docs.append(doc)
                elif name == "doc":
                    flush()
                elif name == "title":
                    if doc is not None:
                        flush()      # the headline is a sentence of its own
                elif name == "dateline":
                    pass             # metadata only, no tokens
                else:
                    log.add(f"other markup lines skipped (<{name}>)", example=f"line {line_no}")
                continue

            if doc is None:
                log.add("token lines before the first <doc> dropped")
                continue

            # ---- token lines ----------------------------------------------
            log.note("token lines")
            cols = line.split("\t")
            if len(cols) > 3:
                log.add("lines with extra columns (extras ignored)", example=f"line {line_no}")
            word = cols[0]
            if len(cols) >= 3:
                tag: Optional[str] = cols[1].strip()
            elif len(cols) == 2 and cols[1].strip() in TAG_DESCRIPTIONS:
                tag = cols[1].strip()
                log.add("lines missing the transliteration column (tag kept)")
            else:
                tag = _fix_missing_tag(word, log, line_no, line)
                if tag is None:
                    continue

            if not word.strip():
                log.add("empty tokens dropped", example=f"line {line_no}: {line!r}")
                continue
            if tag not in TAG_DESCRIPTIONS:
                log.add("tokens with a tag outside the WIC tagset dropped", example=f"line {line_no}: {line!r}")
                continue

            cleaned = normalize(word)
            if cleaned != word:
                log.add("tokens changed by character normalisation", example=f"line {line_no}: {word!r} -> {cleaned!r}")
            pieces = tokenize(cleaned)
            if not pieces:
                log.add("empty tokens dropped", example=f"line {line_no}: {line!r}")
                continue

            if len(pieces) == 1:
                piece = pieces[0]
                if is_punct(piece) and tag != "PUNC":
                    log.add("punctuation tokens with a non-PUNC tag relabelled PUNC",
                            example=f"{piece} {tag}")
                    tag = "PUNC"
                elif not is_punct(piece) and tag == "PUNC":
                    log.add("word tokens wrongly tagged PUNC dropped", example=piece)
                    continue
                append(piece, tag)
                continue

            # The token splits into several pieces.
            if any(ch.isspace() for ch in cleaned.strip()):
                log.add("multi-word WIC tokens split at spaces (pieces keep the tag)",
                        example=f"{cleaned} {tag}")
            else:
                log.add("WIC tokens with attached punctuation split", example=f"{cleaned} {tag}")
            log.add("tokens added by splitting", n=len(pieces) - 1)
            for piece in pieces:
                if is_punct(piece):
                    append(piece, "PUNC")
                elif tag == "PUNC":
                    log.add("word pieces inside PUNC-tagged tokens dropped", example=piece)
                else:
                    append(piece, tag)

    if doc is not None:
        flush()
    return docs, log


def split_articles(docs: List[dict], shares: Dict[str, float], seed: int) -> Dict[str, List[int]]:
    """Shuffle article indices with a fixed seed and cut them 80/10/10."""
    import numpy as np

    order = np.random.default_rng(seed).permutation(len(docs)).tolist()
    n_train = int(round(shares["train"] * len(docs)))
    n_val = int(round(shares["val"] * len(docs)))
    return {
        "train": sorted(order[:n_train]),
        "val": sorted(order[n_train:n_train + n_val]),
        "test": sorted(order[n_train + n_val:]),
    }


def corpus_stats(sentences: List[Sentence], n_articles: int) -> dict:
    words = [w for s in sentences for w, _ in s]
    tags = {t for s in sentences for _, t in s}
    return {"articles": n_articles, "sentences": len(sentences), "tokens": len(words),
            "word_types": len(set(words)), "tags": len(tags)}


# ---------------------------------------------------------------------------
# Processed-corpus files: one row per token, columns sentence_id, word, tag.
# ---------------------------------------------------------------------------

def save_split(path: Path, sentences: List[Tuple[int, Sentence]]) -> None:
    write_tsv(path, ["sentence_id", "word", "tag"],
              ((sid, w, t) for sid, sent in sentences for w, t in sent))


def load_split(path: Path) -> List[Tuple[int, List[str], List[str]]]:
    """Load a processed split as [(sentence_id, words, tags), ...] in file order."""
    out: List[Tuple[int, List[str], List[str]]] = []
    for row in read_tsv(path):
        sid = int(row["sentence_id"])
        if not out or out[-1][0] != sid:
            out.append((sid, [], []))
        out[-1][1].append(row["word"])
        out[-1][2].append(row["tag"])
    return out
