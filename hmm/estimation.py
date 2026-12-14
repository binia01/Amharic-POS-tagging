"""
Task 2: Maximum Likelihood Estimation of the HMM parameters by counting,
with add-alpha smoothing and <UNK> handling for unknown words.

All counts C(.) come from the training set only.

Initial      pi(t)        = (C(t1 = t) + a) / (C(sentences) + a|T|)
Transition   A(t' -> t)   = (C(t', t)  + a) / (C(t', .)   + a|T|)
             where C(t', .) counts t' only where it has a successor, i.e. the
             transitions out of t' inside sentences (never across two sentences)
Emission     B(t, w)      = (C(t, w)   + a) / (C(t)       + a(|V| + U))
             over the vocabulary V plus U unknown-word columns

Unknown words: training words seen <= k times are replaced by an unknown-word
token before counting, so those tokens get real counts from rare words. At
tagging time every word outside V is replaced the same way.

Two unknown-word modes (chosen on the validation set):
  single   one <UNK> token, U = 1: exactly the |V| + 1 formula of the spec.
  classes  the optional extension of the spec: several <UNK-...> tokens chosen
           by the word's surface form (digits, punctuation, Latin letters, and
           common Amharic prefixes and suffixes), so that, e.g., an unseen
           word starting with the preposition በ- can get a different emission
           profile from one ending in the conjunction -ና.

With a = 0 these are the plain relative-frequency (MLE) estimates.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from data.tokenizer import is_punct

TaggedSentence = Tuple[Sequence[str], Sequence[str]]     # (words, tags)

UNK = "<UNK>"
UNK_MODES = ("single", "classes")

# ---------------------------------------------------------------------------
# Unknown-word classes (optional extension)
# ---------------------------------------------------------------------------
# Prefix groups, checked in this order (longer, more specific prefixes first).
PREFIX_GROUPS = [
    ("rel", ("የሚ", "የማ", "የተ", "ያ")),               # relative verb prefixes
    ("prep", ("እንደ", "ስለ", "ወደ", "በ", "ከ", "ለ", "የ")),  # prepositions / genitive
    ("vn", ("መ", "ማ")),                              # verbal noun / infinitive
    ("impf", ("ይ", "ት", "እ", "ን")),                    # imperfective verb prefixes
    ("ta", ("ተ", "አ")),                               # passive / causative stems
]
SUFFIX_GROUPS = [
    ("conj", ("ና", "ም")),                            # attached conjunctions
    ("plural", ("ዎች", "ዎቹ", "ኦች", "ች", "ቹ")),          # plural (and some verb endings)
    ("acc", ("ን",)),                                 # accusative object marker
    ("def", ("ው", "ዋ", "ቱ")),                         # definite article / 3rd person
    ("verb", ("ል", "ሉ")),                            # imperfective verb endings (-al, -alu)
]
_DIGIT = re.compile(r"[0-9፩-፼]")
_LATIN = re.compile(r"[A-Za-z]")
SPECIAL_CLASSES = ["<UNK-PUNC>", "<UNK-NUM>", "<UNK-NUM-PREFIXED>", "<UNK-LATIN>"]
AFFIX_CLASSES = [f"<UNK-{p}-{s}>" for p in [g for g, _ in PREFIX_GROUPS] + ["none"]
                 for s in [g for g, _ in SUFFIX_GROUPS] + ["none"]]
UNK_CLASSES = SPECIAL_CLASSES + AFFIX_CLASSES


def _affix(word: str, groups, at_start: bool) -> str:
    for name, affixes in groups:
        for a in affixes:
            if len(word) > len(a) and (word.startswith(a) if at_start else word.endswith(a)):
                return name
    return "none"


def unk_class(word: str) -> str:
    """The unknown-word class of a word, from its surface form only."""
    if is_punct(word):
        return "<UNK-PUNC>"
    if _DIGIT.search(word):
        return "<UNK-NUM-PREFIXED>" if "ሀ" <= word[0] <= "ፚ" else "<UNK-NUM>"
    if _LATIN.search(word):
        return "<UNK-LATIN>"
    return f"<UNK-{_affix(word, PREFIX_GROUPS, True)}-{_affix(word, SUFFIX_GROUPS, False)}>"


def unk_tokens_for(mode: str) -> Tuple[List[str], Callable[[str], str]]:
    """The unknown-word columns and the word -> column-token function for a mode."""
    if mode == "single":
        return [UNK], lambda w: UNK
    if mode == "classes":
        return list(UNK_CLASSES), unk_class
    raise ValueError(f"unknown unk_mode {mode!r}; use one of {UNK_MODES}")


# ---------------------------------------------------------------------------
# Counting and smoothing
# ---------------------------------------------------------------------------

def build_vocabulary(train: List[TaggedSentence], k: int) -> Tuple[List[str], Counter]:
    """Words seen more than k times in training form the vocabulary V."""
    freq = Counter(w for words, _ in train for w in words)
    vocab = sorted(w for w, c in freq.items() if c > k)
    return vocab, freq


@dataclass
class HMMCounts:
    tags: List[str]
    vocab: List[str]            # V
    unk_tokens: List[str]       # the U unknown-word columns, after V
    initial: np.ndarray         # (T,)        C(t1 = t)
    transitions: np.ndarray     # (T, T)      C(t', t)
    emissions: np.ndarray       # (T, V + U)  C(t, w)
    n_sentences: int

    @property
    def tag_totals(self) -> np.ndarray:        # C(t)
        return self.emissions.sum(axis=1)


def count(train: List[TaggedSentence], tags: List[str], vocab: List[str],
          unk_tokens: List[str], unk_of: Callable[[str], str]) -> HMMCounts:
    """Count initial tags, tag bigrams inside each sentence, and tag-word pairs."""
    t_index: Dict[str, int] = {t: i for i, t in enumerate(tags)}
    w_index: Dict[str, int] = {w: i for i, w in enumerate(vocab)}
    u_index: Dict[str, int] = {u: len(vocab) + i for i, u in enumerate(unk_tokens)}
    T = len(tags)

    initial = np.zeros(T)
    transitions = np.zeros((T, T))
    emissions = np.zeros((T, len(vocab) + len(unk_tokens)))
    n_sentences = 0

    for words, sent_tags in train:
        if not words:
            continue
        n_sentences += 1
        ti = [t_index[t] for t in sent_tags]
        wi = [w_index[w] if w in w_index else u_index[unk_of(w)] for w in words]
        initial[ti[0]] += 1
        for prev, cur in zip(ti, ti[1:]):          # only pairs inside this sentence
            transitions[prev, cur] += 1
        for t, w in zip(ti, wi):
            emissions[t, w] += 1

    return HMMCounts(tags, vocab, unk_tokens, initial, transitions, emissions, n_sentences)


def smooth(counts: HMMCounts, alpha: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn counts into add-alpha smoothed probabilities pi, A and B."""
    T = len(counts.tags)
    columns = counts.emissions.shape[1]            # |V| + U  (U = 1 in single mode)

    pi = (counts.initial + alpha) / (counts.initial.sum() + alpha * T)

    successors = counts.transitions.sum(axis=1, keepdims=True)      # C(t', .)
    A = (counts.transitions + alpha) / np.maximum(successors + alpha * T, 1e-300)

    tag_totals = counts.emissions.sum(axis=1, keepdims=True)        # C(t)
    B = (counts.emissions + alpha) / np.maximum(tag_totals + alpha * columns, 1e-300)

    return pi, A, B
