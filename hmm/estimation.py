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

Only words occurring more than k times receive lexical columns. Replace every
other training occurrence with its unknown class before counting. Use the same
mapping at decoding time.

Unknown-word modes:
  single   one <UNK> token, U = 1: exactly the |V| + 1 formula of the spec.
  classes  the optional extension of the spec: several <UNK-...> tokens chosen
           by the word's surface form (digits, punctuation, Latin letters, and
           common Amharic prefixes and suffixes), so that, e.g., an unseen
           word starting with the preposition በ- can get a different emission
           profile from one ending in the conjunction -ና.
  affixes   individual prefixes crossed with suffix groups.
  verb_affixes  refine those groups where training words show a distinct
                distribution of V, VP and VREL for a prefix or ending.

All observed counts are integers. Setting alpha to zero gives the unsmoothed
relative frequencies for rows with observations.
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
UNK_MODES = ("single", "classes", "affixes", "verb_affixes")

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

# Check compound prefixes before their one-character alternatives.
AFFIX_PREFIXES = (
    "የሚ", "የማ", "የተ", "በሚ", "በተ", "በመ", "እንደ", "እንዲ", "ስለ", "ለመ", "ወደ",
    "የ", "በ", "ከ", "ለ", "መ", "ማ", "ሲ", "ቢ", "ይ", "ት", "እ", "ን", "ተ", "አ", "ያ",
)
PREFIX_SUFFIX_CLASSES = SPECIAL_CLASSES + [
    f"<UNK-{prefix}-{suffix}>"
    for prefix in (*AFFIX_PREFIXES, "none")
    for suffix in [name for name, _ in SUFFIX_GROUPS] + ["none"]
]


def _affix(word: str, groups, at_start: bool) -> str:
    for name, affixes in groups:
        for a in affixes:
            if len(word) > len(a) and (word.startswith(a) if at_start else word.endswith(a)):
                return name
    return "none"


def unk_class(word: str, individual: bool = False) -> str:
    """The unknown-word class of a word, from its surface form only."""
    if is_punct(word):
        return "<UNK-PUNC>"
    if _DIGIT.search(word):
        return "<UNK-NUM-PREFIXED>" if "ሀ" <= word[0] <= "ፚ" else "<UNK-NUM>"
    if _LATIN.search(word):
        return "<UNK-LATIN>"
    if individual:
        prefix = next((p for p in AFFIX_PREFIXES if len(word) > len(p) and word.startswith(p)), "none")
    else:
        prefix = _affix(word, PREFIX_GROUPS, True)
    return f"<UNK-{prefix}-{_affix(word, SUFFIX_GROUPS, False)}>"


def _verb_cues(word: str, parent: str):
    """Overlapping cues in priority order. None of these forces a tag."""
    if parent in SPECIAL_CLASSES or len(word) < 3:
        return
    for prefix in ("የማይ", "የመ", "እያ", "እየ", "አል", "አይ", "ሳይ", "ሊ"):
        if word.startswith(prefix) and len(word) > len(prefix):
            yield f"{parent[:-1]}:prefix={prefix}>"
            break
    if len(word) >= 4:
        yield f"{parent[:-1]}:end2={word[-2:]}>"
    yield f"{parent[:-1]}:end1={word[-1]}>"
    # Pool the same vowel across different final consonants in the regular
    # Ethiopic syllable series. This also covers endings such as -u and -o.
    if "ሀ" <= word[-1] <= "ፗ":
        yield f"{parent[:-1]}:order={ord(word[-1]) % 8}>"


def learn_verb_classes(train, freq, k, min_count=8):
    """Split rare-word classes only on supported differences in WIC training tags.

    Apply each cue to the remaining words in its parent class. Keeping at least
    min_count examples on both sides preserves a fallback for unseen endings.
    """
    groups = {}
    for words, tags in train:
        for w, t in zip(words, tags):
            if freq[w] <= k:
                parent = unk_class(w, individual=True)
                label = t if t in ("V", "VP", "VREL") else "other"
                groups.setdefault(parent, []).append((tuple(_verb_cues(w, parent)), label))
    selected = []
    for parent in sorted(groups):
        remaining = groups[parent]
        if len(remaining) < 2 * min_count:
            continue
        for feature in ("prefix", "end2", "end1", "order"):
            buckets = {}
            for cues, tag in remaining:
                for cue in cues:
                    if cue.startswith(f"{parent[:-1]}:{feature}="):
                        buckets.setdefault(cue, Counter())[tag] += 1
            total = Counter(t for _, t in remaining)
            for cue, counts in sorted(buckets.items()):
                n = sum(counts.values())
                rest = len(remaining) - n
                if min(n, rest) < min_count:
                    continue
                # Total variation distance between the two tag distributions.
                distance = sum(abs(counts[t] / n - (total[t] - counts[t]) / rest)
                               for t in total) / 2
                if distance >= 0.2:
                    selected.append(cue)
                    remaining = [(c, t) for c, t in remaining if cue not in c]
                    total.subtract(counts)
    return selected


def unk_tokens_for(mode: str, refinements=()) -> Tuple[List[str], Callable[[str], str]]:
    """The unknown-word columns and the word -> column-token function for a mode."""
    if mode == "single":
        return [UNK], lambda w: UNK
    if mode == "classes":
        return list(UNK_CLASSES), unk_class
    if mode == "affixes":
        return list(PREFIX_SUFFIX_CLASSES), lambda w: unk_class(w, individual=True)
    if mode == "verb_affixes":
        selected = set(refinements)

        def classify(word):
            parent = unk_class(word, individual=True)
            return next((cue for cue in _verb_cues(word, parent) if cue in selected), parent)

        return PREFIX_SUFFIX_CLASSES + list(refinements), classify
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
