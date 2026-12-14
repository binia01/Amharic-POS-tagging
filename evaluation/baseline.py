"""
Task 5 baseline: the most-frequent-tag tagger.

Every word seen in training receives its most frequent training tag, including
words the HMM maps to <UNK> because they occur only k times. Words never seen in
training receive the most frequent tag over all training tokens. Passing a
vocabulary restricts the word lookup to it (a weaker baseline, kept for tests).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Collection, Dict, List, Optional, Sequence, Tuple


class MostFrequentTagBaseline:
    def fit(self, train: List[Tuple[Sequence[str], Sequence[str]]],
            vocabulary: Optional[Collection[str]] = None) -> "MostFrequentTagBaseline":
        per_word: Dict[str, Counter] = defaultdict(Counter)
        overall: Counter = Counter()
        for words, tags in train:
            for w, t in zip(words, tags):
                if vocabulary is None or w in vocabulary:
                    per_word[w][t] += 1
                overall[t] += 1
        # Ties go to the tag that is more frequent overall, then alphabetically.
        rank = {t: (-c, t) for t, c in overall.items()}
        self.word_tag = {w: min(c, key=lambda t: (-c[t], rank[t])) for w, c in per_word.items()}
        self.default_tag = min(overall, key=lambda t: rank[t])
        return self

    def predict(self, words: Sequence[str]) -> List[str]:
        return [self.word_tag.get(w, self.default_tag) for w in words]
