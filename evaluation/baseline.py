"""
Task 5 baseline: the most-frequent-tag tagger.

Each word seen in training gets the tag it carried most often in training;
every unseen word gets the most frequent tag overall. It ignores context
completely, so comparing it with the HMM shows how much the transition
model adds.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple


class MostFrequentTagBaseline:
    def fit(self, train: List[Tuple[Sequence[str], Sequence[str]]]) -> "MostFrequentTagBaseline":
        per_word: Dict[str, Counter] = defaultdict(Counter)
        overall: Counter = Counter()
        for words, tags in train:
            for w, t in zip(words, tags):
                per_word[w][t] += 1
                overall[t] += 1
        # Ties go to the tag that is more frequent overall, then alphabetically.
        rank = {t: (-c, t) for t, c in overall.items()}
        self.word_tag = {w: min(c, key=lambda t: (-c[t], rank[t])) for w, c in per_word.items()}
        self.default_tag = min(overall, key=lambda t: rank[t])
        return self

    def predict(self, words: Sequence[str]) -> List[str]:
        return [self.word_tag.get(w, self.default_tag) for w in words]
