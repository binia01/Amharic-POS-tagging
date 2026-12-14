"""
HMMTagger: a supervised first-order HMM POS tagger.

Ties together estimation (hmm/estimation.py) and decoding (hmm/viterbi.py),
and saves/loads the trained parameters so the tagger and dashboard never
retrain.

Saved files (in outputs/model/):
    hmm_params.npz    pi, A, B (smoothed), the raw counts, the tagset, V and
                      the unknown-word columns
    model_meta.json   alpha, k, unknown-word mode, sizes, seed, training statistics
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from hmm.estimation import (UNK, HMMCounts, TaggedSentence, build_vocabulary, count,
                            learn_verb_classes, smooth, unk_tokens_for)
from hmm.viterbi import ViterbiTrace, viterbi


class HMMTagger:
    def __init__(self, tags: Sequence[str], alpha: float = 0.01, unk_threshold: int = 1,
                 unk_mode: str = "single") -> None:
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        self.tags: List[str] = list(tags)
        self.alpha = float(alpha)
        self.unk_threshold = int(unk_threshold)
        self.unk_mode = unk_mode
        self.unk_tokens, self.unk_of = unk_tokens_for(unk_mode)
        self.vocab: List[str] = []
        self.counts: Optional[HMMCounts] = None
        self.pi = self.A = self.B = None
        self.meta: dict = {}

    # ------------------------------------------------------------------ fit
    def fit(self, train: List[TaggedSentence]) -> "HMMTagger":
        self.vocab, freq = build_vocabulary(train, self.unk_threshold)
        if self.unk_mode == "verb_affixes":
            refinements = learn_verb_classes(train, freq, self.unk_threshold)
            self.unk_tokens, self.unk_of = unk_tokens_for(self.unk_mode, refinements)
            self.meta["verb_classes"] = refinements
        self.counts = count(train, self.tags, self.vocab, self.unk_tokens, self.unk_of)
        self.pi, self.A, self.B = smooth(self.counts, self.alpha)
        self._prepare()
        self.meta.update({
            "alpha": self.alpha, "unk_threshold": self.unk_threshold, "unk_mode": self.unk_mode,
            "n_tags": len(self.tags), "vocab_size": len(self.vocab),
            "unknown_word_columns": len(self.unk_tokens),
            "train_sentences": int(self.counts.n_sentences),
            "train_tokens": sum(freq.values()),
            "train_tokens_mapped_to_unk": int(self.counts.emissions[:, len(self.vocab):].sum()),
            "estimation": "add_alpha",
        })
        return self

    def _prepare(self) -> None:
        with np.errstate(divide="ignore"):
            self.log_pi = np.log(self.pi)
            self.log_A = np.log(self.A)
            self.log_B = np.log(self.B)
        self.tag_index = {t: i for i, t in enumerate(self.tags)}
        self.word_index = {w: i for i, w in enumerate(self.vocab)}
        self.unk_index = {u: len(self.vocab) + i for i, u in enumerate(self.unk_tokens)}
        self.columns = self.vocab + self.unk_tokens      # names of the emission columns

    # -------------------------------------------------------------- tagging
    def is_known(self, word: str) -> bool:
        return word in self.word_index

    def column(self, word: str) -> int:
        """Emission column of a word: its own if in V, else its unknown-word column."""
        idx = self.word_index.get(word)
        return self.unk_index[self.unk_of(word)] if idx is None else idx

    def encode(self, words: Sequence[str]) -> Tuple[List[int], List[bool]]:
        """Map words to emission columns; words outside V go to an unknown-word column."""
        return [self.column(w) for w in words], [w not in self.word_index for w in words]

    def trace(self, words: Sequence[str]) -> Tuple[ViterbiTrace, List[bool]]:
        obs, unknown = self.encode(words)
        return viterbi(obs, self.log_pi, self.log_A, self.log_B), unknown

    def predict(self, words: Sequence[str]) -> List[str]:
        if not words:
            return []
        tr, _ = self.trace(words)
        return [self.tags[i] for i in tr.path]

    def predict_with_unknown(self, words: Sequence[str]) -> Tuple[List[str], List[bool]]:
        if not words:
            return [], []
        tr, unknown = self.trace(words)
        return [self.tags[i] for i in tr.path], unknown

    # ---------------------------------------------------------- save / load
    def save(self, directory: Path, extra_meta: Optional[dict] = None) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        c = self.counts
        np.savez_compressed(
            directory / "hmm_params.npz",
            pi=self.pi, A=self.A, B=self.B,
            initial_counts=c.initial, transition_counts=c.transitions,
            emission_counts=c.emissions,
            tags=np.array(self.tags), vocab=np.array(self.vocab, dtype=str),
            unk_tokens=np.array(self.unk_tokens, dtype=str))
        meta = dict(self.meta, unk_token=UNK, **(extra_meta or {}))
        (directory / "model_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                                   encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "HMMTagger":
        directory = Path(directory)
        params = directory / "hmm_params.npz"
        if not params.exists():
            raise FileNotFoundError(
                f"{params} not found. Run python main.py train first.")
        meta = json.loads((directory / "model_meta.json").read_text(encoding="utf-8"))
        if meta.get("rare_retention", 0) or meta.get("unigram_weight", 0):
            raise ValueError("The saved model uses the previous estimation method. "
                             "Run python main.py train to refresh it.")
        data = np.load(params, allow_pickle=False)
        model = cls(data["tags"].tolist(), meta["alpha"], meta["unk_threshold"],
                    meta.get("unk_mode", "single"))
        if model.unk_mode == "verb_affixes":
            model.unk_tokens, model.unk_of = unk_tokens_for(model.unk_mode, meta["verb_classes"])
        if data["unk_tokens"].tolist() != model.unk_tokens:
            raise ValueError("Saved unknown-word columns do not match this model's class definitions.")
        model.vocab = data["vocab"].tolist()
        model.pi, model.A, model.B = data["pi"], data["A"], data["B"]
        model.counts = HMMCounts(model.tags, model.vocab, model.unk_tokens, data["initial_counts"],
                                 data["transition_counts"], data["emission_counts"],
                                 int(data["initial_counts"].sum()))
        model.meta = meta
        model._prepare()
        return model
