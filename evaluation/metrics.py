"""
Task 5: token-level evaluation of a tagger against gold tags.

Reports
  * accuracy = correct / total, overall and separately for known and unknown
    words (unknown = not in the model's training vocabulary V, i.e. mapped to <UNK>)
  * precision, recall and F1 per tag
        P = TP / (TP + FP)   R = TP / (TP + FN)   F1 = 2PR / (P + R)
  * macro F1 (every tag weighted equally) and weighted F1 (weighted by the
    number of gold tokens of each tag); both are taken over the tags that
    occur in the gold data
  * a confusion matrix (gold rows x predicted columns), raw and
    row-normalised, and the five most frequent confusions

scikit-learn is used for the metric arithmetic only.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def _ordered(labels, order: Optional[Sequence[str]]) -> List[str]:
    if order is None:
        return sorted(labels)
    rank = {t: i for i, t in enumerate(order)}
    return sorted(labels, key=lambda t: (rank.get(t, len(rank)), t))


def evaluate(gold: List[List[str]], pred: List[List[str]], unknown: List[List[bool]],
             tag_order: Optional[Sequence[str]] = None) -> dict:
    g = np.array([t for s in gold for t in s])
    p = np.array([t for s in pred for t in s])
    u = np.array([x for s in unknown for x in s], dtype=bool)
    if not (len(g) == len(p) == len(u)):
        raise ValueError("gold, predicted and unknown sequences differ in length")

    correct = g == p
    result = {
        "tokens": int(len(g)),
        "accuracy": float(correct.mean()) if len(g) else 0.0,
        "known_tokens": int((~u).sum()),
        "known_accuracy": float(correct[~u].mean()) if (~u).any() else float("nan"),
        "unknown_tokens": int(u.sum()),
        "unknown_accuracy": float(correct[u].mean()) if u.any() else float("nan"),
        "unknown_share": float(u.mean()) if len(u) else 0.0,
    }

    gold_labels = _ordered(set(g), tag_order)
    # Preserve the complete inventory, including tags with no support in this split.
    inventory = set(tag_order) if tag_order is not None else set()
    all_labels = _ordered(inventory | set(g) | set(p), tag_order)

    prec, rec, f1, support = precision_recall_fscore_support(
        g, p, labels=all_labels, zero_division=0)
    predicted = [int((p == t).sum()) for t in all_labels]
    per_tag = pd.DataFrame({"tag": all_labels, "precision": prec, "recall": rec, "f1": f1,
                            "support": support.astype(int), "predicted": predicted})
    in_gold = per_tag["support"] > 0
    result["macro_f1"] = float(per_tag.loc[in_gold, "f1"].mean())
    result["weighted_f1"] = float(np.average(per_tag.loc[in_gold, "f1"],
                                             weights=per_tag.loc[in_gold, "support"]))
    result["per_tag"] = per_tag

    cm = confusion_matrix(g, p, labels=all_labels)
    cm_df = pd.DataFrame(cm, index=all_labels, columns=all_labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
    result["confusion"] = cm_df
    result["confusion_normalised"] = pd.DataFrame(cm_norm, index=all_labels, columns=all_labels)

    off = [(all_labels[i], all_labels[j], int(cm[i, j]), float(cm_norm[i, j]))
           for i in range(len(all_labels)) for j in range(len(all_labels))
           if i != j and cm[i, j] > 0]
    off.sort(key=lambda x: -x[2])
    result["top_confusions"] = pd.DataFrame(
        off[:5], columns=["gold", "predicted", "count", "share_of_gold_tag"])
    result["gold_labels"] = gold_labels
    return result


def summary_row(name: str, res: dict) -> dict:
    return {"system": name, "accuracy": res["accuracy"], "known_accuracy": res["known_accuracy"],
            "unknown_accuracy": res["unknown_accuracy"], "macro_f1": res["macro_f1"],
            "weighted_f1": res["weighted_f1"]}
