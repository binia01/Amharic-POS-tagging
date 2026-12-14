"""
Task 7: error analysis.

Every wrongly tagged token (WIC test set, and the manually tagged GPAC
sample when it exists) gets one or more *likely* causes from these rules:

  unknown word              the word is not in V and was mapped to <UNK>
  ambiguous word            the word appeared with 2+ different tags in training
  unseen word-tag pair      the word is known but never had the gold tag in
                            training, so B(gold, word) is only smoothing mass
  rare tag                  the gold tag has fewer than RARE_TAG_THRESHOLD
                            training tokens
  first-order context       the word is known and has been seen with the gold
                            tag, and the previous token was tagged correctly, so
                            one tag of context was not enough
  error propagation         the previous token was also tagged wrongly
  tokenisation/preprocessing  numbers, punctuation, or tokens with - / . inside
  domain shift              the sentence is from GPAC (general text) while the
                            model was trained on WIC news

The rules only suggest causes: the report should confirm them by reading the
examples. The generated markdown is a draft to edit, not a final analysis.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional

import pandas as pd

from data.tokenizer import is_number, is_punct


def likely_causes(i: int, words, gold, pred, unknown, source: str,
                  word_tags: Dict[str, Counter], tag_counts: Counter,
                  rare_threshold: int) -> List[str]:
    w, g = words[i], gold[i]
    causes = []
    if source == "GPAC":
        causes.append("domain shift")
    seen_tags = word_tags.get(w, Counter())
    if unknown[i]:
        causes.append("unknown word")
    else:
        if len(seen_tags) >= 2:
            causes.append("ambiguous word")
        if seen_tags.get(g, 0) == 0:
            causes.append("unseen word-tag pair")
    if tag_counts.get(g, 0) < rare_threshold:
        causes.append("rare tag")
    if i > 0 and pred[i - 1] != gold[i - 1]:
        causes.append("error propagation")
    elif not unknown[i] and seen_tags.get(g, 0) > 0:
        causes.append("first-order context")
    if is_number(w) or is_punct(w) or any(c in w for c in "-/."):
        causes.append("tokenisation/preprocessing")
    return causes


def collect_errors(records: List[dict], word_tags: Dict[str, Counter], tag_counts: Counter,
                   rare_threshold: int) -> pd.DataFrame:
    """records: dicts with source, sentence_id, words, gold, pred, unknown."""
    rows = []
    for r in records:
        for i, (g, p) in enumerate(zip(r["gold"], r["pred"])):
            if g == p:
                continue
            causes = likely_causes(i, r["words"], r["gold"], r["pred"], r["unknown"], r["source"],
                                   word_tags, tag_counts, rare_threshold)
            marked = r["words"][:i] + [f"[[{r['words'][i]}]]"] + r["words"][i + 1:]
            dist = word_tags.get(r["words"][i], Counter())
            rows.append({
                "source": r["source"], "sentence_id": r["sentence_id"], "position": i + 1,
                "word": r["words"][i], "gold": g, "predicted": p,
                "previous_gold": r["gold"][i - 1] if i else "<s>",
                "previous_predicted": r["pred"][i - 1] if i else "<s>",
                "unknown": bool(r["unknown"][i]),
                "training_tags": ", ".join(f"{t} {c}" for t, c in dist.most_common(5)) or "never seen",
                "causes": "; ".join(causes),
                "sentence": " ".join(marked),
            })
    return pd.DataFrame(rows)


def pick_examples(errors: pd.DataFrame, n_min: int = 10) -> pd.DataFrame:
    """Pick a varied set: at least one error for every cause and source, then fill up."""
    if errors.empty:
        return errors
    chosen = []
    for source in errors["source"].unique():
        for cause in ["unknown word", "ambiguous word", "unseen word-tag pair", "rare tag",
                      "first-order context", "error propagation",
                      "tokenisation/preprocessing", "domain shift"]:
            hit = errors[(errors["source"] == source) & errors["causes"].str.contains(cause, regex=False)
                         & ~errors.index.isin(chosen)]
            if not hit.empty:
                chosen.append(hit.index[0])
    rest = errors[~errors.index.isin(chosen)]
    # Fill with examples of the most frequent confusion pairs.
    pair_rank = rest.groupby(["gold", "predicted"]).size().sort_values(ascending=False)
    for (g, p) in pair_rank.index:
        if len(chosen) >= n_min:
            break
        chosen.append(rest[(rest["gold"] == g) & (rest["predicted"] == p)].index[0])
    return errors.loc[chosen]


def markdown_report(errors: pd.DataFrame, examples: pd.DataFrame, tuning: Optional[pd.DataFrame],
                    chosen: Optional[dict], md_table) -> str:
    out = ["# Task 7: Error analysis (draft)", "",
           "Generated by `python main.py errors`. Causes are assigned by simple rules "
           "(see `evaluation/error_analysis.py`) and are *likely* causes: check each example "
           "and edit the wording before it goes in the report.", ""]

    if errors.empty:
        out.append("No errors found.")
        return "\n".join(out)

    out += ["## Errors by source", ""]
    by_source = errors.groupby("source").size().rename("errors").reset_index()
    out += [md_table(by_source), ""]

    out += ["## How often each likely cause appears", "",
            "A token can have several causes, so the counts add up to more than the number of errors.", ""]
    cause_counts = Counter(c for cs in errors["causes"] for c in cs.split("; ") if c)
    cdf = pd.DataFrame(cause_counts.most_common(), columns=["cause", "errors"])
    cdf["share_of_errors"] = cdf["errors"] / len(errors)
    out += [md_table(cdf), ""]

    out += ["## Most frequent confusions", ""]
    pairs = (errors.groupby(["source", "gold", "predicted"])
             .agg(count=("word", "size"), example_words=("word", lambda s: ", ".join(pd.unique(s)[:5])))
             .reset_index().sort_values("count", ascending=False).head(15))
    out += [md_table(pairs), ""]

    out += ["## Analysed examples", "",
            "The word in [[double brackets]] is the error.", ""]
    for n, (_, r) in enumerate(examples.iterrows(), 1):
        out += [f"### Example {n} ({r['source']}, sentence {r['sentence_id']}, token {r['position']})", "",
                f"- **Sentence:** {r['sentence']}",
                f"- **Word:** {r['word']} ({'unknown, mapped to <UNK>' if r['unknown'] else 'known'})",
                f"- **Gold tag:** {r['gold']}   **Predicted:** {r['predicted']}",
                f"- **Previous token:** gold {r['previous_gold']}, predicted {r['previous_predicted']}",
                f"- **Tags this word had in training:** {r['training_tags']}",
                f"- **Likely cause(s):** {r['causes']}",
                "- **Explanation:** _write one or two sentences here_", ""]

    out += ["## Effect of smoothing (alpha) and the unknown-word threshold (k)", "",
            "Validation accuracy for every setting tried in Task 2:", ""]
    if tuning is not None and not tuning.empty:
        out += [md_table(tuning), ""]
    if chosen:
        out += [f"The chosen setting was unknown-word mode = {chosen.get('unk_mode', 'single')}, "
                f"alpha = {chosen['alpha']}, k = {chosen['unk_threshold']}. "
                "Large alpha flattens the emission distributions, which mostly hurts rare word-tag "
                "pairs (see 'unseen word-tag pair' above); a very small alpha makes the <UNK> "
                "column dominate the decision for unknown words. Compare the rows above to say how "
                "sensitive this model is.", ""]

    out += ["## Improvement suggestions", "",
            "- **Second-order (trigram) HMM:** condition each tag on the two previous tags to "
            "address the first-order context errors (needs interpolation/back-off smoothing).",
            "- **Suffix-based unknown-word model:** estimate P(tag | last 1-4 characters) from rare "
            "training words, since Amharic inflection is mostly marked by affixes.",
            "- **Several unknown-word classes:** separate <UNK> tokens for numbers, words with "
            "prepositional prefixes (በ-, ከ-, ለ-, የ-), and others.",
            "- **Morphological segmentation:** split clitics (prepositions, conjunctions) before "
            "tagging; WIC's compound tags such as NP, VPC exist because they are attached.",
            "- **Character normalisation:** merge Amharic homophone letters (e.g. ሀ/ሐ/ኀ, ሰ/ሠ, አ/ዐ) "
            "to reduce spelling variation between WIC and GPAC.",
            "- **Discriminative taggers:** a CRF or neural tagger can use many overlapping features "
            "(affixes, neighbouring words) that an HMM cannot.",
            "- **More and cleaner annotated data:** WIC has annotation noise (see the Task 1 log).", ""]
    return "\n".join(out)
