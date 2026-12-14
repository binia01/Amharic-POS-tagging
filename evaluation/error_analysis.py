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

These are hypotheses based on the training counts and local context.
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
        if sum(seen_tags.values()) == 1:
            causes.append("seen once in training")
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
                "gold_train_count": tag_counts.get(g, 0),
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


def verb_summary(records):
    """Use all tokens, including correct predictions, for precision and recall."""
    rows = []
    for source in dict.fromkeys(r["source"] for r in records):
        pairs = Counter((g, p) for r in records if r["source"] == source
                        for g, p in zip(r["gold"], r["pred"]))
        for tag in ("V", "VP", "VREL"):
            support = sum(n for (g, _), n in pairs.items() if g == tag)
            predicted = sum(n for (_, p), n in pairs.items() if p == tag)
            hits = pairs[tag, tag]
            rows.append({"source": source, "tag": tag, "support": support,
                         "predicted": predicted, "correct": hits, "false positives": predicted - hits,
                         "precision": hits / predicted if predicted else 0.0,
                         "recall": hits / support if support else 0.0,
                         "F1": 2 * hits / (support + predicted) if support + predicted else 0.0})
    return pd.DataFrame(rows)


def _explain(row) -> str:
    causes = set(row["causes"].split("; "))
    word, gold = row["word"], row["gold"]
    reasons = []
    if "unknown word" in causes:
        evidence = "absent from WIC training" if row["training_tags"] == "never seen" else "below the vocabulary cutoff"
        reasons.append(f"{word} was {evidence}. Its emission score pools evidence across forms, "
                       f"which can hide cues for {gold}.")
    elif "unseen word-tag pair" in causes:
        reasons.append(f"WIC training contains no {word}/{gold} pair. Only smoothing supplies "
                       f"probability for that emission.")
    elif "ambiguous word" in causes:
        reasons.append(f"Training assigns multiple tags to {word}. The local sequence favoured "
                       f"{row['predicted']} over the attested {gold} reading.")
    if "rare tag" in causes:
        reasons.append(f"Only {row['gold_train_count']} training tokens carry {gold}, "
                       "so estimates for that tag rely on few observations.")
    if "error propagation" in causes:
        reasons.append(f"The winning path enters from {row['previous_predicted']} instead of "
                       f"{row['previous_gold']}, changing the transition scores.")
    elif "first-order context" in causes:
        reasons.append("The initial distribution has no preceding context." if row["position"] == 1 else
                       f"The preceding tag {row['previous_gold']} was correct. A first-order transition "
                       "cannot directly represent a dependency on earlier tags.")
    if "tokenisation/preprocessing" in causes:
        reasons.append("The token contains a numeric or punctuation cue. Its boundaries affect which "
                       "training forms can match it.")
    if "domain shift" in causes:
        reasons.append("This GPAC usage may differ from WIC news. The source alone cannot establish the cause.")
    return " ".join(reasons)


def markdown_report(errors: pd.DataFrame, examples: pd.DataFrame, tuning: Optional[pd.DataFrame],
                    chosen: Optional[dict], md_table, verbs=None) -> str:
    out = ["# Task 7: Error analysis", "",
           "The explanations are hypotheses based on WIC training counts, the decoded path "
           "and the data source. Several factors can affect the same token.", ""]

    if verbs is not None and not verbs.empty:
        out += ["## Verb classification", "", md_table(verbs), ""]
        for row in verbs[verbs["tag"] == "VP"].to_dict("records"):
            out += [f"**{row['source']}** — The model predicted VP {row['predicted']} times. "
                    f"{row['correct']} matched the {row['support']} gold VP tokens. "
                    f"VP precision was {row['precision']:.2%}.", ""]
        if not errors.empty:
            fp = errors[(errors["source"] == "GPAC") & (errors["predicted"] == "VP")]
            if not fp.empty:
                out += ["### GPAC tokens incorrectly tagged VP", "",
                        "The table includes training evidence so reviewers can distinguish unseen forms "
                        "from possible differences in attachment conventions. WIC often tags subordinating "
                        "forms beginning with ሲ- and እንዲ- as VP. Review each occurrence in context "
                        "before drawing conclusions about the annotation.", "",
                        md_table(fp[["sentence_id", "position", "word", "gold", "unknown", "training_tags"]]), ""]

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
                f"- **Explanation:** {_explain(r)}", ""]

    out += ["## Smoothing and rare words", "",
            "Validation accuracy for every setting tried in Task 2:", ""]
    if tuning is not None and not tuning.empty:
        out += [md_table(tuning), ""]
    if chosen:
        out += [f"The selected model uses {chosen.get('unk_mode', 'single')} mode, "
                f"α = {chosen['alpha']} and k = {chosen['unk_threshold']}.", ""]
        out += ["Add-α gives unseen sentence starts, transitions and emissions positive probability. "
                "Larger α moves each distribution toward uniformity. This can dilute word-specific "
                "evidence, especially for B with its many columns. All training occurrences of forms "
                "seen at most k times contribute to unknown-word counts.", ""]
        if tuning is not None and not tuning.empty:
            same = tuning[(tuning["unk_mode"] == chosen["unk_mode"]) &
                          (tuning["unk_threshold"] == chosen["unk_threshold"])]
            results = [f"α = {r.alpha:g} ({r.val_accuracy:.2%})" for r in same.itertuples()]
            out += ["With mode and k held fixed, validation accuracy was " + ", ".join(results) + ". "
                    "All three distributions changed together, so these results measure their combined effect.", ""]

    out += ["## Improvement suggestions", "",
            "- **Second-order (trigram) HMM:** condition each tag on the two previous tags to "
            "address the first-order context errors (needs interpolation/back-off smoothing).",
            "- **Suffix-based unknown-word model:** estimate P(tag | last 1-4 characters) from rare "
            "training words, since Amharic inflection is mostly marked by affixes.",
            "- Review remaining VP → NP errors by prefix, including በመ-, ቢ- and ሲ-.",
            "- **Morphological segmentation:** split clitics (prepositions, conjunctions) before "
            "tagging; WIC's compound tags such as NP, VPC exist because they are attached.",
            "- **Character normalisation:** merge Amharic homophone letters (e.g. ሀ/ሐ/ኀ, ሰ/ሠ, አ/ዐ) "
            "to reduce spelling variation between WIC and GPAC.",
            "- **Discriminative taggers:** a CRF or neural tagger can use many overlapping features "
            "(affixes, neighbouring words) that an HMM cannot.",
            "- **More and cleaner annotated data:** WIC has annotation noise (see the Task 1 log).", ""]
    return "\n".join(out)
