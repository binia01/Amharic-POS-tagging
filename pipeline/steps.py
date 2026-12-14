"""
The pipeline, one function per step. `python main.py all` runs them in order.

    preprocess  Task 1  parse WIC, log decisions, split by article
    tune        Task 2  choose HMM settings on the validation set
    train       Task 2  estimate pi, A, B on the training set and save them
    evaluate    Task 5  test-set evaluation, baseline, confusion matrix
    viterbi     Task 3  worked example, underflow demo, tagged examples
    demo        Task 4  tag sentences that are not in WIC
    gpac        Task 6  tag 500+ GPAC sentences, make the manual-annotation sheet
    gpac-eval   Task 6  score the model against the manual GPAC annotation
    errors      Task 7  error analysis
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

import config as C
from data.download import ensure_gpac, ensure_wic
from data.gpac import extract_sentences, manual_tokens, read_annotation, read_sample
from data.tokenizer import is_punct, tokenize
from data.tsv import read_tsv, write_tsv
from data.wic import TAG_DESCRIPTIONS, WIC_TAGS, corpus_stats, load_split, parse_wic, save_split, split_articles
from evaluation import error_analysis as EA
from evaluation.baseline import MostFrequentTagBaseline
from evaluation.metrics import evaluate as score, summary_row
from hmm.model import UNK, HMMTagger
from hmm.viterbi import viterbi
from pipeline import plots
from pipeline.report import md_table, pct, read_csv, save_csv, write_md

R = C.RESULTS_DIR
F = C.FIGURES_DIR
CHOSEN = C.MODEL_DIR / "chosen_hyperparameters.json"
TEST_PREDICTIONS = R / "test_predictions.tsv"
MANUAL_1 = C.MANUAL_DIR / "gpac_manual_annotator1.tsv"
MANUAL_2 = C.MANUAL_DIR / "gpac_manual_annotator2.tsv"
MANUAL_PRED = C.MANUAL_DIR / "gpac_manual_predictions.tsv"
MANUAL_GOLD = C.MANUAL_DIR / "gpac_manual_gold.tsv"
MANUAL_GOLD_ORIGINAL = C.MANUAL_DIR / "gpac_manual_gold_original.tsv"
GOLD_CORRECTIONS = C.MANUAL_DIR / "gold_corrections.tsv"
DISAGREEMENTS = C.MANUAL_DIR / "disagreements.tsv"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _setup() -> None:
    random.seed(C.SEED)
    np.random.seed(C.SEED)
    for d in (C.PROCESSED_DIR, C.MODEL_DIR, R, F, C.GPAC_DIR, C.MANUAL_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _header(title: str) -> None:
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


def _split(name: str):
    path = C.PROCESSED_DIR / f"{name}.tsv"
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run: python main.py preprocess")
    return load_split(path)


def _pairs(rows):
    return [(w, t) for _, w, t in rows]


def _model() -> HMMTagger:
    try:
        return HMMTagger.load(C.MODEL_DIR)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc))


# ---------------------------------------------------------------------------
# Task 1
# ---------------------------------------------------------------------------

def preprocess() -> None:
    _header("Task 1: preprocessing WIC")
    _setup()
    wic_path = ensure_wic(C.RAW_DIR)
    docs, log = parse_wic(wic_path)
    split = split_articles(docs, C.SPLIT_SHARES, C.SEED)
    doc_split = {i: name for name, idx in split.items() for i in idx}

    per_split = {name: [] for name in split}
    sentence_rows = []
    sid = 0
    for i, doc in enumerate(docs):
        for sent in doc["sentences"]:
            sid += 1
            per_split[doc_split[i]].append((sid, sent))
            sentence_rows.append((sid, doc["doc_id"], doc_split[i], len(sent)))

    for name, sents in per_split.items():
        save_split(C.PROCESSED_DIR / f"{name}.tsv", sents)
    write_tsv(C.PROCESSED_DIR / "sentences.tsv", ["sentence_id", "doc_id", "split", "tokens"], sentence_rows)
    (C.PROCESSED_DIR / "split_articles.json").write_text(json.dumps({
        "seed": C.SEED, "shares": C.SPLIT_SHARES,
        **{name: [docs[i]["doc_id"] for i in idx] for name, idx in split.items()}},
        indent=1, ensure_ascii=False), encoding="utf-8")

    # Summary table
    rows = [{"subset": name, **corpus_stats([s for _, s in per_split[name]], len(split[name]))}
            for name in ("train", "val", "test")]
    everything = [s for name in ("train", "val", "test") for _, s in per_split[name]]
    rows.append({"subset": "overall", **corpus_stats(everything, len(docs))})
    summary = pd.DataFrame(rows)
    save_csv(summary, R / "task1_corpus_summary.csv")

    # Tag inventory
    overall = Counter(t for s in everything for _, t in s)
    train_counts = Counter(t for _, s in per_split["train"] for _, t in s)
    total = sum(overall.values())
    inventory = pd.DataFrame([{
        "tag": t, "description": TAG_DESCRIPTIONS[t], "count": overall.get(t, 0),
        "share": overall.get(t, 0) / total, "train_count": train_counts.get(t, 0)}
        for t in WIC_TAGS]).sort_values("count", ascending=False)
    save_csv(inventory, R / "task1_tag_inventory.csv")
    plots.tag_distribution(inventory, F / "tag_distribution.png")

    log_df = log.to_frame()
    save_csv(log_df, R / "task1_preprocessing_log.csv")
    info_df = pd.DataFrame(list(log.info.items()), columns=["line type", "lines"])

    md = [
        "# Task 1: Corpus preprocessing", "",
        f"Source file: `{wic_path.name}` (LINDAT/CLARIAH-CZ, http://hdl.handle.net/11234/1-2593). "
        f"Random seed for the split: **{C.SEED}**.", "",
        "## WIC format (as inspected)", "",
        "- One token per line: `word<TAB>POS tag<TAB>SERA transliteration`; only the first two columns are used.",
        "- `<doc id=\"...\">` starts an article; there is no closing `</doc>`.",
        "- `<title>` ... `</title>` wrap the headline, which is tagged like body text and kept as its own sentence.",
        "- `<dateline ... />` holds article metadata (place and date) and has no tokens.",
        "- There are **no sentence tags**: sentences end after ። ? ! ፧, at `</title>`, and at the end of an article.",
        "- Punctuation tokens are ordinary lines tagged `PUNC` and are **kept**, because they mark boundaries.", "",
        "Lines read:", "", md_table(info_df), "",
        "## Preprocessing decisions that changed the corpus", "",
        "The tokeniser rules are in `data/tokenizer.py`; the same rules are used for new text in "
        "the tagger and for GPAC.", "",
        md_table(log_df), "",
        "The original WIC tagset is kept: no tags were renamed or merged.", "",
        "## Corpus statistics (after preprocessing)", "",
        "The split is by article (80/10/10 of articles), so no article contributes to two subsets.", "",
        md_table(summary), "",
        "## Tag inventory", "",
        md_table(inventory, floatfmt=".4f"), "",
        "Files: `outputs/processed/{train,val,test}.tsv` (columns sentence_id, word, tag), "
        "`outputs/processed/sentences.tsv` (sentence to article), "
        "`outputs/processed/split_articles.json` (article ids per subset).",
    ]
    write_md(R / "task1_preprocessing.md", md)
    print(summary.to_string(index=False))
    print(f"\nPreprocessing decisions: {len(log_df)} kinds; see {R / 'task1_preprocessing.md'}")


# ---------------------------------------------------------------------------
# Task 2
# ---------------------------------------------------------------------------

def _settings():
    for mode in C.UNK_MODES:
        for k in C.UNK_THRESHOLDS:
            for alpha in C.ALPHAS:
                yield dict(unk_mode=mode, unk_threshold=k, alpha=alpha)


def _select_setting(rows):
    best = max(range(len(rows)), key=lambda i: (rows[i]["val_accuracy"], rows[i]["val_macro_f1"]))
    rule = ("Highest validation token accuracy wins. Ties use higher validation macro F1, "
            "then the first setting in the configured grid.")
    return best, rule


def tune() -> None:
    _header("Task 2: choosing HMM settings on the validation set")
    _setup()
    train, val = _pairs(_split("train")), _pairs(_split("val"))
    gold = [t for _, t in val]
    rows = []
    settings = list(_settings())
    for params in settings:
        model = HMMTagger(WIC_TAGS, **params).fit(train)
        pred, unk = zip(*(model.predict_with_unknown(w) for w, _ in val))
        res = score(gold, list(pred), list(unk), WIC_TAGS)
        verbs = res["per_tag"].set_index("tag").reindex(["V", "VP", "VREL"]).fillna(0)
        rows.append({**params, "vocab_size": len(model.vocab),
                     "val_vp_precision": float(verbs.loc["VP", "precision"]),
                     "val_v_recall": float(verbs.loc["V", "recall"]),
                     "val_vrel_recall": float(verbs.loc["VREL", "recall"]),
                     "val_verb_f1": float(verbs["f1"].mean()),
                     "val_accuracy": res["accuracy"], "val_known_accuracy": res["known_accuracy"],
                     "val_unknown_accuracy": res["unknown_accuracy"],
                     "val_unknown_share": res["unknown_share"], "val_macro_f1": res["macro_f1"]})
        print(f"  {params}  accuracy={res['accuracy']:.4f}  "
              f"unknown-word accuracy={res['unknown_accuracy']:.4f}  macro F1={res['macro_f1']:.4f}")
    df = pd.DataFrame(rows)
    best, rule = _select_setting(rows)
    chosen = {**settings[best], "val_accuracy": rows[best]["val_accuracy"],
              "val_macro_f1": rows[best]["val_macro_f1"],
              "val_verb_f1": rows[best]["val_verb_f1"], "chosen_by": rule, "grid": settings}
    CHOSEN.write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    save_csv(df, R / "task2_tuning.csv")
    plots.tuning(df, F / "tuning.png")
    description = (
        "Each candidate uses the same α for π, A and B. Every training word of frequency ≤ k "
        "is replaced before counting emissions. Single mode pools these words into one `<UNK>` "
        "column. Affixes uses surface classes. Verb_affixes refines those classes with prefixes "
        "and endings learned from rare WIC training forms. Verb metrics are diagnostic only."
    )
    write_md(R / "task2_tuning.md", [
        "# Task 2 — Validation results", "", description, "",
        "All candidates use the same WIC training and validation splits. " + rule, "", md_table(df), "",
        f"**Chosen settings** `{settings[best]}`", "",
        f"Validation accuracy **{pct(chosen['val_accuracy'])}**, macro F1 {chosen['val_macro_f1']:.4f}.", "",
        "![tuning](../figures/tuning.png)"])
    print(f"Chosen {settings[best]}  validation accuracy {pct(chosen['val_accuracy'])}, "
          f"macro F1 {chosen['val_macro_f1']:.4f}")


def train() -> None:
    _header("Task 2: estimating π, A and B")
    _setup()
    chosen = json.loads(CHOSEN.read_text(encoding="utf-8")) if CHOSEN.exists() else {}
    settings = list(_settings())
    if chosen.get("grid") != settings or not any(
            all(chosen.get(k) == value for k, value in params.items()) for params in settings):
        print("No matching tuning results. Selecting settings on WIC validation data.")
        tune()
        chosen = json.loads(CHOSEN.read_text(encoding="utf-8"))
    train_rows = _pairs(_split("train"))
    model = HMMTagger(WIC_TAGS, chosen["alpha"], chosen["unk_threshold"],
                      chosen["unk_mode"]).fit(train_rows)
    model.save(C.MODEL_DIR, {"seed": C.SEED, "trained_on": "train split (80% of articles)",
                             "chosen_by": chosen["chosen_by"]})
    tags = model.tags
    c = model.counts

    pi_df = pd.DataFrame({"tag": tags, "count_sentence_starts": c.initial.astype(int), "pi": model.pi})
    save_csv(pi_df, C.MODEL_DIR / "pi.csv")
    save_csv(pd.DataFrame(model.A, index=tags, columns=tags), C.MODEL_DIR / "transitions.csv", index=True)
    save_csv(pd.DataFrame(c.transitions.astype(int), index=tags, columns=tags),
             C.MODEL_DIR / "transition_counts.csv", index=True)
    emissions = pd.DataFrame(model.B.T, index=model.columns, columns=tags)
    emissions.index.name = "word"
    emissions.to_csv(C.MODEL_DIR / "emissions_full.csv.gz", compression="gzip", encoding="utf-8")
    (C.MODEL_DIR / "vocabulary.txt").write_text("\n".join(model.vocab) + "\n", encoding="utf-8")

    words = model.columns
    top_rows = []
    for ti, t in enumerate(tags):
        order = np.argsort(-model.B[ti])[:10]
        for rank, wi in enumerate(order, 1):
            top_rows.append({"tag": t, "rank": rank, "word": words[wi],
                             "count": int(c.emissions[ti, wi]), "probability": float(model.B[ti, wi])})
    top = pd.DataFrame(top_rows)
    save_csv(top, R / "task2_top_emissions.csv")

    plots.heatmap(pd.DataFrame(model.A, index=tags, columns=tags), F / "transition_heatmap.png",
                  "Transition probabilities A(t' → t)", "next tag t", "previous tag t'")
    plots.initial_probabilities(pd.Series(model.pi, index=tags), F / "initial_probabilities.png")

    top5 = (top[top["rank"] <= 5]
            .assign(item=lambda d: d["word"] + " (" + d["probability"].map("{:.3f}".format) + ")")
            .groupby("tag", sort=False)["item"].agg(", ".join)
            .rename("top 5 words (B)").reset_index())
    meta = model.meta
    U = len(model.unk_tokens)
    if model.unk_mode == "single":
        unk_text = (f"|V| = {len(model.vocab):,} (+1 for {UNK}). "
                    f"{meta['train_tokens_mapped_to_unk']:,} training tokens (frequency ≤ k) were replaced by {UNK}.")
        emission_text = ("- **Emission** B(t, w) = (C(t, w) + α) / (C(t) + α(|V| + 1)): the +1 is the extra "
                         f"{UNK} column, which also receives the counts of rare training words.")
        class_table = []
    else:
        unk_text = (f"|V| = {len(model.vocab):,} (+{U} unknown-word classes). "
                    f"{meta['train_tokens_mapped_to_unk']:,} training tokens (frequency ≤ k) were replaced by "
                    "their unknown-word class.")
        if model.unk_mode == "verb_affixes":
            unk_text += (f" The model learned {len(meta['verb_classes'])} additional groups from "
                         "WIC training words using prefixes and endings associated with verb tags.")
        emission_text = (f"- **Emission** B(t, w) = (C(t, w) + α) / (C(t) + α(|V| + U)), U = {U}: the optional "
                         "extension of the specification. Instead of one <UNK> column there is one column per "
                         "unknown-word class (punctuation, digits, Latin letters, Amharic prefix group × suffix "
                         "group; `hmm/estimation.py`). With U = 1 this is exactly the |V| + 1 formula.")
        unk_counts = c.emissions[:, len(model.vocab):]
        best_tag = [tags[int(np.argmax(unk_counts[:, j]))] if unk_counts[:, j].sum() else "—"
                    for j in range(U)]
        cls_df = pd.DataFrame({"class": model.unk_tokens, "count mass": unk_counts.sum(axis=0),
                               "most frequent tag": best_tag})
        class_table = ["## Unknown-word classes", "",
                       "Counts contributed by rare words and the most frequent tag for each class", "",
                       md_table(cls_df[cls_df["count mass"] > 0].sort_values("count mass",
                                                                                ascending=False)), ""]
    write_md(R / "task2_parameters.md", [
        "# Task 2: HMM parameters", "",
        f"Estimated from the training split only: {meta['train_sentences']:,} sentences, "
        f"{meta['train_tokens']:,} tokens. α = {model.alpha}, k = {model.unk_threshold}, "
        f"unknown-word mode = {model.unk_mode}, |T| = {len(tags)}, " + unk_text, "",
        "## Estimates", "",
        "- **Initial** π(t) = (C(t₁ = t) + α) / (C(sentences) + α|T|): how often a sentence starts with t.",
        "- **Transition** A(t′ → t) = (C(t′, t) + α) / (C(t′, ·) + α|T|), where C(t′, ·) counts t′ only "
        "where it has a successor inside the same sentence. No transition is counted across sentences.",
        emission_text,
        "- Without smoothing (α = 0) any unseen event has probability 0 (log = −∞) and blocks every "
        "Viterbi path through it; add-α gives every event a small non-zero probability.", "",
        "## π (initial probabilities)", "", md_table(pi_df.sort_values("pi", ascending=False)), "",
        "## A (transitions)", "",
        "Full |T| × |T| matrix: `../model/transitions.csv` (counts in `transition_counts.csv`).", "",
        "![transitions](../figures/transition_heatmap.png)", "",
        "## B (emissions): top words per tag", "",
        "Full matrix: `../model/emissions_full.csv.gz`; top 10 per tag: `task2_top_emissions.csv`.", "",
        md_table(top5), "", *class_table])
    print(f"Saved model to {C.MODEL_DIR}  (|T|={len(tags)}, |V|={len(model.vocab):,}, "
          f"alpha={model.alpha}, k={model.unk_threshold}, unknown words: {model.unk_mode})")


# ---------------------------------------------------------------------------
# Task 5
# ---------------------------------------------------------------------------

def evaluate(test=None) -> None:
    _header("Task 5: evaluation on the WIC test set")
    _setup()
    model = _model()
    train_rows = _pairs(_split("train"))
    if test is None:
        test = _split("test")
    gold = [t for _, _, t in test]

    hmm_pred, unknown = [], []
    for _, words, _ in test:
        p, u = model.predict_with_unknown(words)
        hmm_pred.append(p)
        unknown.append(u)
    baseline = MostFrequentTagBaseline().fit(train_rows)
    base_pred = [baseline.predict(w) for _, w, _ in test]

    r_hmm = score(gold, hmm_pred, unknown, WIC_TAGS)
    r_base = score(gold, base_pred, unknown, WIC_TAGS)

    write_tsv(TEST_PREDICTIONS, ["sentence_id", "position", "word", "gold", "hmm", "baseline", "unknown"],
              ((sid, i + 1, w, g, h, b, int(u))
               for (sid, words, gtags), htags, btags, unk in zip(test, hmm_pred, base_pred, unknown)
               for i, (w, g, h, b, u) in enumerate(zip(words, gtags, htags, btags, unk))))

    summary = pd.DataFrame([summary_row("HMM + Viterbi", r_hmm),
                            summary_row("Most-frequent-tag baseline", r_base)])
    save_csv(summary, R / "task5_summary.csv")
    comparison = pd.DataFrame({
        "system": ["HMM + Viterbi", "Most-frequent-tag baseline", "difference (HMM − baseline)"],
        "accuracy": [r_hmm["accuracy"], r_base["accuracy"], r_hmm["accuracy"] - r_base["accuracy"]],
        "macro_f1": [r_hmm["macro_f1"], r_base["macro_f1"], r_hmm["macro_f1"] - r_base["macro_f1"]]})
    save_csv(comparison, R / "task5_baseline_comparison.csv")

    per_tag = r_hmm["per_tag"].merge(r_base["per_tag"][["tag", "precision", "recall", "f1"]],
                                     on="tag", how="left", suffixes=("_hmm", "_baseline"))
    per_tag["description"] = per_tag["tag"].map(TAG_DESCRIPTIONS)
    save_csv(per_tag, R / "task5_per_tag.csv")
    save_csv(r_hmm["confusion"], R / "task5_confusion_counts.csv", index=True)
    save_csv(r_hmm["confusion_normalised"], R / "task5_confusion_normalised.csv", index=True)
    save_csv(r_hmm["top_confusions"], R / "task5_top_confusions.csv")
    plots.heatmap(r_hmm["confusion_normalised"], F / "confusion_matrix.png",
                  "Confusion matrix, row-normalised (WIC test set)", "predicted tag", "gold tag",
                  cmap="rocket_r", vmax=1.0)
    plots.per_tag_f1(per_tag, F / "per_tag_f1.png")

    overall = pd.DataFrame([
        {"measure": "accuracy (all tokens)", "value": r_hmm["accuracy"], "tokens": r_hmm["tokens"]},
        {"measure": "accuracy (known words)", "value": r_hmm["known_accuracy"], "tokens": r_hmm["known_tokens"]},
        {"measure": "accuracy (unknown words → <UNK>)", "value": r_hmm["unknown_accuracy"],
         "tokens": r_hmm["unknown_tokens"]},
        {"measure": "macro F1 (gold-supported tags weighted equally)", "value": r_hmm["macro_f1"], "tokens": r_hmm["tokens"]},
        {"measure": "weighted F1 (by tag frequency)", "value": r_hmm["weighted_f1"], "tokens": r_hmm["tokens"]},
    ])
    reliable = per_tag[per_tag["support"] >= 20].sort_values("f1_hmm", ascending=False)
    best3, worst3 = reliable.head(3), reliable.tail(3).iloc[::-1]
    unk_by_tag = (pd.DataFrame({"gold": [t for s in gold for t in s],
                                "unknown": [u for s in unknown for u in s]})
                  .groupby("gold")["unknown"].mean())

    def describe(rows):
        return [f"- **{r.tag}** ({r.description}): F1 {r.f1_hmm:.3f}, {int(r.support)} test tokens, "
                f"{pct(unk_by_tag.get(r.tag, 0.0))} of them unknown words" for r in rows.itertuples()]

    write_md(R / "task5_evaluation.md", [
        "# Task 5: Evaluation on the WIC test set", "",
        "Settings were selected on WIC validation data. This test split has been evaluated previously. "
        "Unknown words are words outside the training vocabulary V (mapped to <UNK>).", "",
        "## Overall", "", md_table(overall), "",
        "## Baseline comparison", "",
        "Baseline: every word seen in training gets its most frequent training tag, including words the "
        "HMM maps to <UNK> because they occur only k times; words never seen in training get the most "
        f"frequent tag overall ({baseline.default_tag}). Known and unknown are counted with the HMM's "
        "vocabulary V for both systems, so they are scored on the same tokens.", "",
        md_table(comparison), "",
        md_table(summary), "",
        "## Per-tag precision, recall and F1", "",
        md_table(per_tag[["tag", "description", "support", "predicted", "precision_hmm", "recall_hmm",
                          "f1_hmm", "f1_baseline"]]), "",
        "![per-tag F1](../figures/per_tag_f1.png)", "",
        "## Confusion matrix", "",
        "Row-normalised (rows with gold tokens sum to 1, absent tags have zero rows): `task5_confusion_normalised.csv`; raw counts: "
        "`task5_confusion_counts.csv`.", "",
        "![confusion](../figures/confusion_matrix.png)", "",
        "### Five most frequent confusions", "", md_table(r_hmm["top_confusions"]), "",
        "## Interpretation", "",
        "Best tags (at least 20 test tokens):", "", *describe(best3), "",
        "Worst tags (at least 20 test tokens):", "", *describe(worst3), "",
        f"The HMM is {100 * (r_hmm['accuracy'] - r_base['accuracy']):+.2f} accuracy points and "
        f"{r_hmm['macro_f1'] - r_base['macro_f1']:+.3f} macro F1 away from the baseline. "
        "The models differ in their use of context and word forms. Known-word accuracy "
        f"{pct(r_hmm['known_accuracy'])} vs unknown-word accuracy {pct(r_hmm['unknown_accuracy'])} "
        "measures the gap between word-specific and pooled emissions. Predictable forms and "
        "consistent local contexts can make tags easier. Rare forms share an emission column "
        "with other words, and a single preceding tag can leave ambiguity unresolved."])

    print(overall.to_string(index=False))
    print()
    print(comparison.to_string(index=False))


# ---------------------------------------------------------------------------
# Task 3
# ---------------------------------------------------------------------------

def _sci(x: int) -> str:
    """1.9 × 10^37 style for very large counts."""
    e = len(str(x)) - 1
    return f"{x / 10 ** e:.1f} × 10^{e}"


def _fmt(x: float) -> str:
    return "−∞" if np.isneginf(x) else f"{x:.4f}"


def _brute_force(obs, log_pi, log_A, log_B, limit: int = 5_000_000):
    """Score every possible tag sequence directly, without dynamic programming.

    log P(t, w) = log π(t1) + log B(t1, w1) + Σᵢ [log A(tᵢ₋₁ → tᵢ) + log B(tᵢ, wᵢ)].
    Used only to check the worked example. Returns (best path, best score,
    number of sequences), or None when |T|^n is too large to list.
    """
    n_tags, n = len(log_pi), len(obs)
    if n_tags ** n > limit:
        return None
    scores = log_pi + log_B[:, obs[0]]                    # one array axis per position
    for i in range(1, n):
        scores = scores[..., :, None] + log_A + log_B[:, obs[i]]
    best = int(np.argmax(scores))
    path = [int(x) for x in np.unravel_index(best, scores.shape)]
    return path, float(scores.flat[best]), n_tags ** n


def _test_texts(test=None):
    """The worked example, duplicate check and coverage comparison need only words."""
    rows = _split("test") if test is None else test
    return {sid: words for sid, words, _ in rows}


def viterbi_demo(sentence: Optional[str] = None, restrict_tags: Optional[Sequence[str]] = None,
                 *, test_texts=None) -> None:
    _header("Task 3: Viterbi worked example and underflow demonstration")
    _setup()
    model = _model()
    words = tokenize(sentence or C.TRACE_SENTENCE)
    if not words:
        raise SystemExit("The worked example needs at least one token.")
    origin = "command line" if sentence else "fixed WIC example"
    full_tags = model.predict(words)
    if not sentence and not restrict_tags:
        # Retain the winning path and model order for deterministic tie breaking.
        selected = set(C.TRACE_TAGS).union(full_tags)
        restrict_tags = [tag for tag in model.tags if tag in selected]

    # ---- tag subset (optional, for a hand trace on paper) ---------------
    if restrict_tags:
        bad = [t for t in restrict_tags if t not in model.tag_index]
        if bad:
            raise SystemExit(f"Unknown tags: {bad}")
        idx = [model.tag_index[t] for t in restrict_tags]
    else:
        idx = list(range(len(model.tags)))
    tags = [model.tags[i] for i in idx]
    log_pi = model.log_pi[idx]
    log_A = model.log_A[np.ix_(idx, idx)]
    log_B = model.log_B[idx]
    obs, unknown = model.encode(words)
    tr = viterbi(obs, log_pi, log_A, log_B)
    out_tags = [tags[i] for i in tr.path]
    n = len(words)

    md = ["# Task 3: Viterbi worked example", "",
          f"Sentence ({origin}): **{' '.join(words)}**", "",
          "Log scores use natural logarithms. Positions are numbered 1..n as in the specification.", ""]
    if restrict_tags:
        md += [f"State space restricted to {len(tags)} tags for a hand trace: {', '.join(tags)}. "
               "Probabilities are the full model's, not renormalised.", ""]
    obs_rows = [{"position": i + 1, "word": w,
                 "column in B": (f"{model.columns[o]} (unknown word)" if u else f"V[{o}]")}
                for i, (w, o, u) in enumerate(zip(words, obs, unknown))]
    md += ["## Words and emission columns", "", md_table(pd.DataFrame(obs_rows)), ""]

    md += ["## Parameters used", "", "### π and B", ""]
    pb = pd.DataFrame({"tag": tags, "π(t)": np.exp(log_pi), "log π(t)": log_pi})
    for i, w in enumerate(words):
        pb[f"B(t, w{i + 1}={w})"] = model.B[idx, obs[i]]
        pb[f"log B(t, w{i + 1}={w})"] = log_B[:, obs[i]]
    md += [md_table(pb, floatfmt=".7g"), ""]
    if len(tags) <= 10:
        md += ["### A (rows t′ → columns t)", "",
               md_table(pd.DataFrame(np.exp(log_A), index=tags, columns=tags), index=True, floatfmt=".7g"), ""]
        a_df = pd.DataFrame(log_A, index=tags, columns=tags)
        md += ["### log A (rows t′ → columns t)", "", md_table(a_df, index=True), ""]
    else:
        md += ["### A", "", "The full transition matrix is in `outputs/model/transitions.csv`; the entry "
               "log A(ψ → t) used for every cell is shown in the recursion tables below. All "
               "candidate scores are in `task3_candidates_i<k>.csv`.", ""]

    # ---- step 1 ---------------------------------------------------------
    init = pd.DataFrame({"tag": tags, "log π(t)": log_pi, "log B(t, w1)": log_B[:, obs[0]],
                         "δ1(t)": tr.delta[0]})
    md += ["## 1. Initialisation", "", "δ₁(t) = log π(t) + log B(t, w₁)", "", md_table(init), ""]

    # ---- step 2 ---------------------------------------------------------
    md += ["## 2. Recursion", "",
           "δᵢ(t) = maxₜ′ [δᵢ₋₁(t′) + log A(t′ → t)] + log B(t, wᵢ); ψᵢ(t) = the maximising t′.", ""]
    for i in range(1, n):
        cand = tr.delta[i - 1][:, None] + log_A
        save_csv(pd.DataFrame(cand, index=tags, columns=tags), R / f"task3_candidates_i{i + 1}.csv", index=True)
        best_prev = tr.psi[i]
        step = pd.DataFrame({
            "tag t": tags,
            "ψ (best t′)": [tags[j] for j in best_prev],
            "δ(t′)": [tr.delta[i - 1][j] for j in best_prev],
            "log A(t′→t)": [log_A[j, k] for k, j in enumerate(best_prev)],
            "max": [cand[j, k] for k, j in enumerate(best_prev)],
            f"log B(t, w{i + 1})": log_B[:, obs[i]],
            f"δ{i + 1}(t)": tr.delta[i]})
        md += [f"### Position {i + 1}: {words[i]}", "", md_table(step), ""]

    delta_df = pd.DataFrame(tr.delta.T, index=tags, columns=[f"{i + 1}:{w}" for i, w in enumerate(words)])
    psi_df = pd.DataFrame([[tags[j] for j in tr.psi[i]] for i in range(1, n)],
                          index=[f"{i + 1}:{words[i]}" for i in range(1, n)], columns=tags).T
    md += ["### δ matrix (all positions)", "", md_table(delta_df, index=True), "",
           "### Backpointer matrix ψ", "", md_table(psi_df, index=True), ""]

    # ---- steps 3 and 4 --------------------------------------------------
    md += ["## 3. Termination", "",
           f"tₙ* = argmaxₜ δ{n}(t) = **{out_tags[-1]}**, log P(t*, w) = {tr.score:.4f}", "",
           "## 4. Backtracking", ""]
    md.append(f"- position {n}: t* = {out_tags[-1]} (from termination)")
    for i in range(n - 1, 0, -1):
        md.append(f"- position {i}: t* = ψ{i + 1}({out_tags[i]}) = {out_tags[i - 1]}")
    result = pd.DataFrame({"position": range(1, n + 1), "word": words, "Viterbi tag": out_tags,
                           "unknown": ["yes" if u else "" for u in unknown]})
    md += ["", "## Output", "", md_table(result), ""]
    if restrict_tags:
        md.append(f"Full-tagset model output for comparison: {' '.join(full_tags)}"
                  f" ({'same' if full_tags == out_tags else 'different'}).")
    else:
        md.append(f"Check: `HMMTagger.predict` gives {' '.join(full_tags)} — "
                  f"{'matches' if full_tags == out_tags else 'DOES NOT match'} the trace above.")
    md += ["", "Complexity: O(n·|T|²) time and O(n·|T|) memory "
           f"(here n = {n}, |T| = {len(tags)}: {(n - 1) * len(tags) ** 2:,} transition candidates)."]

    # ---- check by brute force -------------------------------------------
    checks = [(f"{len(tags)} tags (this trace)" if restrict_tags else f"all {len(tags)} tags",
               tags, log_pi, log_A, log_B, list(tr.path), tr.score)]
    if restrict_tags:
        tr_full, _ = model.trace(words)
        checks.append((f"all {len(model.tags)} tags (full model)", model.tags, model.log_pi,
                       model.log_A, model.log_B, list(tr_full.path), tr_full.score))
    rows, verdicts = [], []
    for label, names, lp, la, lb, v_path, v_score in checks:
        bf = _brute_force(obs, lp, la, lb)
        if bf is None:
            rows.append({"state space": label, "possible tag sequences": f"{len(names) ** n:,}",
                         "Viterbi candidate scores": f"{(n - 1) * len(names) ** 2:,}",
                         "best sequence (brute force)": "too many to list", "log P": "",
                         "same as Viterbi?": "not checked"})
            continue
        b_path, b_score, count = bf
        same = ("yes" if b_path == v_path else
                "same score (tie)" if np.isclose(b_score, v_score) else "NO")
        verdicts.append(same)
        rows.append({"state space": label, "possible tag sequences": f"{count:,}",
                     "Viterbi candidate scores": f"{(n - 1) * len(names) ** 2:,}",
                     "best sequence (brute force)": " ".join(names[j] for j in b_path),
                     "log P": f"{b_score:.4f}", "same as Viterbi?": same})
    big_n, n_tags = 25, len(model.tags)
    md += ["", "## 5. Check by brute force", "",
           "Viterbi never lists whole tag sequences. To confirm that it still finds the best one, "
           "every possible tag sequence was scored directly:", "",
           "log P(t, w) = log π(t₁) + log B(t₁, w₁) + Σᵢ [log A(tᵢ₋₁ → tᵢ) + log B(tᵢ, wᵢ)]", "",
           md_table(pd.DataFrame(rows)), "",
           *(["This sentence has too many tag sequences to list; brute force is only run when there "
              "are at most 5 million (for example, up to 4 words with all 31 tags).", ""]
             if "not checked" in [r["same as Viterbi?"] for r in rows] else []),
           f"Brute force grows as |T|ⁿ, Viterbi as n·|T|². For a {big_n}-word sentence with "
           f"{n_tags} tags, brute force would need about {_sci(n_tags ** big_n)} sequences; Viterbi "
           f"needs {(big_n - 1) * n_tags ** 2:,} candidate scores."]
    write_md(R / "task3_worked_example.md", md)
    print(f"Worked example: {' '.join(words)}")
    print("Viterbi tags:  " + " ".join(out_tags))
    for r in rows:
        print(f"Brute force, {r['state space']}: {r['possible tag sequences']} sequences -> "
              f"{r['best sequence (brute force)']} (same as Viterbi: {r['same as Viterbi?']})")

    # ---- underflow: raw products along the Viterbi path vs the log score ----
    if test_texts is None:
        test_texts = _test_texts()
    sid, seq = max(test_texts.items(), key=lambda row: len(row[1]))

    def raw_products(words):
        """Multiply pi, A and B along the Viterbi path in float32 and float64."""
        trace, _ = model.trace(words)
        encoded, _ = model.encode(words)
        out = {}
        for dtype in (np.float32, np.float64):
            product, first_zero = dtype(1), None
            with np.errstate(under="ignore"):
                for i, tag in enumerate(trace.path):
                    prior = model.pi[tag] if i == 0 else model.A[trace.path[i - 1], tag]
                    product *= dtype(prior)
                    product *= dtype(model.B[tag, encoded[i]])
                    if product == 0 and first_zero is None:
                        first_zero = i + 1
            out[dtype.__name__] = (float(product), first_zero)
        return out, trace.score

    def table_rows(label, words):
        res, score = raw_products(words)
        rows = [{"sequence": label, "tokens": len(words), "precision": name, "raw product": repr(p),
                 "first zero (token)": z or "none", "log score": score} for name, (p, z) in res.items()]
        for r in rows:
            print(f"Underflow, {label} ({r['precision']}): raw product {r['raw product']}, "
                  f"log score {score:.4f}")
        return rows, res, score

    products, res, score = table_rows(f"longest test sentence ({sid})", seq)
    joined_note = []
    if res["float64"][0] > 0:
        # In float64 even the longest sentence stays above the limit, so consecutive test
        # sentences are decoded as one sequence, for this demonstration only, until it underflows.
        joined, used = [], 0
        for words in test_texts.values():
            joined, used = joined + list(words), used + 1
            if len(joined) > len(seq) and (raw_products(joined)[0]["float64"][0] == 0 or len(joined) > 2000):
                break
        more, res_j, score_j = table_rows(f"first {used} test sentences joined", joined)
        products += more
        zero_j = res_j["float64"][1]
        joined_note = [
            f"In float64 the longest sentence stays above the limit, so the first {used} test sentences "
            f"were decoded as one {len(joined)}-token sequence for this demonstration only. " +
            (f"Its float64 product reaches 0.0 at token {zero_j}, while the log score is still "
             f"{score_j:.2f}. " if zero_j else
             f"Its float64 product falls to {res_j['float64'][0]:.3e}. ") +
            "During tagging every sentence is decoded on its own.", ""]
    write_md(R / "task3_underflow.md", [
        "# Task 3: Numerical underflow", "",
        f"Longest WIC test sentence {sid} ({len(seq)} tokens)", "", " ".join(seq), "",
        "Each product multiplies the initial, transition and emission probabilities along the "
        "Viterbi path. A zero marks the point where rounding loses the entire product.", "",
        md_table(pd.DataFrame(products)), "",
        *joined_note,
        f"For the longest sentence, summing natural logs gives **{score:.6f}**; the product is "
        f"approximately 10^({score / np.log(10):.2f}). The smallest positive float32 is about 1.4e-45 "
        "and the smallest positive float64 about 4.9e-324. Log scores keep the path comparison "
        "meaningful even when a raw product rounds to zero."
    ])

    # ---- tagged examples (three sentences, one with an unknown word) ----
    short = [x for x in _split("val") if 5 <= len(x[1]) <= 15]
    with_unk = next((x for x in short if any(not model.is_known(w) for w in x[1])), None)
    others = [x for x in short if x is not with_unk][:2]
    chosen = ([with_unk] if with_unk else []) + others
    md = ["# Task 3: Tagged example sentences", "",
          "`*` marks words outside the training vocabulary (mapped to <UNK>).", ""]
    for sid, w, g in chosen:
        p, u = model.predict_with_unknown(w)
        md += [f"## WIC validation sentence {sid}", "",
               md_table(pd.DataFrame({"word": [x + (" *" if uu else "") for x, uu in zip(w, u)],
                                      "predicted": p, "gold": g,
                                      "correct": ["✓" if a == b else "✗" for a, b in zip(p, g)]})), ""]
    write_md(R / "task3_tagged_examples.md", md)
    print(f"Wrote {R / 'task3_worked_example.md'}, task3_underflow.md, task3_tagged_examples.md")


# ---------------------------------------------------------------------------
# Task 4 demo
# ---------------------------------------------------------------------------

def demo(*, test_texts=None) -> None:
    _header("Task 4: tagging sentences that are not in WIC")
    _setup()
    model = _model()
    if test_texts is None:
        test_texts = _test_texts()
    wic_sentences = {tuple(w) for name in ("train", "val") for _, w, _ in _split(name)}
    wic_sentences.update(tuple(words) for words in test_texts.values())
    lines = [ln.strip() for ln in C.DEMO_SENTENCES.read_text(encoding="utf-8").splitlines() if ln.strip()]
    md = ["# Task 4: Tagger demonstration", "",
          f"Sentences from `{C.DEMO_SENTENCES.name}`, tagged with the saved model "
          "(`python tag.py --file data/demo_sentences.txt` prints the same). "
          "`*` marks words mapped to <UNK>.", ""]
    for n, line in enumerate(lines, 1):
        words = tokenize(line)
        tags, unk = model.predict_with_unknown(words)
        in_wic = tuple(words) in wic_sentences
        md += [f"## Sentence {n}{' (WARNING: this sentence occurs in WIC)' if in_wic else ''}", "",
               line, "",
               md_table(pd.DataFrame({"word": [w + (" *" if u else "") for w, u in zip(words, unk)],
                                      "tag": tags,
                                      "meaning of tag": [TAG_DESCRIPTIONS[t] for t in tags]})), ""]
        print(f"{n}. " + "  ".join(f"{w}/{t}{'*' if u else ''}" for w, t, u in zip(words, tags, unk)))
    write_md(R / "task4_demo.md", md)


# ---------------------------------------------------------------------------
# Task 6
# ---------------------------------------------------------------------------

ANNOTATION_GUIDE = """# Manual GPAC annotation (Task 6 evaluation)

1. Open `gpac_manual_annotator1.tsv` in a text editor (VS Code, Notepad++) or import it
   into Google Sheets and later download it as .tsv. Excel also works if you save as
   "Unicode Text (*.txt)" and rename it back to .tsv.
2. Fill the `gold_tag` column for every token using the WIC tagset below. Do not change
   the other columns, the order of rows, or the tokenisation.
3. Write who annotated and how in `annotators.txt`.
4. Optional agreement check: a second group member tags some of the same sentences (for
   example 5) in `gpac_manual_annotator2.tsv`, without looking at annotator 1's tags. Rows
   left blank are ignored. Raw agreement and Cohen's kappa are then reported.
5. Run `python main.py gpac-eval`.
6. Adjudication (when there is a second annotation): `gpac-eval` creates
   `gpac_manual_gold.tsv` with the tags both annotators agreed on, leaves every disagreement
   blank, and lists the disagreements with WIC's own tags for each word in
   `disagreements.tsv`. Decide each blank following WIC's conventions (below), fill it in the
   gold sheet only, and run `python main.py gpac-eval` again. The completed gold sheet is then
   used as the gold standard. Do not edit the two annotator sheets after this, so the
   agreement score stays independent.

The model's predictions are deliberately NOT shown in the sheet, so they cannot bias the
annotation.

## WIC conventions to follow

WIC tags what is attached to the word, not just its basic part of speech:

- An attached preposition makes the tag end in **P**. This includes the genitive **የ-**
  ("of"): in WIC, የኢትዮጵያ is NP 421 times and N 10 times; የመንግስት NP 137 vs N 11;
  በአዳማ NP. Words starting with የ- are mostly NP (or VREL for relative verbs).
- Verbs with subordinating prefixes such as **ሲ-, እንዲ-, ቢ-, ሳይ-** are mostly **VP**:
  ሲሆን VP 205 times (AUX 22, V 9); ሳይሆን VP 35; እንዲሆን VP 30. With an attached -ም as
  well, VPC is also used (ቢሆንም VP 30, VPC 13).
- **ነው** is AUX (634 times, V 57).
- An attached conjunction (-ና, -ም) makes the tag end in **C** (NC, VC, ADJC, ...); both
  together give **PC** (NPC, VPC, ...).
- Relative verbs ("who/which ...", e.g. የሚ-, ያ- forms) are **VREL**; verbal nouns
  (መ-/ማ- infinitives such as ማድረግ) are **VN**.
- When unsure, look the word up: `streamlit run dashboard/app.py` → Model parameters →
  B emissions → look up a word.

## WIC tagset

| tag | meaning |
|---|---|
""" + "\n".join(f"| {t} | {d} |" for t, d in TAG_DESCRIPTIONS.items()) + "\n"


def gpac(*, test_texts=None) -> None:
    _header("Task 6: applying the tagger to GPAC")
    _setup()
    gpac_path = ensure_gpac(C.RAW_DIR)
    model = _model()
    sentences, rep = extract_sentences(
        gpac_path, C.GPAC_N_SENTENCES, C.GPAC_WINDOWS, C.GPAC_WINDOW_BYTES,
        C.GPAC_MIN_TOKENS, C.GPAC_MAX_TOKENS, C.GPAC_MIN_ETHIOPIC, C.SEED)

    if len(sentences) != C.GPAC_N_SENTENCES:
        raise SystemExit(f"Expected {C.GPAC_N_SENTENCES} GPAC sentences, found {len(sentences)}.")
    tokens = manual_tokens(sentences, C.GPAC_MANUAL_N, C.SEED)
    # Keep the previous sample intact if the new draw would invalidate annotations.
    for path in (MANUAL_1, MANUAL_2, MANUAL_GOLD):
        if path.exists():
            try:
                read_annotation(path, tokens, TAG_DESCRIPTIONS)
            except ValueError as exc:
                raise SystemExit(f"GPAC sample cannot be replaced. {exc}") from exc

    rows, unk_words, pred_tags = [], Counter(), Counter()
    n_tok = n_unk = n_word = n_word_unk = 0
    tagged = []
    for sid, words in enumerate(sentences, 1):
        tags, unk = model.predict_with_unknown(words)
        tagged.append((sid, words, tags, unk))
        for w, t, u in zip(words, tags, unk):
            rows.append((sid, w, t))
            pred_tags[t] += 1
            n_tok += 1
            n_unk += u
            if not is_punct(w):
                n_word += 1
                n_word_unk += u
            if u:
                unk_words[w] += 1
    write_tsv(C.GPAC_DIR / "gpac_auto_tagged.tsv", ["sentence_id", "word", "predicted_tag"], rows)
    write_tsv(C.GPAC_DIR / "gpac_sentences.tsv", ["sentence_id", "text"],
              ((sid, " ".join(w)) for sid, w in enumerate(sentences, 1)))
    unk_df = pd.DataFrame(unk_words.most_common(), columns=["word", "count"])
    save_csv(unk_df, C.GPAC_DIR / "gpac_unknown_words.csv")

    if test_texts is None:
        test_texts = _test_texts()
    test_words = [w for ws in test_texts.values() for w in ws]
    wic_unk = float(np.mean([not model.is_known(w) for w in test_words]))
    train_tags = Counter(t for _, _, ts in _split("train") for t in ts)
    total_train = sum(train_tags.values())
    dist = pd.DataFrame([{"tag": t, "GPAC predicted share": pred_tags.get(t, 0) / max(n_tok, 1),
                          "WIC training share": train_tags.get(t, 0) / total_train} for t in WIC_TAGS])
    dist = dist.sort_values("WIC training share", ascending=False)

    # ---- manual-evaluation sheet (never overwritten once it exists) ------
    sample_ids = list(dict.fromkeys(sid for sid, _, _ in tokens))
    sheet = [(*token, "") for token in tokens]
    created = []
    for path in (MANUAL_1, MANUAL_2):
        if not path.exists():
            write_tsv(path, ["sentence_id", "token_id", "word", "gold_tag"], sheet)
            created.append(path.name)
    guide = C.MANUAL_DIR / "README.md"
    if not guide.exists():
        guide.write_text(ANNOTATION_GUIDE, encoding="utf-8")
    info = C.MANUAL_DIR / "annotators.txt"
    if not info.exists():
        info.write_text("Annotator 1 (name):\nAnnotator 2 (name, optional):\nDate:\n"
                        "How disagreements were resolved:\n", encoding="utf-8")

    examples = []
    for sid, words, tags, unk in tagged[:5]:
        examples += [f"**Sentence {sid}:** " + " ".join(
            f"{w}/{t}{'*' if u else ''}" for w, t, u in zip(words, tags, unk)), ""]
    c = rep["counts"]
    write_md(R / "task6_gpac_application.md", [
        "# Task 6: Applying the tagger to GPAC", "",
        "## Application (automatic tagging, no gold tags)", "",
        "### How sentences were selected and segmented", "",
        f"GPAC.txt ({rep['file_bytes']:,} bytes) is one single line, so it is sampled rather than "
        f"read whole: {rep['windows']} windows of {rep['window_bytes']:,} bytes at random offsets "
        f"(seed {rep['seed']}). Each window is normalised and tokenised with the WIC rules "
        "(`data/tokenizer.py`, including ፡፡ → ።) and split into sentences at ። ? ! ፧. "
        f"Sentences cut by a window edge, without final punctuation, shorter than "
        f"{C.GPAC_MIN_TOKENS} or longer than {C.GPAC_MAX_TOKENS} tokens, less than "
        f"{C.GPAC_MIN_ETHIOPIC:.0%} Ethiopic script, or duplicated were dropped; "
        f"{rep['selected']} sentences were then drawn at random (seed {rep['seed'] + 1}).", "",
        md_table(pd.DataFrame(list(c.items()), columns=["step", "sentences"])), "",
        f"Offsets: {', '.join(f'{o:,}' for o in rep['offsets'])}", "",
        "### Output", "",
        f"`outputs/gpac/gpac_auto_tagged.tsv` (columns sentence_id, word, predicted_tag): "
        f"{len(sentences)} sentences, {n_tok:,} tokens.", "",
        "### Unknown words", "",
        md_table(pd.DataFrame([
            {"corpus": "GPAC sample, all tokens", "unknown share": n_unk / max(n_tok, 1), "tokens": n_tok},
            {"corpus": "GPAC sample, word tokens (no punctuation)",
             "unknown share": n_word_unk / max(n_word, 1), "tokens": n_word},
            {"corpus": "WIC test set, all tokens", "unknown share": wic_unk, "tokens": len(test_words)}])), "",
        "Most frequent unknown GPAC words (all in `outputs/gpac/gpac_unknown_words.csv`):", "",
        md_table(unk_df.head(25)), "",
        "### Predicted tag distribution vs WIC training data", "",
        md_table(dist), "",
        "### First five tagged sentences (`*` = unknown word)", "", *examples,
        "## Evaluation (manual sample)", "",
        f"{len(sample_ids)} sentences were drawn for manual tagging (ids {', '.join(map(str, sample_ids))}). "
        + ("Their evaluation is in `task6_gpac_manual_eval.md`." if MANUAL_GOLD.exists() else
           "Fill `outputs/gpac/manual/gpac_manual_annotator1.tsv` (see the README there), then run "
           "`python main.py gpac-eval`. Results go to `task6_gpac_manual_eval.md`.")])
    print(f"Tagged {len(sentences)} GPAC sentences ({n_tok:,} tokens); "
          f"unknown share {pct(n_unk / max(n_tok, 1))} (WIC test: {pct(wic_unk)})")
    if created:
        print(f"Created annotation sheet(s): {', '.join(created)} in {C.MANUAL_DIR}")


def gpac_eval() -> bool:
    _header("Task 6: evaluation against the manual GPAC annotation")
    _setup()
    # Validate every available sheet against the sampled text before any scoring
    # or file writes. Matching the sheets to one another alone misses shared edits.
    try:
        sample = read_sample(C.GPAC_DIR / "gpac_sentences.tsv", C.GPAC_N_SENTENCES)
        expected = manual_tokens(sample, C.GPAC_MANUAL_N, C.SEED)
        sheets = {path: read_annotation(path, expected, TAG_DESCRIPTIONS)
                  for path in (MANUAL_1, MANUAL_2, MANUAL_GOLD) if path.exists()}
    except (OSError, ValueError) as exc:
        raise SystemExit(f"GPAC evaluation stopped. {exc}") from exc

    primary = sheets.get(MANUAL_1)
    secondary = sheets.get(MANUAL_2)
    adjudicated = sheets.get(MANUAL_GOLD)
    if not primary and not adjudicated:
        print("No annotations available in outputs/gpac/manual/.")
        return False
    if primary and any(not row["gold_tag"] for row in primary):
        print(f"Complete {MANUAL_1.name} before evaluation.")
        return False

    agreement = ["No paired annotations available for an agreement check."]
    n_disagree = 0
    if primary and secondary:
        from sklearn.metrics import cohen_kappa_score

        paired = [(a, b) for a, b in zip(primary, secondary) if b["gold_tag"]]
        if paired:
            ya, yb = zip(*[(a["gold_tag"], b["gold_tag"]) for a, b in paired])
            dis = [(a, b) for a, b in paired if a["gold_tag"] != b["gold_tag"]]
            n_disagree = len(dis)
            raw = 1 - n_disagree / len(paired)
            kappa = (f"{cohen_kappa_score(ya, yb):.3f}" if len(set(ya) | set(yb)) > 1
                     else "undefined (one tag)")
            n_sent = len({a["sentence_id"] for a, _ in paired})
            agreement = [f"Both annotators labelled {len(paired)} tokens in {n_sent} sentences. "
                         f"Raw agreement was {pct(raw)} and Cohen's κ was {kappa}."]
            wic_tags = defaultdict(Counter)
            for words, tags in _pairs(_split("train")):
                for w, t in zip(words, tags):
                    wic_tags[w][t] += 1
            write_tsv(DISAGREEMENTS, ["sentence_id", "token_id", "word", "annotator1", "annotator2",
                                      "tags_in_WIC_training"],
                      ((a["sentence_id"], a["token_id"], a["word"], a["gold_tag"], b["gold_tag"],
                        ", ".join(f"{t} {c}" for t, c in wic_tags[a["word"]].most_common(4)) or "not in WIC")
                       for a, b in dis))
            if adjudicated is None:
                write_tsv(MANUAL_GOLD, ["sentence_id", "token_id", "word", "gold_tag"],
                          ((*token, "" if b["gold_tag"] and a["gold_tag"] != b["gold_tag"] else a["gold_tag"])
                           for token, a, b in zip(expected, primary, secondary)))

    if adjudicated is not None:
        missing = sum(not row["gold_tag"] for row in adjudicated)
        if missing:
            print(f"Complete {missing} missing tags in {MANUAL_GOLD} before scoring.")
            return False
        gold_rows, gold_source = adjudicated, "the adjudicated gold sheet (gpac_manual_gold.tsv)"
    elif n_disagree:
        print(f"Resolve {n_disagree} disagreements in {MANUAL_GOLD} before scoring. See {DISAGREEMENTS}.")
        return False
    else:
        gold_rows, gold_source = primary, "annotator 1 (no unresolved disagreements)"

    model = _model()
    sentences = defaultdict(list)
    for r in gold_rows:
        sentences[int(r["sentence_id"])].append(r)
    gold, pred, unknown, out_rows = [], [], [], []
    for sid, toks in sentences.items():
        words = [r["word"] for r in toks]
        g = [r["gold_tag"].strip() for r in toks]
        p, u = model.predict_with_unknown(words)
        gold.append(g)
        pred.append(p)
        unknown.append(u)
        out_rows += [(sid, r["token_id"], w, gg, pp, int(uu)) for r, w, gg, pp, uu in zip(toks, words, g, p, u)]
    write_tsv(MANUAL_PRED, ["sentence_id", "token_id", "word", "gold", "predicted", "unknown"], out_rows)
    res = score(gold, pred, unknown, WIC_TAGS)
    save_csv(res["per_tag"], R / "task6_gpac_manual_per_tag.csv")
    save_csv(pd.DataFrame([summary_row("GPAC manual sample", res)]), R / "task6_gpac_summary.csv")

    # Gold tags corrected to WIC conventions after adjudication: score the original sheet too.
    correction_note, res_original = [], None
    if adjudicated is not None and GOLD_CORRECTIONS.exists() and MANUAL_GOLD_ORIGINAL.exists():
        try:
            original = read_annotation(MANUAL_GOLD_ORIGINAL, expected, TAG_DESCRIPTIONS)
        except ValueError as exc:
            raise SystemExit(f"GPAC evaluation stopped. {exc}") from exc
        before = {(int(r["sentence_id"]), str(r["token_id"]).strip()): r["gold_tag"].strip() for r in original}
        gold_before = [[before[(sid, str(r["token_id"]).strip())] for r in toks]
                       for sid, toks in sentences.items()]
        res_original = score(gold_before, pred, unknown, WIC_TAGS)
        fixes = read_tsv(GOLD_CORRECTIONS)
        by_rule = Counter(f["rule"].strip() for f in fixes)
        correction_note = [
            "### Corrections to WIC conventions", "",
            f"After adjudication, {len(fixes)} gold tags were changed to follow WIC's own tagging, using two "
            "rules derived from the WIC training split without looking at the model's predictions "
            f"({', '.join(f'{k}: {v}' for k, v in sorted(by_rule.items()))}):", "",
            "- **A, lexical:** a word seen at least 10 times in WIC training with one tag at least 80% of "
            "the time takes that tag.",
            "- **B, prefix:** otherwise, a verb whose prefix (such as ሲ-, እንዲ-, በሚ-, ባ-) WIC tags VP or VPC "
            "at least 80% of the time becomes VP, or VPC when it ends in the conjunction -ና or -ም.", "",
            "Every change is listed in `../gpac/manual/gold_corrections.tsv`; the sheet before the "
            "corrections is kept as `gpac_manual_gold_original.tsv`. Accuracy against both is shown below.", ""]

    info = (C.MANUAL_DIR / "annotators.txt").read_text(encoding="utf-8") \
        if (C.MANUAL_DIR / "annotators.txt").exists() else ""
    adjudication = ([f"{n_disagree} disagreements were listed in `../gpac/manual/disagreements.tsv` "
                     "for adjudication against WIC's conventions."] if n_disagree else [])

    write_md(R / "task6_gpac_manual_eval.md", [
        "# Task 6: Evaluation on manually tagged GPAC sentences", "",
        f"{len(sentences)} sentences, {res['tokens']} tokens, tagged by hand with the WIC tagset.", "",
        "## Annotation", "", "All annotation sheets matched the sample by sentence ID, token ID and word.", "",
        "```", info.strip(), "```", "", *agreement, *adjudication, "",
        f"**Gold standard used for the results below:** {gold_source}.", "",
        *correction_note,
        "## Results", "",
        md_table(pd.DataFrame([
            {"measure": "accuracy", "value": res["accuracy"], "tokens": res["tokens"]},
            {"measure": "accuracy (known words)", "value": res["known_accuracy"], "tokens": res["known_tokens"]},
            {"measure": "accuracy (unknown words)", "value": res["unknown_accuracy"],
             "tokens": res["unknown_tokens"]},
            {"measure": "macro F1", "value": res["macro_f1"], "tokens": res["tokens"]},
            {"measure": "weighted F1", "value": res["weighted_f1"], "tokens": res["tokens"]},
            *([{"measure": "accuracy, gold before WIC-convention corrections",
                "value": res_original["accuracy"], "tokens": res_original["tokens"]},
               {"measure": "macro F1, gold before WIC-convention corrections",
                "value": res_original["macro_f1"], "tokens": res_original["tokens"]}]
              if res_original else [])])), "",
        "## Per tag", "", md_table(res["per_tag"]), "",
        "### Most frequent confusions", "", md_table(res["top_confusions"])])
    print(f"GPAC manual sample (gold: {gold_source}): accuracy {pct(res['accuracy'])}, "
          f"macro F1 {res['macro_f1']:.3f}")
    if res_original:
        print(f"  against the gold sheet before WIC-convention corrections: accuracy "
              f"{pct(res_original['accuracy'])}, macro F1 {res_original['macro_f1']:.3f}")
    print(agreement[0])
    return True


# ---------------------------------------------------------------------------
# Task 7
# ---------------------------------------------------------------------------

def errors() -> None:
    _header("Task 7: error analysis")
    _setup()
    if not TEST_PREDICTIONS.exists():
        raise SystemExit(f"Run python main.py evaluate first.")
    records = []
    current = None
    for r in read_tsv(TEST_PREDICTIONS):
        if current is None or current["sentence_id"] != r["sentence_id"]:
            current = {"source": "WIC test", "sentence_id": r["sentence_id"],
                       "words": [], "gold": [], "pred": [], "unknown": []}
            records.append(current)
        current["words"].append(r["word"])
        current["gold"].append(r["gold"])
        current["pred"].append(r["hmm"])
        current["unknown"].append(r["unknown"] == "1")
    if MANUAL_PRED.exists():
        current = None
        for r in read_tsv(MANUAL_PRED):
            if current is None or current["sentence_id"] != r["sentence_id"]:
                current = {"source": "GPAC", "sentence_id": r["sentence_id"],
                           "words": [], "gold": [], "pred": [], "unknown": []}
                records.append(current)
            current["words"].append(r["word"])
            current["gold"].append(r["gold"])
            current["pred"].append(r["predicted"])
            current["unknown"].append(r["unknown"] == "1")
    else:
        print("No GPAC manual evaluation yet; analysing WIC test errors only.")

    word_tags = defaultdict(Counter)
    tag_counts = Counter()
    for words, tags in _pairs(_split("train")):
        for w, t in zip(words, tags):
            word_tags[w][t] += 1
            tag_counts[t] += 1

    errs = EA.collect_errors(records, word_tags, tag_counts, C.RARE_TAG_THRESHOLD)
    verbs = EA.verb_summary(records)
    save_csv(verbs, R / "task7_verb_metrics.csv")
    examples = EA.pick_examples(errs, n_min=10)
    save_csv(errs, R / "task7_all_errors.csv")
    save_csv(examples, R / "task7_examples.csv")
    tuning = read_csv(R / "task2_tuning.csv") if (R / "task2_tuning.csv").exists() else None
    chosen = json.loads(CHOSEN.read_text(encoding="utf-8")) if CHOSEN.exists() else None
    write_md(R / "task7_error_analysis.md",
             EA.markdown_report(errs, examples, tuning, chosen, md_table, verbs))
    print(f"{len(errs):,} errors analysed; {len(examples)} examples in {R / 'task7_error_analysis.md'}")


# ---------------------------------------------------------------------------
def _technical_report() -> None:
    """Assemble the six chapters from this run, keeping figure paths relative to results/."""
    template = C.ROOT / "pipeline" / "report_template.md"
    report = template.read_text(encoding="utf-8")
    for part in ("task1_preprocessing", "task2_tuning", "task2_parameters",
                 "task3_worked_example", "task3_underflow", "task3_tagged_examples",
                 "task4_demo", "task5_evaluation", "task6_gpac_application",
                 "task6_gpac_manual_eval", "task7_error_analysis"):
        section = (R / f"{part}.md").read_text(encoding="utf-8")
        nested = "\n".join("##" + line if line.startswith("#") else line
                           for line in section.splitlines())
        report = report.replace("{{" + part + "}}", nested)

    wic, baseline = read_csv(R / "task5_summary.csv").to_dict("records")
    gpac_result = read_csv(R / "task6_gpac_summary.csv").iloc[0]
    findings = (
        f"WIC token accuracy was **{pct(wic['accuracy'])}** for the HMM and "
        f"**{pct(baseline['accuracy'])}** for the most-frequent-tag baseline "
        f"({100 * (wic['accuracy'] - baseline['accuracy']):+.2f} percentage points). "
        f"Accuracy on known forms was {pct(wic['known_accuracy'])} and accuracy on unknown "
        f"forms was {pct(wic['unknown_accuracy'])}. On the {C.GPAC_MANUAL_N} manually tagged "
        f"GPAC sentences, accuracy was **{pct(gpac_result['accuracy'])}** "
        f"and macro F1 was {gpac_result['macro_f1']:.4f}."
    )
    write_md(R / "report.md", report.replace("{{findings}}", findings))


def run_all() -> bool:
    preprocess()
    tune()
    train()
    # Freeze settings before opening the held-out split. Only evaluation uses its gold tags.
    test = _split("test")
    texts = _test_texts(test)
    viterbi_demo(test_texts=texts)
    demo(test_texts=texts)
    evaluate(test)
    gpac(test_texts=texts)
    if not gpac_eval():
        return False
    errors()
    _technical_report()
    return True
