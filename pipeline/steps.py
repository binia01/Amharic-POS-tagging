"""
The pipeline, one function per step. `python main.py all` runs them in order
and reproduces every reported number from the raw corpus.

    preprocess  Task 1  parse WIC, log decisions, split by article
    tune        Task 2  choose alpha and k on the validation set
    train       Task 2  estimate pi, A, B on the training set and save them
    evaluate    Task 5  test-set evaluation, baseline, confusion matrix
    viterbi     Task 3  worked example, underflow demo, tagged examples
    demo        Task 4  tag sentences that are not in WIC
    gpac        Task 6  tag 500+ GPAC sentences, make the manual-annotation sheet
    gpac-eval   Task 6  score the model against the manual GPAC annotation
    errors      Task 7  error analysis draft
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
from data.gpac import extract_sentences
from data.tokenizer import SENTENCE_END, is_punct, tokenize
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
    except FileNotFoundError as exc:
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

def tune() -> None:
    _header("Task 2: choosing alpha and k on the validation set")
    _setup()
    train, val = _pairs(_split("train")), _pairs(_split("val"))
    gold = [t for _, t in val]
    rows = []
    for mode in C.UNK_MODES:
        for k in C.UNK_THRESHOLDS:
            for alpha in C.ALPHAS:
                model = HMMTagger(WIC_TAGS, alpha, k, mode).fit(train)
                pred, unk = zip(*(model.predict_with_unknown(w) for w, _ in val))
                res = score(gold, list(pred), list(unk), WIC_TAGS)
                rows.append({"unk_mode": mode, "alpha": alpha, "unk_threshold": k,
                             "vocab_size": len(model.vocab),
                             "val_accuracy": res["accuracy"], "val_known_accuracy": res["known_accuracy"],
                             "val_unknown_accuracy": res["unknown_accuracy"],
                             "val_unknown_share": res["unknown_share"], "val_macro_f1": res["macro_f1"]})
                print(f"  unk={mode:<7} k={k}  alpha={alpha:<6}  accuracy={res['accuracy']:.4f}  "
                      f"unknown-word accuracy={res['unknown_accuracy']:.4f}  macro F1={res['macro_f1']:.4f}")
    df = pd.DataFrame(rows)
    best = df.sort_values(["val_accuracy", "val_macro_f1"], ascending=False).iloc[0]
    chosen = {"alpha": float(best["alpha"]), "unk_threshold": int(best["unk_threshold"]),
              "unk_mode": str(best["unk_mode"]), "val_accuracy": float(best["val_accuracy"]),
              "chosen_by": "highest validation accuracy (ties broken by macro F1); test set not used"}
    CHOSEN.write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    save_csv(df, R / "task2_tuning.csv")
    plots.tuning(df, F / "tuning.png")
    write_md(R / "task2_tuning.md", [
        "# Task 2: Choosing α and k (validation set only)", "",
        f"Grid: α ∈ {C.ALPHAS}, k ∈ {C.UNK_THRESHOLDS}, unknown-word mode ∈ {C.UNK_MODES}. "
        "Models are trained on the training split and scored on the validation split. "
        "The test split is not used.", "",
        "- `single`: one <UNK> token (the |V| + 1 formula of the specification).",
        "- `classes`: the optional extension: unknown words are split into classes by surface form "
        "(punctuation, digits, Latin letters, Amharic prefix group × suffix group); see "
        "`hmm/estimation.py`.", "",
        md_table(df), "",
        f"**Chosen:** unknown-word mode = {chosen['unk_mode']}, α = {chosen['alpha']}, "
        f"k = {chosen['unk_threshold']} (validation accuracy {pct(chosen['val_accuracy'])}).", "",
        "![tuning](../figures/tuning.png)"])
    print(f"\nChosen unk_mode={chosen['unk_mode']}, alpha={chosen['alpha']}, k={chosen['unk_threshold']}")


def train() -> None:
    _header("Task 2: estimating π, A and B")
    _setup()
    if not CHOSEN.exists():
        print("No tuning results yet, running the tuning step first.")
        tune()
    chosen = json.loads(CHOSEN.read_text(encoding="utf-8"))
    train_rows = _pairs(_split("train"))
    model = HMMTagger(WIC_TAGS, chosen["alpha"], chosen["unk_threshold"],
                      chosen.get("unk_mode", "single")).fit(train_rows)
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
        emission_text = (f"- **Emission** B(t, w) = (C(t, w) + α) / (C(t) + α(|V| + U)), U = {U}: the optional "
                         "extension of the specification. Instead of one <UNK> column there is one column per "
                         "unknown-word class (punctuation, digits, Latin letters, Amharic prefix group × suffix "
                         "group; `hmm/estimation.py`). With U = 1 this is exactly the |V| + 1 formula.")
        unk_counts = c.emissions[:, len(model.vocab):]
        best_tag = [tags[int(np.argmax(unk_counts[:, j]))] if unk_counts[:, j].sum() else "—"
                    for j in range(U)]
        cls_df = pd.DataFrame({"class": model.unk_tokens, "training tokens": unk_counts.sum(axis=0).astype(int),
                               "most frequent tag": best_tag})
        class_table = ["## Unknown-word classes", "",
                       "How many rare training tokens fell into each class, and their most frequent tag:", "",
                       md_table(cls_df[cls_df["training tokens"] > 0].sort_values("training tokens",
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
        "Full |T| × |T| matrix: `outputs/model/transitions.csv` (counts in `transition_counts.csv`).", "",
        "![transitions](../figures/transition_heatmap.png)", "",
        "## B (emissions): top words per tag", "",
        "Full matrix: `outputs/model/emissions_full.csv.gz`; top 10 per tag: `task2_top_emissions.csv`.", "",
        md_table(top5), "", *class_table])
    print(f"Saved model to {C.MODEL_DIR}  (|T|={len(tags)}, |V|={len(model.vocab):,}, "
          f"alpha={model.alpha}, k={model.unk_threshold}, unknown words: {model.unk_mode})")


# ---------------------------------------------------------------------------
# Task 5
# ---------------------------------------------------------------------------

def evaluate() -> None:
    _header("Task 5: evaluation on the WIC test set")
    _setup()
    model = _model()
    train_rows = _pairs(_split("train"))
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
        {"measure": "macro F1 (tags weighted equally)", "value": r_hmm["macro_f1"], "tokens": r_hmm["tokens"]},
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
        "The test split was used once, after α and k were fixed on the validation split. "
        "Unknown words are words outside the training vocabulary V (mapped to <UNK>).", "",
        "## Overall", "", md_table(overall), "",
        "## Baseline comparison", "",
        "Baseline: each known word gets its most frequent training tag; unseen words get the most "
        f"frequent tag overall ({baseline.default_tag}).", "",
        md_table(comparison), "",
        md_table(summary), "",
        "## Per-tag precision, recall and F1", "",
        md_table(per_tag[["tag", "description", "support", "predicted", "precision_hmm", "recall_hmm",
                          "f1_hmm", "f1_baseline"]]), "",
        "![per-tag F1](../figures/per_tag_f1.png)", "",
        "## Confusion matrix", "",
        "Row-normalised (each row sums to 1): `task5_confusion_normalised.csv`; raw counts: "
        "`task5_confusion_counts.csv`.", "",
        "![confusion](../figures/confusion_matrix.png)", "",
        "### Five most frequent confusions", "", md_table(r_hmm["top_confusions"]), "",
        "## Interpretation (draft, edit before submitting)", "",
        "Best tags (at least 20 test tokens):", "", *describe(best3), "",
        "Worst tags (at least 20 test tokens):", "", *describe(worst3), "",
        f"The HMM is {100 * (r_hmm['accuracy'] - r_base['accuracy']):+.2f} accuracy points and "
        f"{r_hmm['macro_f1'] - r_base['macro_f1']:+.3f} macro F1 away from the baseline; that "
        "difference is what the transition model (context) adds. Known-word accuracy "
        f"{pct(r_hmm['known_accuracy'])} vs unknown-word accuracy {pct(r_hmm['unknown_accuracy'])} "
        "shows how much the rich Amharic morphology (many unseen word forms) costs."])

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


def viterbi_demo(sentence: Optional[str] = None, restrict_tags: Optional[Sequence[str]] = None) -> None:
    _header("Task 3: Viterbi worked example and underflow demonstration")
    _setup()
    model = _model()
    test = _split("test")

    # ---- choose the sentence -------------------------------------------
    gold = None
    if sentence:
        words = tokenize(sentence)
        origin = "typed on the command line"
    else:
        # A clean sentence of 3-4 words plus final punctuation, preferably all known words.
        def clean(w):
            n_words = sum(1 for x in w if not is_punct(x))
            return (3 <= n_words <= 4 and not is_punct(w[0]) and w[-1] in SENTENCE_END
                    and not any(is_punct(x) for x in w[:-1]))
        candidates = [x for x in test if clean(x[1])]
        all_known = [x for x in candidates if all(model.is_known(v) for v in x[1])]
        if all_known or candidates:
            sid, words, gold = (all_known or candidates)[0]
            origin = (f"WIC test sentence {sid}: the first test sentence with 3–4 words and final "
                      f"punctuation{' whose words are all in the vocabulary' if all_known else ''}")
        else:
            sid, w, t = min(test, key=lambda x: len(x[1]))
            words, gold = w[:4], t[:4]
            origin = f"the first four tokens of WIC test sentence {sid}"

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
    full_tags = model.predict(words)
    n = len(words)

    md = ["# Task 3: Viterbi worked example", "",
          f"Sentence ({origin}): **{' '.join(words)}**", "",
          "All values are natural logarithms. Positions are numbered 1..n as in the specification.", ""]
    if restrict_tags:
        md += [f"State space restricted to {len(tags)} tags for a hand trace: {', '.join(tags)}. "
               "Probabilities are the full model's, not renormalised.", ""]
    obs_rows = [{"position": i + 1, "word": w,
                 "column in B": (f"{model.columns[o]} (unknown word)" if u else f"V[{o}]"),
                 **({"gold tag": gold[i]} if gold else {})}
                for i, (w, o, u) in enumerate(zip(words, obs, unknown))]
    md += ["## Words and emission columns", "", md_table(pd.DataFrame(obs_rows)), ""]

    md += ["## Parameters used", "", "### π and B", ""]
    pb = pd.DataFrame({"tag": tags, "π(t)": np.exp(log_pi), "log π(t)": log_pi})
    for i, w in enumerate(words):
        pb[f"log B(t, w{i + 1}={w})"] = log_B[:, obs[i]]
    md += [md_table(pb), ""]
    if len(tags) <= 10:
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
    if gold:
        result["gold tag"] = gold
    md += ["", "## Output", "", md_table(result), ""]
    if restrict_tags:
        md.append(f"Full-tagset model output for comparison: {' '.join(full_tags)}"
                  f" ({'same' if full_tags == out_tags else 'different'}).")
    else:
        md.append(f"Check: `HMMTagger.predict` gives {' '.join(full_tags)} — "
                  f"{'matches' if full_tags == out_tags else 'DOES NOT match'} the trace above.")
    md += ["", "Complexity: O(n·|T|²) time and O(n·|T|) memory "
           f"(here n = {n}, |T| = {len(tags)}: {n * len(tags) ** 2:,} candidate scores)."]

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
                         "Viterbi candidate scores": f"{n * len(names) ** 2:,}",
                         "best sequence (brute force)": "too many to list", "log P": "",
                         "same as Viterbi?": "not checked"})
            continue
        b_path, b_score, count = bf
        same = ("yes" if b_path == v_path else
                "same score (tie)" if np.isclose(b_score, v_score) else "NO")
        verdicts.append(same)
        rows.append({"state space": label, "possible tag sequences": f"{count:,}",
                     "Viterbi candidate scores": f"{n * len(names) ** 2:,}",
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
           f"needs {big_n * n_tags ** 2:,} candidate scores."]
    write_md(R / "task3_worked_example.md", md)
    print(f"Worked example: {' '.join(words)}")
    print("Viterbi tags:  " + " ".join(out_tags))
    for r in rows:
        print(f"Brute force, {r['state space']}: {r['possible tag sequences']} sequences -> "
              f"{r['best sequence (brute force)']} (same as Viterbi: {r['same as Viterbi?']})")

    # ---- underflow demonstration ---------------------------------------
    def raw_vs_log(seq):
        """Probability of the best path as a plain float64 product and as a log sum."""
        tr_s, _ = model.trace(seq)
        obs_s, _ = model.encode(seq)
        p = float(model.pi[tr_s.path[0]] * model.B[tr_s.path[0], obs_s[0]])
        zero, small = None, p
        for i in range(1, len(tr_s.path)):
            p = p * float(model.A[tr_s.path[i - 1], tr_s.path[i]]) * float(model.B[tr_s.path[i], obs_s[i]])
            if p > 0:
                small = p
            elif zero is None:
                zero = i + 1
        return p, zero, small, tr_s.score

    def result_lines(p, zero, small, score_):
        return ["| method | value |", "|---|---|",
                f"| raw product π·B·A·B·… in float64 | `{p!r}` |",
                f"| sum of logs (Viterbi score) | `{score_:.4f}` (natural log) |",
                f"| same, in base 10 | ≈ 10^{score_ / np.log(10):.1f} |", "",
                (f"The raw product reached exactly 0.0 at token {zero}; just before that it was "
                 f"{small:.3e}." if zero else
                 f"The raw product did not reach 0.0 but fell to {p:.3e}, close to the float64 limit.")]

    sid, words_l, _ = max(test, key=lambda x: len(x[1]))
    prod, zero_at, smallest, score_l = raw_vs_log(words_l)
    md = ["# Task 3: Why log space (underflow demonstration)", "",
          "Multiplying many probabilities in float64 shrinks the result towards the smallest number "
          f"float64 can hold (about {np.finfo(float).tiny:.1e} normal, 4.9e-324 subnormal), after "
          "which it becomes exactly 0.0. Adding log probabilities never has this problem.", "",
          f"## 1. The longest WIC test sentence (sentence {sid}, {len(words_l)} tokens)", "",
          *result_lines(prod, zero_at, smallest, score_l), "",
          f"Sentence: {' '.join(words_l)}", ""]

    if zero_at is None:
        # The longest test sentence is not long enough to underflow, so join consecutive
        # test sentences into one long sequence for this numerical demonstration only.
        seq, used = [], 0
        for _, w_j, _ in test:
            seq, used = seq + list(w_j), used + 1
            if len(seq) <= len(words_l):
                continue
            p_j, zero_j, small_j, score_j = raw_vs_log(seq)
            if zero_j or len(seq) > 2000:
                break
        md += [f"## 2. A longer sequence: the first {used} test sentences joined ({len(seq)} tokens)", "",
               "The longest single sentence stays just above the limit, so consecutive test sentences "
               "were decoded as one sequence to show the product reaching 0.0. This is only for the "
               "demonstration; during tagging every sentence is decoded on its own.", "",
               *result_lines(p_j, zero_j, small_j, score_j), ""]
        print(f"Underflow demo: {len(words_l)}-token sentence -> raw product {prod!r}; "
              f"{len(seq)}-token sequence -> raw product {p_j!r}, log score {score_j:.2f}")
    else:
        print(f"Underflow demo: raw product = {prod!r}, log score = {score_l:.2f}")
    write_md(R / "task3_underflow.md", md)

    # ---- tagged examples (three sentences, one with an unknown word) ----
    short = [x for x in test if 5 <= len(x[1]) <= 15]
    with_unk = next((x for x in short if any(not model.is_known(w) for w in x[1])), None)
    others = [x for x in short if x is not with_unk][:2]
    chosen = ([with_unk] if with_unk else []) + others
    md = ["# Task 3: Tagged example sentences", "",
          "`*` marks words outside the training vocabulary (mapped to <UNK>).", ""]
    for sid, w, g in chosen:
        p, u = model.predict_with_unknown(w)
        md += [f"## WIC test sentence {sid}", "",
               md_table(pd.DataFrame({"word": [x + (" *" if uu else "") for x, uu in zip(w, u)],
                                      "predicted": p, "gold": g,
                                      "correct": ["✓" if a == b else "✗" for a, b in zip(p, g)]})), ""]
    write_md(R / "task3_tagged_examples.md", md)
    print(f"Wrote {R / 'task3_worked_example.md'}, task3_underflow.md, task3_tagged_examples.md")


# ---------------------------------------------------------------------------
# Task 4 demo
# ---------------------------------------------------------------------------

def demo() -> None:
    _header("Task 4: tagging sentences that are not in WIC")
    _setup()
    model = _model()
    wic_sentences = {tuple(w) for name in ("train", "val", "test") for _, w, _ in _split(name)}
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


def gpac() -> None:
    _header("Task 6: applying the tagger to GPAC")
    _setup()
    gpac_path = ensure_gpac(C.RAW_DIR)
    model = _model()
    sentences, rep = extract_sentences(
        gpac_path, C.GPAC_N_SENTENCES, C.GPAC_WINDOWS, C.GPAC_WINDOW_BYTES,
        C.GPAC_MIN_TOKENS, C.GPAC_MAX_TOKENS, C.GPAC_MIN_ETHIOPIC, C.SEED)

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

    test_words = [w for _, ws, _ in _split("test") for w in ws]
    wic_unk = float(np.mean([not model.is_known(w) for w in test_words]))
    train_tags = Counter(t for _, _, ts in _split("train") for t in ts)
    total_train = sum(train_tags.values())
    dist = pd.DataFrame([{"tag": t, "GPAC predicted share": pred_tags.get(t, 0) / max(n_tok, 1),
                          "WIC training share": train_tags.get(t, 0) / total_train} for t in WIC_TAGS])
    dist = dist.sort_values("WIC training share", ascending=False)

    # ---- manual-evaluation sheet (never overwritten once it exists) ------
    rng = np.random.default_rng(C.SEED + 2)
    sample_ids = sorted(int(x) + 1 for x in rng.choice(
        len(sentences), size=min(C.GPAC_MANUAL_N, len(sentences)), replace=False))
    sheet = [(sid, i + 1, w, "") for sid in sample_ids for i, w in enumerate(sentences[sid - 1])]
    created = []
    for path in (MANUAL_1, MANUAL_2):
        if not path.exists():
            write_tsv(path, ["sentence_id", "token_id", "word", "gold_tag"], sheet)
            created.append(path.name)
    guide = C.MANUAL_DIR / "README.md"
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
        "Fill `outputs/gpac/manual/gpac_manual_annotator1.tsv` (see the README there), then run "
        "`python main.py gpac-eval`. Results go to `task6_gpac_manual_eval.md`."])
    print(f"Tagged {len(sentences)} GPAC sentences ({n_tok:,} tokens); "
          f"unknown share {pct(n_unk / max(n_tok, 1))} (WIC test: {pct(wic_unk)})")
    if created:
        print(f"Created annotation sheet(s): {', '.join(created)} in {C.MANUAL_DIR}")


def _read_annotation(path):
    rows = read_tsv(path)
    missing = sum(1 for r in rows if not r.get("gold_tag", "").strip())
    invalid = sorted({r["gold_tag"].strip() for r in rows
                      if r.get("gold_tag", "").strip() and r["gold_tag"].strip() not in TAG_DESCRIPTIONS})
    return rows, missing, invalid


def gpac_eval() -> bool:
    _header("Task 6: evaluation against the manual GPAC annotation")
    _setup()
    if not MANUAL_1.exists():
        print("No annotation sheet yet. Run: python main.py gpac")
        return False
    rows, missing, invalid = _read_annotation(MANUAL_1)
    if missing or invalid:
        print(f"{MANUAL_1.name}: {missing} tokens still have no gold_tag"
              + (f"; invalid tags: {invalid}" if invalid else "")
              + ".\nFill the sheet (see outputs/gpac/manual/README.md), then run: python main.py gpac-eval")
        return False

    key = lambda r: (r["sentence_id"], r["token_id"])  # noqa: E731
    a = {key(r): r["gold_tag"].strip() for r in rows}
    word_of = {key(r): r["word"] for r in rows}

    # ---- agreement between the two independent annotations ---------------
    agreement = ["No second annotation (`gpac_manual_annotator2.tsv`) was completed, so no agreement "
                 "check was run."]
    n_disagree = 0
    if MANUAL_2.exists():
        rows2, _, invalid2 = _read_annotation(MANUAL_2)
        # The second annotator may tag only some sentences; compare the tokens they filled.
        b = {key(r): r["gold_tag"].strip() for r in rows2 if r.get("gold_tag", "").strip()}
        if invalid2:
            agreement = [f"`{MANUAL_2.name}` contains tags outside the WIC tagset ({invalid2}); "
                         "fix them to get the agreement check."]
        elif b:
            from sklearn.metrics import cohen_kappa_score
            keys = [k for k in a if k in b]
            ya, yb = [a[k] for k in keys], [b[k] for k in keys]
            kappa = cohen_kappa_score(ya, yb)
            raw = float(np.mean([x == y for x, y in zip(ya, yb)]))
            n_sent = len({k[0] for k in keys})
            n_total = len({k[0] for k in a})
            agreement = [f"A second annotator independently tagged {n_sent} of the {n_total} sentences "
                         f"({len(keys)} tokens): raw agreement {pct(raw)}, Cohen's κ = {kappa:.3f}."]

            # List the disagreements with WIC's own tags for each word, to help adjudication.
            wic_tags = defaultdict(Counter)
            for words, tags in _pairs(_split("train")):
                for w, t in zip(words, tags):
                    wic_tags[w][t] += 1
            dis = [k for k in keys if a[k] != b[k]]
            n_disagree = len(dis)
            write_tsv(DISAGREEMENTS, ["sentence_id", "token_id", "word", "annotator1", "annotator2",
                                      "tags_in_WIC_training"],
                      ((k[0], k[1], word_of[k], a[k], b[k],
                        ", ".join(f"{t} {c}" for t, c in wic_tags[word_of[k]].most_common(4)) or "not in WIC")
                       for k in dis))
            if not MANUAL_GOLD.exists():
                # Agreed tags (or annotator 1 where annotator 2 left a token blank) are filled;
                # disagreements are left blank for the group to adjudicate.
                write_tsv(MANUAL_GOLD, ["sentence_id", "token_id", "word", "gold_tag"],
                          ((r["sentence_id"], r["token_id"], r["word"],
                            "" if key(r) in b and b[key(r)] != a[key(r)] else a[key(r)]) for r in rows))
                print(f"Created {MANUAL_GOLD.name}: {n_disagree} disagreements left blank to adjudicate "
                      f"(listed in {DISAGREEMENTS.name}).")

    # ---- choose the gold standard ------------------------------------------
    gold_rows, gold_source = rows, "annotator 1 (no adjudicated gold sheet yet)"
    if MANUAL_GOLD.exists():
        g_rows, g_missing, g_invalid = _read_annotation(MANUAL_GOLD)
        if not g_missing and not g_invalid:
            gold_rows, gold_source = g_rows, "the adjudicated gold sheet (gpac_manual_gold.tsv)"
        else:
            print(f"{MANUAL_GOLD.name}: {g_missing} tokens still to adjudicate"
                  + (f", invalid tags {g_invalid}" if g_invalid else "")
                  + f"; using annotator 1 as gold until it is complete. See {DISAGREEMENTS.name}.")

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

    info = (C.MANUAL_DIR / "annotators.txt").read_text(encoding="utf-8") \
        if (C.MANUAL_DIR / "annotators.txt").exists() else ""
    adjudication = ([f"{n_disagree} disagreements were listed in `outputs/gpac/manual/disagreements.tsv` "
                     "for adjudication against WIC's conventions."] if n_disagree else [])

    write_md(R / "task6_gpac_manual_eval.md", [
        "# Task 6: Evaluation on manually tagged GPAC sentences", "",
        f"{len(sentences)} sentences, {res['tokens']} tokens, tagged by hand with the WIC tagset.", "",
        "## Annotation", "", "```", info.strip(), "```", "", *agreement, *adjudication, "",
        f"**Gold standard used for the results below:** {gold_source}.", "",
        "## Results", "",
        md_table(pd.DataFrame([
            {"measure": "accuracy", "value": res["accuracy"], "tokens": res["tokens"]},
            {"measure": "accuracy (known words)", "value": res["known_accuracy"], "tokens": res["known_tokens"]},
            {"measure": "accuracy (unknown words)", "value": res["unknown_accuracy"],
             "tokens": res["unknown_tokens"]},
            {"measure": "macro F1", "value": res["macro_f1"], "tokens": res["tokens"]},
            {"measure": "weighted F1", "value": res["weighted_f1"], "tokens": res["tokens"]}])), "",
        "## Per tag", "", md_table(res["per_tag"]), "",
        "### Most frequent confusions", "", md_table(res["top_confusions"])])
    print(f"GPAC manual sample (gold: {gold_source}): accuracy {pct(res['accuracy'])}, "
          f"macro F1 {res['macro_f1']:.3f}")
    print(agreement[0])
    return True


# ---------------------------------------------------------------------------
# Task 7
# ---------------------------------------------------------------------------

def errors() -> None:
    _header("Task 7: error analysis")
    _setup()
    if not TEST_PREDICTIONS.exists():
        raise SystemExit("Run python main.py evaluate first.")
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
    examples = EA.pick_examples(errs, n_min=10)
    save_csv(errs, R / "task7_all_errors.csv")
    save_csv(examples, R / "task7_examples.csv")
    tuning = read_csv(R / "task2_tuning.csv") if (R / "task2_tuning.csv").exists() else None
    chosen = json.loads(CHOSEN.read_text(encoding="utf-8")) if CHOSEN.exists() else None
    write_md(R / "task7_error_analysis.md", EA.markdown_report(errs, examples, tuning, chosen, md_table))
    print(f"{len(errs):,} errors analysed; {len(examples)} examples in {R / 'task7_error_analysis.md'}")


# ---------------------------------------------------------------------------

def run_all() -> None:
    preprocess()
    tune()
    train()
    evaluate()
    viterbi_demo()
    demo()
    gpac()
    gpac_eval()
    errors()
