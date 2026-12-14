# Amharic POS Tagger with HMM and Viterbi

NLP Assignment 2 (group). A supervised first-order Hidden Markov Model part-of-speech
tagger for Amharic. It is trained on the manually annotated **WIC** corpus, decodes with a
**Viterbi algorithm written from scratch in log space**, and is applied to the unannotated
**GPAC** corpus.

The HMM uses add-α smoothing for π, A and B. Validation selects the rare-word
threshold and either a single `<UNK>` column or surface-based unknown-word classes.
Forward-Backward and Baum-Welch are out of scope.

---

## 1. Setup

Python 3.9 or newer.

```bash
cd Hidden-Markov-Model
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Libraries: NumPy and pandas (data), Matplotlib and Seaborn (plots), scikit-learn (metrics
only), and Streamlit for the optional GUI. No HMM or tagging library is used for estimation
or decoding.

## 2. Data

```bash
python -m data.download          # WIC (1.3 MB) + GPAC (~1 GB) into data/raw/
```

| Corpus | Role | Source |
|---|---|---|
| WIC (Walta Information Center), ~200k tokens, 1,065 news articles, 31 manual POS tags | train / validation / test | LINDAT/CLARIAH-CZ, http://hdl.handle.net/11234/1-2593 (Rychlý 2016) |
| GPAC (General-Purpose Amharic Corpus), ~1 GB, untagged | application + small manual evaluation | Gereme et al. 2021, *Information* 12(1):20, doi:10.3390/info12010020 |

Each file is checked against its size and checksum; interrupted downloads resume.
`data/raw/` is git-ignored.

## 3. Running everything

The pipeline trains one tagger, saves it under `outputs/model/`, and refreshes results
under `outputs/results/`. All random seeds are fixed in `config.py` (seed 42).

```bash
python main.py all
```

The dashboard and command-line tagger both read this saved model. Run the full pipeline
after changing training settings so predictions, metrics and plots stay in sync.
Saved models that retain rare-word counts or interpolate with tag frequencies need
retraining. The full run also assembles `outputs/results/report.md` from the current
tables and the background in `pipeline/report_template.md`. The report and slides at
the project root are earlier snapshots and do not update automatically.

Run the synthetic unit tests with `python -m unittest discover -s tests -v`.

The individual steps run in the following order.

| Step | Command | Task |
|---|---|---|
| 1 | `python main.py preprocess` | Task 1: parse WIC into sentences, log every fix, split 80/10/10 by article |
| 2 | `python main.py tune` | Task 2: measure smoothing and rare-word settings on WIC validation data and select the final parameters |
| 3 | `python main.py train` | Task 2: estimate π, A, B on the training set with the chosen settings and save them |
| 4 | `python main.py viterbi` | Task 3: worked example, underflow demo, tagged examples |
| 5 | `python main.py demo` | Task 4: tag the sentences in `data/demo_sentences.txt` (not in WIC) |
| 6 | `python main.py evaluate` | Task 5: test-set metrics, baseline, confusion matrix |
| 7 | `python main.py gpac` | Task 6: tag 600 GPAC sentences, create the manual-annotation sheet |
| 8 | *(fill the sheet by hand)* | Task 6: see `outputs/gpac/manual/README.md` |
| 9 | `python main.py gpac-eval` | Task 6: accuracy and macro F1 against the manual tags (+ Cohen's κ) |
| 10 | `python main.py errors` | Task 7: error analysis |

For GPAC, keep every row in the manual sheets. The second annotator can leave tags
blank. Evaluation checks the sentence IDs, token positions and words against the seeded
sample, rejects invalid tags and stops when adjudication is incomplete. Existing manual
labels are preserved. On a first run with empty sheets, complete the annotation and
then run `python main.py gpac-eval` and `python main.py errors` for the remaining results.
The combined six-chapter report is written at the end of `python main.py all`.

Worked-example options:

```bash
python main.py viterbi --sentence "ልጆቹ ወደ ትምህርት ቤት ይሄዳሉ ።"   # trace your own sentence
python main.py viterbi --tags N NP V PUNC                      # small tag set for a hand trace
```

## 4. The tagger (Task 4)

Loads the saved parameters (no retraining), tokenises with the Task 1 rules, runs Viterbi and
prints each word with its tag. Unknown words are marked `<UNK>`.

```bash
python tag.py "ተማሪዎቹ ፈተናውን በጥሩ ውጤት አለፉ ።"
python tag.py --file data/demo_sentences.txt
python tag.py                      # interactive mode, empty line quits
```

GUI (live tagger, step-through Viterbi, parameters, evaluation, GPAC, errors):

```bash
streamlit run dashboard/app.py     # opens http://localhost:8501
```

## 5. Where each deliverable is

| # | Deliverable | Files |
|---|---|---|
| 1 | Preprocessed corpus | `outputs/processed/{train,val,test}.tsv` (sentence_id, word, tag), `sentences.tsv`, `split_articles.json` |
|   | Summary table, decisions log, tag inventory | `outputs/results/task1_preprocessing.md`, `task1_corpus_summary.csv`, `task1_preprocessing_log.csv`, `task1_tag_inventory.csv` |
| 2 | HMM parameters (smoothed) and vocabulary | `outputs/model/hmm_params.npz`, `model_meta.json`, `pi.csv`, `transitions.csv`, `emissions_full.csv.gz`, `vocabulary.txt` |
|   | π table, A heatmap, top words per tag, α/k results | `outputs/results/task2_parameters.md`, `task2_top_emissions.csv`, `task2_tuning.md`, `outputs/figures/transition_heatmap.png` |
| 3 | Viterbi implementation + worked example | `hmm/viterbi.py`; `outputs/results/task3_worked_example.md`, `task3_underflow.md`, `task3_tagged_examples.md` |
| 4 | POS tagger | `tag.py`, `dashboard/app.py`; demo in `outputs/results/task4_demo.md` |
| 5 | Evaluation results | `outputs/results/task5_evaluation.md`, `task5_per_tag.csv`, `task5_confusion_normalised.csv`, `task5_top_confusions.csv`, `task5_baseline_comparison.csv`, `outputs/figures/confusion_matrix.png` |
| 6 | GPAC output | Application: `outputs/gpac/gpac_auto_tagged.tsv` + `outputs/results/task6_gpac_application.md`. Evaluation: `outputs/gpac/manual/` + `outputs/results/task6_gpac_manual_eval.md` |
| 7 | Error analysis | `outputs/results/task7_error_analysis.md`, `task7_examples.csv`, `task7_all_errors.csv`, `task7_verb_metrics.csv` |

## 6. Method in brief

**Preprocessing (Task 1).** WIC lines are `word<TAB>tag<TAB>transliteration`. Articles start
at `<doc>`; there are no sentence tags, so sentences end after ። ? ! ፧, at the end of a
headline and at the end of an article. Every change to the corpus is counted in the log:
lines missing their tag, empty tokens, mis-decoded characters, multi-word tokens and
attached punctuation (re-tokenised with the shared rules in `data/tokenizer.py`), and
mis-tagged punctuation. Punctuation is kept with its PUNC tag. The 31 original tags are
kept.

**Estimation (Task 2).** Compute add-α estimates from the WIC training split.

- πₐ(t) = (C(t₁ = t) + α) / (C(sentences) + α|T|)
- Aₐ(t′ → t) = (C(t′, t) + α) / (C(t′, ·) + α|T|), counted only inside sentences
- B(t, w) = (C(t, w) + α) / (C(t) + α(|V| + U))

Only training forms with frequency greater than k enter V. Every occurrence of
other words maps to the corresponding unknown column before emission counting.
The same mapping applies during decoding. In `single` mode, U = 1. In `affixes`
mode, the model uses 166 surface classes for Amharic prefixes and endings,
punctuation, digit patterns and Latin text. The optional `verb_affixes` mode
refines these classes using patterns learned from rare WIC training forms.
At prediction time the class depends only on the spelling.

**Validation.** The grid contains 30 candidates from α ∈ {1, 0.1, 0.01, 0.003, 0.001},
k ∈ {1, 2} and the three unknown-word modes. Highest validation token accuracy wins.
Ties use higher validation macro F1, then grid order. Every candidate is eligible.
The model is fitted on WIC training articles only. WIC test and GPAC scores have
been examined in earlier experiments. The current full run fixes the settings
before evaluating the WIC test split once.

**Decoding (Task 3).** `hmm/viterbi.py` keeps initialisation, recursion (with
backpointers), termination and backtracking as separate functions, all in log space.
Complexity is O(n·|T|²) time and O(n·|T|) memory. The default worked example
uses a small set of states including the winning path, with probabilities from
the full model. The trace shows the full-model prediction for comparison. Three
validation sentences illustrate tagging. The underflow example prints float32
and float64 products alongside the log score for one long WIC test sentence.

**Evaluation (Task 5).** Token accuracy (overall, known, unknown), per-tag P/R/F1, macro and
weighted F1, a row-normalised confusion matrix with the top five confusions, and a
most-frequent-tag baseline. Both systems use the same vocabulary. The baseline
assigns each word outside V the most frequent tag overall. The per-tag tables
and confusion matrix retain all 31 tags. Macro F1 averages over tags with gold
support. Rows with zero gold support are zero in the normalised matrix.

## 7. Project structure

```
config.py                 seeds, paths, hyperparameter grids
main.py                   pipeline entry point (python main.py <step>)
tag.py                    command-line tagger (Task 4)
data/
  download.py             fetch and verify WIC and GPAC
  tokenizer.py            tokenisation and sentence-splitting rules (shared)
  wic.py                  WIC parser, tagset, article split (Task 1)
  gpac.py                 GPAC sentence sampling (Task 6)
  tsv.py                  plain TSV reading/writing
  demo_sentences.txt      sentences not in WIC for the demo
hmm/
  estimation.py           counting, add-α smoothing, <UNK> (Task 2)
  viterbi.py              log-space Viterbi (Task 3)
  model.py                HMMTagger: fit, predict, save, load
evaluation/
  metrics.py              accuracy, P/R/F1, macro/weighted F1, confusion (Task 5)
  baseline.py             most-frequent-tag baseline (Task 5)
  error_analysis.py       error causes and report (Task 7)
pipeline/
  steps.py                one function per pipeline step
  plots.py, report.py     figures and tables
dashboard/                Streamlit GUI (app.py, ui.py, components/)
outputs/                  saved model, datasets, annotations and results
```
