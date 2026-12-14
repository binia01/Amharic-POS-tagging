"""
Project-wide settings: paths, the random seed and the hyperparameter grids.

Every script reads its settings from here, so one change applies everywhere
and every reported number can be reproduced with `python main.py all`.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42                       # article split, GPAC sampling, everything random

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent

RAW_DIR = ROOT / "data" / "raw"
WIC_PATH = RAW_DIR / "wic.vert.gz"
GPAC_PATH = RAW_DIR / "GPAC.txt"

OUTPUT_DIR = ROOT / "outputs"
PROCESSED_DIR = OUTPUT_DIR / "processed"      # Task 1: sentence-level corpus files
MODEL_DIR = OUTPUT_DIR / "model"              # Task 2: saved HMM parameters
RESULTS_DIR = OUTPUT_DIR / "results"          # tables and markdown reports
FIGURES_DIR = OUTPUT_DIR / "figures"          # heatmaps and plots
GPAC_DIR = OUTPUT_DIR / "gpac"                # Task 6: application output
MANUAL_DIR = GPAC_DIR / "manual"              # Task 6: manual evaluation sample

DEMO_SENTENCES = ROOT / "data" / "demo_sentences.txt"   # Task 4 demo input

# ---------------------------------------------------------------------------
# Task 1: article-level split (shares of articles)
# ---------------------------------------------------------------------------
SPLIT_SHARES = {"train": 0.8, "val": 0.1, "test": 0.1}

# ---------------------------------------------------------------------------
# Task 2: hyperparameters chosen on the validation set only
# ---------------------------------------------------------------------------
ALPHAS = [1.0, 0.1, 0.01, 0.003, 0.001]
UNK_THRESHOLDS = [1, 2]
UNK_MODES = ["single", "affixes", "verb_affixes"]
UNK = "<UNK>"

# The short example is also used by the live Viterbi walkthrough.
TRACE_SENTENCE = "እና ሽብር ነዝተዋል !"
TRACE_TAGS = ["CONJ", "N", "NP", "V", "VP", "PUNC"]

# ---------------------------------------------------------------------------
# Task 6: GPAC
# ---------------------------------------------------------------------------
GPAC_N_SENTENCES = 600       # automatic application sample (spec: at least 500)
GPAC_MANUAL_N = 25           # manually tagged evaluation sample (spec: at least 20)
GPAC_WINDOWS = 24            # random places in the 1 GB file to read from
GPAC_WINDOW_BYTES = 256_000  # bytes read at each place
GPAC_MIN_TOKENS = 4          # keep sentences with this many tokens or more
GPAC_MAX_TOKENS = 40         # ...and at most this many
GPAC_MIN_ETHIOPIC = 0.8      # share of letters that must be Ethiopic script

# ---------------------------------------------------------------------------
# Task 7: a tag counts as "rare" if it has fewer training tokens than this
# ---------------------------------------------------------------------------
RARE_TAG_THRESHOLD = 300
