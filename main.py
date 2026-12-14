"""
Amharic POS tagger (first-order HMM + Viterbi) - pipeline entry point.

    python main.py all          # run the full pipeline from the raw corpus

or one step at a time, in this order:

    python main.py preprocess   # Task 1: WIC -> sentence-level train/val/test
    python main.py tune         # Task 2: select HMM settings on validation
    python main.py train        # Task 2: estimate and save pi, A, B
    python main.py viterbi      # Task 3: worked example + underflow demo
    python main.py demo         # Task 4: tag sentences not in WIC
    python main.py evaluate     # Task 5: test set, baseline, confusion matrix
    python main.py gpac         # Task 6: tag GPAC sample, create annotation sheet
    python main.py gpac-eval    # Task 6: score against the manual annotation
    python main.py errors       # Task 7: error analysis

Options for the worked example:
    python main.py viterbi --sentence "ልጁ ወደ ቤት ሄደ ።"
    python main.py viterbi --tags N V PUNC ADJ      # small tag set for a hand trace
"""

from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(description="Amharic HMM POS tagger pipeline")
    parser.add_argument("step", choices=["all", "preprocess", "tune", "train", "evaluate", "viterbi",
                                         "demo", "gpac", "gpac-eval", "errors"])
    parser.add_argument("--sentence", help="viterbi: trace this sentence instead of the fixed example")
    parser.add_argument("--tags", nargs="+", help="viterbi: restrict the trace to these tags")
    args = parser.parse_args(argv)

    from pipeline import steps

    actions = {
        "all": steps.run_all,
        "preprocess": steps.preprocess,
        "tune": steps.tune,
        "train": steps.train,
        "evaluate": steps.evaluate,
        "viterbi": lambda: steps.viterbi_demo(args.sentence, args.tags),
        "demo": steps.demo,
        "gpac": steps.gpac,
        "gpac-eval": steps.gpac_eval,
        "errors": steps.errors,
    }
    if actions[args.step]() is False:
        return 1
    print("\nDone. Results are in outputs/results/, figures in outputs/figures/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
