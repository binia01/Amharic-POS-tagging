"""
Task 4: command-line Amharic POS tagger.

Loads the saved parameters from outputs/model (no retraining), tokenises the
input with the same rules as Task 1, runs Viterbi, and prints each word next
to its tag. Words outside the training vocabulary are marked <UNK>.

    python tag.py "ተማሪዎቹ ፈተናውን በጥሩ ውጤት አለፉ ።"      # one or more sentences
    python tag.py --file data/demo_sentences.txt         # one sentence per line
    python tag.py                                        # interactive; empty line quits
"""

from __future__ import annotations

import argparse
import sys
import unicodedata

import config as C
from data.tokenizer import tokenize_sentences
from data.wic import TAG_DESCRIPTIONS
from hmm.model import HMMTagger


def _width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def tag_text(model: HMMTagger, text: str) -> None:
    for words in tokenize_sentences(text):
        tags, unknown = model.predict_with_unknown(words)
        col = max(_width(w) for w in words) + 2
        print()
        print(f"  {'WORD'.ljust(col)}{'TAG'.ljust(8)}MEANING")
        print("  " + "-" * (col + 34))
        for w, t, u in zip(words, tags, unknown):
            mark = "   <UNK>" if u else ""
            print(f"  {w}{' ' * (col - _width(w))}{t.ljust(8)}{TAG_DESCRIPTIONS.get(t, '')}{mark}")
        n_unk = sum(unknown)
        if n_unk:
            print(f"  ({n_unk} word{'s' if n_unk > 1 else ''} outside the vocabulary, tagged via <UNK>)")


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="Tag Amharic text with the trained HMM.")
    parser.add_argument("text", nargs="*", help="sentence(s) to tag")
    parser.add_argument("--file", help="file with one sentence per line")
    parser.add_argument("--model", default=str(C.MODEL_DIR), help="folder with the saved model")
    args = parser.parse_args(argv)

    try:
        model = HMMTagger.load(args.model)
    except (FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"Loaded model: {len(model.tags)} tags, {len(model.vocab):,} known words, "
          f"mode={model.unk_mode}, alpha={model.alpha}, k={model.unk_threshold}")

    if args.file:
        with open(args.file, encoding="utf-8-sig") as fh:
            for line in fh:
                if line.strip():
                    print(f"\n> {line.strip()}")
                    tag_text(model, line)
    elif args.text:
        tag_text(model, " ".join(args.text))
    else:
        print("Type an Amharic sentence and press Enter (empty line to quit).")
        while True:
            try:
                line = input("\n> ")
            except (EOFError, KeyboardInterrupt):
                break
            if not line.strip():
                break
            tag_text(model, line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
