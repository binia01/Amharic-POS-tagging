# Task 5: Evaluation on the WIC test set

The test split was used once, after α and k were fixed on the validation split. Unknown words are words outside the training vocabulary V (mapped to <UNK>).

## Overall

| measure | value | tokens |
|---|---|---|
| accuracy (all tokens) | 0.8472 | 21995 |
| accuracy (known words) | 0.8895 | 18264 |
| accuracy (unknown words → <UNK>) | 0.6400 | 3731 |
| macro F1 (tags weighted equally) | 0.5753 | 21995 |
| weighted F1 (by tag frequency) | 0.8448 | 21995 |

## Baseline comparison

Baseline: each known word gets its most frequent training tag; unseen words get the most frequent tag overall (N).

| system | accuracy | macro_f1 |
|---|---|---|
| HMM + Viterbi | 0.8472 | 0.5753 |
| Most-frequent-tag baseline | 0.8150 | 0.5627 |
| difference (HMM − baseline) | 0.0322 | 0.0126 |

| system | accuracy | known_accuracy | unknown_accuracy | macro_f1 | weighted_f1 |
|---|---|---|---|---|---|
| HMM + Viterbi | 0.8472 | 0.8895 | 0.6400 | 0.5753 | 0.8448 |
| Most-frequent-tag baseline | 0.8150 | 0.8989 | 0.4042 | 0.5627 | 0.8074 |

## Per-tag precision, recall and F1

| tag | description | support | predicted | precision_hmm | recall_hmm | f1_hmm | f1_baseline |
|---|---|---|---|---|---|---|---|
| N | Noun | 7780 | 7890 | 0.9156 | 0.9285 | 0.9220 | 0.8466 |
| NP | Noun with preposition | 3666 | 3738 | 0.8301 | 0.8464 | 0.8382 | 0.8107 |
| NC | Noun with conjunction | 513 | 587 | 0.7547 | 0.8635 | 0.8055 | 0.6958 |
| NPC | Noun with preposition and conjunction | 268 | 343 | 0.5948 | 0.7612 | 0.6678 | 0.5144 |
| PRON | Pronoun | 111 | 121 | 0.5702 | 0.6216 | 0.5948 | 0.6079 |
| PRONP | Pronoun with preposition | 156 | 180 | 0.6778 | 0.7821 | 0.7262 | 0.7374 |
| PRONC | Pronoun with conjunction | 5 | 3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| PRONPC | Pronoun with preposition and conjunction | 8 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| V | Verb | 1337 | 1234 | 0.8971 | 0.8280 | 0.8611 | 0.8684 |
| VP | Verb with preposition | 1663 | 1392 | 0.6947 | 0.5815 | 0.6331 | 0.6655 |
| VC | Verb with conjunction | 23 | 9 | 0.5556 | 0.2174 | 0.3125 | 0.3636 |
| VPC | Verb with preposition and conjunction | 87 | 78 | 0.3077 | 0.2759 | 0.2909 | 0.1698 |
| VREL | Relative verb | 821 | 907 | 0.7100 | 0.7844 | 0.7454 | 0.6684 |
| VN | Verbal noun | 576 | 594 | 0.8013 | 0.8264 | 0.8137 | 0.8071 |
| AUX | Auxiliary verb | 114 | 109 | 0.7890 | 0.7544 | 0.7713 | 0.8302 |
| ADJ | Adjective | 919 | 861 | 0.7828 | 0.7334 | 0.7573 | 0.7750 |
| ADJP | Adjective with preposition | 231 | 162 | 0.5617 | 0.3939 | 0.4631 | 0.5114 |
| ADJC | Adjective with conjunction | 29 | 13 | 0.7692 | 0.3448 | 0.4762 | 0.4545 |
| ADJPC | Adjective with preposition and conjunction | 9 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ADV | Adverb | 204 | 254 | 0.5197 | 0.6471 | 0.5764 | 0.6253 |
| NUMCR | Cardinal number | 719 | 757 | 0.9009 | 0.9485 | 0.9241 | 0.8666 |
| NUMOR | Ordinal number | 37 | 32 | 0.7812 | 0.6757 | 0.7246 | 0.7945 |
| NUMP | Number with preposition | 334 | 321 | 0.8505 | 0.8174 | 0.8336 | 0.7204 |
| NUMC | Number with conjunction | 3 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| NUMPC | Number with preposition and conjunction | 12 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.2667 |
| PREP | Preposition | 571 | 630 | 0.8397 | 0.9264 | 0.8809 | 0.8917 |
| CONJ | Conjunction | 189 | 174 | 0.8506 | 0.7831 | 0.8154 | 0.8274 |
| PUNC | Punctuation | 1592 | 1592 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| UNC | Unclassified | 18 | 14 | 0.2857 | 0.2222 | 0.2500 | 0.0000 |

![per-tag F1](../figures/per_tag_f1.png)

## Confusion matrix

Row-normalised (each row sums to 1): `task5_confusion_normalised.csv`; raw counts: `task5_confusion_counts.csv`.

![confusion](../figures/confusion_matrix.png)

### Five most frequent confusions

| gold | predicted | count | share_of_gold_tag |
|---|---|---|---|
| VP | NP | 273 | 0.1642 |
| VP | VREL | 171 | 0.1028 |
| NP | N | 160 | 0.0436 |
| NP | VP | 134 | 0.0366 |
| N | ADJ | 133 | 0.0171 |

## Interpretation (draft, edit before submitting)

Best tags (at least 20 test tokens):

- **PUNC** (Punctuation): F1 1.000, 1592 test tokens, 0.00% of them unknown words
- **NUMCR** (Cardinal number): F1 0.924, 719 test tokens, 19.33% of them unknown words
- **N** (Noun): F1 0.922, 7780 test tokens, 12.29% of them unknown words

Worst tags (at least 20 test tokens):

- **VPC** (Verb with preposition and conjunction): F1 0.291, 87 test tokens, 83.91% of them unknown words
- **VC** (Verb with conjunction): F1 0.312, 23 test tokens, 56.52% of them unknown words
- **ADJP** (Adjective with preposition): F1 0.463, 231 test tokens, 16.45% of them unknown words

The HMM is +3.22 accuracy points and +0.013 macro F1 away from the baseline; that difference is what the transition model (context) adds. Known-word accuracy 88.95% vs unknown-word accuracy 64.00% shows how much the rich Amharic morphology (many unseen word forms) costs.
