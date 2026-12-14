# Task 5: Evaluation on the WIC test set

Settings were selected on WIC validation data. This test split has been evaluated previously. Unknown words are words outside the training vocabulary V (mapped to <UNK>).

## Overall

| measure | value | tokens |
|---|---|---|
| accuracy (all tokens) | 0.8608 | 21995 |
| accuracy (known words) | 0.8891 | 18264 |
| accuracy (unknown words → <UNK>) | 0.7226 | 3731 |
| macro F1 (gold-supported tags weighted equally) | 0.5896 | 21995 |
| weighted F1 (by tag frequency) | 0.8593 | 21995 |

## Baseline comparison

Baseline: every word seen in training gets its most frequent training tag, including words the HMM maps to <UNK> because they occur only k times; words never seen in training get the most frequent tag overall (N). Known and unknown are counted with the HMM's vocabulary V for both systems, so they are scored on the same tokens.

| system | accuracy | macro_f1 |
|---|---|---|
| HMM + Viterbi | 0.8608 | 0.5896 |
| Most-frequent-tag baseline | 0.8150 | 0.5627 |
| difference (HMM − baseline) | 0.0459 | 0.0268 |

| system | accuracy | known_accuracy | unknown_accuracy | macro_f1 | weighted_f1 |
|---|---|---|---|---|---|
| HMM + Viterbi | 0.8608 | 0.8891 | 0.7226 | 0.5896 | 0.8593 |
| Most-frequent-tag baseline | 0.8150 | 0.8989 | 0.4042 | 0.5627 | 0.8074 |

## Per-tag precision, recall and F1

| tag | description | support | predicted | precision_hmm | recall_hmm | f1_hmm | f1_baseline |
|---|---|---|---|---|---|---|---|
| N | Noun | 7780 | 7848 | 0.9242 | 0.9323 | 0.9282 | 0.8466 |
| NP | Noun with preposition | 3666 | 3625 | 0.8612 | 0.8516 | 0.8564 | 0.8107 |
| NC | Noun with conjunction | 513 | 574 | 0.7822 | 0.8752 | 0.8261 | 0.6958 |
| NPC | Noun with preposition and conjunction | 268 | 329 | 0.6413 | 0.7873 | 0.7069 | 0.5144 |
| PRON | Pronoun | 111 | 120 | 0.5750 | 0.6216 | 0.5974 | 0.6079 |
| PRONP | Pronoun with preposition | 156 | 180 | 0.6778 | 0.7821 | 0.7262 | 0.7374 |
| PRONC | Pronoun with conjunction | 5 | 3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| PRONPC | Pronoun with preposition and conjunction | 8 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| V | Verb | 1337 | 1278 | 0.9045 | 0.8646 | 0.8841 | 0.8684 |
| VP | Verb with preposition | 1663 | 1507 | 0.7459 | 0.6759 | 0.7091 | 0.6655 |
| VC | Verb with conjunction | 23 | 9 | 0.5556 | 0.2174 | 0.3125 | 0.3636 |
| VPC | Verb with preposition and conjunction | 87 | 78 | 0.5513 | 0.4943 | 0.5212 | 0.1698 |
| VREL | Relative verb | 821 | 927 | 0.7087 | 0.8002 | 0.7517 | 0.6684 |
| VN | Verbal noun | 576 | 590 | 0.8068 | 0.8264 | 0.8165 | 0.8071 |
| AUX | Auxiliary verb | 114 | 109 | 0.7798 | 0.7456 | 0.7623 | 0.8302 |
| ADJ | Adjective | 919 | 862 | 0.7819 | 0.7334 | 0.7569 | 0.7750 |
| ADJP | Adjective with preposition | 231 | 168 | 0.5655 | 0.4113 | 0.4762 | 0.5114 |
| ADJC | Adjective with conjunction | 29 | 14 | 0.7143 | 0.3448 | 0.4651 | 0.4545 |
| ADJPC | Adjective with preposition and conjunction | 9 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ADV | Adverb | 204 | 257 | 0.5136 | 0.6471 | 0.5727 | 0.6253 |
| NUMCR | Cardinal number | 719 | 756 | 0.9021 | 0.9485 | 0.9247 | 0.8666 |
| NUMOR | Ordinal number | 37 | 32 | 0.7812 | 0.6757 | 0.7246 | 0.7945 |
| NUMP | Number with preposition | 334 | 320 | 0.8500 | 0.8144 | 0.8318 | 0.7204 |
| NUMC | Number with conjunction | 3 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| NUMPC | Number with preposition and conjunction | 12 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.2667 |
| PREP | Preposition | 571 | 626 | 0.8419 | 0.9229 | 0.8805 | 0.8917 |
| PREPC | Preposition with conjunction | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| CONJ | Conjunction | 189 | 176 | 0.8466 | 0.7884 | 0.8164 | 0.8274 |
| INT | Interjection | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| PUNC | Punctuation | 1592 | 1593 | 0.9994 | 1.0000 | 0.9997 | 1.0000 |
| UNC | Unclassified | 18 | 14 | 0.2857 | 0.2222 | 0.2500 | 0.0000 |

![per-tag F1](../figures/per_tag_f1.png)

## Confusion matrix

Row-normalised (rows with gold tokens sum to 1, absent tags have zero rows): `task5_confusion_normalised.csv`; raw counts: `task5_confusion_counts.csv`.

![confusion](../figures/confusion_matrix.png)

### Five most frequent confusions

| gold | predicted | count | share_of_gold_tag |
|---|---|---|---|
| VP | VREL | 179 | 0.1076 |
| VP | NP | 163 | 0.0980 |
| NP | N | 161 | 0.0439 |
| N | ADJ | 133 | 0.0171 |
| ADJ | N | 132 | 0.1436 |

## Interpretation

Best tags (at least 20 test tokens):

- **PUNC** (Punctuation): F1 1.000, 1592 test tokens, 0.00% of them unknown words
- **N** (Noun): F1 0.928, 7780 test tokens, 12.29% of them unknown words
- **NUMCR** (Cardinal number): F1 0.925, 719 test tokens, 19.33% of them unknown words

Worst tags (at least 20 test tokens):

- **VC** (Verb with conjunction): F1 0.312, 23 test tokens, 56.52% of them unknown words
- **ADJC** (Adjective with conjunction): F1 0.465, 29 test tokens, 41.38% of them unknown words
- **ADJP** (Adjective with preposition): F1 0.476, 231 test tokens, 16.45% of them unknown words

The HMM is +4.59 accuracy points and +0.027 macro F1 away from the baseline. The models differ in their use of context and word forms. Known-word accuracy 88.91% vs unknown-word accuracy 72.26% measures the gap between word-specific and pooled emissions. Predictable forms and consistent local contexts can make tags easier. Rare forms share an emission column with other words, and a single preceding tag can leave ambiguity unresolved.
