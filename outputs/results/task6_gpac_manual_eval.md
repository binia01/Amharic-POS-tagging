# Task 6: Evaluation on manually tagged GPAC sentences

25 sentences, 390 tokens, tagged by hand with the WIC tagset.

## Annotation

A second annotator independently tagged 25 of the 25 sentences (390 tokens): raw agreement 74.10%, Cohen's κ = 0.690.
101 disagreements were listed in `outputs/gpac/manual/disagreements.tsv` for adjudication against WIC's conventions.

**Gold standard used for the results below:** the adjudicated gold sheet (gpac_manual_gold.tsv).

## Results

| measure | value | tokens |
|---|---|---|
| accuracy | 0.7308 | 390 |
| accuracy (known words) | 0.8638 | 235 |
| accuracy (unknown words) | 0.5290 | 155 |
| macro F1 | 0.5547 | 390 |
| weighted F1 | 0.7397 | 390 |

## Per tag

| tag | precision | recall | f1 | support | predicted |
|---|---|---|---|---|---|
| N | 0.8099 | 0.8596 | 0.8340 | 114 | 121 |
| NP | 0.5246 | 0.8205 | 0.6400 | 39 | 61 |
| NC | 0.5455 | 0.6667 | 0.6000 | 9 | 11 |
| NPC | 0.2857 | 1.0000 | 0.4444 | 2 | 7 |
| PRON | 0.8333 | 0.7143 | 0.7692 | 7 | 6 |
| PRONP | 0.0000 | 0.0000 | 0.0000 | 3 | 1 |
| PRONC | 0.0000 | 0.0000 | 0.0000 | 0 | 1 |
| PRONPC | 0.0000 | 0.0000 | 0.0000 | 1 | 0 |
| V | 0.9310 | 0.5745 | 0.7105 | 47 | 29 |
| VP | 0.1290 | 1.0000 | 0.2286 | 4 | 31 |
| VC | 0.0000 | 0.0000 | 0.0000 | 1 | 0 |
| VPC | 0.0000 | 0.0000 | 0.0000 | 2 | 0 |
| VREL | 1.0000 | 0.4375 | 0.6087 | 32 | 14 |
| VN | 0.5333 | 0.5000 | 0.5161 | 16 | 15 |
| AUX | 1.0000 | 1.0000 | 1.0000 | 7 | 7 |
| ADJ | 0.7778 | 0.4667 | 0.5833 | 15 | 9 |
| ADJP | 1.0000 | 0.2857 | 0.4444 | 7 | 2 |
| ADJC | 0.0000 | 0.0000 | 0.0000 | 1 | 0 |
| ADV | 0.8750 | 0.5000 | 0.6364 | 14 | 8 |
| NUMCR | 1.0000 | 1.0000 | 1.0000 | 9 | 9 |
| NUMP | 1.0000 | 1.0000 | 1.0000 | 2 | 2 |
| PREP | 1.0000 | 0.8889 | 0.9412 | 18 | 16 |
| CONJ | 0.8000 | 0.8000 | 0.8000 | 5 | 5 |
| PUNC | 1.0000 | 1.0000 | 1.0000 | 35 | 35 |

### Most frequent confusions

| gold | predicted | count | share_of_gold_tag |
|---|---|---|---|
| V | N | 10 | 0.2128 |
| V | VP | 10 | 0.2128 |
| VREL | NP | 9 | 0.2812 |
| N | VN | 7 | 0.0614 |
| VREL | VP | 7 | 0.2188 |
