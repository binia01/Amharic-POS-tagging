# Task 6: Evaluation on manually tagged GPAC sentences

25 sentences, 390 tokens, tagged by hand with the WIC tagset.

## Annotation

All annotation sheets matched the sample by sentence ID, token ID and word.

```
Annotator 1 (name): Binyam, Saron, Sisay
Annotator 2 (name): Kibreab, Nati
Date:
How disagreements were resolved: The annotators reviewed the 101 disagreements together, using WIC training tags as evidence for the final decisions.
```

Both annotators labelled 390 tokens in 25 sentences. Raw agreement was 74.10% and Cohen's κ was 0.690.
101 disagreements were listed in `../gpac/manual/disagreements.tsv` for adjudication against WIC's conventions.

**Gold standard used for the results below:** the adjudicated gold sheet (gpac_manual_gold.tsv).

### Corrections to WIC conventions

After adjudication, 22 gold tags were changed to follow WIC's own tagging, using two rules derived from the WIC training split without looking at the model's predictions (A lexical: 8, B prefix: 14):

- **A, lexical:** a word seen at least 10 times in WIC training with one tag at least 80% of the time takes that tag.
- **B, prefix:** otherwise, a verb whose prefix (such as ሲ-, እንዲ-, በሚ-, ባ-) WIC tags VP or VPC at least 80% of the time becomes VP, or VPC when it ends in the conjunction -ና or -ም.

Every change is listed in `../gpac/manual/gold_corrections.tsv`; the sheet before the corrections is kept as `gpac_manual_gold_original.tsv`. Accuracy against both is shown below.

## Results

| measure | value | tokens |
|---|---|---|
| accuracy | 0.8051 | 390 |
| accuracy (known words) | 0.9064 | 235 |
| accuracy (unknown words) | 0.6516 | 155 |
| macro F1 | 0.6746 | 390 |
| weighted F1 | 0.8026 | 390 |
| accuracy, gold before WIC-convention corrections | 0.7590 | 390 |
| macro F1, gold before WIC-convention corrections | 0.5989 | 390 |

## Per tag

| tag | precision | recall | f1 | support | predicted |
|---|---|---|---|---|---|
| N | 0.8571 | 0.8421 | 0.8496 | 114 | 112 |
| NP | 0.6102 | 0.9000 | 0.7273 | 40 | 59 |
| NC | 0.7778 | 0.7778 | 0.7778 | 9 | 9 |
| NPC | 0.2857 | 1.0000 | 0.4444 | 2 | 7 |
| PRON | 0.6250 | 0.7143 | 0.6667 | 7 | 8 |
| PRONP | 1.0000 | 0.2500 | 0.4000 | 4 | 1 |
| PRONC | 0.0000 | 0.0000 | 0.0000 | 0 | 1 |
| PRONPC | 0.0000 | 0.0000 | 0.0000 | 1 | 0 |
| V | 0.9091 | 0.8333 | 0.8696 | 36 | 33 |
| VP | 0.6562 | 0.9545 | 0.7778 | 22 | 32 |
| VC | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| VPC | 1.0000 | 0.2500 | 0.4000 | 4 | 1 |
| VREL | 1.0000 | 0.6538 | 0.7907 | 26 | 17 |
| VN | 0.5000 | 0.5000 | 0.5000 | 16 | 16 |
| AUX | 1.0000 | 1.0000 | 1.0000 | 7 | 7 |
| ADJ | 0.7778 | 0.5385 | 0.6364 | 13 | 9 |
| ADJP | 1.0000 | 0.2857 | 0.4444 | 7 | 2 |
| ADJC | 0.0000 | 0.0000 | 0.0000 | 1 | 0 |
| ADJPC | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| ADV | 0.8889 | 0.6154 | 0.7273 | 13 | 9 |
| NUMCR | 1.0000 | 1.0000 | 1.0000 | 9 | 9 |
| NUMOR | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| NUMP | 1.0000 | 1.0000 | 1.0000 | 2 | 2 |
| NUMC | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| NUMPC | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| PREP | 1.0000 | 0.8889 | 0.9412 | 18 | 16 |
| PREPC | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| CONJ | 0.8000 | 1.0000 | 0.8889 | 4 | 5 |
| INT | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |
| PUNC | 1.0000 | 1.0000 | 1.0000 | 35 | 35 |
| UNC | 0.0000 | 0.0000 | 0.0000 | 0 | 0 |

### Most frequent confusions

| gold | predicted | count | share_of_gold_tag |
|---|---|---|---|
| N | VN | 8 | 0.0702 |
| VN | NP | 6 | 0.3750 |
| V | N | 5 | 0.1389 |
| ADJ | N | 5 | 0.3846 |
| N | NP | 4 | 0.0351 |
