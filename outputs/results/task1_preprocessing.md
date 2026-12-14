# Task 1: Corpus preprocessing

Source file: `wic.vert.gz` (LINDAT/CLARIAH-CZ, http://hdl.handle.net/11234/1-2593). Random seed for the split: **42**.

## WIC format (as inspected)

- One token per line: `word<TAB>POS tag<TAB>SERA transliteration`; only the first two columns are used.
- `<doc id="...">` starts an article; there is no closing `</doc>`.
- `<title>` ... `</title>` wrap the headline, which is tagged like body text and kept as its own sentence.
- `<dateline ... />` holds article metadata (place and date) and has no tokens.
- There are **no sentence tags**: sentences end after ። ? ! ፧, at `</title>`, and at the end of an article.
- Punctuation tokens are ordinary lines tagged `PUNC` and are **kept**, because they mark boundaries.

Lines read:

| line type | lines |
|---|---|
| <doc> lines | 1065 |
| <title> lines | 1065 |
| token lines | 200561 |
| </title> lines | 1065 |
| <dateline> lines | 1065 |

## Preprocessing decisions that changed the corpus

The tokeniser rules are in `data/tokenizer.py`; the same rules are used for new text in the tagger and for GPAC.

| decision | count | examples |
|---|---|---|
| multi-word WIC tokens split at spaces (pieces keep the tag) | 5439 | ስህፈት ቤት N \| ኪሎ ሜትር N \| ኪሎ ሜትር N \| ኪሎ ሜትር N \| ሶስት አራተኛ NUMOR |
| tokens added by splitting | 6598 |  |
| WIC tokens with attached punctuation split | 182 | ወሎ፣ N \| ደቡብ፣ N \| ሚና" N \| ስጥ- V \| በኢትዮጵያ" NP |
| punctuation tokens with a non-PUNC tag relabelled PUNC | 18 | ። V \| ፣ N \| ። V \| - NP \| ፣ N |
| word tokens wrongly tagged PUNC dropped | 18 | ትግራይ \| ላይ \| ውስጥ \| እስከ \| እንዴ |
| word pieces inside PUNC-tagged tokens dropped | 103 | ቦዲጋርድና \| 3 \| ሶዳኖ \| ሲአን \| ተዋቀረ |
| lines missing the POS tag: punctuation, tagged PUNC | 1 | line 10941: '።\t::' |
| lines with invalid UTF-8 bytes (transliteration column only; not used) | 8 | line 16730 \| line 16744 \| line 29650 \| line 30565 \| line 58737 |
| tokens changed by character normalisation | 8 | line 16730: '\x93' -> '"' \| line 16744: '\x93' -> '"' \| line 29650: 'ከጎበ\x97ቸው' -> 'ከጎበቸው' \| line 30565: 'ይጎበ\x97ቸዋል' -> 'ይጎበቸዋል' \| line 58737: 'የማያገ\x97ቸውን' -> 'የማያገቸውን' |
| empty tokens dropped | 31 | line 20093: '\tV\t' \| line 23201: '\tPUNC\t' \| line 28925: '\tPUNC\t' \| line 47016: '\tPUNC\t' \| line 52799: '\tPUNC\t' |
| lines missing the POS tag: numeral, tagged NUMCR | 15 | line 34243: '1 298\t1 298' \| line 42943: '1\t1' \| line 47993: '1\t1' \| line 58318: '1\t1' \| line 74923: '1\t1' |
| punctuation-only sentences dropped | 8 | ። \| ። \| ። \| ። \| ። |

The original WIC tagset is kept: no tags were renamed or merged.

## Corpus statistics (after preprocessing)

The split is by article (80/10/10 of articles), so no article contributes to two subsets.

| subset | articles | sentences | tokens | word_types | tags |
|---|---|---|---|---|---|
| train | 852 | 6433 | 164410 | 28172 | 31 |
| val | 106 | 806 | 20592 | 7104 | 29 |
| test | 107 | 846 | 21995 | 7582 | 29 |
| overall | 1065 | 8085 | 206997 | 32432 | 31 |

## Tag inventory

| tag | description | count | share | train_count |
|---|---|---|---|---|
| N | Noun | 73969 | 0.3573 | 58813 |
| NP | Noun with preposition | 34820 | 0.1682 | 27553 |
| VP | Verb with preposition | 15486 | 0.0748 | 12331 |
| PUNC | Punctuation | 14387 | 0.0695 | 11391 |
| V | Verb | 12550 | 0.0606 | 9964 |
| ADJ | Adjective | 9158 | 0.0442 | 7369 |
| VREL | Relative verb | 7486 | 0.0362 | 5943 |
| NUMCR | Cardinal number | 6462 | 0.0312 | 5162 |
| PREP | Preposition | 5545 | 0.0268 | 4440 |
| VN | Verbal noun | 5242 | 0.0253 | 4150 |
| NC | Noun with conjunction | 4760 | 0.0230 | 3726 |
| NUMP | Number with preposition | 2859 | 0.0138 | 2214 |
| NPC | Noun with preposition and conjunction | 2446 | 0.0118 | 1955 |
| ADV | Adverb | 2415 | 0.0117 | 1949 |
| ADJP | Adjective with preposition | 2359 | 0.0114 | 1890 |
| PRONP | Pronoun with preposition | 1533 | 0.0074 | 1237 |
| CONJ | Conjunction | 1407 | 0.0068 | 1085 |
| PRON | Pronoun | 1048 | 0.0051 | 820 |
| AUX | Auxiliary verb | 1000 | 0.0048 | 787 |
| VPC | Verb with preposition and conjunction | 866 | 0.0042 | 687 |
| NUMOR | Ordinal number | 260 | 0.0013 | 199 |
| ADJC | Adjective with conjunction | 242 | 0.0012 | 191 |
| VC | Verb with conjunction | 192 | 0.0009 | 150 |
| UNC | Unclassified | 171 | 0.0008 | 136 |
| ADJPC | Adjective with preposition and conjunction | 95 | 0.0005 | 74 |
| PRONPC | Pronoun with preposition and conjunction | 80 | 0.0004 | 69 |
| PRONC | Pronoun with conjunction | 68 | 0.0003 | 56 |
| NUMPC | Number with preposition and conjunction | 55 | 0.0003 | 38 |
| NUMC | Number with conjunction | 29 | 0.0001 | 24 |
| PREPC | Preposition with conjunction | 5 | 0.0000 | 5 |
| INT | Interjection | 2 | 0.0000 | 2 |

Files: `outputs/processed/{train,val,test}.tsv` (columns sentence_id, word, tag), `outputs/processed/sentences.tsv` (sentence to article), `outputs/processed/split_articles.json` (article ids per subset).
