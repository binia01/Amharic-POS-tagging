# Task 6: Applying the tagger to GPAC

## Application (automatic tagging, no gold tags)

### How sentences were selected and segmented

GPAC.txt (1,063,098,071 bytes) is one single line, so it is sampled rather than read whole: 24 windows of 256,000 bytes at random offsets (seed 42). Each window is normalised and tokenised with the WIC rules (`data/tokenizer.py`, including ፡፡ → ።) and split into sentences at ። ? ! ፧. Sentences cut by a window edge, without final punctuation, shorter than 4 or longer than 40 tokens, less than 80% Ethiopic script, or duplicated were dropped; 600 sentences were then drawn at random (seed 43).

| step | sentences |
|---|---|
| sentences found in the windows | 31208 |
| dropped: cut by a window edge | 48 |
| dropped: no sentence-final punctuation | 0 |
| dropped: fewer than 4 tokens | 2230 |
| dropped: more than 40 tokens | 1253 |
| dropped: less than 80% Ethiopic letters | 7 |
| dropped: exact duplicate | 77 |
| kept as candidates | 27593 |

Offsets: 91,346,639, 94,859,666, 100,095,646, 136,164,557, 194,021,433, 214,130,295, 394,099,739, 460,226,801, 466,458,460, 478,689,120, 531,795,064, 545,478,790, 559,564,001, 695,706,134, 741,192,069, 762,565,028, 781,988,565, 808,971,289, 822,593,032, 835,462,207, 892,519,743, 912,553,975, 985,004,820, 1,036,932,468

### Output

`outputs/gpac/gpac_auto_tagged.tsv` (columns sentence_id, word, predicted_tag): 600 sentences, 9,318 tokens.

### Unknown words

| corpus | unknown share | tokens |
|---|---|---|
| GPAC sample, all tokens | 0.4334 | 9318 |
| GPAC sample, word tokens (no punctuation) | 0.4686 | 8378 |
| WIC test set, all tokens | 0.1696 | 21995 |

Most frequent unknown GPAC words (all in `outputs/gpac/gpac_unknown_words.csv`):

| word | count |
|---|---|
| ? | 36 |
| ) | 33 |
| ( | 27 |
| ዓመት | 13 |
| ሕይወት | 11 |
| ፥ | 11 |
| ም | 10 |
| ሰዓት | 9 |
| ዓ | 9 |
| እንዲህ | 9 |
| እኔ | 8 |
| እዚህ | 8 |
| ዓለም | 7 |
| ሥራ | 7 |
| የዓለም | 6 |
| ሕዝብ | 6 |
| ዓይነት | 6 |
| ብለን | 5 |
| ይጠፋል | 5 |
| ነህ | 5 |
| ብዬ | 4 |
| ምክንያቱም | 4 |
| ሺህ | 4 |
| 0 | 4 |
| አንፃር | 4 |

### Predicted tag distribution vs WIC training data

| tag | GPAC predicted share | WIC training share |
|---|---|---|
| N | 0.3118 | 0.3577 |
| NP | 0.1509 | 0.1676 |
| VP | 0.0720 | 0.0750 |
| PUNC | 0.0994 | 0.0693 |
| V | 0.0779 | 0.0606 |
| ADJ | 0.0269 | 0.0448 |
| VREL | 0.0456 | 0.0361 |
| NUMCR | 0.0262 | 0.0314 |
| PREP | 0.0342 | 0.0270 |
| VN | 0.0270 | 0.0252 |
| NC | 0.0279 | 0.0227 |
| NUMP | 0.0060 | 0.0135 |
| NPC | 0.0144 | 0.0119 |
| ADV | 0.0102 | 0.0119 |
| ADJP | 0.0039 | 0.0115 |
| PRONP | 0.0071 | 0.0075 |
| CONJ | 0.0133 | 0.0066 |
| PRON | 0.0171 | 0.0050 |
| AUX | 0.0207 | 0.0048 |
| VPC | 0.0041 | 0.0042 |
| NUMOR | 0.0008 | 0.0012 |
| ADJC | 0.0002 | 0.0012 |
| VC | 0.0009 | 0.0009 |
| UNC | 0.0011 | 0.0008 |
| ADJPC | 0.0000 | 0.0005 |
| PRONPC | 0.0001 | 0.0004 |
| PRONC | 0.0001 | 0.0003 |
| NUMPC | 0.0003 | 0.0002 |
| NUMC | 0.0000 | 0.0001 |
| PREPC | 0.0000 | 0.0000 |
| INT | 0.0000 | 0.0000 |

### First five tagged sentences (`*` = unknown word)

**Sentence 1:** በዩኒቨርስቲዎች/NP* የተፈጠረው/VREL አለመረጋጋትና/NC* ግጭት/N ፖለቲካዊ/ADJ ችግር/N መሆኑን/VN የትምህርት/NP ሚኒስትሩ/N ዶ/ር/ADJ ጥላዬ/N* ጌቴ/N* ያስታወቁ/VREL* ሲሆን/VP ችግሩንም/NC* በዘላቂነት/NP ለመፍታት/NP ጥረት/N እየተደረገ/V ነው/AUX ብለዋል/V ።/PUNC

**Sentence 2:** ከዕለታት/NP* አንድ/NUMCR ቀን/N ፤/PUNC አንድ/NUMCR ፣/PUNC አገር/N ሳያውቀው/VP* የሞተ/NP* ሰዓሊ/N* ነበረ/V* ።/PUNC

**Sentence 3:** ይህ/PRON ሰዓሊ/N* የተከራየው/VREL* ግቢ/N ውስጥ/PREP አንድ/NUMCR ካቲካላ/N* አረቄ/N የሚሸጥበት/VREL* ቤት/N አለ/V ።/PUNC

**Sentence 4:** ስለሆነም/CONJ እሱ/N* ወደ/PREP ካቲካላው/VP* ቤት/N ሲገባ/N* አፍ/N* ሁሉ/PRON ይዘጋል/V* ።/PUNC

**Sentence 5:** የምዕራቡ/NP* ዓለም/N* የሚሰጠውን/VREL የገንዘብ/NP እርዳታ/N ለማግኘት/NP የመድበለ/NP* ፓርቲ/N መርህን/VN* ህገ/N መንግስቱ/N ውስጥ/PREP ቢያስገባም/NC* በተግባር/NP ግን/CONJ አልተተረጎመም/V* ።/PUNC

## Evaluation (manual sample)

25 sentences were drawn for manual tagging (ids 11, 52, 60, 71, 95, 97, 150, 200, 224, 236, 239, 241, 247, 264, 313, 367, 385, 387, 402, 436, 474, 504, 566, 571, 583). Fill `outputs/gpac/manual/gpac_manual_annotator1.tsv` (see the README there), then run `python main.py gpac-eval`. Results go to `task6_gpac_manual_eval.md`.
