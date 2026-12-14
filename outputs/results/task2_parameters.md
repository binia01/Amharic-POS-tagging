# Task 2: HMM parameters

Estimated from the training split only: 6,433 sentences, 164,410 tokens. α = 0.01, k = 1, unknown-word mode = classes, |T| = 31, |V| = 12,234 (+40 unknown-word classes). 15,938 training tokens (frequency ≤ k) were replaced by their unknown-word class.

## Estimates

- **Initial** π(t) = (C(t₁ = t) + α) / (C(sentences) + α|T|): how often a sentence starts with t.
- **Transition** A(t′ → t) = (C(t′, t) + α) / (C(t′, ·) + α|T|), where C(t′, ·) counts t′ only where it has a successor inside the same sentence. No transition is counted across sentences.
- **Emission** B(t, w) = (C(t, w) + α) / (C(t) + α(|V| + U)), U = 40: the optional extension of the specification. Instead of one <UNK> column there is one column per unknown-word class (punctuation, digits, Latin letters, Amharic prefix group × suffix group; `hmm/estimation.py`). With U = 1 this is exactly the |V| + 1 formula.
- Without smoothing (α = 0) any unseen event has probability 0 (log = −∞) and blocks every Viterbi path through it; add-α gives every event a small non-zero probability.

## π (initial probabilities)

| tag | count_sentence_starts | pi |
|---|---|---|
| NP | 2920 | 0.4539 |
| N | 1293 | 0.2010 |
| PRONP | 411 | 0.0639 |
| ADJ | 217 | 0.0337 |
| ADV | 201 | 0.0312 |
| NPC | 190 | 0.0295 |
| PREP | 167 | 0.0260 |
| ADJP | 164 | 0.0255 |
| VP | 133 | 0.0207 |
| CONJ | 131 | 0.0204 |
| PRON | 129 | 0.0201 |
| NUMP | 111 | 0.0173 |
| NUMCR | 92 | 0.0143 |
| PUNC | 51 | 0.0079 |
| NC | 39 | 0.0061 |
| PRONPC | 35 | 0.0054 |
| V | 34 | 0.0053 |
| VREL | 30 | 0.0047 |
| VC | 26 | 0.0040 |
| UNC | 17 | 0.0026 |
| NUMOR | 8 | 0.0012 |
| VN | 7 | 0.0011 |
| PRONC | 7 | 0.0011 |
| ADJPC | 7 | 0.0011 |
| VPC | 6 | 0.0009 |
| NUMPC | 4 | 0.0006 |
| ADJC | 2 | 0.0003 |
| INT | 1 | 0.0002 |
| AUX | 0 | 0.0000 |
| PREPC | 0 | 0.0000 |
| NUMC | 0 | 0.0000 |

## A (transitions)

Full |T| × |T| matrix: `outputs/model/transitions.csv` (counts in `transition_counts.csv`).

![transitions](../figures/transition_heatmap.png)

## B (emissions): top words per tag

Full matrix: `outputs/model/emissions_full.csv.gz`; top 10 per tag: `task2_top_emissions.csv`.

| tag | top 5 words (B) |
|---|---|
| N | <UNK-none-none> (0.019), ማእከል (0.015), ብር (0.013), ስራ (0.009), <UNK-none-acc> (0.009) |
| NP | <UNK-prep-none> (0.060), <UNK-prep-def> (0.015), ለዋልታ (0.013), የኢትዮጵያ (0.013), የልማት (0.011) |
| NC | <UNK-none-conj> (0.141), <UNK-vn-conj> (0.060), <UNK-ta-conj> (0.042), <UNK-impf-conj> (0.016), ልማትና (0.013) |
| NPC | <UNK-prep-conj> (0.294), በመሆኑም (0.028), <UNK-rel-conj> (0.020), <UNK-none-conj> (0.014), የገንዘብና (0.013) |
| PRON | ሌሎች (0.076), ይህ (0.048), አንዳንድ (0.047), ይህም (0.045), ይኸው (0.039) |
| PRONP | እንዲሁም (0.298), ከዚህ (0.085), በዚሁ (0.065), በዚህም (0.044), በበኩላቸው (0.035) |
| PRONC | ሌሎችም (0.050), ይህም (0.045), ሁሉንም (0.022), ሌሎችንም (0.017), <UNK-impf-conj> (0.017) |
| PRONPC | እንዲሁም (0.099), በዚህም (0.094), ለዚህም (0.057), <UNK-prep-conj> (0.031), በሁሉም (0.016) |
| V | አስታወቀ (0.046), ገልጸዋል (0.041), ዘግቧል (0.037), አስታውቀዋል (0.035), ተናግረዋል (0.030) |
| VP | <UNK-prep-none> (0.056), እንደገለጹት (0.032), <UNK-none-none> (0.030), <UNK-prep-def> (0.029), <UNK-impf-none> (0.019) |
| VC | አያይዘውም (0.070), <UNK-ta-conj> (0.070), ሆኖም (0.070), <UNK-rel-conj> (0.059), <UNK-none-conj> (0.044) |
| VPC | <UNK-prep-conj> (0.196), <UNK-rel-conj> (0.124), <UNK-none-conj> (0.088), <UNK-impf-conj> (0.075), <UNK-vn-conj> (0.015) |
| VREL | <UNK-rel-none> (0.057), <UNK-rel-acc> (0.030), የተለያዩ (0.028), <UNK-rel-def> (0.027), ያለው (0.021) |
| VN | መሆኑን (0.114), <UNK-vn-none> (0.040), <UNK-vn-acc> (0.038), መሆናቸውን (0.028), መስጠት (0.019) |
| AUX | ነው (0.542), ናቸው (0.068), ሆነ (0.020), ሲሆን (0.019), ነበር (0.015) |
| ADJ | አቶ (0.151), ከፍተኛ (0.041), ዶክተር (0.028), መንግስታዊ (0.026), ዋና (0.024) |
| ADJP | <UNK-prep-none> (0.074), በከፍተኛ (0.016), በአዲስ (0.016), በሙሉ (0.013), የግል (0.013) |
| ADJC | <UNK-none-conj> (0.092), መንግስታዊና (0.073), እኮኖሚያዊና (0.029), <UNK-ta-conj> (0.026), ማሀበራዊና (0.022) |
| ADJPC | <UNK-prep-conj> (0.092), የጥቃቅንና (0.036), በቀጣይም (0.031), የማሀበራዊና (0.015), በጥቃቅንና (0.015) |
| ADV | ዛሬ (0.177), ትናንት (0.070), በተለይም (0.054), ብቻ (0.049), በተለይ (0.041) |
| NUMCR | <UNK-NUM> (0.087), ሺ (0.082), ሚሊየን (0.061), አንድ (0.046), 8 (0.029) |
| NUMOR | 2ኛ (0.084), 3ኛ (0.062), ሁለተኛ (0.053), 4ኛ (0.050), <UNK-NUM> (0.031) |
| NUMP | <UNK-NUM-PREFIXED> (0.137), ሺ (0.036), ሚሊየን (0.034), ለአንድ (0.033), በመቶ (0.028) |
| NUMC | <UNK-NUM> (0.048), አንድም (0.014), አንድና (0.014), ሁለቱም (0.014), 11 (0.007) |
| NUMPC | <UNK-prep-conj> (0.037), በሁለቱም (0.037), <UNK-NUM-PREFIXED> (0.025), የሁለቱም (0.019), እና (0.013) |
| PREP | ላይ (0.312), ወደ (0.105), ጋር (0.090), ውስጥ (0.087), እስከ (0.055) |
| PREPC | ውስጥና (0.016), ውስጥም (0.008), በኋላም (0.008), ላይም (0.008), <UNK-none-def> (0.000) |
| CONJ | እና (0.469), ግን (0.050), ደግሞ (0.047), ኢና (0.039), በመሆኑም (0.039) |
| INT | መካከል (0.008), <UNK-impf-none> (0.008), <UNK-none-def> (0.000), <UNK-none-acc> (0.000), <UNK-none-plural> (0.000) |
| PUNC | ። (0.557), ፣ (0.245), ፤ (0.097), " (0.035), - (0.032) |
| UNC | ያህል (0.128), በተለይም (0.070), <UNK-none-none> (0.023), በተለይ (0.019), መካከል (0.015) |

## Unknown-word classes

How many rare training tokens fell into each class, and their most frequent tag:

| class | training tokens | most frequent tag |
|---|---|---|
| <UNK-prep-none> | 2812 | NP |
| <UNK-none-none> | 1837 | N |
| <UNK-prep-conj> | 1154 | NPC |
| <UNK-none-conj> | 935 | NC |
| <UNK-prep-def> | 914 | NP |
| <UNK-ta-none> | 638 | N |
| <UNK-rel-none> | 599 | VREL |
| <UNK-none-acc> | 595 | N |
| <UNK-impf-none> | 544 | VP |
| <UNK-NUM> | 507 | NUMCR |
| <UNK-prep-acc> | 397 | NP |
| <UNK-NUM-PREFIXED> | 379 | NUMP |
| <UNK-none-def> | 376 | N |
| <UNK-vn-none> | 350 | VN |
| <UNK-vn-conj> | 333 | NC |
| <UNK-ta-conj> | 319 | NC |
| <UNK-vn-acc> | 276 | VN |
| <UNK-prep-plural> | 265 | NP |
| <UNK-rel-acc> | 256 | VREL |
| <UNK-none-plural> | 252 | N |
| <UNK-rel-def> | 229 | VREL |
| <UNK-impf-conj> | 208 | NC |
| <UNK-rel-conj> | 206 | VPC |
| <UNK-ta-acc> | 187 | N |
| <UNK-ta-def> | 171 | V |
| <UNK-prep-verb> | 170 | NP |
| <UNK-none-verb> | 149 | N |
| <UNK-ta-verb> | 134 | V |
| <UNK-impf-def> | 128 | VP |
| <UNK-impf-verb> | 118 | V |
| <UNK-impf-acc> | 103 | N |
| <UNK-vn-def> | 100 | VN |
| <UNK-ta-plural> | 88 | N |
| <UNK-rel-verb> | 75 | VREL |
| <UNK-impf-plural> | 49 | N |
| <UNK-vn-plural> | 39 | N |
| <UNK-vn-verb> | 31 | VN |
| <UNK-rel-plural> | 14 | NP |
| <UNK-PUNC> | 1 | PUNC |
