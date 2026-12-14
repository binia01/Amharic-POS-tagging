# Task 2: HMM parameters

Estimated from the training split only: 6,433 sentences, 164,410 tokens. α = 0.01, k = 1, unknown-word mode = verb_affixes, |T| = 31, |V| = 12,234 (+285 unknown-word classes). 15,938 training tokens (frequency ≤ k) were replaced by their unknown-word class. The model learned 119 additional groups from WIC training words using prefixes and endings associated with verb tags.

## Estimates

- **Initial** π(t) = (C(t₁ = t) + α) / (C(sentences) + α|T|): how often a sentence starts with t.
- **Transition** A(t′ → t) = (C(t′, t) + α) / (C(t′, ·) + α|T|), where C(t′, ·) counts t′ only where it has a successor inside the same sentence. No transition is counted across sentences.
- **Emission** B(t, w) = (C(t, w) + α) / (C(t) + α(|V| + U)), U = 285: the optional extension of the specification. Instead of one <UNK> column there is one column per unknown-word class (punctuation, digits, Latin letters, Amharic prefix group × suffix group; `hmm/estimation.py`). With U = 1 this is exactly the |V| + 1 formula.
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

Full |T| × |T| matrix: `../model/transitions.csv` (counts in `transition_counts.csv`).

![transitions](../figures/transition_heatmap.png)

## B (emissions): top words per tag

Full matrix: `../model/emissions_full.csv.gz`; top 10 per tag: `task2_top_emissions.csv`.

| tag | top 5 words (B) |
|---|---|
| N | <UNK-none-none> (0.017), ማእከል (0.015), ብር (0.013), ስራ (0.009), <UNK-none-acc> (0.009) |
| NP | <UNK-በ-none> (0.019), <UNK-የ-none> (0.015), ለዋልታ (0.013), የኢትዮጵያ (0.013), የልማት (0.011) |
| NC | <UNK-none-conj> (0.139), <UNK-መ-conj> (0.043), <UNK-አ-conj> (0.031), <UNK-ማ-conj> (0.017), ልማትና (0.013) |
| NPC | <UNK-የ-conj> (0.090), <UNK-በ-conj> (0.088), <UNK-ለ-conj> (0.041), <UNK-ከ-conj> (0.032), በመሆኑም (0.028) |
| PRON | ሌሎች (0.076), ይህ (0.048), አንዳንድ (0.047), ይህም (0.044), ይኸው (0.039) |
| PRONP | እንዲሁም (0.297), ከዚህ (0.085), በዚሁ (0.065), በዚህም (0.044), በበኩላቸው (0.035) |
| PRONC | ሌሎችም (0.050), ይህም (0.044), ሁሉንም (0.022), ይሁንና (0.017), ሌሎችንም (0.017) |
| PRONPC | እንዲሁም (0.098), በዚህም (0.093), ለዚህም (0.057), <UNK-ለ-conj> (0.016), ከሁሉም (0.016) |
| V | አስታወቀ (0.046), ገልጸዋል (0.041), ዘግቧል (0.037), አስታውቀዋል (0.034), ተናግረዋል (0.030) |
| VP | እንደገለጹት (0.032), <UNK-እንደ-none> (0.017), ሲሆን (0.013), <UNK-እንዲ-none> (0.011), እንደሆነ (0.009) |
| VC | ሆኖም (0.069), አያይዘውም (0.069), <UNK-ተ-conj> (0.051), <UNK-none-conj> (0.036), <UNK-የሚ-conj> (0.025) |
| VPC | <UNK-እንደ-conj> (0.068), <UNK-none-conj> (0.060), <UNK-የሚ-conj> (0.060), <UNK-እንዲ-conj> (0.054), <UNK-የተ-conj> (0.037) |
| VREL | <UNK-የሚ-none> (0.030), የተለያዩ (0.028), ያለው (0.021), <UNK-የሚ-acc> (0.017), ያልሆኑ (0.017) |
| VN | መሆኑን (0.114), መሆናቸውን (0.028), <UNK-መ-acc> (0.025), <UNK-መ-none> (0.024), መስጠት (0.019) |
| AUX | ነው (0.540), ናቸው (0.068), ሆነ (0.020), ሲሆን (0.019), ነበር (0.015) |
| ADJ | አቶ (0.151), ከፍተኛ (0.041), ዶክተር (0.028), መንግስታዊ (0.026), ዋና (0.024) |
| ADJP | <UNK-በ-none> (0.022), በከፍተኛ (0.016), በአዲስ (0.016), በሙሉ (0.013), የግል (0.013) |
| ADJC | <UNK-none-conj> (0.092), መንግስታዊና (0.073), እኮኖሚያዊና (0.028), ማሀበራዊና (0.022), <UNK-አ-conj> (0.019) |
| ADJPC | <UNK-በ-conj> (0.040), የጥቃቅንና (0.035), <UNK-የ-conj> (0.030), በቀጣይም (0.030), በጥቃቅንና (0.015) |
| ADV | ዛሬ (0.176), ትናንት (0.070), በተለይም (0.054), ብቻ (0.049), በተለይ (0.041) |
| NUMCR | <UNK-NUM> (0.087), ሺ (0.082), ሚሊየን (0.061), አንድ (0.046), 8 (0.029) |
| NUMOR | 2ኛ (0.083), 3ኛ (0.062), ሁለተኛ (0.052), 4ኛ (0.049), <UNK-NUM> (0.031) |
| NUMP | <UNK-NUM-PREFIXED> (0.137), ሺ (0.036), ሚሊየን (0.034), ለአንድ (0.033), በመቶ (0.028) |
| NUMC | <UNK-NUM> (0.047), ሁለቱም (0.013), አንድና (0.013), አንድም (0.013), <UNK-አ-conj> (0.007) |
| NUMPC | በሁለቱም (0.037), <UNK-NUM-PREFIXED> (0.025), የሁለቱም (0.018), <UNK-በ-conj> (0.012), እና (0.012) |
| PREP | ላይ (0.312), ወደ (0.105), ጋር (0.090), ውስጥ (0.087), እስከ (0.055) |
| PREPC | ውስጥና (0.015), ውስጥም (0.008), በኋላም (0.008), ላይም (0.008), <UNK-የሚ-conj:end1=ም> (0.000) |
| CONJ | እና (0.469), ግን (0.050), ደግሞ (0.047), ኢና (0.039), በመሆኑም (0.039) |
| INT | <UNK-እ-none:order=5> (0.008), መካከል (0.008), <UNK-የሚ-conj:end1=ም> (0.000), <UNK-የ-none:order=1> (0.000), <UNK-የ-none:order=0> (0.000) |
| PUNC | ። (0.557), ፣ (0.245), ፤ (0.097), " (0.035), - (0.032) |
| UNC | ያህል (0.126), በተለይም (0.069), በተለይ (0.019), አቶ (0.015), ብቻ (0.015) |

## Unknown-word classes

Counts contributed by rare words and the most frequent tag for each class

| class | count mass | most frequent tag |
|---|---|---|
| <UNK-none-none> | 1271.0000 | N |
| <UNK-none-conj> | 859.0000 | NC |
| <UNK-በ-none> | 662.0000 | NP |
| <UNK-none-acc> | 583.0000 | N |
| <UNK-NUM> | 507.0000 | NUMCR |
| <UNK-የ-none> | 492.0000 | NP |
| <UNK-NUM-PREFIXED> | 379.0000 | NUMP |
| <UNK-በ-conj> | 302.0000 | NPC |
| <UNK-አ-none> | 295.0000 | N |
| <UNK-የ-conj> | 290.0000 | NPC |
| <UNK-none-def:end1=ው> | 268.0000 | N |
| <UNK-ለ-none> | 253.0000 | NP |
| <UNK-እንደ-none> | 244.0000 | VP |
| <UNK-የሚ-none> | 243.0000 | VREL |
| <UNK-none-plural> | 240.0000 | N |
| <UNK-መ-conj> | 236.0000 | NC |
| <UNK-መ-none> | 220.0000 | VN |
| <UNK-አ-conj> | 218.0000 | NC |
| <UNK-መ-acc> | 183.0000 | VN |
| <UNK-ከ-none> | 163.0000 | NP |
| <UNK-የ-acc> | 155.0000 | NP |
| <UNK-እንዲ-none> | 154.0000 | VP |
| <UNK-ከ-def> | 153.0000 | VP |
| <UNK-ለ-conj> | 148.0000 | NPC |
| <UNK-አ-acc> | 140.0000 | N |
| <UNK-የተ-none> | 138.0000 | VREL |
| <UNK-ከ-conj> | 135.0000 | NPC |
| <UNK-ማ-none> | 130.0000 | VN |
| <UNK-የሚ-acc> | 127.0000 | VREL |
| <UNK-none-none:prefix=ሊ> | 114.0000 | VP |
| <UNK-በመ-none> | 110.0000 | NP |
| <UNK-የሚ-def> | 104.0000 | VREL |
| <UNK-ከ-none:end1=ት> | 99.0000 | NP |
| <UNK-ማ-conj> | 97.0000 | NC |
| <UNK-ማ-acc> | 93.0000 | VN |
| <UNK-እ-conj> | 93.0000 | NC |
| <UNK-የ-def> | 87.0000 | VREL |
| <UNK-እ-none:prefix=እየ> | 85.0000 | V |
| <UNK-በሚ-none> | 82.0000 | VP |
| <UNK-እንደ-def> | 80.0000 | VP |
| <UNK-የሚ-conj> | 79.0000 | VPC |
| <UNK-none-none:order=0> | 78.0000 | N |
| <UNK-none-verb:end1=ል> | 78.0000 | N |
| <UNK-ይ-verb> | 77.0000 | V |
| <UNK-እንደ-conj> | 76.0000 | VPC |
| <UNK-መ-def> | 76.0000 | VN |
| <UNK-none-none:order=1> | 75.0000 | N |
| <UNK-እ-none:order=5> | 72.0000 | VP |
| <UNK-ለ-def> | 70.0000 | NP |
| <UNK-ተ-def> | 68.0000 | V |
| <UNK-ተ-conj> | 68.0000 | NC |
| <UNK-በተ-none> | 68.0000 | VP |
| <UNK-ለ-plural> | 67.0000 | NP |
| <UNK-በመ-def> | 66.0000 | NP |
| <UNK-በ-def> | 63.0000 | NP |
| <UNK-ተ-verb> | 62.0000 | V |
| <UNK-ያ-def> | 61.0000 | VREL |
| <UNK-እንዲ-conj> | 61.0000 | VPC |
| <UNK-የ-acc:end2=ውን> | 61.0000 | NP |
| <UNK-በሚ-def> | 61.0000 | VP |
| <UNK-የማ-none> | 61.0000 | NP |
| <UNK-በ-plural> | 59.0000 | NP |
| <UNK-የ-plural> | 58.0000 | NP |
| <UNK-የተ-def> | 57.0000 | VREL |
| <UNK-የ-none:order=1> | 57.0000 | NP |
| <UNK-አ-plural> | 56.0000 | N |
| <UNK-ስለ-none:order=5> | 55.0000 | VP |
| <UNK-ተ-none:order=6> | 54.0000 | V |
| <UNK-በ-def:end1=ቱ> | 52.0000 | NP |
| <UNK-የተ-conj> | 51.0000 | VPC |
| <UNK-አ-def> | 51.0000 | V |
| <UNK-ከ-none:order=1> | 51.0000 | VP |
| <UNK-በ-def:end2=ቸው> | 50.0000 | NP |
| <UNK-ያ-none:order=5> | 50.0000 | VREL |
| <UNK-none-def:end1=ቱ> | 50.0000 | N |
| <UNK-በ-acc> | 50.0000 | NP |
| <UNK-በመ-conj> | 50.0000 | NPC |
| <UNK-ቢ-conj> | 49.0000 | VP |
| <UNK-አ-none:order=6> | 48.0000 | V |
| <UNK-ከ-plural> | 48.0000 | NP |
| <UNK-እ-def> | 48.0000 | VP |
| <UNK-ተ-acc> | 47.0000 | N |
| <UNK-እንደ-conj:end1=ም> | 47.0000 | VP |
| <UNK-እ-acc> | 44.0000 | N |
| <UNK-አ-verb> | 44.0000 | V |
| <UNK-ይ-none> | 44.0000 | V |
| <UNK-ለመ-none> | 43.0000 | NP |
| <UNK-ለ-none:order=1> | 43.0000 | NP |
| <UNK-በ-verb> | 41.0000 | NP |
| <UNK-ስለ-none> | 39.0000 | VP |
| <UNK-የ-none:order=0> | 39.0000 | NP |
| <UNK-ከ-acc> | 39.0000 | NP |
| <UNK-የ-def:end2=ቸው> | 38.0000 | VREL |
| <UNK-የተ-acc> | 38.0000 | VREL |
| <UNK-ያ-verb> | 38.0000 | V |
| <UNK-ተ-none> | 35.0000 | N |
| <UNK-ያ-conj> | 35.0000 | VPC |
| <UNK-ለመ-conj> | 34.0000 | NPC |
| <UNK-ለ-def:end2=ቸው> | 34.0000 | VP |
| <UNK-ሲ-none:order=1> | 34.0000 | VP |
| <UNK-ያ-none:order=1> | 32.0000 | VREL |
| <UNK-ከ-none:end1=ር> | 32.0000 | NP |
| <UNK-በተ-def> | 32.0000 | VP |
| <UNK-ተ-plural> | 32.0000 | N |
| <UNK-ያ-acc> | 31.0000 | VREL |
| <UNK-እ-none:order=0> | 31.0000 | VP |
| <UNK-የማ-conj> | 31.0000 | NPC |
| <UNK-ከ-def:end1=ቱ> | 31.0000 | NP |
| <UNK-ከ-none:order=0> | 30.0000 | VP |
| <UNK-እ-none:prefix=እያ> | 30.0000 | V |
| <UNK-ተ-none:order=0> | 29.0000 | V |
| <UNK-አ-def:end2=ቸው> | 28.0000 | N |
| <UNK-በ-none:order=0> | 28.0000 | NP |
| <UNK-none-def:prefix=ሊ> | 28.0000 | VP |
| <UNK-ት-acc> | 27.0000 | N |
| <UNK-ለ-acc> | 27.0000 | NP |
| <UNK-የ-def:end1=ቱ> | 27.0000 | NP |
| <UNK-መ-plural> | 27.0000 | N |
| <UNK-የ-verb> | 27.0000 | NP |
| <UNK-እንዲ-def> | 27.0000 | VP |
| <UNK-የተ-acc:end2=ውን> | 26.0000 | VREL |
| <UNK-እ-plural> | 26.0000 | N |
| <UNK-none-none:end2=በት> | 25.0000 | VP |
| <UNK-none-none:prefix=ሳይ> | 25.0000 | VP |
| <UNK-ት-conj> | 23.0000 | NC |
| <UNK-መ-verb> | 23.0000 | VN |
| <UNK-ተ-none:order=5> | 23.0000 | N |
| <UNK-የ-acc:end2=ትን> | 23.0000 | VREL |
| <UNK-እ-none:order=1> | 23.0000 | VP |
| <UNK-እ-none:order=3> | 23.0000 | N |
| <UNK-none-verb:end2=ዋል> | 22.0000 | V |
| <UNK-እንደ-verb> | 22.0000 | VP |
| <UNK-none-verb:end1=ሉ> | 22.0000 | VP |
| <UNK-ስለ-def> | 22.0000 | NP |
| <UNK-ያ-none:order=0> | 22.0000 | VREL |
| <UNK-የሚ-verb> | 22.0000 | VREL |
| <UNK-የማ-acc> | 21.0000 | NP |
| <UNK-ስለ-conj> | 21.0000 | VPC |
| <UNK-እንደ-none:order=3> | 21.0000 | VP |
| <UNK-ተ-none:order=1> | 21.0000 | V |
| <UNK-በ-none:end2=በት> | 21.0000 | VP |
| <UNK-ለ-def:end1=ቱ> | 21.0000 | NP |
| <UNK-none-none:end1=ሩ> | 20.0000 | N |
| <UNK-ከ-none:end1=ያ> | 20.0000 | NP |
| <UNK-የማ-none:end1=ት> | 19.0000 | NP |
| <UNK-የማ-none:prefix=የማይ> | 19.0000 | VREL |
| <UNK-አ-verb:end2=ዋል> | 19.0000 | V |
| <UNK-አ-conj:prefix=አል> | 19.0000 | V |
| <UNK-በተ-conj> | 18.0000 | VPC |
| <UNK-እ-none> | 18.0000 | N |
| <UNK-አ-none:end2=ነት> | 18.0000 | N |
| <UNK-ተ-none:end1=ቶ> | 17.0000 | V |
| <UNK-አ-none:end1=ር> | 17.0000 | N |
| <UNK-ሲ-none:order=5> | 17.0000 | VP |
| <UNK-ት-none:order=5> | 17.0000 | N |
| <UNK-none-none:end1=ለ> | 17.0000 | VP |
| <UNK-ስለ-def:end2=ቸው> | 17.0000 | VP |
| <UNK-በመ-verb> | 16.0000 | NP |
| <UNK-ከ-verb> | 16.0000 | NP |
| <UNK-ያ-none> | 15.0000 | NP |
| <UNK-none-none:end1=ቶ> | 15.0000 | N |
| <UNK-ለ-verb> | 15.0000 | NP |
| <UNK-እንዲ-verb> | 15.0000 | VP |
| <UNK-ሲ-conj:end1=ም> | 15.0000 | VP |
| <UNK-እ-def:prefix=እያ> | 15.0000 | V |
| <UNK-እንዲ-conj:end1=ም> | 15.0000 | VP |
| <UNK-ቢ-none> | 14.0000 | VP |
| <UNK-ሲ-def> | 14.0000 | VP |
| <UNK-ሲ-none> | 14.0000 | N |
| <UNK-አ-def:end1=ቱ> | 14.0000 | N |
| <UNK-አ-none:end1=ቶ> | 14.0000 | V |
| <UNK-ተ-none:order=2> | 14.0000 | N |
| <UNK-አ-conj:prefix=አይ> | 14.0000 | V |
| <UNK-none-none:end1=ሙ> | 14.0000 | N |
| <UNK-none-none:end1=ቡ> | 14.0000 | VP |
| <UNK-በሚ-conj> | 13.0000 | VPC |
| <UNK-ማ-def> | 13.0000 | VN |
| <UNK-ወደ-none> | 13.0000 | VP |
| <UNK-ከ-none:end2=በት> | 13.0000 | VP |
| <UNK-እ-verb> | 13.0000 | N |
| <UNK-ት-plural> | 13.0000 | V |
| <UNK-ያ-acc:end2=ትን> | 13.0000 | VREL |
| <UNK-ለ-none:end1=ሩ> | 13.0000 | VP |
| <UNK-አ-none:end1=ስ> | 13.0000 | N |
| <UNK-ተ-none:end1=ት> | 13.0000 | V |
| <UNK-እ-none:end1=ስ> | 13.0000 | N |
| <UNK-none-none:end1=ጡ> | 13.0000 | VP |
| <UNK-እ-def:prefix=እየ> | 13.0000 | V |
| <UNK-ከ-verb:end1=ሉ> | 13.0000 | NP |
| <UNK-የ-none:end2=በት> | 12.0000 | VREL |
| <UNK-ሲ-conj> | 12.0000 | NC |
| <UNK-የተ-plural> | 12.0000 | NP |
| <UNK-ይ-def> | 12.0000 | V |
| <UNK-ማ-plural> | 12.0000 | N |
| <UNK-ሲ-none:end1=ር> | 12.0000 | VP |
| <UNK-የ-acc:end2=ሽን> | 12.0000 | NP |
| <UNK-none-none:end1=ቅ> | 11.0000 | VP |
| <UNK-እንደ-acc> | 11.0000 | VP |
| <UNK-በተ-none:end2=በት> | 11.0000 | VP |
| <UNK-ማ-def:end2=ቸው> | 11.0000 | VN |
| <UNK-ከ-none:end1=ሩ> | 11.0000 | NP |
| <UNK-ት-def> | 11.0000 | N |
| <UNK-ት-none> | 11.0000 | N |
| <UNK-የ-none:end1=ሩ> | 10.0000 | NP |
| <UNK-none-plural:end2=ለች> | 10.0000 | V |
| <UNK-none-none:end1=ሱ> | 10.0000 | VP |
| <UNK-none-none:end1=ሶ> | 10.0000 | N |
| <UNK-በመ-acc> | 10.0000 | NP |
| <UNK-የተ-verb> | 10.0000 | VREL |
| <UNK-የሚ-conj:end1=ም> | 10.0000 | VREL |
| <UNK-ተ-def:end2=ተው> | 10.0000 | V |
| <UNK-በመ-conj:end1=ም> | 10.0000 | NPC |
| <UNK-ሲ-none:end1=ት> | 10.0000 | VP |
| <UNK-ከ-none:end1=ኑ> | 9.0000 | NP |
| <UNK-ከ-none:end1=ዊ> | 9.0000 | ADJP |
| <UNK-ከ-none:end1=ስ> | 9.0000 | NP |
| <UNK-ከ-none:end1=ሮ> | 9.0000 | NP |
| <UNK-ይ-conj> | 9.0000 | NC |
| <UNK-እንደ-conj:end2=ርና> | 9.0000 | VPC |
| <UNK-በመ-plural> | 9.0000 | NP |
| <UNK-እንደ-none:end1=ድ> | 9.0000 | VP |
| <UNK-አ-none:end1=ሎ> | 9.0000 | V |
| <UNK-ተ-none:end2=ነት> | 9.0000 | N |
| <UNK-ን-acc> | 9.0000 | N |
| <UNK-none-verb> | 9.0000 | N |
| <UNK-none-verb:prefix=ሊ> | 9.0000 | VP |
| <UNK-አ-verb:end2=ታል> | 9.0000 | V |
| <UNK-አ-none:end1=ይ> | 9.0000 | N |
| <UNK-እ-acc:end2=ችን> | 9.0000 | N |
| <UNK-ከ-none:end1=ረ> | 8.0000 | VP |
| <UNK-በሚ-none:order=3> | 8.0000 | VP |
| <UNK-ስለ-none:order=3> | 8.0000 | NP |
| <UNK-ቢ-none:order=1> | 8.0000 | VP |
| <UNK-የ-none:end1=ለ> | 8.0000 | NP |
| <UNK-እ-none:end1=ሩ> | 8.0000 | VP |
| <UNK-none-none:end2=ለት> | 8.0000 | N |
| <UNK-none-none:end1=ባ> | 8.0000 | N |
| <UNK-እንዲ-acc> | 8.0000 | VP |
| <UNK-እ-none:order=2> | 8.0000 | N |
| <UNK-እ-verb:prefix=እየ> | 8.0000 | V |
| <UNK-እ-plural:prefix=እያ> | 8.0000 | V |
| <UNK-none-def> | 8.0000 | N |
| <UNK-ማ-verb> | 8.0000 | N |
| <UNK-ቢ-def> | 8.0000 | N |
| <UNK-የማ-def> | 7.0000 | VREL |
| <UNK-ን-conj> | 7.0000 | NC |
| <UNK-ን-none> | 7.0000 | N |
| <UNK-በተ-plural> | 7.0000 | NP |
| <UNK-ሲ-verb> | 7.0000 | N |
| <UNK-ስለ-verb> | 7.0000 | VP |
| <UNK-ለመ-def> | 7.0000 | NP |
| <UNK-ቢ-acc> | 6.0000 | N |
| <UNK-ሲ-acc> | 6.0000 | VP |
| <UNK-ይ-acc> | 6.0000 | N |
| <UNK-ለመ-verb> | 6.0000 | NP |
| <UNK-ስለ-plural> | 5.0000 | NP |
| <UNK-የማ-verb> | 5.0000 | VREL |
| <UNK-በሚ-verb> | 5.0000 | VP |
| <UNK-እንደ-plural> | 4.0000 | VP |
| <UNK-ት-verb> | 4.0000 | N |
| <UNK-ለመ-plural> | 4.0000 | NP |
| <UNK-ስለ-acc> | 4.0000 | VP |
| <UNK-በሚ-plural> | 3.0000 | NP |
| <UNK-ለመ-acc> | 3.0000 | NP |
| <UNK-ወደ-def> | 3.0000 | VP |
| <UNK-በተ-verb> | 2.0000 | NP |
| <UNK-ቢ-plural> | 2.0000 | N |
| <UNK-ን-def> | 2.0000 | N |
| <UNK-በሚ-acc> | 2.0000 | NP |
| <UNK-ቢ-verb> | 2.0000 | N |
| <UNK-ይ-plural> | 1.0000 | N |
| <UNK-PUNC> | 1.0000 | PUNC |
| <UNK-የሚ-plural> | 1.0000 | VP |
| <UNK-እንዲ-plural> | 1.0000 | VP |
| <UNK-ን-verb> | 1.0000 | N |
| <UNK-ወደ-conj> | 1.0000 | NP |
| <UNK-ወደ-plural> | 1.0000 | NP |
| <UNK-ያ-plural> | 1.0000 | V |
