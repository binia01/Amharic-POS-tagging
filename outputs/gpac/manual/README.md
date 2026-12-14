# Manual GPAC annotation (Task 6 evaluation)

1. Open `gpac_manual_annotator1.tsv` in a text editor (VS Code, Notepad++) or import it
   into Google Sheets and later download it as .tsv. Excel also works if you save as
   "Unicode Text (*.txt)" and rename it back to .tsv.
2. Fill the `gold_tag` column for every token using the WIC tagset below. Do not change
   the other columns, the order of rows, or the tokenisation.
3. Write who annotated and how in `annotators.txt`.
4. Optional agreement check: a second group member tags some of the same sentences (for
   example 5) in `gpac_manual_annotator2.tsv`, without looking at annotator 1's tags. Rows
   left blank are ignored. Raw agreement and Cohen's kappa are then reported.
5. Run `python main.py gpac-eval`.
6. Adjudication (when there is a second annotation): `gpac-eval` creates
   `gpac_manual_gold.tsv` with the tags both annotators agreed on, leaves every disagreement
   blank, and lists the disagreements with WIC's own tags for each word in
   `disagreements.tsv`. Decide each blank following WIC's conventions (below), fill it in the
   gold sheet only, and run `python main.py gpac-eval` again. The completed gold sheet is then
   used as the gold standard. Do not edit the two annotator sheets after this, so the
   agreement score stays independent.

The model's predictions are deliberately NOT shown in the sheet, so they cannot bias the
annotation.

## WIC conventions to follow

WIC tags what is attached to the word, not just its basic part of speech:

- An attached preposition makes the tag end in **P**. This includes the genitive **የ-**
  ("of"): in WIC, የኢትዮጵያ is NP 421 times and N 10 times; የመንግስት NP 137 vs N 11;
  በአዳማ NP. Words starting with የ- are mostly NP (or VREL for relative verbs).
- Verbs with subordinating prefixes such as **ሲ-, እንዲ-, ቢ-, ሳይ-** are mostly **VP**:
  ሲሆን VP 205 times (AUX 22, V 9); ሳይሆን VP 35; እንዲሆን VP 30. With an attached -ም as
  well, VPC is also used (ቢሆንም VP 30, VPC 13).
- **ነው** is AUX (634 times, V 57).
- An attached conjunction (-ና, -ም) makes the tag end in **C** (NC, VC, ADJC, ...); both
  together give **PC** (NPC, VPC, ...).
- Relative verbs ("who/which ...", e.g. የሚ-, ያ- forms) are **VREL**; verbal nouns
  (መ-/ማ- infinitives such as ማድረግ) are **VN**.
- When unsure, look the word up: `streamlit run dashboard/app.py` → Model parameters →
  B emissions → look up a word.

## WIC tagset

| tag | meaning |
|---|---|
| N | Noun |
| NP | Noun with preposition |
| NC | Noun with conjunction |
| NPC | Noun with preposition and conjunction |
| PRON | Pronoun |
| PRONP | Pronoun with preposition |
| PRONC | Pronoun with conjunction |
| PRONPC | Pronoun with preposition and conjunction |
| V | Verb |
| VP | Verb with preposition |
| VC | Verb with conjunction |
| VPC | Verb with preposition and conjunction |
| VREL | Relative verb |
| VN | Verbal noun |
| AUX | Auxiliary verb |
| ADJ | Adjective |
| ADJP | Adjective with preposition |
| ADJC | Adjective with conjunction |
| ADJPC | Adjective with preposition and conjunction |
| ADV | Adverb |
| NUMCR | Cardinal number |
| NUMOR | Ordinal number |
| NUMP | Number with preposition |
| NUMC | Number with conjunction |
| NUMPC | Number with preposition and conjunction |
| PREP | Preposition |
| PREPC | Preposition with conjunction |
| CONJ | Conjunction |
| INT | Interjection |
| PUNC | Punctuation |
| UNC | Unclassified |
