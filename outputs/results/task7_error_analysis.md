# Task 7: Error analysis

The explanations are hypotheses based on WIC training counts, the decoded path and the data source. Several factors can affect the same token.

## Verb classification

| source | tag | support | predicted | correct | false positives | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|
| WIC test | V | 1337 | 1278 | 1156 | 122 | 0.9045 | 0.8646 | 0.8841 |
| WIC test | VP | 1663 | 1507 | 1124 | 383 | 0.7459 | 0.6759 | 0.7091 |
| WIC test | VREL | 821 | 927 | 657 | 270 | 0.7087 | 0.8002 | 0.7517 |
| GPAC | V | 36 | 33 | 30 | 3 | 0.9091 | 0.8333 | 0.8696 |
| GPAC | VP | 22 | 32 | 21 | 11 | 0.6562 | 0.9545 | 0.7778 |
| GPAC | VREL | 26 | 17 | 17 | 0 | 1.0000 | 0.6538 | 0.7907 |

**WIC test** — The model predicted VP 1507 times. 1124 matched the 1663 gold VP tokens. VP precision was 74.59%.

**GPAC** — The model predicted VP 32 times. 21 matched the 22 gold VP tokens. VP precision was 65.62%.

### GPAC tokens incorrectly tagged VP

The table includes training evidence so reviewers can distinguish unseen forms from possible differences in attachment conventions. WIC often tags subordinating forms beginning with ሲ- and እንዲ- as VP. Review each occurrence in context before drawing conclusions about the annotation.

| sentence_id | position | word | gold | unknown | training_tags |
|---|---|---|---|---|---|
| 60 | 6 | እያነሳ | V | True | never seen |
| 95 | 7 | ቢኖርም | VPC | False | VP 1, VC 1, VPC 1 |
| 95 | 12 | በመሆን | VN | False | NP 18, VP 9, VN 1 |
| 97 | 10 | የሰጡ | VREL | False | V 1, VP 1 |
| 200 | 6 | ከቤቱ | NP | True | NP 1 |
| 236 | 2 | ቢዳከምም | VPC | True | VP 1 |
| 367 | 13 | እንዲህ | ADV | True | PRON 1 |
| 402 | 3 | ያሳተፈ | VREL | False | VREL 6, VP 5, V 1 |
| 504 | 4 | ከጀመረበት | VREL | False | VP 2 |
| 583 | 16 | ጎርፉ | N | True | never seen |
| 583 | 22 | በዘነበበት | VREL | True | never seen |

## Errors by source

| source | errors |
|---|---|
| GPAC | 76 |
| WIC test | 3061 |

## How often each likely cause appears

A token can have several causes, so the counts add up to more than the number of errors.

| cause | errors | share_of_errors |
|---|---|---|
| ambiguous word | 1805 | 0.5754 |
| first-order context | 1285 | 0.4096 |
| unknown word | 1089 | 0.3471 |
| error propagation | 574 | 0.1830 |
| unseen word-tag pair | 490 | 0.1562 |
| rare tag | 102 | 0.0325 |
| domain shift | 76 | 0.0242 |
| tokenisation/preprocessing | 26 | 0.0083 |

## Most frequent confusions

| source | gold | predicted | count | example_words |
|---|---|---|---|---|
| WIC test | VP | VREL | 179 | እንደሚገለእ, የሚገባቸውን, የተገነቡ, የሚረዱ, የቀረቡ |
| WIC test | VP | NP | 163 | በበረታ, ለወደመው, ከደረሰባት, ስለሌለ, ከሚሰጡት |
| WIC test | NP | N | 161 | ባለስልጣናት, ስጋቸው, አበባ, ሽማግሌዎች, ስፖርት |
| WIC test | N | ADJ | 133 | ተቅላይ, አለም, ቀይ, ጥሬ, ትሬ |
| WIC test | ADJ | N | 132 | ፕሬዚዳንት, ሚኒስትር, ተቅላይሚኒስትሩ, ፕሬዚዳንቱ, አሰቃቂ |
| WIC test | NP | VP | 122 | ከአቻምናው, ባለማለቁ, ለመረዳት, ከተረፈ, በጉልበት |
| WIC test | N | NP | 111 | የስራ, ስለሺ, ከተሞቹን, ከተሞቹ, በሮች |
| WIC test | ADJP | NP | 82 | ከአቶ, የልማት, በዛሬው, የከተማ, በአውደ |
| WIC test | VREL | VP | 82 | የሚታወስ, የሚካሄደውን, ተጠይቀው, እንደገለጹት, እንደሚገኝ |
| WIC test | VN | N | 72 | መግለእ, መስኮች, መፍትሄዎች, ማብራሪያ, መግለጫ |
| WIC test | V | N | 69 | ነጥሮ, ሆን, እገዛ, ተጠናቀቄ, ሳስረክብ |
| WIC test | VP | N | 63 | ሲሰማ, ኢንደሚቀርብ, ኢንደትቀጥል, ልትመረጥ, ማብሰያ |
| WIC test | V | VP | 63 | ሊገልጹ, ይኖሩ, ተቅሶ, ቸርሰው, ብለው |
| WIC test | NP | NPC | 63 | በቅርቡም, ለጥንታዊና, የጋና, ወደፊትም, ከመጠቆም |
| WIC test | VP | V | 56 | ይቀርባል, ተዘጋጅተው, እየተጠባበቀ, ቀርቶ, ኢንደገለጹት |

## Analysed examples

The word in [[double brackets]] is the error.

### Example 1 (WIC test, sentence 10, token 2)

- **Sentence:** በአሜሪካ [[ኒውዮርክና]] ዋሽንግተን ትናንት የደረሱትን አራት የአጥፍቶ መጥፋት የአውሮፕላን አደጋዎች የኢትዮጵያ ህዝብ ያዳመጠው እጅግ በበረታ ሀዘን መሆኑን ፕሬዚዳንት ነጋሶ ጊዳዳ ፣ ተቅላይ ሚኒስትር መለስ ዜናዊና የውጪ ጉዳይ ሚኒስትር ስዩም መስፍን ገለጹ ።
- **Word:** ኒውዮርክና (unknown, mapped to <UNK>)
- **Gold tag:** NP   **Predicted:** NC
- **Previous token:** gold NP, predicted NP
- **Tags this word had in training:** NC 1
- **Likely cause(s):** unknown word
- **Explanation:** ኒውዮርክና was below the vocabulary cutoff. Its emission score pools evidence across forms, which can hide cues for NP.

### Example 2 (WIC test, sentence 10, token 18)

- **Sentence:** በአሜሪካ ኒውዮርክና ዋሽንግተን ትናንት የደረሱትን አራት የአጥፍቶ መጥፋት የአውሮፕላን አደጋዎች የኢትዮጵያ ህዝብ ያዳመጠው እጅግ በበረታ ሀዘን መሆኑን [[ፕሬዚዳንት]] ነጋሶ ጊዳዳ ፣ ተቅላይ ሚኒስትር መለስ ዜናዊና የውጪ ጉዳይ ሚኒስትር ስዩም መስፍን ገለጹ ።
- **Word:** ፕሬዚዳንት (known)
- **Gold tag:** ADJ   **Predicted:** N
- **Previous token:** gold VN, predicted VN
- **Tags this word had in training:** N 72, ADJ 12
- **Likely cause(s):** ambiguous word; first-order context
- **Explanation:** Training assigns multiple tags to ፕሬዚዳንት. The local sequence favoured N over the attested ADJ reading. The preceding tag VN was correct. A first-order transition cannot directly represent a dependency on earlier tags.

### Example 3 (WIC test, sentence 10, token 24)

- **Sentence:** በአሜሪካ ኒውዮርክና ዋሽንግተን ትናንት የደረሱትን አራት የአጥፍቶ መጥፋት የአውሮፕላን አደጋዎች የኢትዮጵያ ህዝብ ያዳመጠው እጅግ በበረታ ሀዘን መሆኑን ፕሬዚዳንት ነጋሶ ጊዳዳ ፣ ተቅላይ ሚኒስትር [[መለስ]] ዜናዊና የውጪ ጉዳይ ሚኒስትር ስዩም መስፍን ገለጹ ።
- **Word:** መለስ (known)
- **Gold tag:** NC   **Predicted:** N
- **Previous token:** gold ADJ, predicted N
- **Tags this word had in training:** N 35, ADJ 1
- **Likely cause(s):** ambiguous word; unseen word-tag pair; error propagation
- **Explanation:** WIC training contains no መለስ/NC pair. Only smoothing supplies probability for that emission. The winning path enters from N instead of ADJ, changing the transition scores.

### Example 4 (WIC test, sentence 12, token 9)

- **Sentence:** በመሆኑም በአደጋው ህይወታቸውን ላጡ አሜሪካውያንና ለወደመው ንብረት ሀዘናቸውን [[በራሳቸውና]] በኢትጵያ ህዝብ ስም የገለጹት ፕሬዚዳንቱና ተቅላይሚኒስትሩ አሸባሪዎችን በመዋጋት በኩል መንግስት ከአሜሪካ ጎን እንደሚቆም አረጋግጠዋል ።
- **Word:** በራሳቸውና (unknown, mapped to <UNK>)
- **Gold tag:** PRONPC   **Predicted:** NPC
- **Previous token:** gold N, predicted N
- **Tags this word had in training:** NPC 1
- **Likely cause(s):** unknown word; rare tag
- **Explanation:** በራሳቸውና was below the vocabulary cutoff. Its emission score pools evidence across forms, which can hide cues for PRONPC. Only 69 training tokens carry PRONPC, so estimates for that tag rely on few observations.

### Example 5 (WIC test, sentence 10, token 23)

- **Sentence:** በአሜሪካ ኒውዮርክና ዋሽንግተን ትናንት የደረሱትን አራት የአጥፍቶ መጥፋት የአውሮፕላን አደጋዎች የኢትዮጵያ ህዝብ ያዳመጠው እጅግ በበረታ ሀዘን መሆኑን ፕሬዚዳንት ነጋሶ ጊዳዳ ፣ ተቅላይ [[ሚኒስትር]] መለስ ዜናዊና የውጪ ጉዳይ ሚኒስትር ስዩም መስፍን ገለጹ ።
- **Word:** ሚኒስትር (known)
- **Gold tag:** ADJ   **Predicted:** N
- **Previous token:** gold ADJ, predicted ADJ
- **Tags this word had in training:** N 155, ADJ 6, NP 1
- **Likely cause(s):** ambiguous word; first-order context
- **Explanation:** Training assigns multiple tags to ሚኒስትር. The local sequence favoured N over the attested ADJ reading. The preceding tag ADJ was correct. A first-order transition cannot directly represent a dependency on earlier tags.

### Example 6 (WIC test, sentence 12, token 15)

- **Sentence:** በመሆኑም በአደጋው ህይወታቸውን ላጡ አሜሪካውያንና ለወደመው ንብረት ሀዘናቸውን በራሳቸውና በኢትጵያ ህዝብ ስም የገለጹት ፕሬዚዳንቱና [[ተቅላይሚኒስትሩ]] አሸባሪዎችን በመዋጋት በኩል መንግስት ከአሜሪካ ጎን እንደሚቆም አረጋግጠዋል ።
- **Word:** ተቅላይሚኒስትሩ (unknown, mapped to <UNK>)
- **Gold tag:** ADJ   **Predicted:** N
- **Previous token:** gold ADJC, predicted NC
- **Tags this word had in training:** never seen
- **Likely cause(s):** unknown word; error propagation
- **Explanation:** ተቅላይሚኒስትሩ was absent from WIC training. Its emission score pools evidence across forms, which can hide cues for ADJ. The winning path enters from NC instead of ADJC, changing the transition scores.

### Example 7 (WIC test, sentence 446, token 7)

- **Sentence:** እንደ ቢሮ ሃላፊው ማብራሪያ እስካሁንም ቢሮው [[10]] ያህል ቅርሶች አሻራቸውን ሳይለቁ ጠግኗል ።
- **Word:** 10 (known)
- **Gold tag:** NUMC   **Predicted:** NUMCR
- **Previous token:** gold N, predicted N
- **Tags this word had in training:** NUMCR 93, NUMP 3, NUMPC 1, PREP 1
- **Likely cause(s):** ambiguous word; unseen word-tag pair; rare tag; tokenisation/preprocessing
- **Explanation:** WIC training contains no 10/NUMC pair. Only smoothing supplies probability for that emission. Only 24 training tokens carry NUMC, so estimates for that tag rely on few observations. The token contains a numeric or punctuation cue. Its boundaries affect which training forms can match it.

### Example 8 (GPAC, sentence 11, token 5)

- **Sentence:** ባንኮቻችንን ተመልከቱ ፤ ብሔርን [[ማዕከል]] አድርገው ፤ የብሔርን ወይም የክልልን መጠሪያ ስማቸው ያደረጉ በሀገሪቱ ውስጥ እንደ አሜባ ተራብተዋል ።
- **Word:** ማዕከል (unknown, mapped to <UNK>)
- **Gold tag:** N   **Predicted:** VN
- **Previous token:** gold N, predicted N
- **Tags this word had in training:** never seen
- **Likely cause(s):** domain shift; unknown word
- **Explanation:** ማዕከል was absent from WIC training. Its emission score pools evidence across forms, which can hide cues for N. This GPAC usage may differ from WIC news. The source alone cannot establish the cause.

### Example 9 (GPAC, sentence 95, token 7)

- **Sentence:** የዱር እንስሳት ሊመጡ ይችላሉ የሚለው ፍርሃት [[ቢኖርም]] ፣ ከሌሎች እረኞች ጋር በመሆን ሲዘፍኑ ያድራሉ ።
- **Word:** ቢኖርም (known)
- **Gold tag:** VPC   **Predicted:** VP
- **Previous token:** gold N, predicted N
- **Tags this word had in training:** VP 1, VC 1, VPC 1
- **Likely cause(s):** domain shift; ambiguous word; first-order context
- **Explanation:** Training assigns multiple tags to ቢኖርም. The local sequence favoured VP over the attested VPC reading. The preceding tag N was correct. A first-order transition cannot directly represent a dependency on earlier tags. This GPAC usage may differ from WIC news. The source alone cannot establish the cause.

### Example 10 (GPAC, sentence 97, token 1)

- **Sentence:** [[ዶ/ር]] ፋንታሁን አገኘሁ በሚሉት የስኳር መድ ኒት ላይ አስተያየት የሰጡ የሕክምና ባለሙያዎች ግኝቱ መድ ኒት ለመባል ሳይንሳዊ ማስረጃዎች እንደሌሉት ፣ እንዲሁም በተለያዩ ሳይንሳዊ ሙከራዎች ማለፍ ሲኖርበት ይህ ሳይሆን መድ ኒት ነው ማለት እንደማይቻል ይከራከራሉ ።
- **Word:** ዶ/ር (known)
- **Gold tag:** N   **Predicted:** ADJ
- **Previous token:** gold <s>, predicted <s>
- **Tags this word had in training:** ADJ 7
- **Likely cause(s):** domain shift; unseen word-tag pair; tokenisation/preprocessing
- **Explanation:** WIC training contains no ዶ/ር/N pair. Only smoothing supplies probability for that emission. The token contains a numeric or punctuation cue. Its boundaries affect which training forms can match it. This GPAC usage may differ from WIC news. The source alone cannot establish the cause.

### Example 11 (GPAC, sentence 566, token 10)

- **Sentence:** መንግስትም የዜጎችን ሰላምና ደህንነት የመጠበቅ ግዴታ ያለበት በመሆኑ ምርጫው [[ሰላማዊና]] ያለምንም እንከን እንዲጠናቀቅ የሚፈለግበትን ሁሉ በተገቢው መንገድ ማድረግ ይኖርበታል ሲሉ ያስረዳሉ ።
- **Word:** ሰላማዊና (unknown, mapped to <UNK>)
- **Gold tag:** ADJC   **Predicted:** NC
- **Previous token:** gold N, predicted N
- **Tags this word had in training:** never seen
- **Likely cause(s):** domain shift; unknown word; rare tag
- **Explanation:** ሰላማዊና was absent from WIC training. Its emission score pools evidence across forms, which can hide cues for ADJC. Only 191 training tokens carry ADJC, so estimates for that tag rely on few observations. This GPAC usage may differ from WIC news. The source alone cannot establish the cause.

### Example 12 (GPAC, sentence 95, token 12)

- **Sentence:** የዱር እንስሳት ሊመጡ ይችላሉ የሚለው ፍርሃት ቢኖርም ፣ ከሌሎች እረኞች ጋር [[በመሆን]] ሲዘፍኑ ያድራሉ ።
- **Word:** በመሆን (known)
- **Gold tag:** VN   **Predicted:** VP
- **Previous token:** gold PREP, predicted PREP
- **Tags this word had in training:** NP 18, VP 9, VN 1
- **Likely cause(s):** domain shift; ambiguous word; first-order context
- **Explanation:** Training assigns multiple tags to በመሆን. The local sequence favoured VP over the attested VN reading. The preceding tag PREP was correct. A first-order transition cannot directly represent a dependency on earlier tags. This GPAC usage may differ from WIC news. The source alone cannot establish the cause.

### Example 13 (GPAC, sentence 60, token 7)

- **Sentence:** በስም የሚታወቁ ሰዎችን እንደ ተዋናዮች እያነሳ [[ትንግርተኛውን]] ታሪክ ዘርግፎ ይተርካል እንደ ድራማ ።
- **Word:** ትንግርተኛውን (unknown, mapped to <UNK>)
- **Gold tag:** ADJ   **Predicted:** N
- **Previous token:** gold V, predicted VP
- **Tags this word had in training:** never seen
- **Likely cause(s):** domain shift; unknown word; error propagation
- **Explanation:** ትንግርተኛውን was absent from WIC training. Its emission score pools evidence across forms, which can hide cues for ADJ. The winning path enters from VP instead of V, changing the transition scores. This GPAC usage may differ from WIC news. The source alone cannot establish the cause.

### Example 14 (GPAC, sentence 60, token 1)

- **Sentence:** [[በስም]] የሚታወቁ ሰዎችን እንደ ተዋናዮች እያነሳ ትንግርተኛውን ታሪክ ዘርግፎ ይተርካል እንደ ድራማ ።
- **Word:** በስም (unknown, mapped to <UNK>)
- **Gold tag:** NP   **Predicted:** NPC
- **Previous token:** gold <s>, predicted <s>
- **Tags this word had in training:** NP 1
- **Likely cause(s):** domain shift; unknown word
- **Explanation:** በስም was below the vocabulary cutoff. Its emission score pools evidence across forms, which can hide cues for NP. This GPAC usage may differ from WIC news. The source alone cannot establish the cause.

## Smoothing and rare words

Validation accuracy for every setting tried in Task 2:

| unk_mode | unk_threshold | alpha | vocab_size | val_vp_precision | val_v_recall | val_vrel_recall | val_verb_f1 | val_accuracy | val_known_accuracy | val_unknown_accuracy | val_unknown_share | val_macro_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| single | 1 | 1.0000 | 12234 | 0.6286 | 0.7910 | 0.5346 | 0.6623 | 0.7709 | 0.8527 | 0.3362 | 0.1585 | 0.4393 |
| single | 1 | 0.1000 | 12234 | 0.5149 | 0.8062 | 0.6094 | 0.6876 | 0.7969 | 0.8852 | 0.3282 | 0.1585 | 0.5234 |
| single | 1 | 0.0100 | 12234 | 0.5177 | 0.8030 | 0.6163 | 0.6907 | 0.8004 | 0.8879 | 0.3359 | 0.1585 | 0.5573 |
| single | 1 | 0.0030 | 12234 | 0.5198 | 0.8030 | 0.6163 | 0.6912 | 0.8001 | 0.8872 | 0.3374 | 0.1585 | 0.5650 |
| single | 1 | 0.0010 | 12234 | 0.5189 | 0.8014 | 0.6163 | 0.6907 | 0.7997 | 0.8870 | 0.3362 | 0.1585 | 0.5729 |
| single | 2 | 1.0000 | 8001 | 0.6027 | 0.7798 | 0.5319 | 0.6539 | 0.7632 | 0.8652 | 0.3326 | 0.1914 | 0.4412 |
| single | 2 | 0.1000 | 8001 | 0.4918 | 0.7974 | 0.5734 | 0.6713 | 0.7837 | 0.8891 | 0.3382 | 0.1914 | 0.5198 |
| single | 2 | 0.0100 | 8001 | 0.4921 | 0.7942 | 0.5762 | 0.6737 | 0.7852 | 0.8902 | 0.3420 | 0.1914 | 0.5422 |
| single | 2 | 0.0030 | 8001 | 0.4931 | 0.7950 | 0.5762 | 0.6737 | 0.7847 | 0.8894 | 0.3422 | 0.1914 | 0.5472 |
| single | 2 | 0.0010 | 8001 | 0.4928 | 0.7934 | 0.5762 | 0.6734 | 0.7845 | 0.8894 | 0.3415 | 0.1914 | 0.5568 |
| affixes | 1 | 1.0000 | 12234 | 0.6757 | 0.8110 | 0.6953 | 0.7149 | 0.8231 | 0.8510 | 0.6748 | 0.1585 | 0.4790 |
| affixes | 1 | 0.1000 | 12234 | 0.7050 | 0.8303 | 0.7867 | 0.7570 | 0.8563 | 0.8855 | 0.7009 | 0.1585 | 0.5756 |
| affixes | 1 | 0.0100 | 12234 | 0.7146 | 0.8295 | 0.7964 | 0.7621 | 0.8596 | 0.8880 | 0.7082 | 0.1585 | 0.6080 |
| affixes | 1 | 0.0030 | 12234 | 0.7158 | 0.8303 | 0.7964 | 0.7624 | 0.8592 | 0.8876 | 0.7082 | 0.1585 | 0.6171 |
| affixes | 1 | 0.0010 | 12234 | 0.7131 | 0.8279 | 0.7964 | 0.7617 | 0.8589 | 0.8874 | 0.7073 | 0.1585 | 0.6271 |
| affixes | 2 | 1.0000 | 8001 | 0.6910 | 0.8135 | 0.7368 | 0.7243 | 0.8310 | 0.8638 | 0.6923 | 0.1914 | 0.4894 |
| affixes | 2 | 0.1000 | 8001 | 0.7067 | 0.8263 | 0.7867 | 0.7545 | 0.8542 | 0.8890 | 0.7070 | 0.1914 | 0.5800 |
| affixes | 2 | 0.0100 | 8001 | 0.7098 | 0.8255 | 0.7950 | 0.7577 | 0.8555 | 0.8900 | 0.7098 | 0.1914 | 0.6029 |
| affixes | 2 | 0.0030 | 8001 | 0.7110 | 0.8255 | 0.7950 | 0.7577 | 0.8553 | 0.8897 | 0.7103 | 0.1914 | 0.6094 |
| affixes | 2 | 0.0010 | 8001 | 0.7110 | 0.8239 | 0.7950 | 0.7575 | 0.8553 | 0.8897 | 0.7100 | 0.1914 | 0.6213 |
| verb_affixes | 1 | 1.0000 | 12234 | 0.6826 | 0.8279 | 0.6884 | 0.7235 | 0.8267 | 0.8511 | 0.6975 | 0.1585 | 0.4835 |
| verb_affixes | 1 | 0.1000 | 12234 | 0.7163 | 0.8455 | 0.7922 | 0.7671 | 0.8602 | 0.8855 | 0.7263 | 0.1585 | 0.5784 |
| verb_affixes | 1 | 0.0100 | 12234 | 0.7176 | 0.8447 | 0.8019 | 0.7702 | 0.8628 | 0.8879 | 0.7297 | 0.1585 | 0.6095 |
| verb_affixes | 1 | 0.0030 | 12234 | 0.7196 | 0.8455 | 0.8019 | 0.7701 | 0.8623 | 0.8874 | 0.7288 | 0.1585 | 0.6192 |
| verb_affixes | 1 | 0.0010 | 12234 | 0.7198 | 0.8439 | 0.8019 | 0.7701 | 0.8620 | 0.8872 | 0.7285 | 0.1585 | 0.6291 |
| verb_affixes | 2 | 1.0000 | 8001 | 0.7006 | 0.8311 | 0.7368 | 0.7383 | 0.8361 | 0.8640 | 0.7182 | 0.1914 | 0.4941 |
| verb_affixes | 2 | 0.1000 | 8001 | 0.7153 | 0.8479 | 0.8019 | 0.7690 | 0.8590 | 0.8889 | 0.7326 | 0.1914 | 0.5833 |
| verb_affixes | 2 | 0.0100 | 8001 | 0.7191 | 0.8471 | 0.8061 | 0.7713 | 0.8601 | 0.8900 | 0.7341 | 0.1914 | 0.6045 |
| verb_affixes | 2 | 0.0030 | 8001 | 0.7197 | 0.8479 | 0.8061 | 0.7713 | 0.8598 | 0.8895 | 0.7341 | 0.1914 | 0.6097 |
| verb_affixes | 2 | 0.0010 | 8001 | 0.7199 | 0.8463 | 0.8061 | 0.7712 | 0.8598 | 0.8894 | 0.7344 | 0.1914 | 0.6203 |

The selected model uses verb_affixes mode, α = 0.01 and k = 1.

Add-α gives unseen sentence starts, transitions and emissions positive probability. Larger α moves each distribution toward uniformity. This can dilute word-specific evidence, especially for B with its many columns. All training occurrences of forms seen at most k times contribute to unknown-word counts.

With mode and k held fixed, validation accuracy was α = 1 (82.67%), α = 0.1 (86.02%), α = 0.01 (86.28%), α = 0.003 (86.23%), α = 0.001 (86.20%). All three distributions changed together, so these results measure their combined effect.

## Improvement suggestions

- **Second-order (trigram) HMM:** condition each tag on the two previous tags to address the first-order context errors (needs interpolation/back-off smoothing).
- **Suffix-based unknown-word model:** estimate P(tag | last 1-4 characters) from rare training words, since Amharic inflection is mostly marked by affixes.
- Review remaining VP → NP errors by prefix, including በመ-, ቢ- and ሲ-.
- **Morphological segmentation:** split clitics (prepositions, conjunctions) before tagging; WIC's compound tags such as NP, VPC exist because they are attached.
- **Character normalisation:** merge Amharic homophone letters (e.g. ሀ/ሐ/ኀ, ሰ/ሠ, አ/ዐ) to reduce spelling variation between WIC and GPAC.
- **Discriminative taggers:** a CRF or neural tagger can use many overlapping features (affixes, neighbouring words) that an HMM cannot.
- **More and cleaner annotated data:** WIC has annotation noise (see the Task 1 log).
