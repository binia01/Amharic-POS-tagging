# Task 4: Tagger demonstration

Sentences from `demo_sentences.txt`, tagged with the saved model (`python tag.py --file data/demo_sentences.txt` prints the same). `*` marks words mapped to <UNK>.

## Sentence 1

ተማሪዎቹ ፈተናውን በጥሩ ውጤት አለፉ ።

| word | tag | meaning of tag |
|---|---|---|
| ተማሪዎቹ | N | Noun |
| ፈተናውን | N | Noun |
| በጥሩ * | NP | Noun with preposition |
| ውጤት | N | Noun |
| አለፉ | V | Verb |
| ። | PUNC | Punctuation |

## Sentence 2

አዲስ አበባ የኢትዮጵያ ዋና ከተማ ናት ።

| word | tag | meaning of tag |
|---|---|---|
| አዲስ | ADJ | Adjective |
| አበባ | N | Noun |
| የኢትዮጵያ | NP | Noun with preposition |
| ዋና | ADJ | Adjective |
| ከተማ | N | Noun |
| ናት * | N | Noun |
| ። | PUNC | Punctuation |

## Sentence 3

ገበሬዎቹ በዚህ ዓመት ብዙ ስንዴ አመረቱ ።

| word | tag | meaning of tag |
|---|---|---|
| ገበሬዎቹ * | N | Noun |
| በዚህ | PRONP | Pronoun with preposition |
| ዓመት * | N | Noun |
| ብዙ | ADJ | Adjective |
| ስንዴ | N | Noun |
| አመረቱ * | V | Verb |
| ። | PUNC | Punctuation |

## Sentence 4

መንግስት አዲስ የመንገድ ግንባታ ፕሮጀክት ጀመረ ።

| word | tag | meaning of tag |
|---|---|---|
| መንግስት | N | Noun |
| አዲስ | N | Noun |
| የመንገድ | NP | Noun with preposition |
| ግንባታ | N | Noun |
| ፕሮጀክት | N | Noun |
| ጀመረ | V | Verb |
| ። | PUNC | Punctuation |

## Sentence 5

ልጆቹ በየቀኑ ጠዋት ወደ ትምህርት ቤት ይሄዳሉ ።

| word | tag | meaning of tag |
|---|---|---|
| ልጆቹ * | N | Noun |
| በየቀኑ | NP | Noun with preposition |
| ጠዋት * | N | Noun |
| ወደ | PREP | Preposition |
| ትምህርት | N | Noun |
| ቤት | N | Noun |
| ይሄዳሉ * | V | Verb |
| ። | PUNC | Punctuation |

## Sentence 6

ቡና የኢትዮጵያ ዋነኛ የውጭ ንግድ ምርት ነው ።

| word | tag | meaning of tag |
|---|---|---|
| ቡና | N | Noun |
| የኢትዮጵያ | NP | Noun with preposition |
| ዋነኛ | ADJ | Adjective |
| የውጭ | NP | Noun with preposition |
| ንግድ | N | Noun |
| ምርት | N | Noun |
| ነው | AUX | Auxiliary verb |
| ። | PUNC | Punctuation |

## Sentence 7

የአርቴፊሻል ኢንተለጀንስ ቴክኖሎጂ በፍጥነት እያደገ ነው ።

| word | tag | meaning of tag |
|---|---|---|
| የአርቴፊሻል * | NP | Noun with preposition |
| ኢንተለጀንስ * | N | Noun |
| ቴክኖሎጂ | N | Noun |
| በፍጥነት | NP | Noun with preposition |
| እያደገ | V | Verb |
| ነው | AUX | Auxiliary verb |
| ። | PUNC | Punctuation |
