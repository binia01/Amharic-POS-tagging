# Task 3: Tagged example sentences

`*` marks words outside the training vocabulary (mapped to <UNK>).

## WIC test sentence 9

| word | predicted | gold | correct |
|---|---|---|---|
| ፕሬዚዳንቱ | N | N | ✓ |
| ፣ | PUNC | PUNC | ✓ |
| ተቅላይ | ADJ | ADJ | ✓ |
| ሚኒስትሩና * | NC | NC | ✓ |
| የውጪ | NP | NP | ✓ |
| ጉዳይ | N | N | ✓ |
| ሚኒስትር | N | N | ✓ |
| አደጋው | N | N | ✓ |
| የኢትዮጵያን | NP | NP | ✓ |
| ህዝብ | N | N | ✓ |
| እንዳሳዘነ * | VP | VP | ✓ |
| ገለጹ | V | V | ✓ |
| ። | PUNC | PUNC | ✓ |

## WIC test sentence 238

| word | predicted | gold | correct |
|---|---|---|---|
| በድህነት | NP | NP | ✓ |
| ቅነሳው | N | N | ✓ |
| ሰነድ | N | N | ✓ |
| የመንግስታዊ | ADJP | NP | ✗ |
| ያልሆኑ | VREL | V | ✗ |
| ድርጅቶች | N | N | ✓ |
| ተሳትፎ | N | N | ✓ |
| ከፍተኛ | ADJ | ADJ | ✓ |
| እንደሆነ | VP | VP | ✓ |
| ተጠቆመ | V | V | ✓ |
| ። | PUNC | PUNC | ✓ |

## WIC test sentence 245

| word | predicted | gold | correct |
|---|---|---|---|
| በአውደ | NP | ADJP | ✗ |
| ትናቱ | N | N | ✓ |
| ላይ | PREP | PREP | ✓ |
| በኢትዮጵያ | NP | NP | ✓ |
| የሚገኙ | VREL | VREL | ✓ |
| መንግስታዊ | ADJ | VN | ✗ |
| ያልሆኑ | VREL | AUX | ✗ |
| ድርጅቶች | N | N | ✓ |
| በሙሉ | ADV | UNC | ✗ |
| መሳተፋቸውን | VN | VN | ✓ |
| ዋልታ | N | N | ✓ |
| እንፎርሜሽን | N | N | ✓ |
| ማእከል | N | N | ✓ |
| ዘግቧል | V | V | ✓ |
| ። | PUNC | PUNC | ✓ |
