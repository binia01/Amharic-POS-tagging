# Task 3: Why log space (underflow demonstration)

Multiplying many probabilities in float64 shrinks the result towards the smallest number float64 can hold (about 2.2e-308 normal, 4.9e-324 subnormal), after which it becomes exactly 0.0. Adding log probabilities never has this problem.

## 1. The longest WIC test sentence (sentence 7633, 65 tokens)

| method | value |
|---|---|
| raw product π·B·A·B·… in float64 | `1.3994748876533406e-207` |
| sum of logs (Viterbi score) | `-476.2990` (natural log) |
| same, in base 10 | ≈ 10^-206.9 |

The raw product did not reach 0.0 but fell to 1.399e-207, close to the float64 limit.

Sentence: በዚሁ መጋቢት 21 በተጀመረውና እስከ መጋቢት 25 በሚቆየው ጉባኤ የገጠር ልማት ፣ የከፍተኛ ፍርድ ቤት ፣ የኦዲት ሪፖርት ፣ የመቀሌ ልዩ ዞን ማቋቋሚያ አዋጅ ፣ የክልሉ ፖሊስ ኮሚሽን ማቋቋሚያ አዋጅ ፣ የገጠር ፣ መሬት የአጠቃቀም አዋጅ ፣ የሀብረት ስራ ማህበራት የብድር ዋስትና አዋጅ ፣ የክልሉ ምክር ቤት ደንብና ስራት ፣ የቱሪዝም የውሃና የውሃ ሀብት ስህፈት ቤቶች የማቋቋሚያ አዋጅና የኩናማ ብሄረሰብ ሪፖርት ውይይት እንደሚቀርብ ታውቋል ።

## 2. A longer sequence: the first 5 test sentences joined (125 tokens)

The longest single sentence stays just above the limit, so consecutive test sentences were decoded as one sequence to show the product reaching 0.0. This is only for the demonstration; during tagging every sentence is decoded on its own.

| method | value |
|---|---|
| raw product π·B·A·B·… in float64 | `0.0` |
| sum of logs (Viterbi score) | `-906.9653` (natural log) |
| same, in base 10 | ≈ 10^-393.9 |

The raw product reached exactly 0.0 at token 103; just before that it was 6.774e-321.
