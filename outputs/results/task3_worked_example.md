# Task 3: Viterbi worked example

Sentence (WIC test sentence 4840: the first test sentence with 3–4 words and final punctuation): **እና ሽብር ነዝተዋል !**

All values are natural logarithms. Positions are numbered 1..n as in the specification.

State space restricted to 6 tags for a hand trace: CONJ, N, NP, V, VP, PUNC. Probabilities are the full model's, not renormalised.

## Words and emission columns

| position | word | column in B | gold tag |
|---|---|---|---|
| 1 | እና | V[7154] | CONJ |
| 2 | ሽብር | <UNK-none-none> (unknown word) | N |
| 3 | ነዝተዋል | <UNK-none-verb> (unknown word) | V |
| 4 | ! | V[0] | PUNC |

## Parameters used

### π and B

| tag | π(t) | log π(t) | log B(t, w1=እና) | log B(t, w2=ሽብር) | log B(t, w3=ነዝተዋል) | log B(t, w4=!) |
|---|---|---|---|---|---|---|
| CONJ | 0.0204 | -3.8940 | -0.7561 | -7.0866 | -11.7017 | -11.7017 |
| N | 0.2010 | -1.6045 | -10.9743 | -3.9542 | -7.0328 | -15.5894 |
| NP | 0.4539 | -0.7899 | -14.8335 | -6.1677 | -9.1264 | -14.8335 |
| V | 0.0053 | -5.2426 | -13.8241 | -4.5004 | -5.4121 | -13.8241 |
| VP | 0.0207 | -3.8788 | -14.0349 | -3.5135 | -5.7919 | -14.0349 |
| PUNC | 0.0079 | -4.8372 | -13.9565 | -13.9565 | -13.9565 | -7.7399 |

### log A (rows t′ → columns t)

| index | CONJ | N | NP | V | VP | PUNC |
|---|---|---|---|---|---|---|
| CONJ | -3.5881 | -1.2858 | -1.1007 | -4.3498 | -3.6571 | -4.5908 |
| N | -4.8574 | -1.1526 | -1.8896 | -2.4599 | -2.1989 | -3.0983 |
| NP | -5.1999 | -0.6566 | -2.0187 | -3.5919 | -2.9926 | -3.5607 |
| V | -6.1618 | -3.0647 | -2.7626 | -3.1833 | -2.8576 | -0.4283 |
| VP | -5.3767 | -1.1800 | -1.7365 | -2.0726 | -2.5836 | -3.4797 |
| PUNC | -5.6201 | -1.2160 | -1.2079 | -5.4195 | -3.5274 | -5.4195 |

## 1. Initialisation

δ₁(t) = log π(t) + log B(t, w₁)

| tag | log π(t) | log B(t, w1) | δ1(t) |
|---|---|---|---|
| CONJ | -3.8940 | -0.7561 | -4.6501 |
| N | -1.6045 | -10.9743 | -12.5788 |
| NP | -0.7899 | -14.8335 | -15.6234 |
| V | -5.2426 | -13.8241 | -19.0667 |
| VP | -3.8788 | -14.0349 | -17.9138 |
| PUNC | -4.8372 | -13.9565 | -18.7937 |

## 2. Recursion

δᵢ(t) = maxₜ′ [δᵢ₋₁(t′) + log A(t′ → t)] + log B(t, wᵢ); ψᵢ(t) = the maximising t′.

### Position 2: ሽብር

| tag t | ψ (best t′) | δ(t′) | log A(t′→t) | max | log B(t, w2) | δ2(t) |
|---|---|---|---|---|---|---|
| CONJ | CONJ | -4.6501 | -3.5881 | -8.2382 | -7.0866 | -15.3247 |
| N | CONJ | -4.6501 | -1.2858 | -5.9359 | -3.9542 | -9.8901 |
| NP | CONJ | -4.6501 | -1.1007 | -5.7508 | -6.1677 | -11.9185 |
| V | CONJ | -4.6501 | -4.3498 | -8.9999 | -4.5004 | -13.5003 |
| VP | CONJ | -4.6501 | -3.6571 | -8.3072 | -3.5135 | -11.8207 |
| PUNC | CONJ | -4.6501 | -4.5908 | -9.2409 | -13.9565 | -23.1974 |

### Position 3: ነዝተዋል

| tag t | ψ (best t′) | δ(t′) | log A(t′→t) | max | log B(t, w3) | δ3(t) |
|---|---|---|---|---|---|---|
| CONJ | N | -9.8901 | -4.8574 | -14.7475 | -11.7017 | -26.4492 |
| N | N | -9.8901 | -1.1526 | -11.0427 | -7.0328 | -18.0754 |
| NP | N | -9.8901 | -1.8896 | -11.7797 | -9.1264 | -20.9061 |
| V | N | -9.8901 | -2.4599 | -12.3501 | -5.4121 | -17.7622 |
| VP | N | -9.8901 | -2.1989 | -12.0890 | -5.7919 | -17.8809 |
| PUNC | N | -9.8901 | -3.0983 | -12.9884 | -13.9565 | -26.9449 |

### Position 4: !

| tag t | ψ (best t′) | δ(t′) | log A(t′→t) | max | log B(t, w4) | δ4(t) |
|---|---|---|---|---|---|---|
| CONJ | N | -18.0754 | -4.8574 | -22.9329 | -11.7017 | -34.6345 |
| N | VP | -17.8809 | -1.1800 | -19.0610 | -15.5894 | -34.6503 |
| NP | VP | -17.8809 | -1.7365 | -19.6174 | -14.8335 | -34.4509 |
| V | VP | -17.8809 | -2.0726 | -19.9535 | -13.8241 | -33.7777 |
| VP | N | -18.0754 | -2.1989 | -20.2743 | -14.0349 | -34.3093 |
| PUNC | V | -17.7622 | -0.4283 | -18.1904 | -7.7399 | -25.9303 |

### δ matrix (all positions)

| index | 1:እና | 2:ሽብር | 3:ነዝተዋል | 4:! |
|---|---|---|---|---|
| CONJ | -4.6501 | -15.3247 | -26.4492 | -34.6345 |
| N | -12.5788 | -9.8901 | -18.0754 | -34.6503 |
| NP | -15.6234 | -11.9185 | -20.9061 | -34.4509 |
| V | -19.0667 | -13.5003 | -17.7622 | -33.7777 |
| VP | -17.9138 | -11.8207 | -17.8809 | -34.3093 |
| PUNC | -18.7937 | -23.1974 | -26.9449 | -25.9303 |

### Backpointer matrix ψ

| index | 2:ሽብር | 3:ነዝተዋል | 4:! |
|---|---|---|---|
| CONJ | CONJ | N | N |
| N | CONJ | N | VP |
| NP | CONJ | N | VP |
| V | CONJ | N | VP |
| VP | CONJ | N | N |
| PUNC | CONJ | N | V |

## 3. Termination

tₙ* = argmaxₜ δ4(t) = **PUNC**, log P(t*, w) = -25.9303

## 4. Backtracking

- position 4: t* = PUNC (from termination)
- position 3: t* = ψ4(PUNC) = V
- position 2: t* = ψ3(V) = N
- position 1: t* = ψ2(N) = CONJ

## Output

| position | word | Viterbi tag | unknown | gold tag |
|---|---|---|---|---|
| 1 | እና | CONJ |  | CONJ |
| 2 | ሽብር | N | yes | N |
| 3 | ነዝተዋል | V | yes | V |
| 4 | ! | PUNC |  | PUNC |

Full-tagset model output for comparison: CONJ N V PUNC (same).

Complexity: O(n·|T|²) time and O(n·|T|) memory (here n = 4, |T| = 6: 144 candidate scores).

## 5. Check by brute force

Viterbi never lists whole tag sequences. To confirm that it still finds the best one, every possible tag sequence was scored directly:

log P(t, w) = log π(t₁) + log B(t₁, w₁) + Σᵢ [log A(tᵢ₋₁ → tᵢ) + log B(tᵢ, wᵢ)]

| state space | possible tag sequences | Viterbi candidate scores | best sequence (brute force) | log P | same as Viterbi? |
|---|---|---|---|---|---|
| 6 tags (this trace) | 1,296 | 144 | CONJ N V PUNC | -25.9303 | yes |
| all 31 tags (full model) | 923,521 | 3,844 | CONJ N V PUNC | -25.9303 | yes |

Brute force grows as |T|ⁿ, Viterbi as n·|T|². For a 25-word sentence with 31 tags, brute force would need about 1.9 × 10^37 sequences; Viterbi needs 24,025 candidate scores.
