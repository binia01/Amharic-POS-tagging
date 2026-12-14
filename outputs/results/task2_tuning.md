# Task 2: Choosing α and k (validation set only)

Grid: α ∈ [1.0, 0.1, 0.01, 0.001], k ∈ [1, 2], unknown-word mode ∈ ['single', 'classes']. Models are trained on the training split and scored on the validation split. The test split is not used.

- `single`: one <UNK> token (the |V| + 1 formula of the specification).
- `classes`: the optional extension: unknown words are split into classes by surface form (punctuation, digits, Latin letters, Amharic prefix group × suffix group); see `hmm/estimation.py`.

| unk_mode | alpha | unk_threshold | vocab_size | val_accuracy | val_known_accuracy | val_unknown_accuracy | val_unknown_share | val_macro_f1 |
|---|---|---|---|---|---|---|---|---|
| single | 1.0000 | 1 | 12234 | 0.7709 | 0.8527 | 0.3362 | 0.1585 | 0.4393 |
| single | 0.1000 | 1 | 12234 | 0.7969 | 0.8852 | 0.3282 | 0.1585 | 0.5234 |
| single | 0.0100 | 1 | 12234 | 0.8004 | 0.8879 | 0.3359 | 0.1585 | 0.5573 |
| single | 0.0010 | 1 | 12234 | 0.7997 | 0.8870 | 0.3362 | 0.1585 | 0.5729 |
| single | 1.0000 | 2 | 8001 | 0.7632 | 0.8652 | 0.3326 | 0.1914 | 0.4412 |
| single | 0.1000 | 2 | 8001 | 0.7837 | 0.8891 | 0.3382 | 0.1914 | 0.5198 |
| single | 0.0100 | 2 | 8001 | 0.7852 | 0.8902 | 0.3420 | 0.1914 | 0.5422 |
| single | 0.0010 | 2 | 8001 | 0.7845 | 0.8894 | 0.3415 | 0.1914 | 0.5568 |
| classes | 1.0000 | 1 | 12234 | 0.8171 | 0.8507 | 0.6390 | 0.1585 | 0.4745 |
| classes | 0.1000 | 1 | 12234 | 0.8517 | 0.8861 | 0.6690 | 0.1585 | 0.5686 |
| classes | 0.0100 | 1 | 12234 | 0.8535 | 0.8886 | 0.6675 | 0.1585 | 0.5947 |
| classes | 0.0010 | 1 | 12234 | 0.8528 | 0.8879 | 0.6663 | 0.1585 | 0.6130 |
| classes | 1.0000 | 2 | 8001 | 0.8241 | 0.8639 | 0.6560 | 0.1914 | 0.4834 |
| classes | 0.1000 | 2 | 8001 | 0.8476 | 0.8891 | 0.6722 | 0.1914 | 0.5701 |
| classes | 0.0100 | 2 | 8001 | 0.8490 | 0.8905 | 0.6735 | 0.1914 | 0.5879 |
| classes | 0.0010 | 2 | 8001 | 0.8487 | 0.8900 | 0.6740 | 0.1914 | 0.6076 |

**Chosen:** unknown-word mode = classes, α = 0.01, k = 1 (validation accuracy 85.35%).

![tuning](../figures/tuning.png)
