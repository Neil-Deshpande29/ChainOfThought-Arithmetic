# IDEAS

Hypotheses and extra analyses to try if there is time. Not part of the required experiment.

## Do nearby numbers sit close together in the output layer? (Neil, 2026-11-28)

**Question.** Direct has one answer token per possible sum (1,999 of them). Is the output vector for 85 close to the one for 86? If the model predicts a wrong answer that is only 1 off in value, is it also close in the output layer, or far? What kind of numbers end up near each other: close in value, or sharing digits (such as the same ones digit)?

**Which weights.** `lm_head.weight` (1999 x 64), one row per answer. In direct the answer tokens are never fed back in, so the input embedding rows for them are never trained and are not the thing to look at. For k1 and k2 the answers are fed back, so both layers carry information.

**Guess (not a result).** At 10,000 problems there are about 5 examples per sum, so little structure. At 100,000 problems some structure may appear, possibly by digit rather than by value.

**How to test.**
1. Without weights: for the problems direct gets wrong, how far is the predicted sum from the true sum, and do they share digits? Needs only predictions.
2. With the output rows: cosine similarity between all pairs of rows, sorted by value, plus a 2-D PCA of the rows colored by magnitude and then by ones digit.

**Needs.** The trained model weights. Our runs do not save them yet. Add an option to save the final weights, then run direct at 100,000 problems (and k1 once).

**Priority.** Optional extra for the write-up. Only after the sweep, plots and write-up draft are done.
