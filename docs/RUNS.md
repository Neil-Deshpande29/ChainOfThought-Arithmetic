# RUNS

Every training run so far, what it showed, and what it means. Raw logs are in `results/logs/`, tables in `results/`.

**Error** means 1 minus exact-match accuracy: the share of test problems where the model's whole answer is not exactly right.

## Setup shared by all runs
- Task: 3-digit addition, sum padded to 4 digits and written reversed (ones place first). Test set: 2,000 problems never seen in training.
- Model: embed 64, 2 layers, 4 heads, block_size 16, dropout 0 (dropout not checked against the paper yet). The only per-format change is the output size A and the matching input embedding rows.
- Training: AdamW, learning rate 2.5e-3 (the paper's, no tuning), batch 256, 10% warmup then linear decay. "20 epochs" is `20 x (n_train // 256)` steps.
- Device: MPS, with the loss computed on CPU (workaround for a torch 2.0.0 + macOS 26 crash in `nll_loss`).
- All runs use seed 0 unless stated.

## What we have learned so far
1. **At 10,000 training problems and 20 epochs the formats separate cleanly.** k1 and split get everything right, k2 misses about 1.5%, direct fails (98% error). So 10,000 is a useful D for comparing m.
2. **A bigger m needs more training problems.** With enough steps, k1 learns from only 2,000 problems (99.6% to 99.9% accuracy), k2 needs about 5,000 (98.9% to 100%; at 2,000 problems it reaches only about 60%), and direct is still at 18% accuracy with 20,000 problems and 4,000 steps. The order follows m, which is the effect the paper predicts. (The earlier claim that k1 needed 10,000 problems was wrong: section B used a fixed 20 epochs, which gave small sizes too few steps. Section G fixes the steps.)
3. **Direct fails because of data per answer, not model size.** It has 1,999 possible sums and 10,000 problems, so about 5 examples per sum. The same attention body gets 100% on k1 and split. At 100,000 problems its train and test losses meet, so it has stopped memorizing.
4. **Learning to add shows up as a sudden drop.** For k1 the loss sits on a plateau near 1.7 for the first 130 to 190 steps, then falls sharply (the carries being learned). A run needs several hundred steps at a high learning rate to get through it.
5. **A fixed number of epochs is not a fixed amount of training.** 20 epochs of 5,000 problems is half the steps of 20 epochs of 10,000. That is why k1 failed at 5,000 and passed at 10,000, and the control below shows it was steps, not data.
6. **Same seed does not give identical numbers on MPS.** Rerunning the same setting moved exact-match by up to about 0.005. Differences smaller than that are noise.
7. **With 50 epochs, k1, split and k2 all learn addition (5 seeds each).** k1 and split get every test problem right in every seed, k2 misses at most 0.25%. Direct does not (mean exact-match 0.083). See section E.
8. **More training does not help direct, more data does.** Direct on 10,000 problems for 7,800 steps memorizes the training set perfectly (train loss 0.002) and gets 5% on test, with test loss rising to 11. The same 7,800 steps on 100,000 problems gave 67%. So the missing ingredient for direct is data, not steps. See section F.
9. **The formats learn at different speeds.** k1 reaches 50% exact-match at about step 330, split at about 470, k2 at about 590 with a wide spread across seeds (350 to 1,010). Split is slower than k1 even though each of its steps is simpler: it has twice as many steps to learn.

## A. Main comparison: n_train 10,000, 20 epochs (780 steps)

| Format | Steps per answer | Choices per step m | Output size A | Exact-match (first run) | Exact-match (rerun) | Final train / test loss |
|---|---|---|---|---|---|---|
| k1 | 4 | 10 | 10 | 1.0000 | 1.0000 | 0.0026 / 0.0033 |
| split | 8 | 2 then 5 | 7 | 0.9995 | 1.0000 | 0.0034 / 0.0034 |
| k2 | 2 | 100 | 100 | 0.9865 | 0.9815 | 0.1499 / 0.1660 |
| direct | 1 | about 2,000 | 1999 | 0.0195 | 0.0185 | 3.7883 / 5.5339 |

- Raw logs: `split_seed0.log`, `k2_seed0.log`, `direct_seed0.log`. The rerun is the 10,000 column of section B.
- k1 and split are tied (0 and 1 wrong out of 2,000). One seed cannot say which is lower.
- k2's train loss is still 0.15 at the end, so it may not have converged in 20 epochs.

## B. Data scaling: error vs n_train (20 epochs each)

| Format | 2,000 | 5,000 | 10,000 | 20,000 | 50,000 | 100,000 |
|---|---|---|---|---|---|---|
| Steps | 140 | 380 | 780 | 1,560 | 3,900 | 7,800 |
| k1 | 0.9995 | 0.9315 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| split | 0.9985 | 0.9935 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| k2 | 0.9870 | 0.7390 | 0.0185 | 0.0000 | 0.0000 | 0.0000 |
| direct | 0.9955 | 0.9885 | 0.9815 | 0.9135 | 0.7985 | 0.3325 |

Direct train / test loss: 5.37 / 7.95 (2k), 4.15 / 6.81 (5k), 3.79 / 5.53 (10k), 2.56 / 3.47 (20k), 2.17 / 2.45 (50k), 1.05 / 1.16 (100k).

- Data: `results/n_train_sweep.csv`. Logs: `results/logs/{format}_n{n_train}_seed0.log`.
- **Superseded by section G for k1 and k2.** In this table the number of steps grows with the data, so the two are mixed together. Section G separates them.
- **Read the small sizes with care.** They have few steps (see finding 5), so the high error at 2,000 and 5,000 is mostly under-training. At 5,000, k2 looks like the best format, but every format is under-trained there.
- The test set changes with n_train (one draw is split into train and test). It is the same for every format at a given n_train.
- Direct's improvement from 10,000 to 100,000 also mixes more data with more steps. Not yet separated (see open questions).

## C. Control: k1 at 5,000 problems with the same steps as 10,000

| n_train | Epochs | Steps | Exact-match | Final train / test loss |
|---|---|---|---|---|
| 5,000 | 20 | 380 | 0.0685 | 0.7680 / 0.7973 |
| 5,000 | 40 | 760 | 0.9990 | 0.0025 / 0.0041 |
| 10,000 | 20 | 780 | 1.0000 | 0.0027 / 0.0033 |

With about the same steps, 5,000 problems are enough for k1. The 380-step run stopped mid-drop: its learning rate had decayed to 0 just as the loss started to fall.

## D. Parameters and data per answer (n_train 10,000)

| Format | Output size A | Total params | Output layer | Everything else (incl. input embedding) | Training targets in 10,000 problems | Targets per possible answer |
|---|---|---|---|---|---|---|
| split | 7 | 102,407 | 455 | 101,952 | 80,000 | about 11,400 |
| k1 | 10 | 102,794 | 650 | 102,144 | 40,000 | 4,000 |
| k2 | 100 | 114,404 | 6,500 | 107,904 | 20,000 | 200 |
| direct | 1999 | 359,375 | 129,935 | 229,440 | 10,000 | about 5 |

The attention blocks are the same size in every format (about 100k parameters). Totals differ because the input embedding and the output layer grow with the answer vocabulary.

## E. Main sweep: n_train 10,000, 50 epochs (1,950 steps), 5 seeds

Data: `results/sweep_main.csv`. Full training curves: `results/history/`. Plots: `results/plots/`.

| Format | Mean exact-match | Lowest seed | Highest seed | Mean test error | Final train loss | Final test loss |
|---|---|---|---|---|---|---|
| split | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0001 | 0.0002 |
| k1 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0002 | 0.0002 |
| k2 | 0.9993 | 0.9975 | 1.0000 | 0.0007 | 0.0062 | 0.0081 |
| direct | 0.0833 | 0.0270 | 0.2530 | 0.9167 | 0.3177 | 6.6725 |

Per-seed exact-match: split 1, 1, 1, 1, 1. k1 1, 1, 1, 1, 1. k2 1.0000, 0.9995, 0.9975, 1.0000, 0.9995. direct 0.049, 0.027, 0.053, 0.035, 0.253.

When each format first reaches 50% test exact-match (step, one value per seed, checked every 39 steps): k1 351, 312, 390, 273, 312 (mean 328). split 468, 429, 585, 507, 351 (mean 468). k2 351, 351, 1,014, 390, 858 (mean 593).

What the training curves show (5 seeds):
- **Loss:** k1, split and k2 each sit on a plateau and then drop sharply. For k1 the plateau is near 1.7 and ends around step 300. Split drops later and its loss has spikes between steps 600 and 900. k2 declines more gradually and is still falling at the end.
- **Gradient size:** during the plateau the gradient is not small. It sits around 0.3 to 0.6 for k1 and split, and about 1 for k2. In k1 it then falls by about 100 times as the loss drops. Direct's gradient stays at 1 to 2 for the whole run.
- **Direct:** train loss falls from 8 to 0.3, while test loss stays near 6 to 7 and the seeds vary widely (0.03 to 0.25 exact-match), which fits memorization.

k1 and split are now both at zero error in all 5 seeds, so at this D they cannot be ranked. The formats separate only at k2 (tiny error) and direct.

## F. Control: direct with 10,000 problems and 100,000-problem step count

| Run | n_train | Steps | Test exact-match | Final train / test loss |
|---|---|---|---|---|
| direct, 50 epochs (seed 0) | 10,000 | 1,950 | 0.0490 | 0.4722 / 6.3795 |
| direct, 200 epochs (control) | 10,000 | 7,800 | 0.0500 | 0.0021 / 10.9715 |
| direct, 20 epochs (section B) | 100,000 | 7,800 | 0.6675 | 1.05 / 1.16 |

Plot: `results/plots/direct_control.png`. Training four times longer on the same 10,000 problems drives the train loss to nearly zero but leaves exact-match at 5%, and the test loss keeps rising (the model gets more and more confident in wrong answers). With the same number of steps on ten times more data, exact-match is 67%. This settles the earlier data-versus-steps question for direct: data is the limit.

## G. Training problems x training steps grid (seed 0, one run per cell)

Data: `results/grid.csv`. Plots: `results/plots/grid_exact_match.png` and `grid_loss.png`. Script: `cot_arithmetic/grid.py`. Each cell trains one model with a fixed step budget (epochs chosen to match, so the real step count is within a few percent). Split was not included.

Test accuracy (rows: steps, columns: training problems):

| k1 | 2,000 | 5,000 | 10,000 | 20,000 |
|---|---|---|---|---|
| 500 steps | 0.996 | 0.725 | 0.988 | 0.596 |
| 1,000 | 0.968 | 1.000 | 1.000 | 1.000 |
| 2,000 | 0.999 | 1.000 | 1.000 | 1.000 |
| 4,000 | 0.951 | 1.000 | 1.000 | 1.000 |

| k2 | 2,000 | 5,000 | 10,000 | 20,000 |
|---|---|---|---|---|
| 500 steps | 0.404 | 0.372 | 0.438 | 0.405 |
| 1,000 | 0.535 | 0.989 | 1.000 | 1.000 |
| 2,000 | 0.622 | 0.998 | 1.000 | 1.000 |
| 4,000 | 0.599 | 1.000 | 1.000 | 1.000 |

| direct | 2,000 | 5,000 | 10,000 | 20,000 |
|---|---|---|---|---|
| 500 steps | 0.010 | 0.013 | 0.017 | 0.017 |
| 1,000 | 0.009 | 0.019 | 0.034 | 0.028 |
| 2,000 | 0.011 | 0.009 | 0.062 | 0.117 |
| 4,000 | 0.007 | 0.013 | 0.045 | 0.184 |

What it shows:
- **k1** needs few problems and enough steps. From 1,000 steps on it is at 95% or better at every size, including 2,000 problems. It is only the 500-step column that is unreliable.
- **k2** needs both. With 2,000 problems it never gets past 62%, whatever the steps. From 5,000 problems and 1,000 steps it is at 99% or better. With 500 steps it is at about 40% at every size, so it needs more steps than k1.
- **direct** is limited by data, not steps. Its accuracy rises with training problems (to 18% at 20,000) and barely with steps. At small sizes more steps make it worse: test loss goes up (for example 2,000 problems: 9.6 at 500 steps, 11.3 at 4,000), which is memorizing.
- **Too many steps on too little data hurts a little, even for k1.** At 2,000 problems k1 is at 99.9% after 2,000 steps and 95.1% after 4,000, and its test loss rises from 0.0008 to 0.054.

Cautions:
- One run per cell, so single cells are noisy. The 500-step column for k1 is not smooth (0.996, 0.725, 0.988, 0.596). Whether the sudden drop in loss happens before the learning rate has decayed is close to chance at 500 steps, so read that row as a coin flip.
- Same seed does not give identical numbers on this GPU (finding 6).

## Open questions
- **Training length for the final comparison.** Settled: 50 epochs at 10,000 problems (1,950 steps), enough for k1, split and k2 to flatten out.
- **Direct: data or steps?** Settled: data (section F).
- **Which format is best?** At 10,000 problems k1 and split are tied at zero error. At smaller data k1 is already near-perfect at 2,000 problems and k2 is not (section G). Split was not in the grid, so it cannot yet be compared at small data. Running split on the same grid would be 16 more runs (about 25 minutes).
- **Dropout** is 0 and not checked against the paper's Appendix A.3.
- **Seeds:** each seed changes both the starting weights and the sampled problems. Direct varies a lot across seeds (0.03 to 0.25), so part of that may be which problems landed in the test set.
- **Ideas for later:** see `docs/IDEAS.md`.
