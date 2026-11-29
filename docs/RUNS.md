# RUNS

Every experiment so far, grouped by the question it answers (not by the order we ran them). Tables are in `results/`, plots in `results/plots/`, raw logs in `results/logs/`.

## Words used here
- **Training problems (n_train):** the addition problems the model learns from. **Test problems:** 2,000 problems it never trained on.
- **Step:** one update of the model, using a batch of 256 problems. **Epoch:** one pass through all training problems. epochs = steps x 256 / training problems.
- **Accuracy:** the share of test problems where the whole answer is right (called exact-match in the code). **Error:** 1 minus accuracy.
- **Loss:** a score of how wrong the model's answers are. Lower is better.
- **m:** the number of choices the model has at each answer step. **Format:** how the answer is written (split, k1, k2, direct).
- **Seed:** the starting number for the random choices (starting weights, batch order, which problems are sampled).

## Setup shared by all runs
- Task: 3-digit addition, sum padded to 4 digits and written reversed (ones place first).
- Model: embed 64, 2 layers, 4 heads, block_size 16, dropout 0 (dropout not checked against the paper yet). The only per-format change is the output size A and the matching input embedding rows.
- Training: AdamW, learning rate 2.5e-3 (the paper's, no tuning), batch 256, 10% warmup then linear decay.
- Device: Apple GPU (MPS), with the loss computed on the CPU (workaround for a torch 2.0.0 + macOS 26 crash in `nll_loss`).
- All runs use seed 0 unless stated.

## Summary: what we have learned, by question

**1. Which formats can learn addition?**
At 10,000 training problems and 50 epochs, split and k1 get every test problem right in all 5 seeds, k2 gets 99.93%, and direct gets 8% (Part 1).

**2. How much data and how many steps does each format need?**
- k1 learns from only 2,000 problems if it gets 1,000 or more steps. Split is similar but needs about 1,000 steps (at 500 steps it is far worse than k1). k2 needs about 5,000 problems and 1,000 or more steps. Direct is at 18% even with 20,000 problems (Part 2).
- A bigger m needs more training problems, which is the effect the paper predicts.
- A fixed number of epochs is not a fixed amount of training: 20 epochs of 5,000 problems is half the steps of 20 epochs of 10,000. Our first data-size experiment (2.1) was confused by this, and the control (2.2) exposed it. An earlier claim that k1 needs 10,000 problems was wrong.

**3. Why does direct fail?**
It has 1,999 possible sums and gets about 5 training examples per sum at 10,000 problems. Training longer on the same problems only memorizes them (train loss 0.002, test accuracy 5%, test loss 11). The same number of steps on 100,000 problems gives 67% (Part 3).

**4. What does learning look like?**
Loss sits on a plateau and then drops suddenly. k1 reaches 50% accuracy at about step 330, split at about 470, k2 at about 590 with a wide spread across seeds. The gradient is not small during the plateau and falls about 100 times at the drop (Part 4).

**Cautions that apply throughout:** most grid cells are one run; seeds change both the starting weights and the sampled problems; dropout is unchecked; the same seed does not give identical numbers on this GPU (differences of about 0.005 in accuracy).

---

## Part 1. Which formats can learn addition?

### 1.1 Main comparison: 10,000 training problems, 50 epochs (1,950 steps), 5 seeds
Data: `results/sweep_main.csv`. Training curves: `results/history/`. Plot: `error_vs_m.png`.

| Format | Mean accuracy | Lowest seed | Highest seed | Mean test error | Final train loss | Final test loss |
|---|---|---|---|---|---|---|
| split | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0001 | 0.0002 |
| k1 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0002 | 0.0002 |
| k2 | 0.9993 | 0.9975 | 1.0000 | 0.0007 | 0.0062 | 0.0081 |
| direct | 0.0833 | 0.0270 | 0.2530 | 0.9167 | 0.3177 | 6.6725 |

Per-seed accuracy: split 1, 1, 1, 1, 1. k1 1, 1, 1, 1, 1. k2 1.0000, 0.9995, 0.9975, 1.0000, 0.9995. direct 0.049, 0.027, 0.053, 0.035, 0.253.

At this size k1 and split are tied at zero error, so they cannot be ranked. The formats separate only at k2 (tiny error) and direct.

### 1.2 The first runs: 10,000 training problems, 20 epochs (780 steps), 1 seed
This was the first comparison. The 50-epoch version above replaces it, but it shows the same pattern.

| Format | Steps per answer | Choices per step m | Output size A | Accuracy (first run) | Accuracy (rerun) | Final train / test loss |
|---|---|---|---|---|---|---|
| k1 | 4 | 10 | 10 | 1.0000 | 1.0000 | 0.0026 / 0.0033 |
| split | 8 | 2 then 5 | 7 | 0.9995 | 1.0000 | 0.0034 / 0.0034 |
| k2 | 2 | 100 | 100 | 0.9865 | 0.9815 | 0.1499 / 0.1660 |
| direct | 1 | about 2,000 | 1999 | 0.0195 | 0.0185 | 3.7883 / 5.5339 |

The rerun (the same setting run again) differs a little even with the same seed. That is GPU noise, about 0.005 in accuracy. Differences smaller than that are not meaningful. k2's train loss was still 0.15 at the end of 20 epochs, which is why we moved to 50 epochs.

### 1.3 Did training finish? Convergence check
Data: `results/convergence.csv`, script `cot_arithmetic/convergence.py`. Compares the model at 80% of training with the end, mean over the 5 seeds of 1.1.

| Format | Train loss at 80% / end | Test loss at 80% / end | Accuracy at 80% / end |
|---|---|---|---|
| split | 0.0002 / 0.0002 | 0.0002 / 0.0002 | 1.0000 / 1.0000 |
| k1 | 0.0002 / 0.0002 | 0.0002 / 0.0002 | 1.0000 / 1.0000 |
| k2 | 0.0085 / 0.0062 | 0.0108 / 0.0081 | 0.9992 / 0.9993 |
| direct | 0.4449 / 0.3109 | 6.4851 / 6.6725 | 0.0815 / 0.0833 |

Split and k1 are flat. k2's loss is still easing a little but its accuracy is flat. Direct's train loss keeps falling while its test loss rises, which is memorizing. So accuracy had stopped changing in every format.

### 1.4 Model size
Data: `results/params.csv`. The body (attention blocks, final layer norm, position embedding) is 100,736 parameters in every format. Only the token embedding and the output layer change with the answer vocabulary.

| Format | Output size A | Input rows | Token embedding | Output layer | Body | Total |
|---|---|---|---|---|---|---|
| split | 7 | 19 | 1,216 | 455 | 100,736 | 102,407 |
| k1 | 10 | 22 | 1,408 | 650 | 100,736 | 102,794 |
| k2 | 100 | 112 | 7,168 | 6,500 | 100,736 | 114,404 |
| direct | 1999 | 2011 | 128,704 | 129,935 | 100,736 | 359,375 |

---

## Part 2. How much data and how many steps does each format need?

### 2.1 More training problems at a fixed 20 epochs (kept for the record, confounded)
Data: `results/n_train_sweep.csv`. Accuracy is 1 minus the error shown here; this table shows error.

| Format | 2,000 | 5,000 | 10,000 | 20,000 | 50,000 | 100,000 |
|---|---|---|---|---|---|---|
| Steps | 140 | 380 | 780 | 1,560 | 3,900 | 7,800 |
| k1 | 0.9995 | 0.9315 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| split | 0.9985 | 0.9935 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| k2 | 0.9870 | 0.7390 | 0.0185 | 0.0000 | 0.0000 | 0.0000 |
| direct | 0.9955 | 0.9885 | 0.9815 | 0.9135 | 0.7985 | 0.3325 |

Direct train / test loss: 5.37 / 7.95 (2k), 4.15 / 6.81 (5k), 3.79 / 5.53 (10k), 2.56 / 3.47 (20k), 2.17 / 2.45 (50k), 1.05 / 1.16 (100k).

**This table mixes two things.** With 20 epochs, more problems also means more steps, so we cannot tell whether a result came from the data or from the extra steps. The high error at 2,000 and 5,000 problems is mostly too few steps. The controls and the grid below separate the two.

### 2.2 Control: was k1's failure at 5,000 problems about data or steps?
k1 with 5,000 problems, trained for as many steps as the 10,000-problem run.

| Training problems | Epochs | Steps | Accuracy | Final train / test loss |
|---|---|---|---|---|
| 5,000 | 20 | 380 | 0.0685 | 0.7680 / 0.7973 |
| 5,000 | 40 | 760 | 0.9990 | 0.0025 / 0.0041 |
| 10,000 | 20 | 780 | 1.0000 | 0.0027 / 0.0033 |

With about the same steps, 5,000 problems are enough for k1, so the failure was too few steps. The 380-step run stopped in the middle of the drop: its learning rate had already decayed to 0 just as the loss started to fall.

### 2.3 Grid: training problems x training steps (all four formats, one run per cell)
Data: `results/grid.csv`. Plots: `grid_exact_match.png` and `grid_loss.png`. Script: `cot_arithmetic/grid.py`. Each cell trains one model with a fixed step budget (the epochs are chosen to match, so the real step count is within a few percent).

Test accuracy (rows: steps, columns: training problems):

| split | 2,000 | 5,000 | 10,000 | 20,000 |
|---|---|---|---|---|
| 500 steps | 0.432 | 0.027 | 0.005 | 0.007 |
| 1,000 steps | 0.993 | 0.999 | 1.000 | 1.000 |
| 2,000 steps | 0.993 | 0.999 | 1.000 | 1.000 |
| 4,000 steps | 0.999 | 1.000 | 1.000 | 1.000 |

| k1 | 2,000 | 5,000 | 10,000 | 20,000 |
|---|---|---|---|---|
| 500 steps | 0.996 | 0.725 | 0.988 | 0.596 |
| 1,000 steps | 0.968 | 1.000 | 1.000 | 1.000 |
| 2,000 steps | 0.999 | 1.000 | 1.000 | 1.000 |
| 4,000 steps | 0.951 | 1.000 | 1.000 | 1.000 |

| k2 | 2,000 | 5,000 | 10,000 | 20,000 |
|---|---|---|---|---|
| 500 steps | 0.404 | 0.372 | 0.438 | 0.405 |
| 1,000 steps | 0.535 | 0.989 | 1.000 | 1.000 |
| 2,000 steps | 0.622 | 0.998 | 1.000 | 1.000 |
| 4,000 steps | 0.599 | 1.000 | 1.000 | 1.000 |

| direct | 2,000 | 5,000 | 10,000 | 20,000 |
|---|---|---|---|---|
| 500 steps | 0.010 | 0.013 | 0.017 | 0.017 |
| 1,000 steps | 0.009 | 0.019 | 0.034 | 0.028 |
| 2,000 steps | 0.011 | 0.009 | 0.062 | 0.117 |
| 4,000 steps | 0.007 | 0.013 | 0.045 | 0.184 |

What it shows:
- **k1** needs few problems and enough steps. From 1,000 steps on it is at 95% or better at every size, including 2,000 problems.
- **split** also learns from 2,000 problems (99.3% or better from 1,000 steps), but it needs more steps than k1: at 500 steps it is at 43% for 2,000 problems and under 3% for 5,000 or more, where k1 is mostly above 70%. That fits split having twice as many answer steps to learn.
- **k2** needs both. With 2,000 problems it never gets past 62%, whatever the steps. From 5,000 problems and 1,000 steps it is at 99% or better. With 500 steps it is at about 40% at every size.
- **direct** is limited by data, not steps. Its accuracy rises with training problems (to 18% at 20,000) and barely with steps. At small sizes more steps make it worse: test loss goes up (2,000 problems: 9.6 at 500 steps, 11.3 at 4,000), which is memorizing.
- **Too many steps on too little data hurts a little, even for k1.** At 2,000 problems k1 is at 99.9% after 2,000 steps and 95.1% after 4,000, and its test loss rises from 0.0008 to 0.054.

Cautions: one run per cell, so single cells are noisy. The 500-step row is the least reliable: whether the sudden drop in loss happens before the learning rate has decayed is close to a coin flip there. For k1 it reads 0.996, 0.725, 0.988, 0.596 across the four sizes, which is not smooth.

### 2.4 k1 in detail: accuracy vs training problems at each step budget, 3 seeds
Data: `results/k1_detail.csv` (written by `cot_arithmetic/detail.py`, 60 runs). Plot: `k1_accuracy_vs_data.png` (one line per step budget, darker means more steps, dots are single seeds, shaded band is min to max). Purpose: check whether the bumps in the grid's 500-step row (2.3) are real or luck.

Test accuracy, mean over 3 seeds (lowest to highest seed in brackets). Epochs for each cell in the second table.

| Steps | 2,000 | 3,500 | 5,000 | 10,000 | 20,000 |
|---|---|---|---|---|---|
| 500 | 0.991 (0.984 to 0.997) | 0.998 (0.995 to 0.999) | 0.937 (0.813 to 0.999) | 0.697 (0.104 to 0.999) | 0.566 (0.239 to 0.891) |
| 1,000 | 0.994 (0.982 to 1.000) | 0.999 (0.998 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) |
| 2,000 | 1.000 (0.999 to 1.000) | 1.000 (0.999 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) |
| 4,000 | 0.987 (0.961 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) |

| Epochs | 2,000 | 3,500 | 5,000 | 10,000 | 20,000 |
|---|---|---|---|---|---|
| 500 steps | 71 | 38 | 26 | 13 | 6 |
| 1,000 steps | 143 | 77 | 53 | 26 | 13 |
| 2,000 steps | 286 | 154 | 105 | 51 | 26 |
| 4,000 steps | 571 | 308 | 211 | 103 | 51 |

Per-seed accuracy in the 500-step row (seeds 0, 1, 2): 2,000 problems 0.997, 0.984, 0.993; 3,500 problems 0.999, 0.995, 0.999; 5,000 problems 0.813, 0.999, 0.999; 10,000 problems 0.988, 0.999, 0.104; 20,000 problems 0.567, 0.891, 0.239.

What the numbers show (facts only, no interpretation):
- From 1,000 steps on, every cell has mean accuracy of 0.987 or higher, and from 5,000 problems on every seed is at 1.000.
- In the 500-step row, mean accuracy is 0.99 or higher at 2,000 and 3,500 problems and falls to 0.937, 0.697 and 0.566 at 5,000, 10,000 and 20,000 problems (26, 13 and 6 epochs).
- In that row the seeds disagree strongly from 5,000 problems on (for example 0.104 to 0.999 at 10,000 problems).
- At 2,000 problems, 4,000 steps (571 epochs) is slightly lower than 2,000 steps (0.987 with a lowest seed of 0.961, against 1.000).

### 2.5 m* search: error vs choices per step m at small training sizes
Data: `results/mstar_runs.csv` (32 runs, `cot_arithmetic/mstar.py`, run on the CPU). Plot: `error_vs_m_by_size.png`. Every format trained for exactly 3,000 steps, 2 seeds, test set 2,000. Effective m per format: split 3.16 (its 8 steps of 2 and 5 multiply to the same 10,000 answers as k1's 4 steps of 10), k1 10, k2 100, direct about 2,000. Predicted m* = e^(d/2) with d = 6 (Neil's choice, six independent input digits) = 20.1.

Test error, mean over 2 seeds (lowest to highest seed in brackets):

| Format (m) | 500 problems | 1,000 problems | 2,000 problems | 5,000 problems |
|---|---|---|---|---|
| split (3.2) | 0.9925 (0.9915 to 0.9935) | 0.5135 (0.2075 to 0.8195) | 0.0095 (0.0025 to 0.0165) | 0.0003 (0.0000 to 0.0005) |
| k1 (10) | 0.9940 (0.9930 to 0.9950) | 0.6678 (0.3880 to 0.9475) | 0.0275 (0.0000 to 0.0550) | 0.0003 (0.0000 to 0.0005) |
| k2 (100) | 0.9932 (0.9930 to 0.9935) | 0.9657 (0.9580 to 0.9735) | 0.5340 (0.3260 to 0.7420) | 0.0008 (0.0000 to 0.0015) |
| direct (about 2,000) | 0.9970 (0.9960 to 0.9980) | 0.9963 (0.9950 to 0.9975) | 0.9940 (0.9935 to 0.9945) | 0.9843 (0.9820 to 0.9865) |

Per-seed test error (seed 0, seed 1): 500 problems: split 0.9935, 0.9915; k1 0.9950, 0.9930; k2 0.9930, 0.9935; direct 0.9960, 0.9980. 1,000: split 0.8195, 0.2075; k1 0.9475, 0.3880; k2 0.9580, 0.9735; direct 0.9975, 0.9950. 2,000: split 0.0025, 0.0165; k1 0.0550, 0.0000; k2 0.3260, 0.7420; direct 0.9945, 0.9935. 5,000: split 0.0005, 0.0000; k1 0.0000, 0.0005; k2 0.0000, 0.0015; direct 0.9820, 0.9865.

Facts (no interpretation):
- The format with the lowest mean error at each size: split at 500, 1,000 and 2,000 problems; split and k1 tied (0.0003) at 5,000.
- At 500 problems all formats are within 0.005 of error 1.0 (the lowest is split at 0.9925).
- The two seeds overlap between split and k1 at 1,000 problems (split 0.21 and 0.82, k1 0.39 and 0.95) and at 2,000 problems (split 0.0025 and 0.0165, k1 0.0 and 0.055).
- The predicted m* of 20.1 lies between k1 (m = 10) and k2 (m = 100). No format has m near 20.1.
- k2's error is far above k1's at 1,000 and 2,000 problems and about equal at 5,000.
- Only 2 seeds per cell, and these runs are on the CPU while earlier ones were on the GPU (a difference of the order of the GPU's own noise, about 0.005).

---

## Part 3. Why does direct fail?

### 3.1 Training examples per possible answer (10,000 training problems)

| Format | Output size A | Training targets in 10,000 problems | Targets per possible answer |
|---|---|---|---|
| split | 7 | 80,000 | about 11,400 |
| k1 | 10 | 40,000 | 4,000 |
| k2 | 100 | 20,000 | 200 |
| direct | 1999 | 10,000 | about 5 |

Every training problem gives one target per answer step: 8 for split, 4 for k1, 2 for k2, 1 for direct. The same attention body gets 100% on k1 and split, so model size is not the cause. Direct has about 5 examples per possible sum.

### 3.2 Control: direct with the same number of steps as a 100,000-problem run
Plot: `direct_control.png`.

| Run | Training problems | Steps | Accuracy | Final train / test loss |
|---|---|---|---|---|
| direct, 50 epochs | 10,000 | 1,950 | 0.0490 | 0.4722 / 6.3795 |
| direct, 200 epochs | 10,000 | 7,800 | 0.0500 | 0.0021 / 10.9715 |
| direct, 20 epochs (from 2.1) | 100,000 | 7,800 | 0.6675 | 1.05 / 1.16 |

Training four times longer on the same 10,000 problems drives the train loss to nearly zero but leaves accuracy at 5%, and the test loss keeps rising (the model grows more confident in wrong answers). With ten times more problems and the same steps, accuracy is 67%. So data, not steps, is what limits direct. At 100,000 problems the train and test losses meet, so it has stopped memorizing.

---

## Part 4. What does learning look like?
Plots: `loss_curves.png`, `grad_norm.png`, `exact_match_vs_step.png`. All from the 5-seed runs in 1.1.

- **Loss:** k1, split and k2 each sit on a plateau and then drop sharply. For k1 the plateau is near 1.7 and ends around step 300. Split drops later and its loss has spikes between steps 600 and 900. k2 declines more gradually and is still falling at the end. Direct's train loss falls from 8 to 0.3 while its test loss stays near 6 to 7 (memorizing).
- **Gradient size** (how hard the model is being pushed): during the plateau it is not small. It sits around 0.3 to 0.6 for k1 and split, and about 1 for k2. In k1 it then falls about 100 times as the loss drops. Direct's gradient stays at 1 to 2 for the whole run.
- **When each format first reaches 50% accuracy** (step, one value per seed, checked every 39 steps): k1 351, 312, 390, 273, 312 (mean 328). split 468, 429, 585, 507, 351 (mean 468). k2 351, 351, 1,014, 390, 858 (mean 593). Direct never gets there. Split is slower than k1 even though each of its steps is simpler: it has twice as many steps to learn.

---

## Open questions
- **Which format is best, and where is m*?** The m* search (2.5) is the data for this; the predicted m* = 20.1 (d = 6) lies between k1 and k2, with no format near it. At 10,000 problems k1 and split are tied at zero error. At small data and few steps, k1 is the best of the formats (2.3). So far k1 is the best candidate, but "best m" (the paper's m*) has not been estimated.
- **Is the bumpy 500-step row real?** Tested in 2.4: the seeds disagree strongly in that row (so single-run grid cells there are unreliable), and the mean also falls as the training set grows at 500 steps.
- **Dropout** is 0 and not checked against the paper's Appendix A.3.
- **Seeds:** each seed changes both the starting weights and the sampled problems. Direct varies a lot across seeds (0.03 to 0.25), so part of that may be which problems landed in the test set.
- **Ideas for later:** see `docs/IDEAS.md`.
