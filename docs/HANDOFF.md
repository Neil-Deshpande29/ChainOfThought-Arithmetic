# HANDOFF

Update at the end of every session. For a complete, self-contained summary of the whole project see `docs/FULL_HANDOFF.md`.

## 2026-11-29
**Done:** convergence check (`cot_arithmetic/convergence.py`, results/convergence.csv): split and k1 flat over the last 20% of training, k2 test loss still easing (0.0108 to 0.0081) but accuracy flat (0.9992 to 0.9993), direct train loss still falling and test loss rising (memorizing). Parameter table (results/params.csv): body 100,736 parameters in every format; the token embedding and output layer grow with A (total 102,407 / 102,794 / 114,404 / 359,375). README rewritten with the result, layout and how to run. Split added to the grid (running).
**m* and d (decided 2026-11-29):** Neil: d is the intrinsic dimension of the inputs; he chose d = 6 (six independent input digits, uniformly sampled problems), so the predicted m* = e^(6/2) = e^3, about 20.1 (between k1 m=10 and k2 m=100, closer to k1). Sanity check by the assistant: TwoNN on the six-digit inputs gives about 5.3 to 5.7 (slightly below 6 from grid and finite-sample bias); on (a, b) as two numbers it gives about 2, so the representation matters. Effective m per format: split sqrt(10) = 3.16 (8 steps of 2 and 5, same 10,000 answers as k1), k1 10, k2 100, direct about 2,000. To find the measured best m: `cot_arithmetic/mstar.py` trains all four formats at 500, 1,000, 2,000 and 5,000 problems, 3,000 steps, 2 seeds (32 runs, results/mstar_runs.csv); compare which format has the lowest error at each size. Optional for Neil to learn: `cot_arithmetic/intrinsic_dim.py` has a `twonn` stub (he writes it; `python3 -m cot_arithmetic.id_check` tests it on toy data). `train.py` now evaluates at most about 50 times per run (logging only, training unchanged).
**Rule from Neil (2026-11-28):** Neil writes the learning-relevant code (core logic, model, training loop, schedule, evaluation); Claude only writes boilerplate and analysis infrastructure. Claude quizzes Neil on the pipeline. Neil writes the analysis parts of the write-up.
**Next:** Neil writes the write-up (parts 1 and 2) and explains the pipeline back to Claude. If time: about an hour going through the transformer (model.py) line by line, Neil takes notes and Claude explains every line. Mon 11/30: finish, push, email Chaudhari.

## 2026-11-28
**Done:** ran split, k2 and direct at 10,000 problems, then all four formats at 6 training sizes (2,000 to 100,000), plus a control for k1. `train.py` now has `run(seed, n_train, n_test, fmt)` which returns a results dict, with helpers that take explicit arguments. All results are in `docs/RUNS.md` (read its "What we have learned" section first), with data in `results/n_train_sweep.csv` and logs in `results/logs/`.
**Learned:** k1 and split are perfect at 10,000 problems, k2 misses about 1.5%, direct fails (2%). Bigger m needs more data (k2 perfect from 20,000, direct 67% at 100,000). Learning to add is a sudden drop after a plateau, so a run needs several hundred steps. A fixed number of epochs gives different amounts of training at different n_train, so the small-data results are mostly under-training.
**Next:** sweep script (4 formats x 3 to 5 seeds, rows to a CSV in `results/`), parameter counts for the write-up, error vs m plot with error bars. Then Sunday: convergence check, write-up draft. Monday: finish and email Chaudhari.
**Decisions:** learning rate stays the paper's (no tuning); D of 10,000 problems works for comparing m (placeholder until confirmed).
**Open:** training length for the main sweep (20 epochs vs a fixed step count); direct data-vs-steps control; k2 convergence; dropout vs the paper; seeds changing data as well as weights.
**Decided later on 2026-11-28:** main sweep uses 50 epochs (1,950 steps) at 10,000 problems, 5 seeds. `run` now records train loss and gradient norm every 5 steps and test loss and exact-match every epoch. `cot_arithmetic/sweep.py` runs everything and saves to `results/sweep_main.csv` and `results/history/`. The direct control (10,000 problems, 200 epochs) runs at the end of the sweep.
**Done later on 2026-11-28:** the 5-seed sweep (50 epochs, 10,000 problems), the direct control (10,000 problems, 7,800 steps: 5% accuracy, so data and not steps limits direct), and a training problems x steps grid for k1, k2 and direct (`cot_arithmetic/grid.py`, `results/grid.csv`, heatmaps in `results/plots/`). Plots from `cot_arithmetic/plots.py`. Everything is written up in `docs/RUNS.md` (regrouped by topic on 2026-11-29: Parts 1 to 4).
**Corrected:** k1 does NOT need 10,000 training problems. With 500 to 1,000+ steps it learns from 2,000 (grid). The earlier claim came from a fixed 20 epochs giving small sizes too few steps.
**Next (Sun 11/29, old plan):** write-up draft and README, parameter table from RUNS.md section 1.4, optional: run split on the grid (16 runs). Mon 11/30: finish, push, email Chaudhari.
**Idea saved for later:** do nearby numbers sit close together in the output layer? See `docs/IDEAS.md` (needs saved weights; optional).

## 2026-11-27
**Done:** `model.py` adapted (`GPT(n_in, A)`, paper size: embed 64, 2 layers, 4 heads, block_size 16, dropout 0 unverified) and commented. `train.py` rewritten: tensors from `data.py` and the tokenizer, `get_batch`, AdamW with warmup then linear decay (paper lr 2.5e-3, batch 256, 20 epochs), `test_loss`, `exact_match` (greedy generation, whole answer must match). **k1 reaches 100% exact-match on the test set** (n_train 10,000, n_test 2,000, seed 0), about 30 s on MPS.
**Workaround:** `nll_loss` segfaults on MPS with torch 2.0.0 on macOS 26, so the loss in `model.py` is computed on CPU (`logits.cpu()`). Real fix is `pip install -U torch` (not done).
**Next (Sat 11/28):** run split, k2 and direct (change `fmt` at the top of `train.py`), then 3 to 5 seeds per format and the error vs m plot, then parameter counts (body vs output layer). Sun: convergence check, write-up draft, README. Mon 11/30: finish, push, email Chaudhari.
**Decisions:** paper lr for every format, no lr check or tuning; loss on answer tokens via `ignore_index` (-100); deadline moved to Mon 11/30.
**Open:** size of D (n_train 10,000 and n_test 2,000 are placeholders); confirm dropout against the paper's Appendix A.3; `.DS_Store` untracked.

## 2026-11-26
**Done:** pushed repo to GitHub (main), restructured into `cot_arithmetic/`, `tests/`, `docs/`. `data.py`: fixed-D disjoint train/test sampler, prompt tokens, answer tokens for split, k1, k2, direct. `tokenizer.py`: per-format answer vocab at ids 0..A-1 (A = 7, 10, 100, 1999), shared 12-token prompt vocab at ids A..A+11, `encode_example` returns (x, y) with -100 on prompt targets so `F.cross_entropy` does answer-only loss. `tests/test_tokenizer.py` passes for all four formats (`python3 -m tests.test_tokenizer`).
**Broken:** `model.py` and `train.py` are the nanoGPT Shakespeare code copied verbatim; they do not run in this repo yet (globals, `input.txt`, char vocab).
**Next:** adapt `model.py` (embedding `n_in` rows, output layer `A`, embed 64, 2 layers, 4 heads, small block_size), `train.py` (batching from `data.py` and the tokenizer, AdamW lr 2.5e-3, batch 256, 10% warmup then linear decay, 20 epochs, exact-match eval by greedy generation). Then a k1 run until test exact-match is over 95%, then the lr check and the sweep of all 4 formats.
**Decisions:** reversed output; fixed D, hyperparameters and prompt tokenization; per-format answer vocab; 3-digit operands so the direct vocab stays small; separate ids for prompt and answer tokens so the output layer is exactly an m-way choice; `ignore_index` (-100) instead of a mask.
**Decided 2026-11-26:** use the paper's learning rate (2.5e-3, 10% warmup, linear decay) for every format, no tuning, so no separate lr check.
**Open:** size of D (n_train, n_test); the redundant "thinking" variant (parked); `.DS_Store` is untracked (add to `.gitignore`?).

## 2026-11-24
**Done:** read the paper, designed the experiment (see CLAUDE.md), set up the repo.
**Broken:** nothing yet.
**Next (Wed 11/25):** data generator for all 4 formats, a tokenizer per format, answer-only loss, k1 training run. Done when k1 gets over 95% exact-match on the test set.
**Decisions:** reversed output; fixed D, hyperparameters and prompt tokenization; per-format answer vocab; 3-digit operands so the direct vocab stays small.
**Open:** tune learning rate once or per format; the redundant "thinking" variant (parked).
