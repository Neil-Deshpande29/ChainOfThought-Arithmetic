# ChainOfThought-Arithmetic

Small transformers trained on 3-digit addition to test when chain of thought helps: how the number of choices per reasoning step (m) affects how much training data a model needs. Based on Nadgir, Balasubramanian and Chaudhari, "How does Chain of Thought decompose complex tasks?" (ICML 2026).

## Result in one paragraph

The same small GPT (embed 64, 2 layers, 4 heads) is trained to write the sum of two 3-digit numbers in four formats: **split** (8 steps, choices 2 then 5), **k1** (4 steps, 10 choices), **k2** (2 steps, 100 choices) and **direct** (1 step, about 2,000 choices). Accuracy means the whole answer is right on a test problem the model never saw.

| Format | Choices per step m | Accuracy, 10,000 training problems, 50 epochs, 5 seeds |
|---|---|---|
| split | 2, then 5 | 1.0000 |
| k1 | 10 | 1.0000 |
| k2 | 100 | 0.9993 |
| direct | about 2,000 | 0.0833 |

A larger m needs more training problems: with enough steps k1 learns from 2,000 problems, k2 needs about 5,000, and direct is at 18% with 20,000. For direct, training longer on the same problems only memorizes them, while more problems help. Full results and plots are in [`docs/RUNS.md`](docs/RUNS.md) and `results/plots/`.

## The experiment

- **Task:** the prompt is `037+048=` (operands padded to 3 digits, read digit by digit). The answer is the sum padded to 4 digits and written reversed (ones digit first), so 85 is `0085` reversed to `5800`.
- **Formats:** only the answer vocabulary changes. k1 writes `5 8 0 0`, k2 writes `58 00`, split writes `5-9 0 5-9 3 0-4 0 0-4 0`, direct writes the single token `85`.
- **Held fixed across formats:** the training and test problems, the model body, and the paper's settings (AdamW, learning rate 2.5e-3, batch 256, 10% warmup then linear decay).
- **Loss** is counted on the answer tokens only. **Accuracy** is measured by letting the model write the whole answer by itself (greedy decoding), and a problem counts only if every answer token is right.

## Layout

```
cot_arithmetic/
  data.py          problem sampling and the answer tokens for each format
  tokenizer.py     per-format vocabularies and id maps, encode_example
  model.py         the GPT
  train.py         training loop, accuracy check, run(seed, n_train, n_test, fmt, epochs)
  sweep.py         4 formats x 5 seeds (10,000 problems, 50 epochs) plus the direct control
  grid.py          training problems x training steps grid
  convergence.py   convergence check and parameter table
  plots.py         all the plots
tests/             tokenizer tests
docs/              RUNS.md (all results and findings), HANDOFF.md (session notes), IDEAS.md
results/           CSVs, training histories (json), plots, raw logs
```

## Setup

Python 3.11 with `torch` (tested on 2.0.0), `numpy` and `matplotlib`. All commands are run from the repo root.

The code uses the Apple GPU (MPS) when available, then CUDA, then CPU. On torch 2.0.0 with macOS 26 the `nll_loss` operation crashes on MPS, so `model.py` computes the loss on the CPU (gradients still flow back to the GPU). A newer torch should not need this.

## How to run

```bash
python3 -m tests.test_tokenizer          # tokenizer checks, prints "ok" per format

python3 -m cot_arithmetic.train          # one run: edit the call at the bottom of train.py
                                         # (default: k1, 10,000 problems, seed 0, 20 epochs, about 30 s)

python3 -m cot_arithmetic.sweep          # main sweep, about 40 min: results/sweep_main.csv, results/history/
python3 -m cot_arithmetic.grid           # grid, about 1 hour: results/grid.csv (resumes if interrupted)
python3 -m cot_arithmetic.convergence    # results/convergence.csv, results/params.csv
python3 -m cot_arithmetic.plots          # all plots into results/plots/
```

To run one setting from Python:

```python
from cot_arithmetic.train import run
result = run(seed=0, n_train=10_000, n_test=2_000, fmt="k2", epochs=50)
print(result["exact_match"], result["test_loss"])   # result also holds the training history
```

## Results files

| File | What it is |
|---|---|
| `results/sweep_main.csv` | One row per run: 4 formats x 5 seeds, plus the direct control (200 epochs) |
| `results/history/*.json` | Training loss and gradient size every 5 steps, test loss and accuracy every epoch, per run |
| `results/grid.csv` | One row per grid cell (format, training problems, step budget) |
| `results/n_train_sweep.csv` | Earlier sweep over training sizes with a fixed 20 epochs (the steps grow with the data, see `docs/RUNS.md`) |
| `results/convergence.csv`, `results/params.csv` | Convergence check and parameter counts |
| `results/plots/` | `error_vs_m`, `loss_curves`, `grad_norm`, `exact_match_vs_step`, `direct_control`, `grid_loss`, `grid_exact_match` |

Raw text logs are in `results/logs/` and are not committed (`*.log` is ignored).

## Caveats

- Each grid cell is one run. The seeds in the sweep change both the starting weights and the sampled problems.
- Dropout is 0 and has not been checked against the paper's Appendix A.3.
- The same seed does not give identical numbers on the Apple GPU (differences of about 0.005 in accuracy).
- The paper's optimal degree m* = e^(d/2) has not been estimated.
