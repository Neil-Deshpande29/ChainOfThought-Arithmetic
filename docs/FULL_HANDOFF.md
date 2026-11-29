# FULL HANDOFF: CoT-Arithmetic project

Written Sunday 2026-11-29, for moving this work into another chat or tool. Everything done so far is in here, in enough detail that someone with no memory of the conversations can continue. Other docs in the repo: `README.md` (short), `docs/RUNS.md` (results by topic), `docs/HANDOFF.md` (session-by-session log), `docs/IDEAS.md` (optional extras), `CLAUDE.md` (the project spec and rules).

---

## 0. The 60-second version

- **What:** Neil Deshpande is replicating the idea of a paper on chain of thought. A tiny GPT learns 3-digit addition, with the answer written in four different formats (split, k1, k2, direct). The formats differ in how many choices the model makes at each answer step (m). The question: how does m change how much data and training the model needs?
- **For whom:** Prof. Pratik Chaudhari. Based on Nadgir, Balasubramanian and Chaudhari, "How does Chain of Thought decompose complex tasks?" (ICML 2026).
- **Deadline:** Monday 2026-11-30 (moved from Sunday 11-29 by Neil on 11-26). Deliverable: a short write-up and the repo, emailed to Chaudhari. Hard deadline Monday; a work block is planned Monday 3:30 to 6:30 PM.
- **State:** All code is written and works. All experiments are done except one (k1 detail, running). Plots and notes are written. Repo: https://github.com/Neil-Deshpande29/ChainOfThought-Arithmetic (branch `main`, last pushed commit `d8b284f`).
- **Main findings:**
  1. At 10,000 training problems and 50 epochs, **split and k1 get every test problem right (5 of 5 seeds), k2 gets 99.93%, direct gets 8.3%.**
  2. **A bigger m needs more training problems.** k1 learns from 2,000 problems if it gets 1,000+ steps. Split is similar but needs 1,000+ steps. k2 needs about 5,000 problems and 1,000+ steps. Direct is at 18% even with 20,000 problems.
  3. **Direct fails because of data, not steps.** Same number of steps on 10,000 problems: 5% accuracy (memorized, test loss 11). On 100,000 problems: 67%.
  4. **Learning is a plateau, then a sudden drop** in loss (k1 around step 300, split around 450, k2 more gradual). The gradient does not vanish during the plateau.
  5. **A fixed number of epochs is not a fixed amount of training.** An early experiment was confounded by this, and a control exposed it (details in section 9.2).
- **m\* and d (added 2026-11-29):** Neil defined d as the intrinsic dimension of the inputs and chose d = 6 (six independent input digits), so the predicted m\* = e^(6/2) = e^3 = about 20.1. A search for the measured best m (`mstar.py`, 32 runs) is running; see 8.11.
- **Write-up constraint (Neil, 2026-11-29):** maximum 2 pages. Neil does all the data analysis and writing; the assistant only supplies the plots, tables and notes (plan in section 12).
- **What is left:** Neil writes the analysis and the write-up (his own words, 2 pages), the README is already done, then Monday finish and email. Optional: a one-hour line-by-line walkthrough of the transformer code with Neil taking notes, and a quiz on the whole pipeline.
- **Rule for the assistant (set by Neil on 2026-11-28):** Neil writes the code that is meaningful for learning (core logic, model, training loop, schedule, evaluation). The assistant writes only boilerplate and analysis infrastructure (sweeps, plots, tests, README, notes, git). The assistant gives hints, skeletons and reviews for the learning parts, even when Neil asks it to just do them. See section 1.

---

## 1. People, working agreement, how Neil likes to work

- **Neil** is a Penn student. This project is a learning project: the point is for him to understand it and be able to explain every part.
- **Learning mode** (from the repo's `CLAUDE.md`):
  - Neil writes the core code: data generator, tokenizers, model, training loop, evaluation.
  - The assistant tutors: explain the concept, ask a guiding question, give a hint, then let Neil implement. Review code Neil writes: point out bugs by location and say what is wrong conceptually, and let him fix it.
  - Boilerplate is fine for the assistant to write when asked: plotting, CLI args, config loading, CI, README formatting.
  - Keep explanations short and direct. **No em dashes.**
- **Honest accounting of who wrote what (Neil asked for honesty on 2026-11-28):**
  - Neil wrote: the tokenizer (answer vocab lists, the `Tokenizer` class, id maps, `itos`, encode and decode methods, `encode_example` with the `-100` idea), most of the data-to-tensor lines in `train.py`, the structure of the `run` function, and `exact_match` (he filled in the last blanks of a skeleton). He also worked out the four answer formats by hand. His old nanoGPT code (from `~/Penn/Projects/NanoGPT/v2.py`, in the style of Karpathy's tutorial) is the base of `model.py` and `train.py`.
  - The assistant wrote, at Neil's request: `data.py`, the small edits to `model.py` (imports, `n_in` and `A` arguments, device, loss on CPU, rename to `GPT`, constants), the hyperparameter block, `get_batch`, the learning rate schedule and training loop, and the fixes to `run`.
  - The assistant wrote on its own (allowed: infrastructure): `sweep.py`, `grid.py`, `detail.py`, `plots.py`, `convergence.py`, the tests, the README and notes, the folder layout, git commits.
  - Neil's ideas that shaped the project: separating data from epochs, per-format heatmaps, gradient-size graphs, the k1 accuracy-vs-data plot with one line per step budget, the question of whether neighboring numbers sit close together in the output layer, and the request to group the notes by topic.
  - Neil's decision (2026-11-28): from now on, make him write anything meaningful to the learning, even if he asks the assistant to do it or sounds tired. He will sit down, go through everything, and explain it back, and the assistant should quiz him. He said not to redo things "for the sake of it".
- **Explanation style Neil wants:** plain words, standard terms used consistently (he complained about buzzwords), concrete examples with numbers, each question answered directly. He asks "what is X" for terms; answer simply. He likes tables. He sometimes says he feels lost: slow down and tie back to a concrete example.
- **Planning preferences** (from his global notes): sleeps about 12:30 to 1 AM so evening blocks can run to about 11:30 PM; keep about 20% of each day unplanned; show a plan first and write to the calendar only after he says approve; calendar blocks are tagged "Planned by Claude" (project blocks are titled "Project" with details in the description). Neil said on 2026-11-28 to ignore non-project items that are not yet due (for example the Writing seminar Letter of Reflection, which he cannot draft until he gets feedback).
- **Date context:** today is Sunday 2026-11-29. Thanksgiving break week.

---

## 2. The research question and the paper

- **Chain of thought (CoT)** means the model writes intermediate steps before the final answer. The paper studies how CoT breaks a hard task into easier steps.
- In the paper's framing, a task has a total difficulty. If the answer is produced in n steps with m choices per step, then roughly m^n has to cover the answer space. More steps means fewer choices per step (smaller m), but more steps to get right.
- The paper predicts an **optimal degree m\* = e^(d/2)**, where d is a quantity measuring the task's difficulty. The lowest-error format brackets m\*.
- The project goal: train one small GPT per answer format on 3-digit addition, compare test error, and see how m affects the data and training needed. Stretch (not done): estimate d from error vs training size and check whether e^(d/2) lands near the best measured m.
- **Scope (cut on 2026-11-20 to what Chaudhari asked):** small transformer on arithmetic, direct vs chain-of-thought comparison, short write-up. No extra MLOps or ablations. Subtraction and multiplication are for later (the data generator takes an `op` argument, only `+` is implemented).
- **Paper settings used (Appendix A.3):** GPT-2 style, embedding size 64, 2 layers, 4 heads; AdamW, learning rate 2.5e-3, batch 256, 10% warmup then linear decay, 20 epochs. Parameters of body and output layer reported separately. (Dropout is not given in `CLAUDE.md` and is set to 0; this is unverified against the paper.)

---

## 3. Experiment design

### 3.1 The task and data
- **Problems:** `a + b` with a and b in 0 to 999. The full space is 1,000,000 ordered pairs.
- **Prompt** (identical in every format), tokenized digit by digit: operands padded to 3 digits, then `+` and `=`. Example: 37 + 48 becomes `0 3 7 + 0 4 8 =` (8 tokens).
- **Answer:** the sum padded to 4 digits and **written reversed (ones digit first)**. 85 becomes `0085`, reversed `5800`. Reversal helps because addition is computed from the ones place upward and carries move left, so each digit depends only on digits and carries already seen.
- **Sampling (fixed D):** `sample_problems(n_train, n_test, seed)` draws `n_train + n_test` distinct indices from `range(10**6)` without replacement (`random.Random(seed).sample`), turns each index into `(a, b)` with `// 1000` and `% 1000`, and uses the first `n_train` as training problems and the rest as test problems. They never overlap and never repeat. The same seed gives the same sets for every format. Note: because it is one draw, the test set changes when `n_train` changes (it is the same for every format at a given `n_train` and seed).
- **Test set size:** 2,000 problems in every experiment.

### 3.2 The four formats (only the answer vocabulary differs)
Example 37 + 48 = 85. Reversed padded sum `5800`.

| Format | Answer tokens | Steps | Choices per step m | Answer vocab size A |
|---|---|---|---|---|
| k1 | `5 8 0 0` (one digit per step) | 4 | 10 | 10 |
| k2 | `58 00` (two-digit chunks) | 2 | 100 | 100 |
| split | `5-9 0 5-9 3 0-4 0 0-4 0` (for each digit: first the half "0-4" or "5-9", then the offset 0 to 4 inside the half) | 8 | 2, then 5 | 7 (`0-4`, `5-9`, `0`,`1`,`2`,`3`,`4`) |
| direct | `85` (the whole sum as one token, no padding or reversal) | 1 | about 2,000 | 1,999 (sums 0 to 1998) |

- Operands are 3 digits so the padded answer is 4 digits, which splits evenly into 2 chunks for k2 and keeps direct's vocabulary at about 2,000. (With 2-digit operands a 3-digit answer would not split evenly; with 4-digit operands direct would need about 20,000 tokens.)
- Digit 8 in split: half token `5-9`, then offset `3` (8 minus 5). The second token is `d % 5`, so it has exactly 5 choices. Without that, the second step would be a 10-way choice and the design (m = 2 then 5) would break.
- The prompt is tokenized digit by digit in every format so the task difficulty d is fixed. Only the answer vocabulary changes, so each step really is an m-way choice.

### 3.3 Held fixed and varied
- Fixed across formats: the training and test problems (for a given seed and size), the model body, the hyperparameters, the loss definition.
- Varied: only the answer format (and so the output layer size A and the input embedding rows).
- **Loss on answer tokens only.** Prompt positions do not count.
- **Metric: accuracy** (called `exact_match` in code): the model gets only the 8 prompt tokens and writes the answer by itself, greedily (always the highest-scoring token), and a problem counts only if every answer token matches. **Error** = 1 minus accuracy. This is stricter than the loss, which is a per-token average.

---

## 4. Environment, repo, git

- **Machine:** Apple M1 Pro, macOS 26.5.2 (Darwin 25.5.0), Python 3.11.4, torch 2.0.0, numpy 1.23.5, matplotlib 3.7.2. MPS (Apple GPU) is available, CUDA is not. `device` is chosen as CUDA, then MPS, then CPU.
- **Known bug and workaround:** on torch 2.0.0 with macOS 26, `nll_loss` (inside `F.cross_entropy`) segfaults on MPS (exit code 138 or 139). Everything else works on MPS. Workaround in `model.py`: `loss = F.cross_entropy(logits.cpu(), targets.cpu())`. Gradients still flow back to the GPU, and the numbers match CPU runs exactly. The proper fix is a newer torch (`pip install -U torch`); not done because it changes the environment.
- **Speed:** for this tiny model the GPU is slower than the CPU (about 2.5 s vs 1.1 s per 30 steps), because transfers dominate. It does not matter: 780 steps takes about 30 seconds either way. The default stays MPS.
- **GPU noise:** the same seed does not give identical numbers on MPS. Rerunning the same setting moved accuracy by up to about 0.005. Differences smaller than that are noise.
- **Repo:** https://github.com/Neil-Deshpande29/ChainOfThought-Arithmetic, local path `~/Penn/CoT-Arithmetic`, branch `main`. Last pushed commit: `d8b284f` ("Regroup RUNS.md by topic, add split to the grid and a k1 accuracy-vs-data plot"). Commit history (newest first): `d8b284f`, `ac39288` (README, convergence, params), `43e9e39` (sweep, grid, plots, run notes), `7af5cbc` (adapt GPT and training loop; k1 100%), `f9fccfc`, `8af9c19`, `554cedb` (tokenizer, tests, package layout), `68a5299` (data generator), earlier skeleton commits.
- **Not in git:** `results/logs/*.log` (the `*.log` pattern is ignored by `.gitignore`; the CSVs hold the same numbers), `.DS_Store`, and `results/k1_detail.csv` plus the regenerated `k1_accuracy_vs_data.png` while the detail run is still going (commit them when it finishes).
- **Where the code came from:** `model.py` and `train.py` started as verbatim copies of Neil's nanoGPT code from `~/Penn/Projects/NanoGPT/v2.py` (character-level Shakespeare model, class `BigramLanguageModel`). The class was renamed `GPT` (it is not a bigram model). A typo `droupout` (for dropout) in the attribute names is consistent and harmless.

### Repo layout
```
CLAUDE.md                  project spec and rules (loaded by Claude Code from the repo root)
README.md                  short overview, result, how to run
cot_arithmetic/
  __init__.py
  data.py                  sample_problems, prompt_tokens, answer_tokens, make_example
  tokenizer.py             answer_vocab, Tokenizer (id maps, encode/decode, encode_example)
  model.py                 GPT (Head, MultiHeadAttention, FeedForward, Block, GPT)
  train.py                 helpers + run(seed, n_train, n_test, fmt, epochs)
  sweep.py                 4 formats x 5 seeds (10,000 problems, 50 epochs) + direct control
  grid.py                  training problems x steps grid, all four formats
  detail.py                k1 over more sizes and step budgets, 3 seeds (finished)
  mstar.py                 all four formats at 500/1,000/2,000/5,000 problems, 3,000 steps, 2 seeds (finished): the m* search
  intrinsic_dim.py         twonn() stub for Neil to write (optional): intrinsic dimension estimator
  id_check.py              tests twonn() on toy data with known dimension and on our inputs
  convergence.py           convergence check and parameter table
  plots.py                 all plots
tests/__init__.py, tests/test_tokenizer.py
docs/
  FULL_HANDOFF.md          this file
  HANDOFF.md               session-by-session log
  RUNS.md                  all results grouped by topic (Parts 1 to 4)
  IDEAS.md                 optional extra analyses
results/
  sweep_main.csv, grid.csv, k1_detail.csv (in progress), n_train_sweep.csv,
  convergence.csv, params.csv
  history/*.json           training curves per run
  plots/*.png
  logs/*.log               raw logs (not in git)
```

### Commands (from the repo root)
```
python3 -m tests.test_tokenizer          # tokenizer checks, prints ok per format
python3 -m cot_arithmetic.train          # one k1 run, about 30 s (edit the call at the bottom of train.py)
python3 -m cot_arithmetic.sweep          # main sweep, about 40 min
python3 -m cot_arithmetic.grid           # grid, about 1 hour, resumes if interrupted
python3 -m cot_arithmetic.detail         # k1 detail, resumes if interrupted
python3 -m cot_arithmetic.mstar          # m* search, 32 runs, resumes if interrupted (results/mstar_runs.csv)
python3 -m cot_arithmetic.id_check       # checks Neil's twonn() on toy data (needs twonn written)
python3 -m cot_arithmetic.convergence    # convergence and parameter tables
python3 -m cot_arithmetic.plots          # redraw all plots into results/plots/
```
Notes: `tests/` needs its `__init__.py` because a different `tests` package is installed in this Python's site-packages and shadowed ours. In zsh, unquoted `*.py` patterns in `grep --include` fail; quote them.

---

## 5. Code, file by file

### 5.1 `data.py`
- `FORMATS = ("split", "k1", "k2", "direct")`.
- `sample_problems(n_train, n_test, op="+", seed=0)` returns `(train_pairs, test_pairs)`, lists of `(a, b)`. Raises `NotImplementedError` for any op other than `+`.
- `answer(a, b, op)` returns the sum.
- `prompt_tokens(a, b, op)` returns the 8 string tokens, for example `['0','3','7','+','0','4','8','=']`.
- `answer_tokens(a, b, fmt, op)`: `s = f"{total:04d}"[::-1]` (pad to 4 digits, then reverse). k1: `list(s)`. k2: `[s[0:2], s[2:4]]`. split: for each character, `"0-4" if d < 5 else "5-9"` then `str(d % 5)`. direct: `[str(total)]`.
- `make_example(a, b, fmt, op)` returns `(prompt_tokens, answer_tokens)` as lists of strings.
- Order of padding and reversal matters: pad first, then reverse. For a sum of 1: pad gives `0001`, reverse gives `1000` (ones digit first). Reversing first gives `1` then padding gives `0001` (wrong).

### 5.2 `tokenizer.py` (written by Neil)
- `answer_vocab(fmt)`: k1 `["0".."9"]`; k2 `["00".."99"]`; split `["0-4","5-9","0","1","2","3","4"]`; direct `["0".."1998"]`.
- `Tokenizer(fmt)`:
  - `prompt_vocab` = digits `0` to `9` plus `+` and `=` (12 tokens), the same for every format.
  - `A = len(answer_vocab)`; `n_in = A + 12`.
  - **Id layout:** answer tokens get ids `0` to `A-1`; prompt tokens get ids `A` to `A+11`. Two separate dicts: `answer_stoi` and `prompt_stoi` (needed because the string `"5"` appears in both vocabularies, and a single dict would overwrite). `itos` merges the two inverse maps (ids never collide).
  - Why this layout: the output layer has `A` scores and the loss targets must be in `0..A-1`. With answers first, the answer ids are directly valid targets and valid inputs. The input embedding needs a row for every id the model reads (`n_in`); the output layer only needs the answer tokens (`A`), so each step is exactly an m-way choice and the model can never output `+` or `=`.
  - Separate ids for prompt and answer tokens (not shared) so that all four formats are treated the same way (k1 would share 10 tokens, split 5, k2 none, direct 10 of 1,999 if shared).
  - Methods: `encode_prompt(tokens)`, `encode_answer(tokens)`, `decode_prompt(ids)`, `decode_answer(ids)`, `encode_example(prompt_tokens, answer_tokens)`.
  - `encode_example` returns `(x, y)` lists: `encoded = prompt_ids + answer_ids`; `x = encoded[:-1]`; `y = [-100] * (len(prompt_tokens) - 1) + answer_ids`. So `y[t]` is the next token after `x[t]`, with `-100` ("ignore") at positions whose next token is a prompt token.
- `FORMATS` is defined again locally in `tokenizer.py` (a duplicate of the one in `data.py`).

### 5.3 `model.py`
Constants at the top (fixed for all formats): `n_embd = 64`, `n_layer = 2`, `n_head = 4`, `block_size = 16`, `dropout = 0.0`. The file is commented line by line with shape annotations.

- `Head(head_size)`: `key`, `query`, `value` linear layers from 64 to `head_size` (16), no bias; a lower-triangular `tril` buffer of shape `(16, 16)`. Forward: scores `q @ k^T * C**-0.5` (here C is 64, the embedding size; the usual scaling is by `head_size`, harmless), masked so future positions get `-inf`, softmax, dropout, then `wei @ v`.
- `MultiHeadAttention(num_heads, head_size)`: 4 heads in a `ModuleList`, outputs concatenated (4 x 16 = 64), then `proj` (64 to 64) and dropout.
- `FeedForward(n_embd)`: Linear 64 to 256, ReLU, Linear 256 to 64, dropout. Works on each position independently.
- `Block(n_embd, n_head)`: `x = x + sa(ln1(x))`, then `x = x + ffwd(ln2(x))`. Layer norms before each sub-layer, residual connections.
- `GPT(n_in, A)`: `token_embedding_table = Embedding(n_in, 64)`; `position_embedding_table = Embedding(16, 64)`; `blocks` = 2 Blocks; `ln_f` = LayerNorm; `lm_head = Linear(64, A)`.
  - `forward(idx, targets=None)`: `idx` is `(B, T)` ids. `tok_emb` `(B,T,C)` + `pos_emb` `(T,C)` (device taken from `idx.device`) gives `(B,T,C)`; blocks; `ln_f`; `lm_head` gives logits `(B,T,A)`. With targets: logits flattened to `(B*T, A)`, targets to `(B*T)`, and `F.cross_entropy(logits.cpu(), targets.cpu())`. Targets equal to `-100` are skipped by default (`ignore_index=-100`), and the loss averages over the remaining positions. Returns `(logits, loss)`; note that `logits` is returned flattened when targets are given.
  - `generate(idx, max_new_tokens)`: samples with `torch.multinomial`; it is left over from the nanoGPT code and is **not** used for evaluation (evaluation uses greedy argmax in `train.py`).

### 5.4 `train.py`
Module-level settings that never change between runs: `batch_size = 256`, `learning_rate = 2.5e-3`, `epochs = 20` (default), `warmup_frac = 0.1`, `log_every = 5`, `device`.

- `build_tensors(pairs, tok, fmt)`: for each `(a, b)`, `tok.encode_example(*make_example(a, b, fmt))`; then `zip(*examples)` splits into all the `x`s and all the `y`s; `torch.tensor(...)` makes two `(N, T)` int64 tensors. T is fixed within a format.
- `get_batch(X, Y)`: `idx = torch.randperm(N)[:256]`, returns `X[idx], Y[idx]` on the device. Unique rows within a batch, but across batches a problem can repeat before others appear (so "epoch" is approximate).
- `get_lr(step, warmup_steps, total_steps)`: if `step < warmup_steps`, `lr = learning_rate * (step + 1) / warmup_steps`; else `progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)` and `lr = learning_rate * (1 - progress)`. So it ramps up linearly to 2.5e-3 over the first 10% of steps, then falls linearly to 0 at the last step.
- `test_loss(model, X, Y)`: eval mode, whole test set in one pass (teacher-forced), returns the loss.
- `exact_match(model, x, y)` (written by Neil): `seq = x[:, :8]` (the prompts); `true = y[:, 7:]` (the correct answer ids; the first 7 columns of `y` are `-100`); `n_ans = true.shape[1]`; repeat `n_ans` times: run the model on `seq`, take the scores at the last position, `argmax`, append as a new column (`torch.cat((seq, next_id[:, None]), dim=1)`); then `pred = seq[:, 8:]`, correct only if `(pred == true).all(dim=1)`; return the mean. The generated ids are answer ids (`0..A-1`), which are also valid input ids because answer ids come first in the id layout and the embedding covers them.
- `run(seed, n_train, n_test, fmt, epochs=epochs)`:
  1. `torch.manual_seed(seed)` (starting weights and batch order).
  2. `sample_problems(n_train, n_test, seed=seed)` (so a seed also changes which problems are sampled), build the `Tokenizer`, and the four tensors.
  3. `GPT(tok.n_in, tok.A).to(device)`; `steps_per_epoch = n_train // batch_size`; `total_steps = epochs * steps_per_epoch`; `warmup_steps = int(warmup_frac * total_steps)`; AdamW at `learning_rate`.
  4. Loop over steps: set the learning rate, get a batch, forward, `zero_grad`, `backward`; every 5 steps record the gradient norm (`clip_grad_norm_(..., inf)` measures it without clipping); `optimizer.step()`; once per epoch (and at the last step) record test loss and accuracy and print a line.
  5. Returns a dict: `fmt`, `seed`, `n_train`, `n_test`, `steps`, `train_loss` (the **last mini-batch** loss, so noisy), `test_loss` (final, whole test set), `exact_match` (final accuracy), `history` (every 5 steps: `step`, `lr`, `train_loss`, `grad_norm`) and `evals` (once per epoch: `step`, `test_loss`, `exact_match`).
- `if __name__ == "__main__":` runs `run(seed=0, n_train=10_000, n_test=2_000, fmt="k1")` and prints the accuracy. Importing the module does not train.

**Change on 2026-11-29 (logging only, training unchanged):** `run()` now evaluates once per epoch but at most about 50 times per run (`eval_every = max(steps_per_epoch, total_steps // 50)`), because at 500 training problems an epoch is a single step and it would have evaluated 3,000 times. For sizes of 10,000 problems and more the behavior is the same as before. The k1 detail run (started earlier) uses the older code.

### 5.5 `sweep.py`, `grid.py`, `detail.py` (infrastructure)
- `sweep.py`: for seeds 0 to 4 (outer loop) and formats k1, split, k2, direct: `run(seed, 10_000, 2_000, fmt, epochs=50)`. Appends one row per run to `results/sweep_main.csv` (columns `fmt, seed, n_train, n_test, epochs, steps, train_loss, test_loss, exact_match, test_error, seconds`) and writes `results/history/{fmt}_n10000_e50_seed{seed}.json`. At the end runs the **direct control**: seed 0, 10,000 problems, `epochs=200` (7,800 steps), saved with the tag `_control` (`direct_n10000_e200_seed0_control.json`, row with `epochs=200` in the CSV).
- `grid.py`: formats split, k1, k2, direct; sizes 2,000, 5,000, 10,000, 20,000; step budgets 500, 1,000, 2,000, 4,000; seed 0. `epochs = max(1, round(budget / (n // 256)))`, so the real step count is close to the budget (recorded in the `steps` column). One row per cell in `results/grid.csv` (`fmt, n_train, budget_steps, epochs, steps, train_loss, test_loss, exact_match, seconds`). Resumes by skipping cells already in the CSV.
- `detail.py`: k1 only; sizes 2,000, 3,500, 5,000, 10,000, 20,000; budgets 500, 1,000, 2,000, 4,000; seeds 0, 1, 2; writes `results/k1_detail.csv` (adds a `seed` column). 60 runs. Resumes.

- `mstar.py`: formats split, k1, k2, direct; training sizes 500, 1,000, 2,000, 5,000; fixed 3,000 steps for every run (epochs = round(3000 / (n // 256))); seeds 0 and 1; test set 2,000; 32 runs in `results/mstar_runs.csv` (`fmt, m, n_train, seed, epochs, steps, train_loss, test_loss, exact_match, test_error, seconds`). It records the effective m per format: split sqrt(10) = 3.162 (its 8 steps of 2 and 5 multiply to the same 10,000 answers as k1's 4 steps of 10), k1 10, k2 100, direct 1,999. Predicted m\* = e^(6/2) = 20.09. Resumes by skipping rows already in the CSV.
- `intrinsic_dim.py` and `id_check.py`: scaffolding for Neil to learn intrinsic dimension (see 8.11). `twonn(points)` is a stub for him to write; `id_check.py` makes toy data (line, circle, plane, cube, noisy plane embedded in 10 dimensions and rotated) with known dimension and runs his function, then runs it on the real inputs in two representations.

### 5.6 `convergence.py`
Compares each sweep run at 80% of training with the end (train loss, test loss, accuracy) and writes `results/convergence.csv`; computes parameter counts (token embedding, output layer, body = everything else, total) and writes `results/params.csv`.

### 5.7 `plots.py`
Design choices: first four slots of a colorblind-checked categorical palette in fixed order by m: **split `#2a78d6` (blue), k1 `#eb6834` (orange), k2 `#1baf7a` (aqua), direct `#eda100` (yellow)**, each format keeps its color in every chart. Aqua and yellow have low contrast on a light surface, so there are legends or direct labels, marker shapes as a second cue, and the CSVs as the table version. Surface `#fcfcfb`, text `#0b0b0b` / `#52514e`, recessive grid, thin lines. Sequential single-hue blue ramp for the heatmaps and the k1 step-budget lines. Functions: `plot_error_vs_m`, `plot_curves` (loss and gradient), `plot_exact_match`, `plot_direct_control`, `plot_grid` (two heatmaps, four panels), `plot_k1_lines`.

### 5.8 `tests/test_tokenizer.py`
For each format checks: sizes (`A` is 7, 10, 100, 1999; `n_in` and `len(itos)` equal `A + 12`), the id layout (answers `0..A-1`, prompts `A..A+11`, `itos` inverts both), and 504 random plus edge-case problems (0+0, 0+1, 999+999, 37+48) for round trips and id ranges. Run with `python3 -m tests.test_tokenizer`; prints `ok` per format.

---

## 6. How data flows (worked example, k1)

Problem 37 + 48 = 85.
1. `make_example(37, 48, "k1")` gives prompt `0 3 7 + 0 4 8 =` and answer `5 8 0 0`.
2. Ids (k1: answers 0 to 9, prompt tokens from 10): prompt `10 13 17 20 10 14 18 21` (digit d becomes 10 + d; `+` is 20; `=` is 21), answer `5 8 0 0`.
3. Full sequence has 12 tokens. `x` = first 11: `10 13 17 20 10 14 18 21 5 8 0`. `y` = `-100 x7, 5, 8, 0, 0`. `y[t]` is the token that follows `x[t]`. The first answer target is at index 7 (the `=`).
4. A batch of B problems gives `x` with shape `(B, T)`, T = 11. Through the model: embeddings `(B,T,64)`, blocks `(B,T,64)`, final layer norm, `lm_head` gives `(B,T,10)`; flattened to `(B*T, 10)` and compared to `y` flattened. Only the 4 answer positions per problem count.
5. **T per format** (length of `x`): split 15 (prompt 8 + answer 8, minus 1), k1 11, k2 9, direct 8. Full sequence lengths 16, 12, 10, 9. `block_size = 16` is the longest.
6. **The last answer token never appears in `x`**: an input token is read to predict the token after it, and nothing follows the last one. It only appears in `y`. So k1 shows the model 3 of its 4 answer tokens as inputs.
7. At test time the model gets only the 8 prompt tokens and generates the answer one token at a time, feeding each generated token back in (this is what "autoregressive" means).
8. Starting loss is about ln(A) (random guessing): split 1.95, k1 2.30, k2 4.61, direct 7.60.

---

## 7. Concepts, as explained to Neil (keep terms consistent)

- **B, T, C, A:** B = batch (problems per step, 256); T = tokens per sequence (see above); C = numbers in each token's vector (`n_embd` = 64); A = answer vocabulary size (7, 10, 100, 1999). `head_size` = 16 (64 / 4 heads), not related to batch.
- **N vs B:** N = all training problems (`n_train`); B = one batch (256).
- **Logits / scores:** raw numbers, one per candidate answer token, before softmax. The highest score is the highest probability, so greedy decoding can use `argmax` without softmax.
- **Which positions the model predicts:** every position predicts the next token, in one pass. For the prompt `0 3 7 + 0 4 8 =` the position of `=` predicts the first answer token; the earlier positions predict prompt tokens (ignored). For generation we only use the last position's scores.
- **Causal mask (`tril`)**: stops a position from seeing later tokens, otherwise it could read the answer it is supposed to predict.
- **Attention:** each position makes a query, key and value; scores are query-key matches; each position takes a weighted mix of earlier positions' values. 4 heads each use 16 numbers; each head's key, query and value layers read all 64 numbers and compress to 16.
- **Residual connection:** `x = x + sublayer(x)`, so the original information is kept and gradients flow easily. **Layer norm** rescales each token's 64 numbers to a steady range.
- **Position embedding:** attention has no sense of order, so each position gets its own learned vector, added to the token vector.
- **Token embedding vs output layer:** the embedding is a table with one row per input id (`n_in` rows) that the model reads. `lm_head` has one output per answer token (`A`). In direct the answer ids are never input, so their embedding rows are never trained.
- **Loss, `-100`, cross entropy:** cross entropy is small when the correct token gets a high score. Targets equal to `-100` are skipped and the loss is the average over the answer positions only. The `-100` also keeps invalid (prompt) ids out of the loss.
- **Step, epoch, data:** step = one update on a batch; epoch = one pass through all training problems; epochs = steps x 256 / n_train. You can have more problems than steps (20,000 problems, 500 steps = 6.4 epochs) or more steps than problems (2,000 problems, 4,000 steps = about 512 epochs). Steps are how much practice; training problems are how much variety.
- **Seed:** the starting number of the random choices (starting weights, batch order, sampled problems). Same seed means the same sequence of "random" choices (up to GPU noise). Several seeds show how much a result depends on luck.
- **Memorizing:** low training loss and high test loss; the model learned its training problems but not the rule.
- **Plateau then drop:** the loss barely moves for a while (the model has learned the easy parts), then suddenly falls (the carries are learned).
- **Gradient norm:** the overall size of the adjustment signal at a step.
- **Why direct needs more data (Neil's own statement, refined):** direct gets 1 training target per problem (k1 gets 4, split 8, k2 2), and its 1,999 answers are separate tokens with no shared structure (86 is not close to 85 as far as the model is told). k1, k2 and split each reuse one small rule at every position, so every problem teaches that rule several times and it generalizes.
- **Learning rate schedule effect:** the learning rate falls to 0 at the last step. If the sudden drop has not happened by then, the run ends mid-drop. This is why short runs (380 steps) fail and 500-step runs are unreliable.

---

## 8. Results (all numbers)

Setup for all: 3-digit addition, test set 2,000 problems, learning rate 2.5e-3, batch 256, seed 0 unless stated. Accuracy and error as defined in 3.3.

### 8.1 Main comparison: 10,000 problems, 50 epochs (1,950 steps), 5 seeds (`results/sweep_main.csv`)

| Format | Mean accuracy | Lowest seed | Highest seed | Mean error | Final train loss | Final test loss |
|---|---|---|---|---|---|---|
| split | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0001 | 0.0002 |
| k1 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0002 | 0.0002 |
| k2 | 0.9993 | 0.9975 | 1.0000 | 0.0007 | 0.0062 | 0.0081 |
| direct | 0.0833 | 0.0270 | 0.2530 | 0.9167 | 0.3177 | 6.6725 |

Per-seed accuracy (seeds 0 to 4): split 1, 1, 1, 1, 1. k1 1, 1, 1, 1, 1. k2 1.0000, 0.9995, 0.9975, 1.0000, 0.9995. direct 0.049, 0.027, 0.053, 0.035, 0.253. Each run took about 75 s (split 79 s, k1 75 to 83 s, k2 73 to 77 s, direct about 90 s). k1 and split are tied at zero error, so they cannot be ranked at this size.

### 8.2 First runs: 10,000 problems, 20 epochs (780 steps), 1 seed

| Format | Accuracy (first run) | Accuracy (rerun, same seed) | Final train / test loss (first run) | Time |
|---|---|---|---|---|
| k1 | 1.0000 | 1.0000 | 0.0026 / 0.0033 | about 31 s |
| split | 0.9995 | 1.0000 | 0.0034 / 0.0034 | about 35 s |
| k2 | 0.9865 | 0.9815 | 0.1499 / 0.1660 | about 31 s |
| direct | 0.0195 | 0.0185 | 3.7883 / 5.5339 | about 37 s |

The rerun differs with the same seed because of GPU noise. k2's train loss was still 0.15 at the end, which motivated 50 epochs. Direct's train and test loss gap widened from epoch 5 on.

### 8.3 Convergence check (`results/convergence.csv`), mean over the 5 seeds of 8.1

| Format | Train loss 80% / end | Test loss 80% / end | Accuracy 80% / end |
|---|---|---|---|
| split | 0.0002 / 0.0002 | 0.0002 / 0.0002 | 1.0000 / 1.0000 |
| k1 | 0.0002 / 0.0002 | 0.0002 / 0.0002 | 1.0000 / 1.0000 |
| k2 | 0.0085 / 0.0062 | 0.0108 / 0.0081 | 0.9992 / 0.9993 |
| direct | 0.4449 / 0.3109 | 6.4851 / 6.6725 | 0.0815 / 0.0833 |

Accuracy had stopped changing in every format. k2's loss is still easing slightly; direct is memorizing (train loss falling, test loss rising).

### 8.4 Model size (`results/params.csv`)
The body (attention blocks, final layer norm, position embedding) is 100,736 parameters in every format.

| Format | A | Input rows (n_in) | Token embedding | Output layer | Body | Total |
|---|---|---|---|---|---|---|
| split | 7 | 19 | 1,216 | 455 | 100,736 | 102,407 |
| k1 | 10 | 22 | 1,408 | 650 | 100,736 | 102,794 |
| k2 | 100 | 112 | 7,168 | 6,500 | 100,736 | 114,404 |
| direct | 1999 | 2011 | 128,704 | 129,935 | 100,736 | 359,375 |

(Token embedding = `n_in` x 64; output layer = 64 x A + A.) Training targets per problem: split 8, k1 4, k2 2, direct 1. In 10,000 problems: 80,000, 40,000, 20,000, 10,000 targets, i.e. about 11,400, 4,000, 200 and **about 5 per possible answer** for split, k1, k2 and direct.

### 8.5 Fixed 20 epochs, more problems (`results/n_train_sweep.csv`): confounded, kept for the record
Steps = 20 x (n_train // 256). Entries are accuracy / final train loss / final test loss.

| Format | 2,000 (140 steps) | 5,000 (380) | 10,000 (780) | 20,000 (1,560) | 50,000 (3,900) | 100,000 (7,800) |
|---|---|---|---|---|---|---|
| k1 | 0.0005 / 1.680 / 1.743 | 0.0685 / 0.768 / 0.797 | 1.0000 / 0.0027 / 0.0033 | 1.0000 / 0.0004 / 0.0005 | 1.0000 / 0.0001 / 0.0001 | 1.0000 / 0.0000 / 0.0000 |
| split | 0.0015 / 0.865 / 0.870 | 0.0065 / 0.681 / 0.693 | 1.0000 / 0.0031 / 0.0033 | 1.0000 / 0.0002 / 0.0002 | 1.0000 / 0.0000 / 0.0000 | 1.0000 / 0.0000 / 0.0000 |
| k2 | 0.0130 / 2.807 / 3.005 | 0.2610 / 1.107 / 1.263 | 0.9815 / 0.154 / 0.174 | 1.0000 / 0.0056 / 0.0064 | 1.0000 / 0.0005 / 0.0005 | 1.0000 / 0.0001 / 0.0001 |
| direct | 0.0045 / 5.373 / 7.950 | 0.0115 / 4.149 / 6.809 | 0.0185 / 3.787 / 5.532 | 0.0865 / 2.558 / 3.473 | 0.2015 / 2.168 / 2.447 | 0.6675 / 1.047 / 1.161 |

Run times (s): k1 8, 15, 29, 56, 140, 280; direct 8, 18, 35, 68, 190, 364. In this table more problems also means more steps, so the data and the steps cannot be separated. The conclusion "k1 needs 10,000 problems" drawn from it was **wrong** (8.6, 8.7 show why).

### 8.6 Control: k1, 5,000 problems, same steps as the 10,000 run

| Training problems | Epochs | Steps | Accuracy | Final train / test loss |
|---|---|---|---|---|
| 5,000 | 20 | 380 | 0.0685 | 0.7680 / 0.7973 |
| 5,000 | 40 | 760 | 0.9990 | 0.0025 / 0.0041 |
| 10,000 | 20 | 780 | 1.0000 | 0.0027 / 0.0033 |

The 5,000-problem failure was too few steps. The 380-step run ended in the middle of the loss drop because the learning rate had decayed to 0 just as it began (the 10,000-problem run's loss was 1.27 at step 195 and 0.05 at step 390; the 5,000 run's loss was still 0.77 at step 380).

### 8.7 Grid: training problems x training steps (`results/grid.csv`, one run per cell, seed 0)
Columns are training problems, rows are step budgets. 

**split, test accuracy**

| split | 2,000 problems | 5,000 problems | 10,000 problems | 20,000 problems |
|---|---|---|---|---|
| ~500 steps | 0.432 | 0.027 | 0.005 | 0.007 |
| ~1,000 steps | 0.993 | 0.999 | 1.000 | 1.000 |
| ~2,000 steps | 0.993 | 0.999 | 1.000 | 1.000 |
| ~4,000 steps | 0.999 | 1.000 | 1.000 | 1.000 |

**k1, test accuracy**

| k1 | 2,000 problems | 5,000 problems | 10,000 problems | 20,000 problems |
|---|---|---|---|---|
| ~500 steps | 0.996 | 0.725 | 0.988 | 0.596 |
| ~1,000 steps | 0.968 | 1.000 | 1.000 | 1.000 |
| ~2,000 steps | 0.999 | 1.000 | 1.000 | 1.000 |
| ~4,000 steps | 0.951 | 1.000 | 1.000 | 1.000 |

**k2, test accuracy**

| k2 | 2,000 problems | 5,000 problems | 10,000 problems | 20,000 problems |
|---|---|---|---|---|
| ~500 steps | 0.404 | 0.372 | 0.438 | 0.405 |
| ~1,000 steps | 0.535 | 0.989 | 1.000 | 1.000 |
| ~2,000 steps | 0.622 | 0.998 | 1.000 | 1.000 |
| ~4,000 steps | 0.599 | 1.000 | 1.000 | 1.000 |

**direct, test accuracy**

| direct | 2,000 problems | 5,000 problems | 10,000 problems | 20,000 problems |
|---|---|---|---|---|
| ~500 steps | 0.010 | 0.013 | 0.017 | 0.017 |
| ~1,000 steps | 0.009 | 0.019 | 0.034 | 0.028 |
| ~2,000 steps | 0.011 | 0.009 | 0.062 | 0.117 |
| ~4,000 steps | 0.007 | 0.013 | 0.045 | 0.184 |

**split, final test loss**

| split | 2,000 problems | 5,000 problems | 10,000 problems | 20,000 problems |
|---|---|---|---|---|
| ~500 steps | 0.2382 | 0.5515 | 0.6045 | 0.6058 |
| ~1,000 steps | 0.0036 | 0.0012 | 8.4e-04 | 0.0012 |
| ~2,000 steps | 0.0053 | 3.0e-04 | 1.5e-04 | 1.4e-04 |
| ~4,000 steps | 3.6e-04 | 5.2e-05 | 4.2e-05 | 5.4e-05 |

**k1, final test loss**

| k1 | 2,000 problems | 5,000 problems | 10,000 problems | 20,000 problems |
|---|---|---|---|---|
| ~500 steps | 0.0061 | 0.1983 | 0.0504 | 0.3083 |
| ~1,000 steps | 0.0232 | 5.4e-04 | 0.0012 | 0.0013 |
| ~2,000 steps | 8.4e-04 | 1.7e-04 | 2.2e-04 | 2.3e-04 |
| ~4,000 steps | 0.0539 | 8.4e-05 | 4.8e-05 | 4.7e-05 |

**k2, final test loss**

| k2 | 2,000 problems | 5,000 problems | 10,000 problems | 20,000 problems |
|---|---|---|---|---|
| ~500 steps | 0.9957 | 0.9886 | 0.9111 | 1.0827 |
| ~1,000 steps | 0.8717 | 0.0910 | 0.0264 | 0.0696 |
| ~2,000 steps | 0.7611 | 0.0081 | 0.0029 | 0.0040 |
| ~4,000 steps | 0.8719 | 0.0018 | 0.0011 | 7.4e-04 |

**direct, final test loss**

| direct | 2,000 problems | 5,000 problems | 10,000 problems | 20,000 problems |
|---|---|---|---|---|
| ~500 steps | 9.6451 | 7.0577 | 5.5940 | 5.3940 |
| ~1,000 steps | 10.5559 | 9.3477 | 5.5402 | 4.5872 |
| ~2,000 steps | 11.0391 | 10.9460 | 6.5108 | 3.1602 |
| ~4,000 steps | 11.2606 | 11.6087 | 9.2942 | 3.3838 |

**split, final train loss (last batch)**

| split | 2,000 problems | 5,000 problems | 10,000 problems | 20,000 problems |
|---|---|---|---|---|
| ~500 steps | 0.1794 | 0.5369 | 0.6025 | 0.6071 |
| ~1,000 steps | 5.1e-04 | 7.8e-04 | 7.5e-04 | 0.0011 |
| ~2,000 steps | 1.3e-04 | 1.3e-04 | 1.4e-04 | 1.4e-04 |
| ~4,000 steps | 3.9e-05 | 3.8e-05 | 3.8e-05 | 5.3e-05 |

**k1, final train loss (last batch)**

| k1 | 2,000 problems | 5,000 problems | 10,000 problems | 20,000 problems |
|---|---|---|---|---|
| ~500 steps | 0.0020 | 0.1806 | 0.0434 | 0.3084 |
| ~1,000 steps | 5.3e-04 | 4.8e-04 | 0.0011 | 0.0012 |
| ~2,000 steps | 1.5e-04 | 1.4e-04 | 1.9e-04 | 2.3e-04 |
| ~4,000 steps | 4.5e-05 | 4.7e-05 | 4.7e-05 | 4.6e-05 |

**k2, final train loss (last batch)**

| k2 | 2,000 problems | 5,000 problems | 10,000 problems | 20,000 problems |
|---|---|---|---|---|
| ~500 steps | 0.2081 | 0.8981 | 0.8567 | 1.0595 |
| ~1,000 steps | 0.0086 | 0.0585 | 0.0208 | 0.0672 |
| ~2,000 steps | 0.0014 | 0.0032 | 0.0020 | 0.0038 |
| ~4,000 steps | 3.6e-04 | 5.5e-04 | 6.5e-04 | 6.7e-04 |

**direct, final train loss (last batch)**

| direct | 2,000 problems | 5,000 problems | 10,000 problems | 20,000 problems |
|---|---|---|---|---|
| ~500 steps | 0.1254 | 3.1120 | 4.7104 | 5.1352 |
| ~1,000 steps | 0.0154 | 0.1907 | 2.7837 | 4.0285 |
| ~2,000 steps | 0.0040 | 0.0136 | 0.3534 | 1.9305 |
| ~4,000 steps | 0.0012 | 0.0027 | 0.0164 | 0.6244 |

**Actual number of steps per grid cell** (the epochs are rounded, so the real steps differ slightly from the budget)

| budget | 2,000 problems | 5,000 problems | 10,000 problems | 20,000 problems |
|---|---|---|---|---|
| 500 | 497 steps (71 epochs) | 494 steps (26 epochs) | 507 steps (13 epochs) | 468 steps (6 epochs) |
| 1,000 | 1001 steps (143 epochs) | 1007 steps (53 epochs) | 1014 steps (26 epochs) | 1014 steps (13 epochs) |
| 2,000 | 2002 steps (286 epochs) | 1995 steps (105 epochs) | 1989 steps (51 epochs) | 2028 steps (26 epochs) |
| 4,000 | 3997 steps (571 epochs) | 4009 steps (211 epochs) | 4017 steps (103 epochs) | 3978 steps (51 epochs) |


### 8.8 Direct control: same steps, more data vs fewer data (`direct_control.png`)

| Run | Training problems | Steps | Accuracy | Final train / test loss |
|---|---|---|---|---|
| direct, 50 epochs (seed 0) | 10,000 | 1,950 | 0.0490 | 0.4722 / 6.3795 |
| direct, 200 epochs (control) | 10,000 | 7,800 | 0.0500 | 0.0021 / 10.9715 |
| direct, 20 epochs (from 8.5) | 100,000 | 7,800 | 0.6675 | 1.05 / 1.16 |

On the same 10,000 problems, 4 times more training drives the train loss to almost 0, but accuracy stays at 5% and the test loss rises (more and more confident in wrong answers). On 100,000 problems with the same number of steps, accuracy is 67% and train and test loss meet.

### 8.9 Training dynamics, 5 seeds of 8.1 (`loss_curves.png`, `grad_norm.png`, `exact_match_vs_step.png`)
- **Loss:** k1, split and k2 each sit on a plateau, then drop sharply. k1's plateau is near 1.7 and ends around step 300 (earlier 10,000-problem run: loss 1.28 at step 195, 0.36 near step 310, 0.04 at step 390). Split's plateau is near 0.9 (steps about 50 to 300) and it drops around steps 400 to 500, with loss spikes between steps 600 and 900. k2 declines more gradually, is still falling at the end (test loss a bit above train: 0.008 vs 0.006). Direct's train loss falls from 8 to about 0.3 while test loss stays near 6 to 7.
- **Gradient size:** not small during the plateau. About 0.3 to 0.6 for k1 and split, about 1 for k2 (peaking near step 300 to 500). In k1 it then falls about 100 times as the loss drops (to about 0.001 by the end). Split falls later with spikes. k2 decays more slowly with the widest spread across seeds. Direct stays at 1 to 2 and ends near 1. So there is **no spike at the drop; the gradient falls**. (Neil was asked to guess what it would do; he had not answered.)
- **When each format first reaches 50% accuracy** (step, per seed, checked every 39 steps): k1 351, 312, 390, 273, 312 (mean 328); split 468, 429, 585, 507, 351 (mean 468); k2 351, 351, 1,014, 390, 858 (mean 593, widest spread). Direct never reaches it (about 5% at best, 25% for the lucky seed 4). Split is slower than k1 although each of its steps is simpler: it has twice as many answer steps to learn.

### 8.10 k1 in detail (finished 2026-11-29; `results/k1_detail.csv`, 60 runs, plot `k1_accuracy_vs_data.png`)
`python3 -m cot_arithmetic.detail`: k1, 5 sizes x 4 step budgets x 3 seeds. Purpose: Neil noticed that the grid's 500-step row for k1 is bumpy (0.996, 0.725, 0.988, 0.596 for 2,000, 5,000, 10,000, 20,000 problems, i.e. about 64, 26, 13 and 6 epochs), and asked for a plot of k1 accuracy vs training problems with one line per step budget. Possible explanations were (a) timing: at 500 steps k1 is at the edge of the sudden drop and whether it finishes before the learning rate reaches 0 is close to chance, and (b) repeating each problem many times (few problems, many epochs) helps early learning. Neil analyzes which.

Test accuracy, mean over 3 seeds (lowest to highest seed):

| Steps | 2,000 | 3,500 | 5,000 | 10,000 | 20,000 |
|---|---|---|---|---|---|
| 500 | 0.991 (0.984 to 0.997) | 0.998 (0.995 to 0.999) | 0.937 (0.813 to 0.999) | 0.697 (0.104 to 0.999) | 0.566 (0.239 to 0.891) |
| 1,000 | 0.994 (0.982 to 1.000) | 0.999 (0.998 to 1.000) | 1.000 | 1.000 | 1.000 |
| 2,000 | 1.000 (0.999 to 1.000) | 1.000 (0.999 to 1.000) | 1.000 | 1.000 | 1.000 |
| 4,000 | 0.987 (0.961 to 1.000) | 1.000 | 1.000 | 1.000 | 1.000 |

Epochs at 500 steps: 71, 38, 26, 13, 6 (for the five sizes). Per-seed accuracy in the 500-step row (seeds 0, 1, 2): 2,000: 0.997, 0.984, 0.993; 3,500: 0.999, 0.995, 0.999; 5,000: 0.813, 0.999, 0.999; 10,000: 0.988, 0.999, 0.104; 20,000: 0.567, 0.891, 0.239. Facts: from 1,000 steps on every cell is at 0.987 or higher; in the 500-step row the seeds disagree strongly from 5,000 problems on, and the mean falls as the training set grows; at 2,000 problems 4,000 steps (571 epochs) is slightly lower than 2,000 steps. Full tables and epochs per cell in `docs/RUNS.md` section 2.4.

### 8.11 m\* and d (in progress)
- **Neil's definition:** d is the intrinsic dimension of the inputs. He first said we should measure it, then (2026-11-29) chose **d = 6**: our inputs are six digits (three per operand), problems are sampled uniformly, so all six digits vary independently and the data realistically uses all 6 dimensions. Predicted **m\* = e^(d/2) = e^3 = 20.09**. It lies between k1 (m = 10) and k2 (m = 100), closer to k1 in log terms (log10 gives 1.30 vs 1.0 and 2.0).
- **Sanity check by the assistant (scratch code, not in the repo):** the TwoNN estimator (for each point, mu = r2 / r1 is the ratio of distances to the second and first nearest neighbors; P(mu <= x) = 1 - x^(-d); maximum-likelihood d = N / sum(log mu)) gives about 1, 1, 2, 3 for a line, circle, plane and cube embedded in 10 dimensions. On our inputs: (a, b) as two numbers about 2 (1.87 to 2.06); (a, b) as six digits about 5.3 to 5.7 (slightly below 6, from the integer grid and finite sample size). Identical points must be dropped (r1 = 0 gives a divide by zero). So the representation changes d: 2 would give m\* = 2.7, 6 gives 20.1. Neil chose 6 because the model reads six separate digit tokens. Writing `twonn` himself is optional and left for his learning.
- **Finding the measured best m:** `mstar.py` trained all four formats at 500, 1,000, 2,000 and 5,000 training problems with exactly 3,000 steps and 2 seeds (32 runs, finished 2026-11-29, on the CPU). For each size, the format with the lowest error gives a bracket for the best m. Plot: `error_vs_m_by_size.png` (test error vs m on a log scale, one panel per size, dashed line at 20.1). Our m values are coarse (3.2, 10, 100, about 2,000), so we can only bracket m\*.
- **Results (test error, mean of 2 seeds):**

| Format (m) | 500 | 1,000 | 2,000 | 5,000 |
|---|---|---|---|---|
| split (3.2) | 0.9925 | 0.5135 | 0.0095 | 0.0003 |
| k1 (10) | 0.9940 | 0.6678 | 0.0275 | 0.0003 |
| k2 (100) | 0.9932 | 0.9657 | 0.5340 | 0.0008 |
| direct (about 2,000) | 0.9970 | 0.9963 | 0.9940 | 0.9843 |

  Per-seed values, ranges and facts are in `docs/RUNS.md` section 2.5. Facts: lowest mean error is split at 500, 1,000 and 2,000 problems and a tie of split and k1 at 5,000; the two seeds overlap between split and k1 at 1,000 and 2,000 problems; the predicted m\* = 20.1 lies between k1 and k2 with no format near it. Neil analyzes what this means.
- **Earlier hint from the grid (single runs):** at 2,000 problems with 1,000+ steps, split had lower error than k1 (0.007 vs 0.03 to 0.05); the m\* runs above give the same ordering at 2,000 problems.
- **Why this is a stretch:** originally optional. At large data all formats except direct are at zero error, so only small data separates the formats; hence the small sizes here.

---

## 9. Plots (`results/plots/`)

| File | What it shows | How to read it |
|---|---|---|
| `error_vs_m.png` | Final test error per format, 10,000 problems, 50 epochs, 5 seeds | One column per format ordered by m; dots are seeds, bar is the mean; split, k1, k2 at about 0, direct about 0.92 (one seed at 0.75) |
| `loss_curves.png` | Train loss (solid colored, mean over 5 seeds, band = min to max) and test loss (dashed gray) vs step, one panel per format, log y axis | Plateau then drop for k1/split/k2; direct's train and test loss separate (memorizing) |
| `grad_norm.png` | Gradient size vs step, log y axis, one panel per format | Stays at 0.3 to 0.6 on the plateau, falls about 100x at the drop; direct stays 1 to 2 |
| `exact_match_vs_step.png` | Test accuracy vs step, all four formats on one axis | k1 jumps first (about step 330), split about 470, k2 about 590 with a wide band; direct stays near 5% |
| `direct_control.png` | Direct with 10,000 problems, 50 vs 200 epochs: loss (left, solid test, dashed train) and accuracy (right) | Training longer: train loss goes to 0, accuracy stays 5%, test loss rises to 11 |
| `grid_exact_match.png` | Heatmaps, one panel per format (split, k1, k2, direct): columns training problems, rows steps; cell number = accuracy; darker is worse | k1 and split light almost everywhere except the 500-step row; k2 dark in the 2,000-problem column and the 500-step row; direct dark everywhere |
| `grid_loss.png` | Same layout; color is test loss as a fraction of chance (0 perfect, 1 as bad as guessing), the number is the raw test loss | Same story, shows direct's loss above chance at small data (overfit) |
| `error_vs_m_by_size.png` | Test error vs choices per step m (log x), one panel per training size (500, 1,000, 2,000, 5,000), dots are seeds, grey line the mean, dashed vertical line at the predicted m\* = 20.1 | Where the lowest point sits relative to the dashed line. An index of every plot is in `results/plots/INDEX.md` |
| `k1_accuracy_vs_data.png` | k1 accuracy vs training problems (log x), one line per step budget (darker = more steps), legend with marker shapes | Currently a one-seed preview from the grid; redraw after `detail.py` finishes |

---

## 10. Findings, interpretation, caveats

**Findings (what the data supports)**
1. Split, k1 and k2 learn 3-digit addition perfectly or nearly perfectly with enough steps and data; direct does not with up to 20,000 problems.
2. Data needed grows with m: k1 about 2,000 problems, split about 2,000, k2 about 5,000, direct far more than 20,000 (18% at 20,000, 67% at 100,000). Steps needed: k1 500 to 1,000, split about 1,000, k2 about 1,000.
3. Direct is data limited. About 5 training examples per possible sum at 10,000 problems; longer training only memorizes.
4. Learning shows a plateau and a sudden drop; the gradient is not small on the plateau.
5. Too many steps on too little data hurts slightly even for k1 (2,000 problems: 99.9% at 2,000 steps, 95.1% at 4,000 steps, test loss 0.0008 to 0.054).
6. Split is slower to learn than k1 despite simpler steps (more steps to learn: 8 vs 4).
7. k2 learning time varies a lot between seeds (350 to 1,010 steps).
8. At 10,000 problems the best format cannot be named (k1 and split tied at zero error). In the grid, k1 is the most data- and step-efficient of the four (at 500 steps and 2,000 problems k1 gets 99.6%, split 43%, k2 40%, direct 1%).

**Corrections made along the way**
- Wrong: "k1 needs 10,000 problems". Right: k1 needs enough steps and few problems (2,000 is enough). The error came from fixed-epoch runs giving small datasets too few steps (8.5, 8.6).
- The first grid-style conclusion "bigger m needs more data" still holds, but the thresholds are lower than first thought.

**Not established**
- The paper's optimal m\* (e^(d/2)) was not estimated; we have no single "best m".
- Whether the bumpy 500-step row is real (8.10 in progress).
- Whether dropout 0 matches the paper.

**Caveats**
- One run per grid cell and per sweep-size cell.
- Seeds change both the starting weights and which problems are sampled (so part of direct's large spread may be which problems landed in the test set).
- The same seed does not reproduce exactly on this GPU (about 0.005 noise).
- `train_loss` in result rows is the last mini-batch loss.
- The test set changes with `n_train`.
- Actual step counts in the grid differ slightly from the budgets because epochs are rounded.

---

## 11. Neil's questions and ideas, and the answers (so they are not lost)

- **"Why is direct bad? Is the model too big for the data?"** No: the same body gets 100% on k1 and split. Direct gets about 5 examples per possible sum. Confirmed by the direct control (8.8). The extra parameters in direct (359k vs about 102k) are the input embedding and output layer, which scale with m and cannot be shrunk without changing the experiment.
- **"Do k1/split/k2 need more total steps and direct more data?"** Mostly yes; refined: k1 needs enough steps and little data; k2 needs both; direct needs data; too many steps on too little data hurts.
- **"Is it that k1/k2 learn from which digit they got wrong, while direct only gets right or wrong?"** Partly: direct gets 1 target per problem vs 4, 8 or 2, and its answers have no shared structure. But the model is not told which digit is wrong; each step has its own loss and sees the correct earlier digits (teacher forcing), so each step is a small reusable job.
- **"Do close numbers (85, 86) sit close together in the output layer?"** Unknown, not tested. Saved in `docs/IDEAS.md`: look at `lm_head.weight` (1999 x 64) for direct; for k1 and k2 both the input embedding and output layer carry information; in direct the answer rows of the input embedding are never trained. Needs saved model weights (the runs currently do not save them). First easy check without weights: for problems direct gets wrong, how far is its answer from the truth and does it share digits? Then cosine similarity and a 2-D PCA of the output rows colored by magnitude and by ones digit. Optional, only after the write-up.
- **"Is this what ML interpretability is like?"** Partly: the experiments are experimental ML science (scaling and training dynamics); interpretability proper means opening the trained model (which input digits an attention head looks at, carry features, the embedding question). A doable first interpretability step: plot k1's attention weights.
- **"The 500-step row is weird (less epochs per problem performs worse)."** See 8.10.
- **"Gradient graphs would be interesting"** Done (`grad_norm.png`).
- **"Heatmap of steps vs data size"** Done; one panel per format.
- **"Plot for k1: accuracy vs data, one line per step budget"** Done as a preview; final version when `detail.py` finishes.
- **"Group the experiments by relation, not by the order done"** Done in `RUNS.md` (Parts 1 to 4).

- **"d is the intrinsic dimension of the inputs. Let's measure it."** Taught step by step (what intrinsic dimension is: the number of free quantities, a sheet of paper curled in 3D is 2-dimensional; neighbors within distance r grow like r^d; the TwoNN ratio idea). Scaffolding written (`intrinsic_dim.py`, `id_check.py`) for Neil to write `twonn`. Then Neil decided (2026-11-29): "lets just use 6" because the data realistically uses all six digit dimensions (uniformly varying examples). The assistant agreed: all six digits vary independently, and the estimate on the six-digit inputs came out near 5.5. So d = 6, m\* about 20.1.
- **"You do all of this (infrastructure); just give me all the plots and I'll do the data analysis in the write-up. Maximum 2 pages."** Agreed. The assistant supplies plots, tables and notes only, with no interpretation unless asked.

---

## 12. Plan from here

**Today (Sunday 11-29)** (Gmail calendar blocks exist: 11:00 AM to 1:30 PM and 2:30 to 5:30 PM)
- Assistant (done): convergence check, parameter table, README, split grid, k1 detail started, notes regrouped.
- **Neil:** (1) sit-down walkthrough: explain the whole pipeline in his own words (problem to `x` and `y`, through the model, to the loss, the schedule, accuracy); the assistant quizzes. (2) Write his answers to: why the loss has a plateau and then a drop; why larger m needs more training problems; why split learns slower than k1; what the gradient plot shows. (3) Write the write-up (part 1: question, method, main results; part 2: analysis, grid heatmaps, direct control, caveats).
- **Optional if time:** about **one hour going through the transformer (`model.py`) line by line**, Neil taking notes and the assistant explaining every line (order: constants; `Head` including the `tril` mask and the scale; `MultiHeadAttention`; `FeedForward`; `Block` and the residuals; `GPT.__init__`; `forward` with shapes; the loss and `-100`; `generate` vs greedy `exact_match`; then the training loop and schedule).

**Monday 11-30** (3:30 to 6:30 PM block; free after WRIT 0380 ends at 3:15): finish the write-up, check plots, push, **email Chaudhari**.

**2-page limit (Neil, 2026-11-29).** About 700 to 900 words plus figures. Use 4 or 5 figures, two per row: (1) `error_vs_m.png` (main result), (2) `error_vs_m_by_size.png` (error vs m at each training size with the predicted m\*, the figure that addresses "what is m\*?"), (3) `grid_exact_match.png` (how data and steps each matter), (4) `direct_control.png` (why direct fails), (5) optional `loss_curves.png`. Everything else stays in the repo notes (gradient plots, the k1 accuracy-vs-data plot, the n_train sweep, the parameter table, which can be two lines of text). Suggested word budget: the question and setup about 150 words, results about 400, Neil's analysis about 200, caveats about 100.

**Division of labor from here (Neil's instruction):** the assistant does the infrastructure (runs, plots, an index of plots with one line each and no interpretation, the numbers behind each plot, committing); Neil reads the data, does the analysis, and writes the write-up. When the m\* runs and the k1 detail run finish, the assistant redraws all plots, writes `results/plots/INDEX.md`, tells Neil, and commits.

**Write-up outline (agreed, to be shortened to 2 pages)**
1. The question: CoT splits an answer into steps; more steps means fewer choices (smaller m). Is there a best m? The paper predicts one. Four formats on 3-digit addition.
2. How the experiment works: same small model for every format (embed 64, 2 layers, 4 heads); only the answer vocabulary changes; same problems, paper settings; accuracy means the whole answer is right; reversed sum, digit-by-digit prompt, loss on the answer only.
3. Main result (`error_vs_m.png`, section 8.1): split and k1 perfect, k2 almost, direct fails.
4. Bigger m needs more training problems (grid heatmaps, 8.7).
5. Why direct fails (`direct_control.png`): about 5 examples per sum; longer training memorizes; 10x data at the same steps gives 67%.
6. How the model learns (loss curves, gradient size, accuracy over steps): plateau and drop; k1 first, then split, then k2 (wide spread).
7. Model size table (8.4).
8. Caveats (section 10).
9. What is next: subtraction and multiplication, the attention and output-layer analyses.
The analysis in parts 4 to 6 should be Neil's own words.

**Quiz questions for Neil (assistant to ask later)**
1. Walk through `(a, b)` to `x` and `y`. Why is `y` shifted by one? Why are the prompt positions `-100`?
2. Why `A` outputs but `n_in` embedding rows? Why answer ids first?
3. What does the causal mask do? What is a residual connection? What does a layer norm do?
4. How does the learning rate schedule work, and why can a 500-step run fail?
5. How is accuracy different from loss? Why greedy decoding?
6. Why does direct need more data? Use the numbers.
7. What went wrong in the first data-size experiment, and how did the control expose it?
8. What would estimating m\* need that we do not have?

**Possible extras** (only after the write-up): split on the k1-style detail plot; a second plot flipping the axes (accuracy vs steps, one line per training size); attention weight plots for k1; the output-layer neighbor analysis (needs saved weights); estimate d from error vs training size and check m\* = e^(d/2); subtraction and multiplication (change `op`); upgrade torch to remove the loss-on-CPU workaround; check dropout against the paper.

---

## 13. Status of things in flight and external state

- **All background runs have finished (m\* search done 2026-11-29; nothing is running).** Earlier description kept for reference: the m\* search was started and restarted on the CPU. (Old text:) (1) `python3 -m cot_arithmetic.mstar`, the m\* search, 32 runs, **on the CPU** (set by `DEVICE` in `mstar.py`; restarted on 2026-11-29 so it does not compete with the detail run for the GPU; CPU is about 2x faster than MPS for this model; these runs are on a different device from the earlier ones, which only matters at the level of GPU noise, about 0.005), `results/mstar_runs.csv`, log `results/logs/mstar.log`; progress check `echo $(($(wc -l < results/mstar_runs.csv)-1))/32`; resumes if interrupted. (2) the k1 detail run, now finished. When the m\* search finishes: `python3 -m cot_arithmetic.plots` redraws every plot including `error_vs_m_by_size.png`, then write `results/plots/INDEX.md`, add the m\* and k1 detail results to `docs/RUNS.md` and sections 8.10 and 8.11 here, commit and push.
- **Finished (k1 detail):** `python3 -m cot_arithmetic.detail` (done, 60 of 60; kept here for the command) (k1 detail, writes `results/k1_detail.csv`, log `results/logs/k1_detail.log`). Check progress: `echo $(($(wc -l < results/k1_detail.csv)-1))/60`. If the machine restarts, rerun the same command; it resumes. When done: `python3 -m cot_arithmetic.plots`, add the result to `docs/RUNS.md` section 2.4, then commit and push (`results/k1_detail.csv` and `results/plots/k1_accuracy_vs_data.png` are the uncommitted files).
- **Uncommitted:** only `.DS_Store` (everything else is committed after the final push of 2026-11-29). Last pushed commit: `35bc7a5` (m\* search script, eval frequency cap, d = 6 decision in HANDOFF.md).
- **Calendar (Gmail, tagged "Planned by Claude"):** project blocks Thu 11-26 11:00 AM to 1:30 PM and 2:30 to 5:00 PM; Fri 11-27 10:00 AM to 12:00 PM; Sat 11-28 11:00 AM to 1:30 PM and 2:30 to 5:00 PM; Sun 11-29 11:00 AM to 1:30 PM and 2:30 to 5:30 PM; Mon 11-30 3:30 to 6:30 PM. There is also a Sat 8:00 to 9:00 PM "Draft Letter of Reflection" block (WRIT 0380) that Neil said to ignore for now, and a Sun 9:00 PM weekly review.
- **Notion (Neil HQ):** the Now page ("Last updated" line and the planned-blocks table updated; deadline moved to Mon Nov 30), the Task page "Arithmetic transformer: baseline, direct vs chain-of-thought comparison, short write-up" (due date 2026-11-30, progress sections added), and Log entries for 11-26 and 11-28. Notion does not yet record the 11-29 work (convergence, README, regrouped notes, split grid, detail run).
- **Assistant memory** (Claude Code, `~/.claude/projects/-Users-neildeshpande/memory/`): two files, the learning-mode rule and a project status note.

---

## 14. Troubleshooting notes

- Exit code 138 or 139 on MPS: the `nll_loss` crash; the workaround in `model.py` already handles it. If it reappears, check the loss line still uses `.cpu()`.
- `ModuleNotFoundError: tests.test_tokenizer`: run from the repo root and keep `tests/__init__.py`.
- zsh: "no matches found: --include=*.py": quote the glob.
- Output piped through `tail` shows nothing until the command finishes.
- `run()` prints one line per epoch; at small sizes this is many lines.
- The grid and sweep scripts resume only if their CSV exists; to restart from scratch delete the CSV.
- Changing `epochs` for one call: `run(..., epochs=50)`; the module default is 20.

---

## 15. Glossary (the standard terms used everywhere)

- **Training problems (n_train)**, **test problems** (2,000, never trained on).
- **Step**: one update on a batch of 256. **Epoch**: one pass through the training problems.
- **Accuracy** (code: `exact_match`): share of test problems whose whole answer is right. **Error** = 1 minus accuracy.
- **Loss**: how wrong the answers are, per token, averaged over answer positions. Lower is better.
- **m**: choices per answer step (split 2 then 5, k1 10, k2 100, direct about 2,000). **A**: answer vocabulary size (7, 10, 100, 1999). **n_in**: input embedding rows (A + 12).
- **Format**: how the answer is written. **Seed**: starting number of the random choices.
- **Memorizing**: low train loss, high test loss. **Plateau**: a stretch where the loss barely moves before a sudden drop.
- **Gradient (norm)**: the adjustment signal at a step (its overall size).
- **Sweep**: many runs of one setting with different seeds. **Grid**: many runs at different settings, one run each. **Heatmap**: the grid as colored squares.
- **m\***: the paper's optimal choices per step, e^(d/2), d being the task's difficulty.
