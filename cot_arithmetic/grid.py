"""Data size x training steps grid, to separate the effect of data from the effect of steps.

Run from the repo root:  python3 -m cot_arithmetic.grid
For every format (split, k1, k2, direct), every training size and every step budget it trains one model (seed 0) and appends the
final numbers to results/grid.csv. The number of epochs is chosen so the step count is close to the budget.
"""
import csv
import os
import time

from cot_arithmetic.train import run, batch_size

FORMATS = ["split", "k1", "k2", "direct"]
SIZES = [2_000, 5_000, 10_000, 20_000]
BUDGETS = [500, 1_000, 2_000, 4_000]  # target number of training steps
N_TEST = 2_000
SEED = 0
CSV_PATH = os.path.join("results", "grid.csv")
FIELDS = ["fmt", "n_train", "budget_steps", "epochs", "steps", "train_loss", "test_loss", "exact_match", "seconds"]


def run_grid(formats=FORMATS, sizes=SIZES, budgets=BUDGETS, csv_path=CSV_PATH):
    done = set()
    if os.path.exists(csv_path):  # resume: skip cells that are already saved
        done = {(r["fmt"], int(r["n_train"]), int(r["budget_steps"])) for r in csv.DictReader(open(csv_path))}
    else:
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    for n in sizes:  # small sizes first, so partial results cover every format
        for budget in budgets:
            for fmt in formats:
                if (fmt, n, budget) in done:
                    continue
                steps_per_epoch = n // batch_size
                epochs = max(1, round(budget / steps_per_epoch))
                t0 = time.time()
                r = run(SEED, n, N_TEST, fmt, epochs=epochs)
                row = {"fmt": fmt, "n_train": n, "budget_steps": budget, "epochs": epochs, "steps": r["steps"],
                       "train_loss": r["train_loss"], "test_loss": r["test_loss"],
                       "exact_match": r["exact_match"], "seconds": round(time.time() - t0)}
                with open(csv_path, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
                print("grid", fmt, n, budget, "test loss", round(r["test_loss"], 4), "exact-match", round(r["exact_match"], 4), flush=True)


if __name__ == "__main__":
    run_grid()
