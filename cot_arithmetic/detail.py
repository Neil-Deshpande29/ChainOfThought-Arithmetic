"""k1 in detail: accuracy vs number of training problems, at several fixed step budgets, with 3 seeds per cell.

Run from the repo root:  python3 -m cot_arithmetic.detail
Appends one row per run to results/k1_detail.csv (resumes if interrupted).
"""
import csv
import os
import time

from cot_arithmetic.train import run, batch_size

FMT = "k1"
SIZES = [2_000, 3_500, 5_000, 10_000, 20_000]
BUDGETS = [500, 1_000, 2_000, 4_000]  # target number of training steps
SEEDS = [0, 1, 2]
N_TEST = 2_000
CSV_PATH = os.path.join("results", "k1_detail.csv")
FIELDS = ["fmt", "n_train", "budget_steps", "seed", "epochs", "steps", "train_loss", "test_loss", "exact_match", "seconds"]


def main():
    done = set()
    if os.path.exists(CSV_PATH):
        done = {(int(r["n_train"]), int(r["budget_steps"]), int(r["seed"])) for r in csv.DictReader(open(CSV_PATH))}
    else:
        with open(CSV_PATH, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    for seed in SEEDS:  # seeds outer so a partial run still covers every cell once
        for n in SIZES:
            for budget in BUDGETS:
                if (n, budget, seed) in done:
                    continue
                epochs = max(1, round(budget / (n // batch_size)))
                t0 = time.time()
                r = run(seed, n, N_TEST, FMT, epochs=epochs)
                row = {"fmt": FMT, "n_train": n, "budget_steps": budget, "seed": seed, "epochs": epochs, "steps": r["steps"],
                       "train_loss": r["train_loss"], "test_loss": r["test_loss"], "exact_match": r["exact_match"],
                       "seconds": round(time.time() - t0)}
                with open(CSV_PATH, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
                print("k1", n, budget, "seed", seed, "accuracy", round(r["exact_match"], 4), flush=True)


if __name__ == "__main__":
    main()
