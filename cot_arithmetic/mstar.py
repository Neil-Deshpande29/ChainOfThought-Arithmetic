"""Error vs training size for every format at small sizes, to find which m is best (m* search).

Run from the repo root:  python3 -m cot_arithmetic.mstar   (runs on the CPU, see DEVICE)
Appends one row per run to results/mstar_runs.csv (resumes if interrupted).

Predicted m* = e^(d/2) with d = 6 (six independent input digits) is about 20.1.
Effective m per format: split 10**0.5 (its 8 steps of 2 and 5 multiply to the same 10,000 answers as k1), k1 10, k2 100, direct about 2,000.
"""
import csv
import math
import os
import time

import cot_arithmetic.train as train
from cot_arithmetic.train import run

FORMATS = ["split", "k1", "k2", "direct"]
SIZES = [500, 1_000, 2_000, 5_000]
STEPS = 3_000  # fixed for every run, so formats and sizes get the same amount of practice
SEEDS = [0, 1]
N_TEST = 2_000
DEVICE = "cpu"  # this search runs on the CPU (faster than the GPU for this tiny model, and it leaves the GPU to other runs)
M = {"split": math.sqrt(10), "k1": 10, "k2": 100, "direct": 1999}
D = 6
M_STAR = math.exp(D / 2)
CSV_PATH = os.path.join("results", "mstar_runs.csv")
FIELDS = ["fmt", "m", "n_train", "seed", "epochs", "steps", "train_loss", "test_loss", "exact_match", "test_error", "seconds"]


def main():
    from cot_arithmetic.train import batch_size
    train.device = DEVICE  # run() and its helpers read this module-level setting
    done = set()
    if os.path.exists(CSV_PATH):
        done = {(r["fmt"], int(r["n_train"]), int(r["seed"])) for r in csv.DictReader(open(CSV_PATH))}
    else:
        with open(CSV_PATH, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    print(f"predicted m* = e^({D}/2) = {M_STAR:.2f}", flush=True)
    for seed in SEEDS:
        for n in SIZES:
            for fmt in FORMATS:
                if (fmt, n, seed) in done:
                    continue
                epochs = max(1, round(STEPS / (n // batch_size)))
                t0 = time.time()
                r = run(seed, n, N_TEST, fmt, epochs=epochs)
                row = {"fmt": fmt, "m": round(M[fmt], 3), "n_train": n, "seed": seed, "epochs": epochs, "steps": r["steps"],
                       "train_loss": r["train_loss"], "test_loss": r["test_loss"], "exact_match": r["exact_match"],
                       "test_error": round(1 - r["exact_match"], 4), "seconds": round(time.time() - t0)}
                with open(CSV_PATH, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
                print(fmt, n, "seed", seed, "error", row["test_error"], flush=True)


if __name__ == "__main__":
    main()
