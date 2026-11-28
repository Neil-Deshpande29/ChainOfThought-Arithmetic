"""Main sweep: every format x several seeds, saved to results/.

Run from the repo root:  python3 -m cot_arithmetic.sweep
Writes one summary row per run to results/sweep_main.csv and the full training history
(loss, gradient norm, per-epoch test numbers) to results/history/<fmt>_seed<seed>.json.
"""
import csv
import json
import os
import time

from cot_arithmetic.train import run

FORMATS = ["k1", "split", "k2", "direct"]
SEEDS = range(5)
N_TRAIN = 10_000
N_TEST = 2_000
EPOCHS = 50  # long enough for every format to flatten out (1,950 steps at 10,000 problems)

RESULTS_DIR = "results"
HISTORY_DIR = os.path.join(RESULTS_DIR, "history")
CSV_PATH = os.path.join(RESULTS_DIR, "sweep_main.csv")
FIELDS = ["fmt", "seed", "n_train", "n_test", "epochs", "steps", "train_loss", "test_loss", "exact_match", "test_error", "seconds"]


def save(result, epochs, seconds, tag=""):
    """Append the summary row to the CSV and write the history JSON."""
    os.makedirs(HISTORY_DIR, exist_ok=True)
    name = f"{result['fmt']}_n{result['n_train']}_e{epochs}_seed{result['seed']}{tag}"
    with open(os.path.join(HISTORY_DIR, name + ".json"), "w") as f:
        json.dump({"history": result["history"], "evals": result["evals"]}, f)
    row = {k: result[k] for k in ["fmt", "seed", "n_train", "n_test", "steps", "train_loss", "test_loss", "exact_match"]}
    row.update(epochs=epochs, test_error=round(1 - result["exact_match"], 4), seconds=round(seconds))
    new_file = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    print("saved", name, "exact-match", round(result["exact_match"], 4), flush=True)


def main():
    for seed in SEEDS:  # seeds outer, so a partial run still covers every format
        for fmt in FORMATS:
            t0 = time.time()
            result = run(seed, N_TRAIN, N_TEST, fmt, epochs=EPOCHS)
            save(result, EPOCHS, time.time() - t0)

    # Control: direct at 10,000 problems with as many steps as the 100,000-problem run (7,800)
    t0 = time.time()
    result = run(0, N_TRAIN, N_TEST, "direct", epochs=200)
    save(result, 200, time.time() - t0, tag="_control")


if __name__ == "__main__":
    main()
