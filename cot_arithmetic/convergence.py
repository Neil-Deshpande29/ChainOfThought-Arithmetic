"""Convergence check on the sweep runs and the parameter-count table.

Run from the repo root:  python3 -m cot_arithmetic.convergence
Writes results/convergence.csv and results/params.csv and prints both.
"""
import csv
import glob
import json
import statistics as st

from cot_arithmetic.model import GPT
from cot_arithmetic.tokenizer import Tokenizer

FORMATS = ["split", "k1", "k2", "direct"]


def at_fraction(points, frac):
    """The recorded point closest to `frac` of the way through training."""
    return min(points, key=lambda p: abs(p["step"] - frac * points[-1]["step"]))


def convergence():
    rows = []
    for fmt in FORMATS:
        for path in sorted(glob.glob(f"results/history/{fmt}_n10000_e50_seed*.json")):
            if path.endswith("_control.json"):
                continue
            d = json.load(open(path))
            seed = int(path.split("seed")[1].split(".")[0])
            tr_80, tr_end = at_fraction(d["history"], 0.8)["train_loss"], d["history"][-1]["train_loss"]
            ev_80, ev_end = at_fraction(d["evals"], 0.8), d["evals"][-1]
            rows.append({"fmt": fmt, "seed": seed,
                         "train_loss_at_80pct": tr_80, "train_loss_end": tr_end,
                         "test_loss_at_80pct": ev_80["test_loss"], "test_loss_end": ev_end["test_loss"],
                         "accuracy_at_80pct": ev_80["exact_match"], "accuracy_end": ev_end["exact_match"]})
    with open("results/convergence.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Convergence: last 20% of training (step at 80% of training vs the end), mean over 5 seeds")
    print(f"{'format':7s} {'train loss 80%':>15s} {'train loss end':>15s} {'test loss 80%':>14s} {'test loss end':>14s} {'accuracy 80%':>13s} {'accuracy end':>13s}")
    for fmt in FORMATS:
        r = [x for x in rows if x["fmt"] == fmt]
        m = lambda k: st.mean(x[k] for x in r)
        print(f"{fmt:7s} {m('train_loss_at_80pct'):15.4f} {m('train_loss_end'):15.4f} {m('test_loss_at_80pct'):14.4f} "
              f"{m('test_loss_end'):14.4f} {m('accuracy_at_80pct'):13.4f} {m('accuracy_end'):13.4f}")


def count(module):
    return sum(p.numel() for p in module.parameters())


def params():
    rows = []
    for fmt in FORMATS:
        tok = Tokenizer(fmt)
        m = GPT(tok.n_in, tok.A)
        total = count(m)
        fmt_dependent = count(m.token_embedding_table) + count(m.lm_head)
        rows.append({"fmt": fmt, "A_output_size": tok.A, "n_in_input_rows": tok.n_in,
                     "token_embedding": count(m.token_embedding_table), "output_layer": count(m.lm_head),
                     "body_same_in_every_format": total - fmt_dependent, "total": total})
    with open("results/params.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nParameters (body = attention blocks, final layer norm, position embedding; the same in every format)")
    print(f"{'format':7s} {'A':>6s} {'input rows':>11s} {'token emb':>10s} {'output layer':>13s} {'body':>8s} {'total':>8s}")
    for r in rows:
        print(f"{r['fmt']:7s} {r['A_output_size']:6d} {r['n_in_input_rows']:11d} {r['token_embedding']:10,d} "
              f"{r['output_layer']:13,d} {r['body_same_in_every_format']:8,d} {r['total']:8,d}")


if __name__ == "__main__":
    convergence()
    params()
