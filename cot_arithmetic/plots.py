"""Plots from the sweep results.

Run from the repo root after the sweep:  python3 -m cot_arithmetic.plots
Reads results/sweep_main.csv and results/history/*.json, writes PNGs to results/plots/.
"""
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import numpy as np

RESULTS = "results"
OUT = os.path.join(RESULTS, "plots")

# Formats in order of increasing choices per step m. Colors are the first four slots of a validated
# categorical palette (colorblind-checked), assigned in this fixed order so a format keeps its color in every chart.
FORMATS = ["split", "k1", "k2", "direct"]
LABELS = {"split": "split (m = 2, 5)", "k1": "k1 (m = 10)", "k2": "k2 (m = 100)", "direct": "direct (m ~ 2,000)"}
COLORS = {"split": "#2a78d6", "k1": "#eb6834", "k2": "#1baf7a", "direct": "#eda100"}
MARKERS = {"split": "o", "k1": "s", "k2": "^", "direct": "D"}  # second cue besides color

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 1.8, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
})


def load_history(fmt, epochs=50, n_train=10000):
    """All seeds' histories for one format: list of dicts with 'history' and 'evals'."""
    runs = []
    for path in sorted(glob.glob(os.path.join(RESULTS, "history", f"{fmt}_n{n_train}_e{epochs}_seed*.json"))):
        if path.endswith("_control.json"):
            continue
        with open(path) as f:
            runs.append(json.load(f))
    return runs


def stack(runs, section, key):
    """Stack one metric across seeds into an array (seeds x points), plus the x values."""
    x = np.array([p["step"] for p in runs[0][section]])
    y = np.array([[p[key] for p in r[section]] for r in runs])
    return x, y


def band(ax, x, y, color, label=None, marker=None, markevery=None):
    """Mean line with a light min-to-max band across seeds."""
    ax.plot(x, y.mean(0), color=color, label=label, marker=marker, markevery=markevery, markersize=5)
    if len(y) > 1:
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.18, linewidth=0)


def finish(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(OUT, name))


def plot_error_vs_m():
    """Final test error per format. Every seed is a dot, the bar marks the mean."""
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "sweep_main.csv"))))
    rows = [r for r in rows if r["epochs"] == "50"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, fmt in enumerate(FORMATS):
        errs = np.array([float(r["test_error"]) for r in rows if r["fmt"] == fmt])
        if len(errs) == 0:
            continue
        jitter = np.linspace(-0.12, 0.12, len(errs)) if len(errs) > 1 else [0]
        ax.scatter(i + np.array(jitter), errs, color=COLORS[fmt], marker=MARKERS[fmt], s=40, zorder=3,
                   edgecolor=SURFACE, linewidth=1.5)
        ax.hlines(errs.mean(), i - 0.28, i + 0.28, color=COLORS[fmt], linewidth=2.5, zorder=2)
        ax.annotate(f"{errs.mean():.3f}", (i + 0.3, errs.mean()), va="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(FORMATS)))
    ax.set_xticklabels([LABELS[f].replace(" (", "\n(") for f in FORMATS])
    ax.set_ylabel("test error (1 - exact-match)")
    ax.set_ylim(-0.04, 1.04)
    ax.set_xlim(-0.6, len(FORMATS) - 0.2)
    ax.set_title("Test error by format: 10,000 training problems, 50 epochs")
    ax.text(0.0, -0.3, "Dots are individual seeds, bars the mean over seeds. Formats ordered by choices per step m.",
            transform=ax.transAxes, fontsize=8.5, color=INK2)
    finish(fig, "error_vs_m.png")


def plot_curves(section, key, ylabel, title, name, logy=True, extra=None):
    """One panel per format. `extra` adds a second metric (for example test loss) to each panel."""
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    for ax, fmt in zip(axes, FORMATS):
        runs = load_history(fmt)
        if not runs:
            ax.set_title(LABELS[fmt] + " (no data yet)")
            continue
        x, y = stack(runs, section, key)
        band(ax, x, y, COLORS[fmt], label="train" if extra else None)
        if extra:
            xe, ye = stack(runs, "evals", extra)
            ax.plot(xe, ye.mean(0), color=INK2, linestyle="--", label="test")  # dashed: second cue besides color
            ax.legend(frameon=False, loc="lower left" if fmt == "direct" else "upper right")
        if logy:
            ax.set_yscale("log")
        ax.set_title(LABELS[fmt] + f"  ({len(runs)} seeds)")
        ax.set_xlabel("step")
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title, x=0.01, y=1.06, ha="left", fontweight="bold")
    finish(fig, name)


def plot_exact_match():
    """Test exact-match through training, all four formats on one axis, labelled at the line ends."""
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for fmt in FORMATS:
        runs = load_history(fmt)
        if not runs:
            continue
        x, y = stack(runs, "evals", "exact_match")
        band(ax, x, y, COLORS[fmt], label=LABELS[fmt], marker=MARKERS[fmt], markevery=5)
        if fmt == "direct":
            ax.annotate(fmt, (x[-1], y.mean(0)[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK)
    ax.set_xlabel("step")
    ax.set_ylabel("test exact-match")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("Test exact-match during training (mean over seeds, band = min to max)")
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(0.98, 0.45))
    finish(fig, "exact_match_vs_step.png")


def plot_direct_control():
    """Direct at 10,000 problems: 50 epochs vs 200 epochs (same steps as a 100,000-problem run)."""
    base = glob.glob(os.path.join(RESULTS, "history", "direct_n10000_e50_seed0.json"))
    ctrl = glob.glob(os.path.join(RESULTS, "history", "direct_n10000_e200_seed0_control.json"))
    if not base or not ctrl:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for path, style, label in [(base[0], "-", "50 epochs (1,950 steps)"), (ctrl[0], "-", "200 epochs (7,800 steps)")]:
        d = json.load(open(path))
        c = COLORS["direct"] if "e50" in path else INK2
        steps = [p["step"] for p in d["evals"]]
        axes[0].plot(steps, [p["test_loss"] for p in d["evals"]], color=c, label=label + " test")
        axes[0].plot([p["step"] for p in d["history"]], [p["train_loss"] for p in d["history"]], color=c,
                     linestyle="--", alpha=0.6, label=label + " train")
        axes[1].plot(steps, [p["exact_match"] for p in d["evals"]], color=c, label=label)
    axes[0].set_xlabel("step"); axes[0].set_ylabel("loss"); axes[0].set_title("direct: loss (solid test, dashed train)")
    axes[1].set_xlabel("step"); axes[1].set_ylabel("test exact-match"); axes[1].set_title("direct: test exact-match")
    axes[0].legend(frameon=False, fontsize=8); axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Direct with 10,000 problems: does more training help?", x=0.01, y=1.04, ha="left", fontweight="bold")
    finish(fig, "direct_control.png")


def plot_grid():
    """Heatmaps of data size (columns) vs training steps (rows), one panel per format."""
    path = os.path.join(RESULTS, "grid.csv")
    if not os.path.exists(path):
        return
    from matplotlib.colors import LinearSegmentedColormap
    chance = {"split": np.log(7), "k1": np.log(10), "k2": np.log(100), "direct": np.log(1999)}  # loss of guessing uniformly
    ramp = LinearSegmentedColormap.from_list("blue", ["#e8f0fb", "#2a78d6", "#12386b"])  # one hue, light to dark
    rows = list(csv.DictReader(open(path)))
    fmts = [f for f in FORMATS if any(r["fmt"] == f for r in rows)]
    for metric, title, name in [("test_loss", "Test loss as a fraction of chance (cell text: raw test loss)", "grid_loss.png"),
                                ("exact_match", "Test exact-match (cell text: exact-match)", "grid_exact_match.png")]:
        fig, axes = plt.subplots(1, len(fmts), figsize=(4.6 * len(fmts), 4.2), squeeze=False)
        for ax, fmt in zip(axes[0], fmts):
            sizes = sorted({int(r["n_train"]) for r in rows if r["fmt"] == fmt})
            budgets = sorted({int(r["budget_steps"]) for r in rows if r["fmt"] == fmt})
            grid = np.full((len(budgets), len(sizes)), np.nan)
            text = [["" for _ in sizes] for _ in budgets]
            for r in rows:
                if r["fmt"] != fmt:
                    continue
                i, j = budgets.index(int(r["budget_steps"])), sizes.index(int(r["n_train"]))
                v = float(r[metric])
                grid[i, j] = v / chance[fmt] if metric == "test_loss" else 1 - v  # darker = worse in both
                text[i][j] = f"{v:.3f}" if v >= 0.001 or v == 0 else f"{v:.0e}"
            ax.grid(False)
            ax.imshow(grid, cmap=ramp, vmin=0, vmax=1.0, origin="lower", aspect="auto")
            for i in range(len(budgets)):
                for j in range(len(sizes)):
                    if not np.isnan(grid[i, j]):
                        ax.text(j, i, text[i][j], ha="center", va="center", fontsize=9,
                                color="white" if grid[i, j] > 0.45 else INK)
            ax.set_xticks(range(len(sizes))); ax.set_xticklabels([f"{n:,}" for n in sizes])
            ax.set_yticks(range(len(budgets))); ax.set_yticklabels([f"{b:,}" for b in budgets])
            ax.set_xlabel("training problems"); ax.set_title(LABELS[fmt])
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes[0][0].set_ylabel("training steps")
        fig.suptitle(title + ". Darker is worse.", x=0.01, y=1.04, ha="left", fontweight="bold")
        finish(fig, name)


def plot_k1_lines():
    """k1 accuracy vs number of training problems, one line per step budget (darker = more steps).
    Uses results/k1_detail.csv (3 seeds) if it exists, otherwise the single-seed k1 rows of results/grid.csv."""
    rows = []
    for name in ["k1_detail.csv", "grid.csv"]:  # prefer the 3-seed detail runs, fall back to the single-seed grid
        path = os.path.join(RESULTS, name)
        if os.path.exists(path):
            rows = [r for r in csv.DictReader(open(path)) if r["fmt"] == "k1"]
        if rows:
            break
    if not rows:
        return
    sizes = sorted({int(r["n_train"]) for r in rows})
    budgets = sorted({int(r["budget_steps"]) for r in rows})
    shades = ["#9ec5f0", "#5b9ae0", "#2a78d6", "#12386b"]  # one hue, light to dark: more steps = darker
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for color, marker, budget in zip(shades, ["o", "s", "^", "D"], budgets):  # marker shape is a second cue besides shade
        means, lows, highs = [], [], []
        for n in sizes:
            vals = [float(r["exact_match"]) for r in rows if int(r["n_train"]) == n and int(r["budget_steps"]) == budget]
            means.append(np.mean(vals)); lows.append(min(vals)); highs.append(max(vals))
            ax.scatter([n] * len(vals), vals, color=color, s=14, alpha=0.5, zorder=2, linewidth=0)  # individual seeds
        ax.plot(sizes, means, color=color, marker=marker, markersize=6, label=f"{budget:,} steps")
        ax.fill_between(sizes, lows, highs, color=color, alpha=0.12, linewidth=0)
    ax.set_xscale("log")
    ax.set_xticks(sizes); ax.set_xticklabels([f"{n:,}" for n in sizes]); ax.minorticks_off()
    ax.set_xlim(sizes[0] * 0.9, sizes[-1] * 1.1)
    ax.set_ylim(-0.03, 1.05)
    ax.legend(frameon=False, loc="lower left", title="training steps", title_fontsize=9)
    ax.set_xlabel("training problems (log scale)")
    ax.set_ylabel("test accuracy")
    nseeds = len({r.get("seed", "0") for r in rows})
    ax.set_title(f"k1: accuracy vs training problems, one line per step budget ({nseeds} seed{'s' if nseeds > 1 else ''})")
    finish(fig, "k1_accuracy_vs_data.png")


def plot_mstar():
    """Test error vs m (log scale), one panel per training size, dots = seeds, line = mean.
    Dashed vertical line = predicted m* = e^(d/2) with d = 6."""
    path = os.path.join(RESULTS, "mstar_runs.csv")
    if not os.path.exists(path):
        return
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return
    m_star = float(np.exp(6 / 2))
    sizes = sorted({int(r["n_train"]) for r in rows})
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 3.8), sharey=True, squeeze=False)
    for ax, n in zip(axes[0], sizes):
        xs, means = [], []
        for fmt in FORMATS:
            rs = [r for r in rows if r["fmt"] == fmt and int(r["n_train"]) == n]
            if not rs:
                continue
            m = float(rs[0]["m"])
            errs = [float(r["test_error"]) for r in rs]
            ax.scatter([m] * len(errs), errs, color=COLORS[fmt], marker=MARKERS[fmt], s=34, zorder=3,
                       edgecolor=SURFACE, linewidth=1.2, label=LABELS[fmt] if n == sizes[0] else None)
            xs.append(m); means.append(np.mean(errs))
        ax.plot(xs, means, color=INK2, linewidth=1.2, zorder=2)
        ax.axvline(m_star, color=INK, linestyle="--", linewidth=1,
                   label=f"predicted m* = e^(6/2) = {m_star:.1f}" if n == sizes[0] else None)
        ax.set_xscale("log")
        ax.set_title(f"{n:,} training problems")
        ax.set_xlabel("choices per step m (log scale)")
        ax.set_ylim(-0.03, 1.05)
    axes[0][0].set_ylabel("test error")
    handles, labels = axes[0][0].get_legend_handles_labels()  # one legend under all panels, so it never covers data
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.09))
    nseeds = len({r["seed"] for r in rows})
    fig.suptitle(f"Test error vs choices per step m, 3,000 steps each ({nseeds} seed{'s' if nseeds > 1 else ''}); dashed line is the predicted m*",
                 x=0.01, y=1.04, ha="left", fontweight="bold")
    finish(fig, "error_vs_m_by_size.png")


def main():
    plot_mstar()
    plot_k1_lines()
    plot_grid()
    plot_error_vs_m()
    plot_curves("history", "train_loss", "loss (log scale)", "Loss during training", "loss_curves.png", extra="test_loss")
    plot_curves("history", "grad_norm", "gradient norm (log scale)", "Gradient size during training", "grad_norm.png")
    plot_exact_match()
    plot_direct_control()


if __name__ == "__main__":
    main()
