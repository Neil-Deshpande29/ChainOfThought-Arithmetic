# Plot index

One line per plot: what is on the axes and what the marks are. No interpretation. Redraw all with `python3 -m cot_arithmetic.plots`. The numbers behind each plot are in the CSVs in `results/` (see `docs/RUNS.md`).

| File | Axes and marks | Data |
|---|---|---|
| `error_vs_m.png` | One column per format (split, k1, k2, direct, ordered by choices per step m); vertical: test error (1 minus accuracy) at 10,000 training problems and 50 epochs; dots are the 5 seeds, the bar is their mean | `sweep_main.csv` |
| `error_vs_m_by_size.png` | Four panels, one per training size (500, 1,000, 2,000, 5,000); horizontal: choices per step m on a log scale; vertical: test error after 3,000 steps; dots are the 2 seeds, grey line connects the means; dashed vertical line is the predicted m* = e^(6/2) = 20.1 | `mstar_runs.csv` |
| `grid_exact_match.png` | Four heatmaps (split, k1, k2, direct); columns: number of training problems (2,000, 5,000, 10,000, 20,000); rows: training steps (about 500, 1,000, 2,000, 4,000); cell value and shade: test accuracy (darker is worse); one run per cell | `grid.csv` |
| `grid_loss.png` | Same layout as above; shade: test loss as a fraction of the loss of random guessing (0 is perfect, 1 is as bad as guessing); the number in each cell is the raw test loss | `grid.csv` |
| `k1_accuracy_vs_data.png` | k1 only; horizontal: training problems (log scale); vertical: test accuracy; one line per step budget (500, 1,000, 2,000, 4,000; darker is more steps) through the mean of 3 seeds, shaded band from lowest to highest seed, small dots are single seeds | `k1_detail.csv` |
| `direct_control.png` | direct with 10,000 training problems, 50 epochs (yellow) and 200 epochs (grey); left: loss against step (solid: test, dashed: train); right: test accuracy against step | `history/direct_n10000_e50_seed0.json`, `history/direct_n10000_e200_seed0_control.json` |
| `loss_curves.png` | Four panels (one per format); horizontal: training step; vertical: loss on a log scale; coloured line: training loss, mean of 5 seeds, band from lowest to highest seed; dashed grey line: test loss | `history/*_n10000_e50_seed*.json` |
| `grad_norm.png` | Four panels; horizontal: training step; vertical: gradient size (norm) on a log scale; line: mean of 5 seeds, band from lowest to highest seed | `history/*_n10000_e50_seed*.json` |
| `exact_match_vs_step.png` | One panel, four formats; horizontal: training step; vertical: test accuracy (checked about every 39 steps); line: mean of 5 seeds, band from lowest to highest seed | `history/*_n10000_e50_seed*.json` |

Colors: split blue, k1 orange, k2 green, direct yellow (the same in every chart). Format marks: split circle, k1 square, k2 triangle, direct diamond.
