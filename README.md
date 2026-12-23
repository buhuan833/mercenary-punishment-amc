# When is mercenary punishment worth its maintenance cost?

Code and simulation data for the spatial public goods game study. The two regimes compared in the manuscript are mercenary punishment (H) and peer punishment (P).

## Reproduce the eight figures

Use Python 3.13 in an isolated environment. From the repository root run

~~~sh
python -m pip install -r requirements.txt
python figures.py
~~~

The script reads the included data without rerunning the simulations. For the original typography install Times New Roman and Arial locally. Matplotlib may substitute fonts. Files are written to the working tree. The repository includes the original numerical inputs, not the manuscript.

| Figure | Inputs | Output |
|---|---|---|
| 1 | sweep.csv and 80 time series in runs/sweep | Fig1_H_vs_P_cumulative.pdf |
| 2 | spatial.csv and 3 trajectories with 15 lattice snapshots in runs/spatial | Fig2_spatial.pdf |
| 3 and 4 | Local configurations and payoff tables in the two layout scripts and pgg_loss | Fig3_cluster_layout.pdf and Fig4_CHD_layout.pdf |
| 5 to 7 | rf51/results.csv (78,030 runs) and rf51/rf51_means.csv | rf51/section32/Fig5.pdf through Fig7.pdf |
| 8 | fig8/runs_used.csv (350 distinct runs) | fig8/Fig8.pdf and fig8/summary.csv |

## Check the simulator

Run these commands from the same environment. The first evaluates one run per input table. The second is an optional, computationally expensive full replay. Each replay writes time series to checks/ and may require substantial disk space. Existing results there are cached. Use a fresh working directory after modifying the model.

~~~sh
python verify.py
python verify.py --limit 0 --workers 4
~~~

The replay compares the late means of contribution, payoff and loss, the final contributor fraction and the cumulative loss against the archived values. The model is in pgg_loss. The simulation driver is simulate.py. Monomorphic states and states containing only contributors and peer punishers have invariant aggregate observables. Eligible aggregate runs use these identities after closure. No later lattice snapshots are inferred from aggregate closure.

## Reading the data

Each row records a regime, parameters, seed and outcomes. The multiplier is r, fine f, maintenance cost m, and per-defector peer enforcement cost gamma. The lattice is 100 by 100 with periodic boundaries. Each individual participates in five groups. Late means use observations every 100 Monte Carlo steps after burn-in. With unit contributions, w_mean = (r - 1) q_mean - loss_mean. Cumulative system loss is measured over the entire trajectory.

For Figures 1 and 5 to 7, runs are paired by seed (401 to 410) with initial contributor locations matched. The parameter grid contains 51 values per axis, spaced by 0.06. Heatmap interpolation is for display only. For Figure 8 the initial defector fraction is d and the punisher fraction is p. Defectors and punishers occupy matched starting sites across regimes (seeds 3101 to 3110). Changing gamma has no effect on H, so the same H runs are reused for the first two columns. Error bars in Figure 8 are standard errors within each regime. The field retained, when present, is a legacy indicator and is not used for the plotted means.
