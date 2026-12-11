# Tracking Trust Degradation in Multimodal Predictive Maintenance

Code and results for the paper

> T. T. Omeche, "Tracking Trust Degradation in Multimodal Predictive Maintenance: A Run-to-Failure Study," submitted to IEEE INDIN 2027.

The paper asks how far a multimodal predictive-maintenance model can be trusted as the machine it monitors wears out. It defines label-free trust metrics (temporal instability, confidence drift, and weighted inter-modality disagreement), combines them into a Trust Degradation Index (TDI), and evaluates them on run-to-failure bearings from the PRONOSTIA (FEMTO-ST) platform.

Every number, table, and figure in the paper is produced by the scripts in this repository, and two independent scripts re-check them.

## Data

We use the 13 PRONOSTIA bearings that have both vibration and temperature records:

| Split | Bearings | Snapshots | Hours |
|---|---|---|---|
| Train | Bearing1_1, 1_2, 2_1, 3_1 (original learning set) | 5,100 | 14.2 |
| Test | Bearing1_4, 1_5, 1_6, 1_7, 2_4, 2_5, 2_6, 2_7, 3_3 (full test set) | 13,025 | 36.2 |

Each run has two accelerometers (horizontal and vertical, 25.6 kHz, 2560-sample snapshots every 10 s) and a temperature sensor (10 Hz). The data come from the IEEE PHM 2012 Prognostic Challenge:

> P. Nectoux, R. Gouriveau, K. Medjaher, E. Ramasso, B. Morello, N. Zerhouni, and C. Varnier, "PRONOSTIA: An experimental platform for bearings accelerated degradation tests," in *Proc. IEEE Int. Conf. Prognostics Health Manage. (PHM)*, Denver, CO, USA, 2012.

`fetch_data.py` downloads the 21,143 files listed in `data_files.txt` (about 1.5 GB) from a public GitHub mirror of the challenge data into `data/`. The same data set is also distributed by the NASA Prognostics Data Repository as the "FEMTO Bearing Data Set".

## Quick start

Tested with Python 3.13 and the package versions pinned in `requirements.txt`.

```bash
pip install -r requirements.txt

python fetch_data.py         # ~1.5 GB download into data/
python features.py           # data/ -> features.csv            (~1.5 min)
python model.py              # features.csv -> predictions.csv  (~1 min)
python calib.py              # out-of-fold logs of the training bearings -> calib_predictions.csv (~10 s)
python metrics.py            # predictions.csv -> results.json, figdata.json, figs/*.pdf
python revision.py           # calibration, ablation, weight/threshold sensitivity, corrections, bearing-level CIs (~2.5 min)
python fig_reliability.py    # reliability diagram -> figs/reliability.pdf
python verify_figs.py        # independent re-check of every plotted value
python verify_text.py        # independent re-check of the numbers quoted in the paper
python verify_revision.py    # independent re-check of results_revision.json and the reliability diagram (~2 min)
python model_selection.py    # leave-one-bearing-out CV on the training bearings (~1.5 min)
```

`features.csv` and `predictions.csv` are included in the repository, so you can skip the download and the first two steps and start from `python metrics.py`.

## What each script does

| Script | Purpose |
|---|---|
| `fetch_data.py` | Downloads the 13 bearings used in the paper. Re-running skips files already present. |
| `features.py` | One row per 10-s vibration snapshot, with log RMS, log peak, crest factor, kurtosis, skewness, and eight log band energies per axis, plus the latest temperature reading. |
| `prep.py` | Shared preparation, covering per-run baseline standardization (first 5 minutes), temperature glitch handling (readings above 200 °C held at the last valid value), causal history features, and the label definitions. |
| `model.py` | Trains one gradient-boosted tree classifier per stream (vibration H, vibration V, temperature) on the 4 training bearings for the end-of-life task (last 10% of life), fuses them by averaging probabilities, and writes predictions for all snapshots. |
| `model_selection.py` | Leave-one-bearing-out cross-validation on the training bearings only. Shows that a three-stage health labeling is not learnable from four runs (balanced accuracy 0.34–0.51, chance 0.33) and compares model families for the binary task. |
| `trust.py` | The trust metrics and the TDI exactly as defined in Section IV of the paper (windowed instability, confidence drift, weighted disagreement, normalization, TDI). |
| `calib.py` | Calibration logs for the TDI normalization, in which each training bearing is predicted by models trained on the other three. No test bearing is used, so the normalization ranges are fixed before testing. |
| `metrics.py` | The main results, namely the accuracy table, trust metrics and TDI with the frozen normalization, early–late tests, Hamed–Rao modified Mann–Kendall tests, window sensitivity, case studies, and Figs. 3–6. |
| `revision.py` | ECE and Brier score, the component ablation (Table III), the weight sensitivity over 231 weightings, the temperature-threshold sensitivity, Holm and Benjamini–Hochberg corrections, the bearing-level bootstrap CIs of Table I, and the effect of the five-minute baseline period at the start of each run. Writes `results_revision.json`. |
| `fig_reliability.py` | The reliability diagram (Fig. 2). |
| `verify_figs.py` | Recomputes every plotted series from `predictions.csv` with separate, loop-based code and compares it with `figdata.json`. |
| `verify_text.py` | Recomputes the accuracy table, early–late tests, and case-study timings from `predictions.csv`. |
| `verify_revision.py` | Recomputes, without importing the analysis code, the normalization ranges, ECE and Brier scores, the ablation, all 231 weightings, the Holm and Benjamini–Hochberg corrections, the bearing-level bootstrap intervals, the temperature-threshold check, the baseline-period comparison, and the plotted values of the reliability diagram, and compares them with the saved outputs. |

## Main results (test bearings)

| Stream | Accuracy | Balanced accuracy | Mean confidence | Mean TDI |
|---|---|---|---|---|
| Vibration (H) | 91.1% | 0.64 | 0.995 | 0.051 |
| Vibration (V) | 75.8% | 0.58 | 0.991 | 0.079 |
| Temperature | 85.4% | 0.56 | 0.988 | 0.094 |
| Fused | 89.4% | 0.55 | 0.900 | 0.076 |

All results are on the 12,755 test snapshots after each run's five-minute baseline period. The majority-class baseline accuracy is 89.7%. Pairwise disagreement between streams rose from 0.20 in the first half of life to 0.31 in the second (paired t-test over the 9 test bearings, p = 0.010), and the fused TDI rose 3.3-fold from the first to the last tenth of life. On Bearing2_6, whose temperature sensor failed, the fused output stayed correct while disagreement with temperature reached 100%. The ablation shows that inter-stream disagreement carries most of the signal, and that low fused confidence is nearly as informative as the full TDI for the fused output. All values are in `results.json` and `results_revision.json`.

## Notes

- Results are deterministic, because every model uses `random_state=0`, and the bootstrap uses a fixed seed.
- The streams are replayed offline. Processing time per snapshot was measured on a 2-core 2.3 GHz Xeon CPU, not on embedded hardware.
- The first five minutes of each run are a baseline period. Vibration features are standardized against them, so predictions inside it see up to five minutes ahead. Monitoring and every reported result start after it, and `revision.py` reports the effect of including it.
- The TDI normalization ranges come only from the training bearings (`calib.py`), so after the baseline period the TDI on the test bearings is causal.
- The trust metrics need no labels. Labels are used only to report accuracy and to evaluate whether the TDI tracks end of life.

## License

MIT. See `LICENSE`. The PRONOSTIA data are not redistributed here; see the data source above for their terms.
