# OPS-SAT real-data benchmark

Generated from metrics.csv and intervals.csv. Complete-segment offline classification; not continuous monitoring, early warning or flight validation.

## Measured results

5 seed means (not an ensemble). Thresholds are fitted to independent normal calibration segments at a 5% target. That target is not a guarantee under distribution shift.

| Protocol | Features | Model | AP | Recall | False-positive rate | F1 |
|---|---|---|---:|---:|---:|---:|
| chronological | full | Autoencoder | 0.560 | 0.974 | 0.740 | 0.526 |
| chronological | full | IsolationForest | 0.261 | 0.172 | 0.347 | 0.173 |
| chronological | full | RobustDistance | 0.375 | 1.000 | 0.997 | 0.461 |
| chronological | shape | Autoencoder | 0.561 | 0.975 | 0.775 | 0.515 |
| chronological | shape | IsolationForest | 0.293 | 0.171 | 0.235 | 0.199 |
| chronological | shape | RobustDistance | 0.375 | 1.000 | 0.997 | 0.461 |
| official | full | Autoencoder | 0.759 | 0.602 | 0.045 | 0.678 |
| official | full | IsolationForest | 0.573 | 0.290 | 0.040 | 0.401 |
| official | full | RobustDistance | 0.829 | 0.779 | 0.079 | 0.752 |
| official | shape | Autoencoder | 0.702 | 0.542 | 0.045 | 0.629 |
| official | shape | IsolationForest | 0.715 | 0.473 | 0.029 | 0.597 |
| official | shape | RobustDistance | 0.831 | 0.788 | 0.075 | 0.764 |

![Performance](figures/performance.png)

## Scope and limitations

- Official: predefined provider train/test split; internal channel-stratified split of training only. Fit, early stopping, and threshold calibration use normal segments exclusively. Official train/test overlap in calendar time.
- Chronological: before 27 January 2022 for fit, 27 January for validation, 28 January-May for calibration, June for test. This independent secondary protocol replaces the official partition. Boundary-straddling segments are excluded.
- Supplied summary features require a complete, manually delimited segment. Segment boundaries are privileged curation: neither latency nor false alarms per day can be inferred from these selected excerpts.
- Channel-day bootstrap intervals account partially for grouped recordings, not mission-level generalization. Small numbers of recording days and channels limit inference; paired intervals are marginal, exploratory.
- The shape feature ablation removes level and variance descriptors; it is not a calibrated physical model.
- Noise, missing descriptors and offsets are feature-space sensitivities, not simulated spacecraft failures.
- No model was selected or retuned on test scores. Negative results and all seeds are retained.
- Sparse or unseen channels use pooled training scaling; see per-channel diagnostics and prediction metadata.

![Precision-recall](figures/precision_recall.png)

![Sensitivity](figures/robustness.png)

## Evidence

See splits.csv, calibration.csv, predictions.csv, channel_metrics.csv, paired_comparisons.csv, training.csv and manifest.json. The manifest records source/data/package versions and all artifact hashes.
