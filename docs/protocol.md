# OPS-SAT protocol

The config is saved into each run before fitting any detector. The primary analysis is
official/full. The chronological protocol, shape ablation and feature sensitivities
are specified in advance of model outcomes. This is a local experimental declaration,
not a preregistration in an independent public registry.

## Experimental unit and eligibility

A row is a complete, manually delimited univariate telemetry segment. We use the 19
provider-computed descriptors in dataset.csv and link segments.csv for dates and
inspection. A model cannot compute these final descriptors before the segment ends.
No continuous-time detection or event-onset latency is claimed.

The official data split is kept intact. Within official training, a deterministic
70/15/15 split is made separately by channel using RNG seed 20261008. This split
does not inspect labels or model scores. Anomalous training, validation and calibration
rows are retained in the split manifest but excluded from normal-only fitting,
early stopping and threshold calibration. Only test includes both classes for scoring.

The secondary calendar boundaries are 2022-01-27, 2022-01-28 and 2022-06-01 (UTC).
Fit segments end strictly before the first boundary. Validation and calibration must
start and end within their declared interval; test starts at or after the third.
Boundary-crossing segments remain unused. No official-test holdout guarantee is
claimed for this separate chronological protocol.

## Features and normalizer

Full uses the 19 official descriptors. Shape removes mean, var, std, diff_var,
diff2_var, var_div_duration and var_div_len. This is an ablation, not a sensor model.

Apply sign(x)*log(1+abs(x)), then subtract training-normal median and divide by IQR.
Channel-specific statistics require at least 10 normal fit rows; otherwise use pooled
normal-fit statistics. Small scales have a training-derived floor. Missing descriptors
at inference are filled by the appropriate training median. No test clipping,
refitting, channel-label encoding or class-prior adjustment is performed.

This normalization is a modeling choice and is itself a limitation when a channel's
nominal regime shifts. Shape, scaling and model choices were not selected by test AP.

## Models

- RobustDistance: maximum absolute robust-scaled feature.
- IsolationForest: 200 trees, max_samples=auto, contamination=auto, one CPU thread.
  Its built-in classification cutoff is never used.
- Autoencoder: input -> 32 -> 16 -> 4 -> 16 -> 32 -> input, ReLU hidden layers;
  Adam lr=0.001, weight decay=1e-5, batch=64, at most 120 epochs, patience=15,
  validation-based scheduler. Reconstruction MSE is the score.

Training seeds: 11, 23, 37, 51, 71. CPU deterministic PyTorch. Minibatches may shuffle
within normal fit data; this is not a temporal split and does not leak holdout data.

## Operating point

For n normal calibration scores and alpha=.05, choose order statistic
ceil((n+1)*(1-alpha)); predict anomaly when score > threshold. If the rank exceeds n,
the threshold is infinity and the scientific runner refuses the insufficient sample.
Ties are conservative. Validation is used only for early stopping, calibration only
for cutoffs. Exchangeability is not assumed under chronological distribution shift;
the 5% calibration target need not hold on test.

## Inference and comparisons

Report all seeds and models without picking a test winner for deployment. Metrics are
computed per seed, then averaged (not from a seed ensemble). Bootstrap resamples
channel-day clusters jointly across all compared models/features, retaining each
segment's predictions across seeds; 1000 replicates, marginal percentile intervals.
Per-seed metrics are retained to inspect algorithm variability separately.
These conditional intervals do not quantify all training/data/model uncertainty.
Small and correlated channel/day groups limit precision.

Paired contrasts compare each model with RobustDistance and full with shape. They are
exploratory and have no multiplicity correction. AP's no-skill reference is test
prevalence, which differs between protocols. Normal-only or anomaly-only channel AP
and ROC-AUC are undefined, retained as blank rather than set to an artificial score.

## Stress tests

No retraining or recalibration. On standardized descriptors: independent Gaussian
noise sigma=.1, 20% descriptor removal with training-median imputation, constant
offset +.5. Shared perturbation RNG makes comparisons paired. These do not preserve
the physical relationships between descriptors and must not be called spacecraft
failure simulations.

## Stopping rule

A reproducible run, honest negative findings, independent calibration and verified
artifacts complete this study. No additional architecture or tuning is justified by
the held-out results.
