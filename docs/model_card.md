# Model card

## Intended use

Research/portfolio study of offline anomaly ranking and classification on complete,
curated OPS-SAT telemetry segments. Compare simple and neural methods with independent
false-alert calibration. Review false positives and misses with the local dashboard.

## Inputs and outputs

Inputs: the exact documented numerical descriptor schema plus a channel ID for fitted
normalization. No annotation or split flag is required at prediction time.
Output: anomaly score, saved threshold and binary alert per supplied segment.

Every saved bundle includes model, feature order, fitted preprocessing and threshold.
Only load local/trusted joblib bundles; serialized Python models can execute code.

## Training and validation

Normal fit data only. Separate normal validation controls neural early stopping;
separate normal calibration determines the threshold for all models.
The official split and the additional calendar split are independent experiments.
All five seeds are retained. No score threshold is selected on test labels.

## Evaluation

Read the generated outputs/opssat/REPORT.md and measured CSVs. The comparative study
can finish even if a simple method is best or calendar shift breaks the false-alert
target. There is no promised F1, “optimal policy” or deployment recommendation.

## Limitations

- Selection and manual delimitation of segments are privileged curation.
- Supplied full-segment descriptors prevent causal online timing claims.
- Model performance on another satellite is untested.
- Official train/test share calendar periods and channels.
- Calendar shift includes a change in channel composition and few sampled days.
- Low normal sample counts trigger pooled scaling, potentially inappropriate for a channel.
- Label errors, correlated segments, class prevalence changes and missing mission
  exposure limit generalization and uncertainty estimates.
- Noise/offset/missing-feature probes are mathematical sensitivities, not validated
  thermal, electrical, RF or attitude failures.
- The 5% calibration false-positive target is not an operational guarantee.

## Legacy prototype

Old notebooks and results are synthetic. Their unverified physical feature names and
performance claims should not be used as evidence for the real-data models.
The reusable autoencoder was corrected for weighted-loss normalization and preservation
of feature weights when saving/loading. Legacy physical derived quantities are now
computed before scaling; the SNR flag is named low_snr_proxy.
