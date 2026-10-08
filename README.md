# Satellite anomaly detection on real OPS-SAT telemetry

An offline benchmark of **Robust Distance, Isolation Forest and a PyTorch autoencoder**
on real, annotated ESA OPS-SAT telemetry. The question is whether model complexity
improves anomaly recall at a fixed calibration false-alert budget, and whether that
operating point survives a calendar shift.

**This is segment classification, not an early-warning system.** A complete, manually
delimited segment is required before its descriptors can be scored.

## Start here

- [Measured results and figures](outputs/opssat/REPORT.md)
- [Experimental protocol](docs/protocol.md)
- [Data provenance and license](docs/data_card.md)
- [Limitations and model card](docs/model_card.md)
- [Local verification](docs/validation.md)

The downloaded data, fitted pipelines and measured outputs are present in this local
checkout. Nothing has been pushed or published. This repository's old synthetic
demonstration is retained for provenance; its scores are not real-data results.

## Main measured findings

Five-seed means, official test, all 19 descriptors:

| Model | Average precision | Recall | False positives / normal segments |
|---|---:|---:|---:|
| Robust Distance | 0.829 | 77.9% | 7.9% |
| Isolation Forest | 0.573 | 29.0% | 4.0% |
| Autoencoder | 0.759 | 60.2% | 4.5% |

The simple baseline has the best ranking and recall here, but exceeds the 5%
calibration target on test. The autoencoder offers a different operating tradeoff;
complexity does not deliver a universal improvement. On the chronological test,
full-feature false-positive rates rise to 99.7%, 34.7% and 74.0%, respectively.
This is a substantive failure to generalize, not a deployment-ready detector.
Calendar and channel composition both change. See the report for all seeds,
feature ablations, uncertainty and per-channel results; these are descriptive
comparisons, not evidence of statistically universal superiority.

## Data

Pinned **OPSSAT-AD v1**, DOI [10.5281/zenodo.12588359](https://doi.org/10.5281/zenodo.12588359),
by Bogdan Ruszczak and collaborators, CC BY 4.0. Two official files are verified
against the publisher's MD5 checksums; SHA-256 is also recorded.

- 2,123 annotated segments from 9 telemetry channels.
- 303,493 raw samples, in selected excerpts between January and June 2022.
- 19 supplied numerical segment descriptors. Channel identifiers select training
  normalization; labels, IDs, split flags and timestamps are excluded from model inputs.
- Official test: 529 segments, including 113 annotated anomalous segments.
- No invented mapping of anonymous channel codes to temperatures, voltage or attitude.
- No synthetic fallback if data are missing, corrupted or inaccessible.

## Experiment

Two predeclared protocols are evaluated separately:

1. **Official split (primary):** preserve the publisher's test partition. Divide only
   official training segments into fit, early-stopping validation and calibration,
   stratified by channel with a fixed seed.
2. **Chronological split (secondary):** fit before 27 January 2022; validate on
   27 January; calibrate from 28 January until June; test on June. Segments spanning a
   cutoff are excluded. This protocol replaces, rather than combines with, the official split.

Every model and preprocessor fits **normal fit segments only**. The autoencoder uses
normal validation for early stopping. All thresholds use a separate normal calibration
partition, targeting 5% false positives with a finite-sample upper order statistic.

Five seeds, identical partitions, full-feature versus shape-descriptor ablation and fixed
noise/missing-feature/offset sensitivities are retained. There is no test-based tuning.
The official split overlaps calendar time; only the secondary protocol tests future data.

Metrics: average precision (PR), ROC-AUC, recall, precision, F1, confusion counts and
false alerts per normal segment. Channel-day cluster bootstrap intervals and paired
comparisons acknowledge grouped recordings. They are conditional, exploratory intervals,
not guarantees for a new spacecraft.

## Run locally

Python **3.12** is the tested version. In this checkout use the isolated
`.venv-real` environment; the pre-existing `.venv` is not used or changed.

```powershell
# Already installed in this local checkout:
.\.venv-real\Scripts\python.exe -m src.opssat.run --output outputs/new_run

# Inspect the completed real-data run without training:
.\.venv-real\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1

# Unit tests:
New-Item -ItemType Directory -Force .test-runs | Out-Null
.\.venv-real\Scripts\python.exe -m pytest --basetemp .test-runs/manual-1

# Standalone inference; use only a bundle you trained or trust:
.\.venv-real\Scripts\python.exe -m src.opssat.predict --bundle outputs/opssat/models/official/full/11/IsolationForest.joblib --input data/opssat/dataset.csv --output outputs/inference.csv
```

For a fresh checkout:

```bash
python -m venv .venv-real
# Activate the environment, then:
python -m pip install -r requirements-real.txt
python -m src.opssat.run
python -m streamlit run app.py --server.address 127.0.0.1
```

`requirements-lock.txt` records the exact local resolution. The broader requirement
ranges are used by the optional CI definition. Completed experiments refuse to be
overwritten: use a new output folder to rerun. Data are downloaded only when absent;
after the first successful download, training and reporting work offline.

A reduced real-data integration run is available with
`python -m src.opssat.run --smoke --output outputs/smoke_new`.
It uses fewer epochs/seeds and **must not be cited as scientific evidence**.

## Saved evidence

`outputs/opssat/` contains per-seed metrics, segment predictions, split identities,
threshold calibration, per-channel diagnostics, paired uncertainty, training curves,
figures and a generated report. All 60 model/preprocessor/threshold bundles are saved
locally under `models/` and excluded from Git. Every bundle is reloaded and checked for
exact score agreement during the run.

`manifest.json` records the actual source hashes (including uncommitted local code),
configuration, data checksums, dependency versions and output hashes.
`python -m src.opssat.verify --output outputs/opssat` checks these products.

## Structure

```text
configs/opssat.json       Frozen experiment choices
src/opssat/              Real-data loading, training, calibration, evaluation, reporting
src/models/              Reused PyTorch autoencoder and legacy IF wrapper
src/utils/               Legacy synthetic preprocessing (corrected physical transforms)
tests/                   Leakage, calibration, numerical and regression tests
docs/                    Protocol, data/model cards and local verification
data/opssat/              Official CSVs, local only
outputs/opssat/           Measured results and local model bundles
app.py                   Read-only results and raw-segment review
```

## Interpretation boundaries

A segment label is not a validated failure diagnosis. Full-segment descriptors and
curated boundaries do not support detection-delay or false-alerts-per-day claims.
The excerpts are not a continuous representative mission stream. Channels share only
a small number of recording days; bootstrapping does not create additional missions.
The chronological experiment changes both the calendar and channel mix, so performance
changes cannot be attributed solely to temporal drift. Feature perturbations are not
a physical spacecraft fault model. No deployment, safety or regulatory claim is made.

The notebooks and old `results/` figures describe the historical synthetic prototype.
They are not part of the real-data benchmark and should not be compared directly with it.

## References

- Ruszczak, Kotowski, Evans and Nalepa. *The OPS-SAT benchmark for detecting anomalies
  in satellite telemetry*. [Scientific Data](https://doi.org/10.1038/s41597-025-05035-3).
- [Official code](https://github.com/kplabs-pl/OPS-SAT-AD).
- [Pinned dataset](https://doi.org/10.5281/zenodo.12588359), CC BY 4.0.
