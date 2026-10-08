# Local verification - 8 October 2026

Environment: Windows, Python 3.12.14, isolated `.venv-real`; exact packages in
`requirements-lock.txt`. The pre-existing `.venv` was preserved.

## Completed checks

- 97 unit/regression tests passed (JUnit evidence: `outputs/tests.xml`). Tests cover
  split isolation, metadata exclusion, normal-only fitting, threshold order statistics,
  paired bootstrap identities, weighted loss and model serialization, and causal
  preprocessing. Two earlier attempts encountered temporary-directory setup errors;
  creating `.test-runs` and using a dedicated basetemp resolved them.
- Real-data reduced integration run completed both protocols, all models and feature sets.
- Full experiment fitted 60 bundles: 2 protocols x 2 feature sets x 5 seeds x 3 models.
  Each saved pipeline was reloaded and its test scores matched exactly.
- Standalone saved Isolation Forest inference reproduced all 529 official test decisions
  (scores matched within 1e-14 relative tolerance after CSV serialization).
- Streamlit AppTest completed the official view, chronological view, shape ablation and
  false-alert filter without exceptions. Raw telemetry plots are connected to real data.
- Figures inspected visually. A typography/encoding issue was corrected; experiment
  rerun without changing numerical modeling choices.
- `git diff --check` passed.

- Independent full rerun reproduced all segment predictions, splits, calibration,
  per-channel metrics and evaluation metrics exactly; elapsed timings are excluded.

## Reproduce

From the repository root:

```powershell
New-Item -ItemType Directory -Force .test-runs | Out-Null
.\.venv-real\Scripts\python.exe -m pytest --basetemp .test-runs/manual-2
.\.venv-real\Scripts\python.exe -m src.opssat.verify
.\.venv-real\Scripts\python.exe -m src.opssat.run --output outputs/reproduction
```

Use a new output folder for each completed experiment. The initial execution is retained
locally in `outputs/opssat_initial` (ignored by Git), the corrected canonical result in
`outputs/opssat`. Raw data, fitted bundles and virtual environments remain local.
The verifier checks all products and the source files recorded at training time.
Documentation and the viewer are not covered by those training-source hashes.

## Limits of validation

The CI workflow is supplied locally but has not run on GitHub. Linux and other Python
versions have not been tested. No PR, push or deployment was performed. Unit-test
coverage does not cover every orchestration branch; the real-data integration runs
provide separate end-to-end evidence. Tests and deterministic runs validate the
implementation, not spacecraft deployment safety or performance on another mission.
