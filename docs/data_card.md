# Data card

## Source and attribution

OPSSAT-AD v1, Zenodo record 12588359, published 29 June 2024.
Creator: Bogdan Ruszczak. Contributors: Krzysztof Kotowski, David Evans, Jakub Nalepa.
License: Creative Commons Attribution 4.0 (CC BY 4.0), as recorded by the Zenodo API.
https://doi.org/10.5281/zenodo.12588359
https://creativecommons.org/licenses/by/4.0/

The dataset contains telemetry acquired aboard ESA OPS-SAT. The provider extracted
statistical descriptors from manually delimited and labeled signal segments.
Here, “synthetic features” in the provider description means computed descriptors,
not simulated telemetry. A newer dataset record exists; v1 is deliberately pinned
for immutable source checksums and an explicit reproduction target.

| File | Bytes | Publisher MD5 |
|---|---:|---|
| dataset.csv | 507568 | c12fb83863afa4463dec07303a20bb14 |
| segments.csv | 17970946 | 1f4b6ffd0359efac96a6698ff557e0f9 |

No input file is modified. A local provenance file additionally records SHA-256.
Downloads come from the official Zenodo record; there is no alternate synthetic source.

## Contents actually inspected

2,123 feature rows, 9 channels, 434 anomalous and 1,689 normal segments.
Raw file: 303,493 observations. Dates: 4 January to 2 June 2022, with gaps.
Official training: 1,594 segments (321 anomalous); official test:
529 segments (113 anomalous). These prevalences describe curated excerpts only.

Raw and descriptor IDs, labels, channel IDs and provider partition flags are checked
for agreement. Dates are read from raw telemetry, not inferred from row order.
The code uses the provider's split flags and records every subsequent partition.

## What is unavailable

A continuous operational sampling frame, complete nominal mission exposure time,
validated anomaly onset/failure times and a verified mapping of each channel to a
physical sensor/unit are not supplied by this project. We do not invent them.
Scores therefore support offline segment classification, not daily alarm rates,
fault diagnosis, warning lead time or real mission risk.

## Transformations

Supplied numerical descriptors are signed-log transformed and robust-scaled using
normal fit data only. A shape ablation removes seven level/variance descriptors.
No raw signal modification is made. Feature-space perturbations are evaluation-only.
Local raw data are excluded from Git and remain available in data/opssat.
