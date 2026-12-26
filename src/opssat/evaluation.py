"""Segment metrics, fixed false-alarm calibration and paired cluster intervals."""
import math

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def threshold_from_normals(scores, alpha):
    """Finite-sample upper order statistic; alert iff score > threshold.

    Coverage would require exchangeable normal calibration/test scores. The
    temporal-shift experiment deliberately does not assume that guarantee.
    """
    x = np.asarray(scores, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or not 0 < alpha < 1:
        raise ValueError("Finite normal calibration scores and 0 < alpha < 1 required")
    rank = math.ceil((len(x) + 1) * (1 - alpha))
    return float(np.sort(x)[rank - 1]) if rank <= len(x) else float("inf")


def metrics(labels, scores, threshold):
    y, s = np.asarray(labels, int), np.asarray(scores, float)
    if y.shape != s.shape or not len(y) or not np.isfinite(s).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid binary labels/scores")
    p = s > threshold
    tp, fp = int(np.sum(p & (y == 1))), int(np.sum(p & (y == 0)))
    fn, tn = int(np.sum(~p & (y == 1))), int(np.sum(~p & (y == 0)))
    recall = tp / (tp + fn) if tp + fn else np.nan
    precision = tp / (tp + fp) if tp + fp else 0.
    both_classes = len(np.unique(y)) == 2
    return dict(segments=len(y), anomalies=int(y.sum()), tp=tp, fp=fp, fn=fn, tn=tn,
                precision=precision, recall=recall, f1=2 * tp / max(1, 2 * tp + fp + fn),
                false_positive_rate=fp / (fp + tn) if fp + tn else np.nan,
                average_precision=float(average_precision_score(y, s)) if both_classes else np.nan,
                roc_auc=float(roc_auc_score(y, s)) if both_classes else np.nan)


def cluster_intervals(frame, repetitions=1000, seed=20261008):
    """Paired channel-day resampling, shared across seeds/models and feature sets.

    Channels/days are not independent missions; intervals are descriptive and
    conditional on this dataset. Training-seed uncertainty is summarized separately.
    """
    import pandas as pd
    names = ["average_precision", "recall", "false_positive_rate", "f1"]
    samples, point = {}, {}
    keys = ["feature_set", "model"]
    groups = {}
    for key, g in frame.groupby(keys, sort=True):
        panels = []
        for _, f in g.groupby("seed", sort=True):
            f = f.sort_values("segment").reset_index(drop=True)
            panels.append(f)
        groups[key] = panels
        measured = [metrics(f.anomaly, f.score, f.threshold.iloc[0]) for f in panels]
        point[key] = {name: np.mean([row[name] for row in measured]) for name in names}
        samples[key] = []
    reference = next(iter(groups.values()))[0]
    cluster_ids = sorted(reference.cluster.unique())
    blocks = [np.flatnonzero(reference.cluster.eq(c)) for c in cluster_ids]
    for panels in groups.values():
        for f in panels:
            if not f.segment.equals(reference.segment) or not f.cluster.equals(reference.cluster):
                raise ValueError("Bootstrap requires identical paired test segments")
    rng = np.random.default_rng(seed)
    for _ in range(repetitions):
        ids = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        for key, panels in groups.items():
            measured = [metrics(f.anomaly.to_numpy()[ids], f.score.to_numpy()[ids], f.threshold.iloc[0]) for f in panels]
            samples[key].append([np.mean([r[n] for r in measured]) for n in names])
    rows, contrasts = [], []
    for key, values in samples.items():
        arr = np.array(values)
        for j, metric in enumerate(names):
            valid = arr[np.isfinite(arr[:, j]), j]
            lo, hi = np.quantile(valid, [.025, .975]) if len(valid) else [np.nan, np.nan]
            rows.append(dict(feature_set=key[0], model=key[1], metric=metric, mean=point[key][metric],
                             lower=lo, upper=hi, valid_bootstraps=len(valid), clusters=len(blocks)))
        for base in [(key[0], "RobustDistance"), ("shape", key[1])]:
            if base == key or base not in samples:
                continue
            diff = arr - np.array(samples[base])
            for j, metric in enumerate(names):
                valid = diff[np.isfinite(diff[:, j]), j]
                lo, hi = np.quantile(valid, [.025, .975]) if len(valid) else [np.nan, np.nan]
                contrasts.append(dict(left=f"{key[0]}/{key[1]}", right=f"{base[0]}/{base[1]}",
                                      metric=metric, difference=point[key][metric]-point[base][metric],
                                      lower=lo, upper=hi, valid_bootstraps=len(valid)))
    return pd.DataFrame(rows), pd.DataFrame(contrasts)
