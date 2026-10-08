"""One local command: verify/download data, train, evaluate, save and report."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import FEATURES, SHAPE, download, load, partition, SegmentPreprocessor, digest
from .evaluation import threshold_from_normals, metrics, cluster_intervals
from .models import SegmentDetector, perturb

MODELS = ("RobustDistance", "IsolationForest", "Autoencoder")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def run(data_dir, output, config, smoke=False):
    data_dir, output, config = Path(data_dir), Path(output), Path(config)
    settings = json.loads(config.read_text(encoding="utf-8"))
    if settings["dataset_record"] != "12588359":
        raise ValueError("This pipeline is pinned to OPS-SAT-AD v1")
    if smoke:
        settings.update(seeds=[11], epochs=3, bootstrap_repetitions=20, if_trees=20)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError("Completed run exists. Use a new output directory; do not overwrite evidence.")
    provenance = download(data_dir)
    frame = load(data_dir)
    # This declaration is saved BEFORE fitting any model.
    write_json(output / "protocol.json", dict(settings=settings, smoke=smoke,
        created_utc=datetime.now(timezone.utc).isoformat(),
        feature_sets={"full": FEATURES, "shape": SHAPE},
        models=MODELS, unit="complete annotated segment; offline classification",
        primary="official/full; chronological and shape are prespecified secondary analyses"))
    records, predictions, training, calibration, splits, channels = [], [], [], [], [], []
    started = time.perf_counter()
    for protocol in settings["protocols"]:
        panel = partition(frame, protocol, settings)
        split = panel[["segment", "channel", "cluster", "start", "end", "anomaly", "train", "role"]].copy()
        split["protocol"] = protocol
        splits.append(split)
        normal = panel.anomaly.eq(0)
        fit = panel[panel.role.eq("fit") & normal]
        val = panel[panel.role.eq("validation") & normal]
        cal = panel[panel.role.eq("calibration") & normal]
        test = panel[panel.role.eq("test")]
        for feature_set in settings["feature_sets"]:
            features = FEATURES if feature_set == "full" else SHAPE
            preprocessor = SegmentPreprocessor(features).fit(fit)
            xfit, xval, xcal, xtest = [preprocessor.transform(f) for f in (fit, val, cal, test)]
            for seed in settings["seeds"]:
                for name in MODELS:
                    print(f"{protocol}/{feature_set}/{seed}/{name}", flush=True)
                    tick = time.perf_counter()
                    with threadpool_limits(limits=1):
                        detector = SegmentDetector(name, len(features), settings, seed).fit(xfit, xval)
                        cal_scores = detector.score(xcal)
                        threshold = threshold_from_normals(cal_scores, settings["false_positive_target"])
                        if not np.isfinite(threshold):
                            raise ValueError("Not enough calibration normals for requested false-alarm target")
                        fit_seconds = time.perf_counter() - tick
                        tags = dict(protocol=protocol, feature_set=feature_set, model=name, seed=seed)
                        calibration.append(dict(**tags, normals=len(cal), threshold=threshold,
                            observed_fpr=float(np.mean(cal_scores > threshold))))
                        model_path = output / "models" / protocol / feature_set / str(seed) / f"{name}.joblib"
                        model_path.parent.mkdir(parents=True, exist_ok=True)
                        bundle = dict(detector=detector, preprocessor=preprocessor, threshold=threshold,
                                      features=features, tags=tags, input_sha256=provenance["files"]["dataset.csv"]["sha256"])
                        joblib.dump(bundle, model_path)
                        # Trusted artifact created by this process. Never load arbitrary uploaded pickles.
                        restored = joblib.load(model_path)
                        original_scores = detector.score(xtest)
                        np.testing.assert_allclose(
                            restored["detector"].score(restored["preprocessor"].transform(test)),
                            original_scores, rtol=0, atol=0)
                        for condition in settings["robustness"]:
                            tick = time.perf_counter()
                            scores = detector.score(perturb(xtest, condition))
                            elapsed = time.perf_counter() - tick
                            records.append(dict(**tags, condition=condition, threshold=threshold,
                                fit_seconds=fit_seconds, score_seconds=elapsed,
                                **metrics(test.anomaly, scores, threshold)))
                            if condition == "clean":
                                pred = test[["segment", "channel", "cluster", "start", "end", "anomaly"]].copy()
                                for key, value in tags.items():
                                    pred[key] = value
                                pred["score"], pred["threshold"] = scores, threshold
                                pred["prediction"] = (scores > threshold).astype(int)
                                pred["channel_scaling"] = np.where(test.channel.isin(preprocessor.by_channel), "channel", "pooled_fallback")
                                predictions.append(pred)
                                for channel, g in pred.groupby("channel"):
                                    channels.append(dict(**tags, channel=channel, **metrics(g.anomaly, g.score, threshold)))
                        if name == "Autoencoder":
                            training.extend(dict(**tags, epoch=i+1, train_loss=t, validation_loss=v)
                                for i, (t, v) in enumerate(zip(detector.model.train_losses_, detector.model.val_losses_)))
    pd.DataFrame(records).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(calibration).to_csv(output / "calibration.csv", index=False)
    pd.DataFrame(training).to_csv(output / "training.csv", index=False)
    pd.DataFrame(channels).to_csv(output / "channel_metrics.csv", index=False)
    pd.concat(splits, ignore_index=True).to_csv(output / "splits.csv", index=False)
    predictions = pd.concat(predictions, ignore_index=True)
    predictions.to_csv(output / "predictions.csv", index=False)
    interval_frames, contrast_frames = [], []
    for protocol, group in predictions.groupby("protocol"):
        print(f"Paired cluster uncertainty: {protocol}", flush=True)
        intervals, contrasts = cluster_intervals(group, settings["bootstrap_repetitions"])
        intervals["protocol"], contrasts["protocol"] = protocol, protocol
        interval_frames.append(intervals)
        contrast_frames.append(contrasts)
    pd.concat(interval_frames, ignore_index=True).to_csv(output / "intervals.csv", index=False)
    pd.concat(contrast_frames, ignore_index=True).to_csv(output / "paired_comparisons.csv", index=False)
    from .report import report
    report(output)
    source_files = sorted([*Path("src").rglob("*.py"), config, Path("requirements-real.txt")])
    source_hashes = {str(p.as_posix()): digest(p) for p in source_files if p.is_file()}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    manifest = dict(completed_utc=datetime.now(timezone.utc).isoformat(), git_head=commit,
        source_sha256=source_hashes, settings=settings, smoke=smoke,
        python=platform.python_version(), platform=platform.platform(),
        packages={p: importlib.metadata.version(p) for p in
            ("numpy", "pandas", "scikit-learn", "torch", "matplotlib", "joblib")},
        data=provenance, segments=len(frame), raw_samples=303493,
        duration_seconds=time.perf_counter()-started, roundtrip="exact predictions for every saved pipeline",
        products_sha256={str(p.relative_to(output).as_posix()): digest(p) for p in sorted(output.rglob("*"))
                         if p.is_file() and p.name != "manifest.json"})
    write_json(output / "manifest.json", manifest)
    print(f"Complete: {output.resolve()}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/opssat"))
    parser.add_argument("--output", type=Path, default=Path("outputs/opssat"))
    parser.add_argument("--config", type=Path, default=Path("configs/opssat.json"))
    parser.add_argument("--smoke", action="store_true", help="Integration only; never scientific evidence")
    args = parser.parse_args()
    run(args.data_dir, args.output, args.config, args.smoke)


if __name__ == "__main__":
    main()
