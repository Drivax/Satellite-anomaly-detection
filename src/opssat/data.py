"""Pinned real data, validated schema, and explicit experimental partitions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

RECORD = "12588359"
FILES = {"dataset.csv": "c12fb83863afa4463dec07303a20bb14",
         "segments.csv": "1f4b6ffd0359efac96a6698ff557e0f9"}
FEATURES = (
    "sampling", "duration", "len", "mean", "var", "std", "kurtosis", "skew",
    "n_peaks", "smooth10_n_peaks", "smooth20_n_peaks", "diff_peaks", "diff2_peaks",
    "diff_var", "diff2_var", "gaps_squared", "len_weighted", "var_div_duration", "var_div_len",
)
# Predeclared ablation removing level/variance, not a claim of scale invariance.
SHAPE = tuple(x for x in FEATURES if x not in {
    "mean", "var", "std", "diff_var", "diff2_var", "var_div_duration", "var_div_len"})


def digest(path: Path, algorithm: str = "sha256") -> str:
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(folder: Path) -> dict:
    """Atomic official downloads; checksums are published by Zenodo. No fallback."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    provenance = {"record": RECORD, "doi": f"10.5281/zenodo.{RECORD}",
                  "license": "CC-BY-4.0", "files": {}}
    for name, md5 in FILES.items():
        path = folder / name
        url = f"https://zenodo.org/records/{RECORD}/files/{name}?download=1"
        if not path.exists():
            temporary = path.with_suffix(".download")
            with urllib.request.urlopen(url, timeout=120) as source, temporary.open("wb") as target:
                while block := source.read(1024 * 1024):
                    target.write(block)
            if digest(temporary, "md5") != md5:
                temporary.unlink()
                raise ValueError(f"Checksum mismatch for {name}")
            temporary.replace(path)
        if digest(path, "md5") != md5:
            raise ValueError(f"Checksum mismatch: {path}; refusing altered data")
        provenance["files"][name] = {"url": url, "md5": md5, "sha256": digest(path),
                                      "bytes": path.stat().st_size}
    (folder / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return provenance


def load(folder: Path) -> pd.DataFrame:
    for name, expected in FILES.items():
        if digest(Path(folder) / name, "md5") != expected:
            raise ValueError(f"Invalid pinned input: {name}")
    frame = pd.read_csv(Path(folder) / "dataset.csv")
    raw = pd.read_csv(Path(folder) / "segments.csv")
    if frame.segment.duplicated().any() or not set(frame.anomaly).issubset({0, 1}):
        raise ValueError("Invalid segment identities/labels")
    if not set(frame.train).issubset({0, 1}):
        raise ValueError("Invalid official partition")
    if not np.isfinite(frame[list(FEATURES)].to_numpy(float)).all():
        raise ValueError("Nonfinite dataset features")
    if set(frame.segment) != set(raw.segment):
        raise ValueError("Raw and feature identities disagree")
    raw["timestamp"] = pd.to_datetime(raw.timestamp, utc=True)
    groups = raw.groupby("segment")
    for field in ("anomaly", "train", "channel"):
        if (groups[field].nunique() != 1).any():
            raise ValueError(f"Mixed {field} in segment")
        if not groups[field].first().sort_index().equals(frame.set_index("segment")[field].sort_index()):
            raise ValueError(f"Raw/feature {field} mismatch")
    bounds = groups.timestamp.agg(start="min", end="max")
    frame = frame.merge(bounds, on="segment", validate="one_to_one")
    frame["cluster"] = frame.channel + "/" + frame.start.dt.strftime("%Y-%m-%d")
    return frame.sort_values("segment").reset_index(drop=True)


def partition(frame: pd.DataFrame, protocol: str, settings: dict) -> pd.DataFrame:
    result = frame.copy()
    result["role"] = "unused"
    if protocol == "official":
        result.loc[result.train.eq(0), "role"] = "test"
        # Within official training only. Not chronological; no labels/scores used.
        rng = np.random.default_rng(settings["split_seed"])
        for _, group in result[result.train.eq(1)].groupby("channel", sort=True):
            ids = rng.permutation(group.sort_values("segment").index)
            a, b = int(.70 * len(ids)), int(.85 * len(ids))
            result.loc[ids[:a], "role"] = "fit"
            result.loc[ids[a:b], "role"] = "validation"
            result.loc[ids[b:], "role"] = "calibration"
    elif protocol == "chronological":
        a, b, c = [pd.Timestamp(x, tz="UTC") for x in settings["chronological_boundaries"]]
        if not a < b < c:
            raise ValueError("Chronological boundaries must increase")
        for role, mask in (
            ("fit", result.end.lt(a)),
            ("validation", result.start.ge(a) & result.end.lt(b)),
            ("calibration", result.start.ge(b) & result.end.lt(c)),
            ("test", result.start.ge(c)),
        ):
            result.loc[mask, "role"] = role
        # Straddling segments remain unused; never split an annotated segment.
    else:
        raise ValueError(f"Unknown protocol {protocol}")
    for role in ("fit", "validation", "calibration"):
        if len(result[result.role.eq(role) & result.anomaly.eq(0)]) < 5:
            raise ValueError(f"Too few normal {role} segments")
    if result[result.role.eq("test")].anomaly.nunique() != 2:
        raise ValueError("Test requires both classes")
    return result


class SegmentPreprocessor:
    """Signed-log then robust channel scaling using normal FIT rows exclusively.

    Sparse/unseen channels use pooled statistics. Metadata never enters model
    inputs. Missing values use the training median; test extremes are not clipped.
    """
    def __init__(self, features: tuple[str, ...]):
        if not features or not set(features).issubset(FEATURES):
            raise ValueError("Only documented telemetry features are allowed")
        self.features = tuple(features)

    def _array(self, frame):
        x = frame[list(self.features)].to_numpy(float)
        return np.sign(x) * np.log1p(np.abs(x))

    @staticmethod
    def _stats(x):
        return np.median(x, axis=0), np.quantile(x, .75, axis=0) - np.quantile(x, .25, axis=0)

    def fit(self, frame):
        if frame.empty or not frame.anomaly.eq(0).all() or not frame.role.eq("fit").all():
            raise ValueError("Preprocessor requires normal fit rows only")
        x = self._array(frame)
        if not np.isfinite(x).all():
            raise ValueError("Training features must be finite")
        center, scale = self._stats(x)
        scale = np.maximum(scale, np.maximum(np.std(x, axis=0) * .01, 1e-12))
        self.pooled = center, scale
        self.by_channel = {}
        for channel in sorted(frame.channel.unique()):
            subset = x[frame.channel.eq(channel).to_numpy()]
            if len(subset) >= 10:
                c, s = self._stats(subset)
                self.by_channel[channel] = c, np.maximum(s, scale * .01)
        return self

    def transform(self, frame):
        x = self._array(frame)
        for channel in frame.channel.unique():
            mask = frame.channel.eq(channel).to_numpy()
            center, scale = self.by_channel.get(channel, self.pooled)
            block = np.where(np.isfinite(x[mask]), x[mask], center)
            x[mask] = (block - center) / scale
        return x.astype(np.float32)
