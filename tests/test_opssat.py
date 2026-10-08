"""Information-boundary and numerical tests; synthetic fixtures are not evidence."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.opssat.data import SegmentPreprocessor, FEATURES, partition
from src.opssat.evaluation import threshold_from_normals, metrics, cluster_intervals
from src.opssat.models import perturb
from src.models.autoencoder import SatelliteAutoencoder
from src.utils.preprocessing import preprocess_pipeline, add_physics_features, FEATURE_COLUMNS


def fixture_frame():
    rng = np.random.default_rng(21)
    n = 200
    d = pd.DataFrame(rng.uniform(.1, 10, (n, len(FEATURES))), columns=FEATURES)
    d["segment"], d["channel"], d["anomaly"], d["train"] = np.arange(n), "C1", 0, 1
    d.loc[180:, "train"] = 0
    d.loc[::9, "anomaly"] = 1
    d["start"] = pd.date_range("2022-01-01", periods=n, freq="D", tz="UTC")
    d["end"] = d.start + pd.Timedelta(hours=1)
    d["cluster"] = d.channel + "/" + d.start.dt.strftime("%Y-%m-%d")
    return d


def settings():
    return json.loads(Path("configs/opssat.json").read_text())


def test_official_test_untouched_and_splits_deterministic():
    d = fixture_frame()
    a, b = partition(d, "official", settings()), partition(d.sample(frac=1), "official", settings())
    assert a.set_index("segment").role.equals(b.set_index("segment").role.reindex(a.segment))
    assert set(a.loc[a.role.eq("test"), "segment"]) == set(d.loc[d.train.eq(0), "segment"])
    assert set(a.role) == {"fit", "validation", "calibration", "test"}


def test_time_split_strict_boundaries_and_straddler_exclusion():
    d = fixture_frame()
    c = settings()
    c["chronological_boundaries"] = ["2022-02-01", "2022-03-01", "2022-04-01"]
    d.loc[0, "start"], d.loc[0, "end"] = pd.Timestamp("2022-01-31", tz="UTC"), pd.Timestamp("2022-02-02", tz="UTC")
    a = partition(d, "chronological", c)
    assert a.loc[0, "role"] == "unused"
    for left, right in zip(["fit", "validation", "calibration"], ["validation", "calibration", "test"]):
        assert a.loc[a.role.eq(left), "end"].max() < a.loc[a.role.eq(right), "start"].min()


def test_scaler_never_accepts_test_or_anomalies():
    d = fixture_frame()
    d["role"] = "fit"
    with pytest.raises(ValueError, match="normal fit"):
        SegmentPreprocessor(FEATURES).fit(d)
    normal = d[d.anomaly.eq(0)].copy()
    normal["role"] = "test"
    with pytest.raises(ValueError, match="normal fit"):
        SegmentPreprocessor(FEATURES).fit(normal)


def test_metadata_does_not_enter_inputs_and_unseen_channel_missing_is_finite():
    d = fixture_frame()
    d["role"] = "fit"
    pre = SegmentPreprocessor(FEATURES).fit(d[d.anomaly.eq(0)])
    before = pre.transform(d)
    changed = d.assign(anomaly=1-d.anomaly, train=0, segment=10000+d.segment, role="test")
    np.testing.assert_array_equal(before, pre.transform(changed))
    changed["channel"] = "UNSEEN"
    changed["mean"] = np.nan
    assert np.isfinite(pre.transform(changed)).all()
    with pytest.raises(ValueError, match="documented"):
        SegmentPreprocessor(("anomaly",))


def test_threshold_budget_ties_and_too_small_sample():
    x = np.arange(100, dtype=float)
    threshold = threshold_from_normals(x, .05)
    assert threshold == 95.
    assert np.mean(x > threshold) <= .05
    assert threshold_from_normals(np.ones(100), .05) == 1
    assert threshold_from_normals([1, 2], .05) == np.inf
    with pytest.raises(ValueError):
        threshold_from_normals([np.nan], .05)


def test_metrics_from_hand_and_single_class():
    m = metrics([0, 0, 1, 1], [0, 2, 3, 1], 1.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["recall"] == m["false_positive_rate"] == m["precision"] == .5
    assert np.isnan(metrics([0, 0], [0, 1], .5)["roc_auc"])


def test_paired_cluster_bootstrap_identical_models_have_zero_difference():
    rows = []
    for name in ("RobustDistance", "Autoencoder"):
        for seed in (11, 23):
            for i in range(12):
                rows.append(dict(model=name, seed=seed, feature_set="full", segment=i,
                                 cluster=f"c{i//2}", anomaly=i % 2, score=float(i % 2), threshold=.5))
    intervals, contrasts = cluster_intervals(pd.DataFrame(rows), repetitions=30)
    assert np.all(contrasts[["difference", "lower", "upper"]].to_numpy() == 0)
    assert len(intervals) == 8


def test_feature_stress_is_paired_reproducible_and_does_not_mutate():
    x = np.ones((100, 19), dtype=np.float32)
    for condition in ("clean", "noise_0.1", "missing_20pct", "offset_0.5"):
        np.testing.assert_array_equal(perturb(x, condition), perturb(x, condition))
    np.testing.assert_array_equal(x, np.ones_like(x))
    assert 0 < (perturb(x, "missing_20pct") == 0).sum() < x.size


def test_weighted_loss_matches_formula_and_save_load_keeps_weights(tmp_path):
    model = SatelliteAutoencoder(input_dim=2, hidden_dims=(4,), latent_dim=1,
                                 feature_weights=np.array([1., 3.]), device="cpu")
    x, recon = torch.tensor([[1., 2.]]), torch.tensor([[0., 0.]])
    assert model._weighted_mse(x, recon).item() == pytest.approx(3.25)
    p = tmp_path / "weighted.pt"
    model.save(p)
    restored = SatelliteAutoencoder(input_dim=2, hidden_dims=(4,), latent_dim=1, device="cpu")
    restored.load(p)
    sample = np.array([[1., 2.]], dtype=np.float32)
    np.testing.assert_array_equal(model.anomaly_scores(sample), restored.anomaly_scores(sample))


def test_legacy_physical_features_before_scaling_and_future_invariance():
    rng = np.random.default_rng(3)
    d = pd.DataFrame(rng.uniform(2, 8, (100, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    d["timestamp"], d["label"] = pd.date_range("2024-01-01", periods=100, freq="10s"), 0
    train, _, _, scaler, cols = preprocess_pipeline(d, window=5)
    phys = add_physics_features(d.iloc[:70])
    power_idx = list(scaler.feature_names_in_).index("power_estimate_1")
    assert scaler.data_min_[power_idx] == phys.power_estimate_1.min()
    changed = d.copy()
    changed.loc[85:, FEATURE_COLUMNS] *= 1000
    other = preprocess_pipeline(changed, window=5)[0]
    np.testing.assert_array_equal(train[cols], other[cols])
