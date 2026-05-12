"""
Tests for src/models/isolation_forest.py
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.models.isolation_forest import SatelliteIsolationForest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_data(n_normal: int = 400, n_anomaly: int = 20,
               n_features: int = 10, seed: int = 0):
    """Return (X_train, X_test, y_test) with clear separation."""
    rng = np.random.default_rng(seed)
    X_normal = rng.standard_normal((n_normal, n_features)).astype(np.float32)
    # Anomalies are far from the normal cluster
    X_anomaly = rng.standard_normal((n_anomaly, n_features)).astype(np.float32) + 10.0
    X_test = np.vstack([X_normal[:100], X_anomaly])
    y_test = np.array([0] * 100 + [1] * n_anomaly)
    return X_normal, X_test, y_test


# ---------------------------------------------------------------------------
# Instantiation
# ---------------------------------------------------------------------------

class TestInstantiation:
    def test_default_construction(self):
        model = SatelliteIsolationForest()
        assert model.model is not None

    def test_custom_params(self):
        model = SatelliteIsolationForest(n_estimators=50, contamination=0.05)
        assert model.model.n_estimators == 50

    def test_threshold_none_before_fitting(self):
        model = SatelliteIsolationForest()
        assert model.threshold_ is None


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------

class TestFit:
    def test_returns_self(self):
        X_train, _, _ = _make_data()
        model = SatelliteIsolationForest()
        result = model.fit(X_train)
        assert result is model

    def test_model_is_fitted(self):
        X_train, _, _ = _make_data()
        model = SatelliteIsolationForest()
        model.fit(X_train)
        # sklearn sets estimators_ after fitting
        assert hasattr(model.model, "estimators_")


# ---------------------------------------------------------------------------
# anomaly_scores
# ---------------------------------------------------------------------------

class TestAnomalyScores:
    def test_output_shape(self):
        X_train, X_test, _ = _make_data()
        model = SatelliteIsolationForest()
        model.fit(X_train)
        scores = model.anomaly_scores(X_test)
        assert scores.shape == (len(X_test),)

    def test_scores_in_unit_interval(self):
        X_train, X_test, _ = _make_data()
        model = SatelliteIsolationForest()
        model.fit(X_train)
        scores = model.anomaly_scores(X_test)
        assert scores.min() >= 0.0 - 1e-6
        assert scores.max() <= 1.0 + 1e-6

    def test_anomalies_score_higher(self):
        """Injected far-from-normal points should score higher on average."""
        X_train, X_test, y_test = _make_data(seed=42)
        model = SatelliteIsolationForest()
        model.fit(X_train)
        scores = model.anomaly_scores(X_test)
        mean_normal = scores[y_test == 0].mean()
        mean_anomaly = scores[y_test == 1].mean()
        assert mean_anomaly > mean_normal


# ---------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------

class TestPredict:
    def test_output_shape(self):
        X_train, X_test, _ = _make_data()
        model = SatelliteIsolationForest()
        model.fit(X_train)
        preds = model.predict(X_test)
        assert preds.shape == (len(X_test),)

    def test_binary_labels(self):
        X_train, X_test, _ = _make_data()
        model = SatelliteIsolationForest()
        model.fit(X_train)
        preds = model.predict(X_test)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_detects_obvious_anomalies(self):
        """Extreme outliers must be labelled as anomalies (1)."""
        rng = np.random.default_rng(0)
        X_train = rng.standard_normal((500, 5)).astype(np.float32)
        X_extreme = np.full((10, 5), 100.0, dtype=np.float32)
        model = SatelliteIsolationForest(contamination=0.038)
        model.fit(X_train)
        preds = model.predict(X_extreme)
        assert preds.sum() == 10  # all flagged


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------

class TestEvaluate:
    def test_returns_expected_keys(self):
        X_train, X_test, y_test = _make_data()
        model = SatelliteIsolationForest()
        model.fit(X_train)
        metrics = model.evaluate(X_test, y_test)
        assert set(metrics.keys()) == {"precision", "recall", "f1", "roc_auc"}

    def test_metrics_in_valid_range(self):
        X_train, X_test, y_test = _make_data()
        model = SatelliteIsolationForest()
        model.fit(X_train)
        metrics = model.evaluate(X_test, y_test)
        for value in metrics.values():
            assert 0.0 <= value <= 1.0

    def test_roc_auc_above_chance_on_easy_data(self):
        X_train, X_test, y_test = _make_data(seed=42)
        model = SatelliteIsolationForest()
        model.fit(X_train)
        metrics = model.evaluate(X_test, y_test)
        assert metrics["roc_auc"] > 0.5


# ---------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------

class TestSaveLoad:
    def test_save_creates_file(self):
        X_train, _, _ = _make_data()
        model = SatelliteIsolationForest()
        model.fit(X_train)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "if_model.joblib")
            model.save(path)
            assert Path(path).exists()

    def test_load_produces_same_predictions(self):
        X_train, X_test, _ = _make_data()
        model = SatelliteIsolationForest()
        model.fit(X_train)
        preds_before = model.predict(X_test)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "if_model.joblib")
            model.save(path)
            loaded = SatelliteIsolationForest.load(path)
        preds_after = loaded.predict(X_test)
        np.testing.assert_array_equal(preds_before, preds_after)
