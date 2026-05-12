"""
Tests for src/models/autoencoder.py

Small networks and few epochs keep the suite fast (<30 s on CPU).
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.autoencoder import Autoencoder, SatelliteAutoencoder


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_data(n_normal: int = 300, n_anomaly: int = 30,
               n_features: int = 8, seed: int = 0):
    """Return (X_train, X_val, X_test, y_test)."""
    rng = np.random.default_rng(seed)
    X_all = rng.standard_normal((n_normal, n_features)).astype(np.float32)
    # Clip to [0, 1] to mimic normalised telemetry
    X_all = (X_all - X_all.min()) / (X_all.max() - X_all.min() + 1e-8)
    split = int(n_normal * 0.7)
    val_split = int(n_normal * 0.85)
    X_train = X_all[:split]
    X_val = X_all[split:val_split]

    # Test set: normal + far-out anomalies
    X_normal_test = X_all[val_split:]
    X_anomaly = np.full((n_anomaly, n_features), 5.0, dtype=np.float32)
    X_test = np.vstack([X_normal_test, X_anomaly])
    y_test = np.array([0] * len(X_normal_test) + [1] * n_anomaly)
    return X_train, X_val, X_test, y_test


def _tiny_ae(**kwargs) -> SatelliteAutoencoder:
    """Fast autoencoder with small architecture for unit tests."""
    defaults = dict(
        input_dim=8,
        hidden_dims=(16, 8),
        latent_dim=4,
        epochs=5,
        batch_size=32,
        lr=1e-3,
    )
    defaults.update(kwargs)
    return SatelliteAutoencoder(**defaults)


# ---------------------------------------------------------------------------
# Autoencoder (nn.Module)
# ---------------------------------------------------------------------------

class TestAutoencoderModule:
    def test_output_shape_matches_input(self):
        model = Autoencoder(input_dim=20)
        x = torch.randn(16, 20)
        out = model(x)
        assert out.shape == x.shape

    def test_latent_dim(self):
        model = Autoencoder(input_dim=20, latent_dim=6)
        x = torch.randn(4, 20)
        z = model.encode(x)
        assert z.shape == (4, 6)

    def test_custom_hidden_dims(self):
        model = Autoencoder(input_dim=10, hidden_dims=(32, 16), latent_dim=4)
        x = torch.randn(8, 10)
        out = model(x)
        assert out.shape == (8, 10)

    def test_parameters_exist(self):
        model = Autoencoder(input_dim=8)
        params = list(model.parameters())
        assert len(params) > 0


# ---------------------------------------------------------------------------
# SatelliteAutoencoder – instantiation
# ---------------------------------------------------------------------------

class TestSatelliteAutoencoderInstantiation:
    def test_threshold_none_before_fitting(self):
        ae = _tiny_ae()
        assert ae.threshold_ is None

    def test_device_auto_detected(self):
        ae = _tiny_ae()
        assert ae.device is not None

    def test_custom_device_cpu(self):
        ae = _tiny_ae(device="cpu")
        assert ae.device == torch.device("cpu")

    def test_feature_weights_tiled_for_window_input(self):
        weights = np.array([1.0, 1.5, 0.8, 1.0], dtype=np.float32)
        # input_dim = 4*3 = 12 → weights tiled 3 times
        ae = SatelliteAutoencoder(
            input_dim=12, hidden_dims=(8,), latent_dim=4,
            feature_weights=weights,
        )
        assert ae.feature_weights_ is not None
        assert ae.feature_weights_.shape == (12,)


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------

class TestFit:
    def test_returns_self(self):
        X_train, X_val, _, _ = _make_data()
        ae = _tiny_ae()
        result = ae.fit(X_train, X_val)
        assert result is ae

    def test_threshold_set_after_fitting(self):
        X_train, X_val, _, _ = _make_data()
        ae = _tiny_ae()
        ae.fit(X_train, X_val)
        assert ae.threshold_ is not None
        assert ae.threshold_ > 0.0

    def test_training_losses_recorded(self):
        X_train, X_val, _, _ = _make_data()
        ae = _tiny_ae(epochs=3)
        ae.fit(X_train, X_val)
        assert len(ae.train_losses_) > 0

    def test_val_losses_recorded_when_val_provided(self):
        X_train, X_val, _, _ = _make_data()
        ae = _tiny_ae(epochs=3)
        ae.fit(X_train, X_val)
        assert len(ae.val_losses_) > 0

    def test_fit_without_val_does_not_set_threshold(self):
        X_train, _, _, _ = _make_data()
        ae = _tiny_ae()
        ae.fit(X_train)
        assert ae.threshold_ is None

    def test_early_stopping_triggers(self):
        """With patience=1 and enough epochs, training stops early."""
        X_train, X_val, _, _ = _make_data()
        ae = _tiny_ae(epochs=50, patience=1)
        ae.fit(X_train, X_val)
        assert len(ae.train_losses_) < 50


# ---------------------------------------------------------------------------
# anomaly_scores
# ---------------------------------------------------------------------------

class TestAnomalyScores:
    def test_output_shape(self):
        X_train, X_val, X_test, _ = _make_data()
        ae = _tiny_ae()
        ae.fit(X_train, X_val)
        scores = ae.anomaly_scores(X_test)
        assert scores.shape == (len(X_test),)

    def test_scores_non_negative(self):
        X_train, X_val, X_test, _ = _make_data()
        ae = _tiny_ae()
        ae.fit(X_train, X_val)
        scores = ae.anomaly_scores(X_test)
        assert (scores >= 0).all()

    def test_anomalies_score_higher_on_average(self):
        X_train, X_val, X_test, y_test = _make_data(seed=42)
        ae = _tiny_ae()
        ae.fit(X_train, X_val)
        scores = ae.anomaly_scores(X_test)
        mean_normal = scores[y_test == 0].mean()
        mean_anomaly = scores[y_test == 1].mean()
        assert mean_anomaly > mean_normal


# ---------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------

class TestPredict:
    def test_binary_output(self):
        X_train, X_val, X_test, _ = _make_data()
        ae = _tiny_ae()
        ae.fit(X_train, X_val)
        preds = ae.predict(X_test)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_output_shape(self):
        X_train, X_val, X_test, _ = _make_data()
        ae = _tiny_ae()
        ae.fit(X_train, X_val)
        preds = ae.predict(X_test)
        assert preds.shape == (len(X_test),)

    def test_raises_before_fitting(self):
        ae = _tiny_ae()
        with pytest.raises(RuntimeError, match="threshold"):
            ae.predict(np.zeros((5, 8), dtype=np.float32))

    def test_detects_extreme_anomalies(self):
        """Points far outside the training distribution must be flagged."""
        rng = np.random.default_rng(0)
        X_train = rng.uniform(0, 1, (200, 8)).astype(np.float32)
        X_val = rng.uniform(0, 1, (50, 8)).astype(np.float32)
        X_extreme = np.full((10, 8), 20.0, dtype=np.float32)
        ae = _tiny_ae(epochs=10, threshold_percentile=90)
        ae.fit(X_train, X_val)
        preds = ae.predict(X_extreme)
        assert preds.sum() == 10


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------

class TestEvaluate:
    def test_returns_expected_keys(self):
        X_train, X_val, X_test, y_test = _make_data()
        ae = _tiny_ae()
        ae.fit(X_train, X_val)
        metrics = ae.evaluate(X_test, y_test)
        assert set(metrics.keys()) == {"precision", "recall", "f1", "roc_auc"}

    def test_metrics_in_valid_range(self):
        X_train, X_val, X_test, y_test = _make_data()
        ae = _tiny_ae()
        ae.fit(X_train, X_val)
        metrics = ae.evaluate(X_test, y_test)
        for value in metrics.values():
            assert 0.0 <= value <= 1.0

    def test_roc_auc_above_chance(self):
        X_train, X_val, X_test, y_test = _make_data(seed=7)
        ae = _tiny_ae(epochs=10, threshold_percentile=90)
        ae.fit(X_train, X_val)
        metrics = ae.evaluate(X_test, y_test)
        assert metrics["roc_auc"] > 0.5


# ---------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------

class TestSaveLoad:
    def test_save_creates_file(self):
        X_train, X_val, _, _ = _make_data()
        ae = _tiny_ae()
        ae.fit(X_train, X_val)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "ae.pt")
            ae.save(path)
            assert Path(path).exists()

    def test_load_restores_threshold(self):
        X_train, X_val, _, _ = _make_data()
        ae = _tiny_ae()
        ae.fit(X_train, X_val)
        original_threshold = ae.threshold_
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "ae.pt")
            ae.save(path)
            ae2 = _tiny_ae()
            ae2.load(path)
        assert ae2.threshold_ == pytest.approx(original_threshold)

    def test_load_restores_predictions(self):
        X_train, X_val, X_test, _ = _make_data()
        ae = _tiny_ae()
        ae.fit(X_train, X_val)
        preds_before = ae.predict(X_test)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "ae.pt")
            ae.save(path)
            ae2 = _tiny_ae()
            ae2.load(path)
        preds_after = ae2.predict(X_test)
        np.testing.assert_array_equal(preds_before, preds_after)
