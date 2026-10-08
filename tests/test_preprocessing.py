"""
Tests for src/utils/preprocessing.py

All tests use small synthetic dataframes to stay fast.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler

from src.utils.preprocessing import (
    FEATURE_COLUMNS,
    ORBITAL_PERIOD_SAMPLES,
    add_orbital_features,
    add_physics_features,
    add_rolling_features,
    build_feature_weights,
    chronological_split,
    generate_synthetic_dataset,
    minmax_normalize,
    preprocess_pipeline,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_df(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """Return a minimal dataframe with all FEATURE_COLUMNS plus a label."""
    rng = np.random.default_rng(seed)
    data = rng.uniform(0.1, 1.0, size=(n, len(FEATURE_COLUMNS)))
    df = pd.DataFrame(data, columns=FEATURE_COLUMNS)
    df["label"] = 0
    df["timestamp"] = pd.date_range("2024-01-01", periods=n, freq="10s")
    return df


# ---------------------------------------------------------------------------
# minmax_normalize
# ---------------------------------------------------------------------------

class TestMinmaxNormalize:
    def test_values_in_unit_interval(self):
        df = _make_df()
        df_norm, _ = minmax_normalize(df, FEATURE_COLUMNS)
        assert df_norm[FEATURE_COLUMNS].min().min() >= 0.0 - 1e-9
        assert df_norm[FEATURE_COLUMNS].max().max() <= 1.0 + 1e-9

    def test_returns_fitted_scaler(self):
        df = _make_df()
        _, scaler = minmax_normalize(df, FEATURE_COLUMNS)
        assert hasattr(scaler, "n_features_in_")

    def test_non_feature_columns_unchanged(self):
        df = _make_df()
        df_norm, _ = minmax_normalize(df, FEATURE_COLUMNS)
        pd.testing.assert_series_equal(df["label"], df_norm["label"])

    def test_reuse_scaler_does_not_refit(self):
        df_train = _make_df(200, seed=1)
        df_test = _make_df(50, seed=2)
        _, scaler = minmax_normalize(df_train, FEATURE_COLUMNS)
        df_test_norm, scaler_out = minmax_normalize(
            df_test, FEATURE_COLUMNS, scaler=scaler
        )
        # The returned scaler must be the same object (not refitted)
        assert scaler_out is scaler

    def test_shape_preserved(self):
        df = _make_df(100)
        df_norm, _ = minmax_normalize(df, FEATURE_COLUMNS)
        assert df_norm.shape == df.shape


# ---------------------------------------------------------------------------
# add_rolling_features
# ---------------------------------------------------------------------------

class TestAddRollingFeatures:
    def test_new_columns_added(self):
        df = _make_df()
        df_roll = add_rolling_features(df, FEATURE_COLUMNS, window=10)
        for col in FEATURE_COLUMNS:
            assert f"{col}_roll_mean" in df_roll.columns
            assert f"{col}_roll_std" in df_roll.columns
            assert f"{col}_zscore" in df_roll.columns

    def test_no_nan_values(self):
        df = _make_df()
        df_roll = add_rolling_features(df, FEATURE_COLUMNS, window=10)
        assert not df_roll.isnull().any().any()

    def test_original_columns_unchanged(self):
        df = _make_df()
        df_roll = add_rolling_features(df, FEATURE_COLUMNS, window=10)
        pd.testing.assert_frame_equal(
            df[FEATURE_COLUMNS], df_roll[FEATURE_COLUMNS]
        )

    def test_row_count_preserved(self):
        df = _make_df(150)
        df_roll = add_rolling_features(df, FEATURE_COLUMNS, window=20)
        assert len(df_roll) == 150


# ---------------------------------------------------------------------------
# add_orbital_features
# ---------------------------------------------------------------------------

class TestAddOrbitalFeatures:
    def test_orbital_columns_present(self):
        df = _make_df()
        df_orb = add_orbital_features(df)
        assert "orbital_cos" in df_orb.columns
        assert "orbital_sin" in df_orb.columns

    def test_orbital_values_in_range(self):
        df = _make_df(600)
        df_orb = add_orbital_features(df)
        assert df_orb["orbital_cos"].between(-1.0, 1.0).all()
        assert df_orb["orbital_sin"].between(-1.0, 1.0).all()

    def test_eclipse_column_present_when_snr_exists(self):
        df = _make_df()
        df_orb = add_orbital_features(df)
        assert "low_snr_proxy" in df_orb.columns

    def test_eclipse_binary(self):
        df = _make_df(300)
        df_orb = add_orbital_features(df)
        assert set(df_orb["low_snr_proxy"].unique()).issubset({0.0, 1.0})

    def test_orbital_periodicity(self):
        """After one full orbital period the cos/sin must repeat."""
        n = ORBITAL_PERIOD_SAMPLES * 2
        df = _make_df(n)
        df_orb = add_orbital_features(df)
        first = df_orb["orbital_cos"].iloc[0]
        middle = df_orb["orbital_cos"].iloc[ORBITAL_PERIOD_SAMPLES]
        assert abs(first - middle) < 1e-10

    def test_start_index_offset(self):
        """start_index shifts the phase without changing the period."""
        df = _make_df(100)
        df_a = add_orbital_features(df, start_index=0)
        df_b = add_orbital_features(df, start_index=100)
        # They should differ (different phase offset)
        assert not df_a["orbital_cos"].equals(df_b["orbital_cos"])


# ---------------------------------------------------------------------------
# add_physics_features
# ---------------------------------------------------------------------------

class TestAddPhysicsFeatures:
    def test_power_estimates_added(self):
        df = _make_df()
        df_phys = add_physics_features(df)
        for i in range(1, 4):
            assert f"power_estimate_{i}" in df_phys.columns

    def test_power_estimate_equals_voltage_times_current(self):
        df = _make_df()
        df_phys = add_physics_features(df)
        expected = df["voltage_1"] * df["current_1"]
        pd.testing.assert_series_equal(
            df_phys["power_estimate_1"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
        )

    def test_thermal_gradients_added(self):
        df = _make_df()
        df_phys = add_physics_features(df)
        assert "thermal_gradient_12" in df_phys.columns
        assert "thermal_gradient_23" in df_phys.columns

    def test_thermal_gradient_12_value(self):
        df = _make_df()
        df_phys = add_physics_features(df)
        expected = df["temperature_1"] - df["temperature_2"]
        pd.testing.assert_series_equal(
            df_phys["thermal_gradient_12"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
        )

    def test_gyro_magnitude_added(self):
        df = _make_df()
        df_phys = add_physics_features(df)
        assert "gyro_magnitude" in df_phys.columns

    def test_gyro_magnitude_non_negative(self):
        df = _make_df()
        df_phys = add_physics_features(df)
        assert (df_phys["gyro_magnitude"] >= 0).all()

    def test_mag_magnitude_added(self):
        df = _make_df()
        df_phys = add_physics_features(df)
        assert "mag_magnitude" in df_phys.columns

    def test_mag_magnitude_non_negative(self):
        df = _make_df()
        df_phys = add_physics_features(df)
        assert (df_phys["mag_magnitude"] >= 0).all()


# ---------------------------------------------------------------------------
# build_feature_weights
# ---------------------------------------------------------------------------

class TestBuildFeatureWeights:
    def test_length_matches_input(self):
        cols = FEATURE_COLUMNS[:10]
        weights = build_feature_weights(cols)
        assert len(weights) == len(cols)

    def test_all_positive(self):
        weights = build_feature_weights(FEATURE_COLUMNS)
        assert (weights > 0).all()

    def test_rf_power_weight(self):
        cols = ["rf_power_1"]
        weights = build_feature_weights(cols)
        assert weights[0] == pytest.approx(1.5)

    def test_voltage_weight(self):
        cols = ["voltage_1"]
        weights = build_feature_weights(cols)
        assert weights[0] == pytest.approx(1.3)

    def test_gyro_weight(self):
        cols = ["gyro_x"]
        weights = build_feature_weights(cols)
        assert weights[0] == pytest.approx(0.8)

    def test_temperature_weight(self):
        cols = ["temperature_1"]
        weights = build_feature_weights(cols)
        assert weights[0] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# chronological_split
# ---------------------------------------------------------------------------

class TestChronologicalSplit:
    def test_split_fractions(self):
        df = _make_df(1000)
        train, val, test = chronological_split(df, 0.70, 0.15)
        assert len(train) == 700
        assert len(val) == 150
        assert len(test) == 150

    def test_no_overlap(self):
        df = _make_df(200)
        train, val, test = chronological_split(df)
        combined = len(train) + len(val) + len(test)
        assert combined == len(df)

    def test_chronological_order(self):
        """Train must precede val which must precede test."""
        df = _make_df(300)
        df["seq"] = range(len(df))
        train, val, test = chronological_split(df)
        assert train["seq"].max() < val["seq"].min()
        assert val["seq"].max() < test["seq"].min()


# ---------------------------------------------------------------------------
# preprocess_pipeline
# ---------------------------------------------------------------------------

class TestPreprocessPipeline:
    def test_returns_five_items(self):
        df = _make_df(300)
        result = preprocess_pipeline(df, FEATURE_COLUMNS)
        assert len(result) == 5

    def test_no_nan_in_any_split(self):
        df = _make_df(500)
        train, val, test, _, all_cols = preprocess_pipeline(df, FEATURE_COLUMNS)
        for split in (train, val, test):
            assert not split[all_cols].isnull().any().any()

    def test_all_feature_cols_in_splits(self):
        df = _make_df(400)
        train, val, test, _, all_cols = preprocess_pipeline(df, FEATURE_COLUMNS)
        for split in (train, val, test):
            for col in all_cols:
                assert col in split.columns

    def test_label_preserved(self):
        df = _make_df(300)
        df.loc[10:20, "label"] = 1
        train, val, test, _, _ = preprocess_pipeline(df, FEATURE_COLUMNS)
        total_anomalies = (
            train["label"].sum() + val["label"].sum() + test["label"].sum()
        )
        assert total_anomalies == 11  # rows 10â€“20 inclusive


# ---------------------------------------------------------------------------
# generate_synthetic_dataset
# ---------------------------------------------------------------------------

class TestGenerateSyntheticDataset:
    def test_row_count(self):
        df = generate_synthetic_dataset(n_samples=500)
        assert len(df) == 500

    def test_feature_columns_present(self):
        df = generate_synthetic_dataset(n_samples=200)
        for col in FEATURE_COLUMNS:
            assert col in df.columns

    def test_label_column_present(self):
        df = generate_synthetic_dataset(n_samples=200)
        assert "label" in df.columns

    def test_label_binary(self):
        df = generate_synthetic_dataset(n_samples=500)
        assert set(df["label"].unique()).issubset({0, 1})

    def test_anomaly_ratio_approximate(self):
        df = generate_synthetic_dataset(n_samples=5000, anomaly_ratio=0.05)
        ratio = df["label"].mean()
        assert 0.02 <= ratio <= 0.10

    def test_reproducible_with_seed(self):
        df1 = generate_synthetic_dataset(n_samples=100, seed=7)
        df2 = generate_synthetic_dataset(n_samples=100, seed=7)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seeds_differ(self):
        df1 = generate_synthetic_dataset(n_samples=100, seed=1)
        df2 = generate_synthetic_dataset(n_samples=100, seed=2)
        assert not df1[FEATURE_COLUMNS[0]].equals(df2[FEATURE_COLUMNS[0]])

    def test_timestamp_column_present(self):
        df = generate_synthetic_dataset(n_samples=100)
        assert "timestamp" in df.columns
