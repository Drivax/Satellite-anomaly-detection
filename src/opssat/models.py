"""Three models using identical inputs, normal-only fit and separate calibration."""
import numpy as np
import torch
from sklearn.ensemble import IsolationForest

from src.models.autoencoder import SatelliteAutoencoder


class SegmentDetector:
    def __init__(self, name, features, settings, seed):
        self.name, self.seed = name, seed
        self.settings = settings.copy()
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        if name == "Autoencoder":
            self.model = SatelliteAutoencoder(
                input_dim=features, hidden_dims=tuple(settings["hidden_dims"]),
                latent_dim=settings["latent_dim"], epochs=settings["epochs"],
                patience=settings["patience"], batch_size=settings["batch_size"],
                lr=settings["learning_rate"], device="cpu")
        elif name == "IsolationForest":
            self.model = IsolationForest(n_estimators=settings["if_trees"], max_samples="auto",
                                         contamination="auto", random_state=seed, n_jobs=1)
        elif name != "RobustDistance":
            raise ValueError(f"Unknown detector {name}")

    def fit(self, train, validation):
        if self.name == "Autoencoder":
            self.model.fit(train, validation)
            # The wrapper's provisional validation threshold is deliberately not
            # used. A disjoint calibration partition defines every model's cutoff.
            self.model.threshold_ = None
        elif self.name == "IsolationForest":
            self.model.fit(train)
        return self

    def score(self, x):
        if self.name == "RobustDistance":
            result = np.max(np.abs(x), axis=1)
        elif self.name == "IsolationForest":
            result = -self.model.score_samples(x)
        else:
            result = self.model.anomaly_scores(x)
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite anomaly score")
        return result


def perturb(x, condition, seed=20261008):
    """Feature-space stress tests, NOT simulated physical spacecraft faults."""
    rng = np.random.default_rng(seed)
    result = x.copy()
    if condition == "noise_0.1":
        result += rng.normal(0, .1, size=x.shape).astype(np.float32)
    elif condition == "missing_20pct":
        # Zero is the fitted median in this coordinate system.
        result[rng.random(x.shape) < .2] = 0.
    elif condition == "offset_0.5":
        result += .5
    elif condition != "clean":
        raise ValueError(condition)
    return result
