"""Apply a trusted locally trained bundle to documented OPS-SAT segment features."""
import argparse
from pathlib import Path

import joblib
import pandas as pd


def predict(bundle_path, data_path, output_path):
    # Only use artifacts you trained locally or trust. Joblib is executable pickle.
    bundle = joblib.load(bundle_path)
    frame = pd.read_csv(data_path)
    required = ["segment", "channel", *bundle["features"]]
    if not set(required).issubset(frame):
        raise ValueError(f"Expected columns: {required}")
    if frame.segment.duplicated().any():
        raise ValueError("Duplicate segment identities")
    x = bundle["preprocessor"].transform(frame)
    scores = bundle["detector"].score(x)
    result = frame[["segment", "channel"]].copy()
    result["score"] = scores
    result["threshold"] = bundle["threshold"]
    result["prediction"] = (scores > bundle["threshold"]).astype(int)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", required=True, type=Path)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    predict(a.bundle, a.input, a.output)
