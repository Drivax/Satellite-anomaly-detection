"""Read-only verification of an existing experiment and its local artifacts."""
import argparse
import json
from pathlib import Path
from .data import digest


def verify(output, check_source=True):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    failures = []
    for name, expected in manifest["products_sha256"].items():
        path = output / name
        if not path.is_file() or digest(path) != expected:
            failures.append(f"artifact: {name}")
    if check_source:
        for name, expected in manifest["source_sha256"].items():
            if not Path(name).is_file() or digest(Path(name)) != expected:
                failures.append(f"source: {name}")
    if failures:
        raise ValueError("Verification failed: " + "; ".join(failures))
    return {"verified_products": len(manifest["products_sha256"]),
            "verified_source_files": len(manifest["source_sha256"]) if check_source else 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/opssat"))
    parser.add_argument("--artifacts-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.output, not args.artifacts_only), indent=2))
