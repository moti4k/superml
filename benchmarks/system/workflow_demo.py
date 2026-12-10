"""Reproduce the offline workflow demonstration using a dataset shipped with scikit-learn."""

import argparse
import json
from pathlib import Path

from sklearn.datasets import load_diabetes

from ml_system.workflow import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--isolation", choices=("auto", "macos", "linux", "phases"), default="auto")
    args = parser.parse_args()
    directory = args.directory
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "diabetes.csv"
    frame = load_diabetes(as_frame=True, scaled=False).frame
    expected = frame.to_csv(index=False, lineterminator="\n").encode()
    if source.exists():
        if source.read_bytes() != expected:
            raise ValueError("The saved demo input differs from the bundled dataset")
    else:
        with source.open("xb") as file:
            file.write(expected)
    location = directory / "run"
    result = run(Path(__file__).with_name("workflow-demo.json"), source, location, isolation=args.isolation)
    score = result["evaluation"]
    print(json.dumps({"rmse": score["metric_value"], "baseline_rmse": score["baseline_metric_value"],
                      "fits": score["sealed"]["fit_budget"]["attempts"], "isolation": result["isolation"]["mode"],
                      "report": str(location / "result.json")}, indent=2))


if __name__ == "__main__":
    main()
