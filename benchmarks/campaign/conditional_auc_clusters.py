"""Grade C41 sensitivity to repeated feature rows within a held panel."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.campaign.conditional_transfer import LABEL, checked_bundle, panel_file, registration
from ml_system.fit_budget import sha
from ml_system.runner import paired_interval
from ml_system.sealed import read, write
from ml_system.task import Task


def grade_clusters(spec, location, output):
    public, panels = registration(spec, location)
    rows = {}
    for key, panel in panels.items():
        if not panel["duplicate_feature_rows"]:
            continue
        receipt, _, scores = checked_bundle(spec, location / key, panel)
        x = panel_file(public, key, "held", panel["panels"]["held"])
        truth_path = location / "private" / f"{key}.parquet"
        truth = pd.read_parquet(truth_path)
        if sha(truth_path) != panel["truth_sha256"] or not truth.index.equals(scores.index):
            raise ValueError(f"Unmatched held labels: {key}")
        group = pd.util.hash_pandas_object(x, index=False).to_numpy()
        task = Task(key, LABEL, "auc", "group", group="fingerprint")
        y = truth[LABEL].to_numpy()
        control = scores["blend-second-tree"].to_numpy()
        candidate = scores["blend-conditional-tree"].to_numpy()
        rows[key] = {"predictions_sha256": receipt["predictions_sha256"], "groups": int(np.unique(group).size),
                     "rows": len(group), "ci_95": paired_interval(
                         task, y, np.column_stack((1 - candidate, candidate)), np.column_stack((1 - control, control)),
                         np.array([0, 1]), group, seed=1901, trials=300,
                     )}
    write(output, {"scope": "Group-bootstrap sensitivity for the fixed C41 comparisons with duplicate source features",
                   "seed": 1901, "trials": 300, "panels": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("location", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    grade_clusters(read(args.protocol), args.location, args.output)
