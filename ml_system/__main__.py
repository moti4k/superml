"""Run SuperML against a CSV task contract, or predict with its fitted artifact."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from .runner import predict_file, run
from .task import Task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("contract", type=Path)
    fit.add_argument("csv", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--folds", type=int, default=3)
    fit.add_argument("--slots", type=int, default=4)
    fit.add_argument("--finalists", type=int, default=3)
    fit.add_argument("--index", type=Path)
    fit.add_argument("--policy", choices=("neutral", "guided", "diverse"), default="neutral")
    fit.add_argument("--exclude-competition", action="append", default=[])
    predict = commands.add_parser("predict", help="Load only a joblib model from a trusted source")
    predict.add_argument("model", type=Path)
    predict.add_argument("csv", type=Path)
    predict.add_argument("output", type=Path)
    args = parser.parse_args()
    frame = pd.read_csv(args.csv)
    if args.command == "predict":
        with args.output.open("x") as stream:
            pd.DataFrame(predict_file(frame, args.model)).to_csv(stream, index=False)
        return
    data = json.loads(args.contract.read_text())
    for field in ("drop", "features", "categorical", "calendar"):
        if field in data:
            data[field] = tuple(data[field])
    task = Task(**data)
    with args.csv.open("rb") as stream:
        source = {"filename": args.csv.name, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
    report = run(frame, task, args.output, seed=args.seed, folds=args.folds, slots=args.slots,
                 finalists=args.finalists, index=args.index,
                 exclude=args.exclude_competition, source=source, export_policy=args.policy)
    print(json.dumps(report["scores"], indent=2))


if __name__ == "__main__":
    main()
