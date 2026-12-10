"""Run the frozen offline benchmark on pinned Kaggle training mirrors and UCI datasets."""

import argparse
import gzip
from hashlib import file_digest
import io
import json
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import BaseCrossValidator

from ml_system.runner import predictions, run
from ml_system.task import Task


ROOT = Path(__file__).parent
FILES = json.loads((ROOT / "data.json").read_text())
ORIGINAL_PANEL = ("titanic", "house_prices", "amazon_access", "bike", "spam", "spaceship", "disaster_tweets")
DIVERSITY_PANEL = ("amazon_access", "bike", "spaceship", "seoul_bike", "metro_traffic")


def normalize_text_group(series):
    return series.str.casefold().str.replace(r"\W+", " ", regex=True).str.strip()


def load_source(case, cache):
    spec = FILES[case]
    path = cache / spec["filename"]
    if not path.exists():
        with urlopen(spec["url"], timeout=60) as response:
            payload = response.read(16 * 1024 * 1024 + 1)
        if len(payload) > 16 * 1024 * 1024:
            raise ValueError(f"{case}: input exceeds the archive size cap")
        from hashlib import sha256
        if sha256(payload).hexdigest() != spec["sha256"]:
            raise ValueError(f"{case}: remote archive digest differs from the frozen source")
        path.write_bytes(payload)
    with path.open("rb") as file:
        sha = file_digest(file, "sha256").hexdigest()
    if sha != spec["sha256"]:
        raise ValueError(f"{case}: cached archive digest differs from the frozen source")
    if case == "titanic":
        frame = pd.read_csv(path)
        # Raw Name is reserved for the registered title extraction.
        frame["TicketGroup"] = frame["Ticket"].str.upper().str.replace(r"\s+", "", regex=True)
        task = Task(case, "Survived", "accuracy", "group", drop=("PassengerId", "Ticket", "Cabin"),
                    group="TicketGroup", categorical=("Pclass",), titanic=True)
    elif case == "spaceship":
        frame = pd.read_csv(path)
        frame["TravelGroup"] = frame["PassengerId"].str.split("_").str[0]
        task = Task(case, "Transported", "accuracy", "group", group="TravelGroup",
                    drop=("PassengerId", "Name"), spaceship=True)
    elif case == "disaster_tweets":
        frame = pd.read_csv(path)
        frame["TextGroup"] = normalize_text_group(frame["text"])
        task = Task(case, "target", "f1", "group", group="TextGroup", text="text",
                    drop=("id", "keyword", "location"))
    elif case in {"house_prices", "amazon_access"}:
        import arff
        with path.open(encoding="utf-8") as stream:
            dataset = arff.load(stream)
        frame = pd.DataFrame(dataset["data"], columns=[name for name, _ in dataset["attributes"]])
        if case == "house_prices":
            task = Task(case, "SalePrice", "log_rmse", "iid", drop=("Id",),
                        categorical=("MSSubClass",))
        else:
            features = list(frame.columns.drop("target"))
            frame["FeatureGroup"] = pd.util.hash_pandas_object(frame[features], index=False).to_numpy()
            task = Task(case, "target", "auc", "group", group="FeatureGroup")
    elif case == "bike":
        with ZipFile(path) as archive:
            frame = pd.read_csv(archive.open("hour.csv")).rename(
                columns={"hr": "hour", "mnth": "month"}
            )
        task = Task(case, "cnt", "rmsle", "time", time="dteday",
                    drop=("instant", "casual", "registered"),
                    calendar=("hour", "weekday", "month", "workingday"))
    elif case in {"seoul_bike", "metro_traffic"}:
        with ZipFile(path) as archive:
            if case == "metro_traffic":
                with gzip.GzipFile(fileobj=archive.open("Metro_Interstate_Traffic_Volume.csv.gz")) as csv_file:
                    frame = pd.read_csv(csv_file, keep_default_na=False)
                stamp = pd.to_datetime(frame.pop("date_time"), format="%Y-%m-%d %H:%M:%S")
                frame["hour"] = stamp.dt.hour
                holiday = frame["holiday"] != "None"
                target, metric = "traffic_volume", "rmse"
            else:
                frame = pd.read_csv(archive.open("SeoulBikeData.csv"), encoding="cp1252").rename(
                    columns={"Hour": "hour", "Rented Bike Count": "bike_count"}
                )
                stamp = pd.to_datetime(frame.pop("Date"), format="%d/%m/%Y")
                holiday = frame["Holiday"] != "No Holiday"
                target, metric = "bike_count", "rmsle"
        frame["calendar_date"] = stamp.dt.floor("D")
        frame["weekday"], frame["month"] = stamp.dt.weekday, stamp.dt.month
        frame["workingday"] = ((frame["weekday"] < 5) & ~holiday).astype(int)
        task = Task(case, target, metric, "time", time="calendar_date",
                    calendar=("hour", "weekday", "month", "workingday"))
    elif case == "spam":
        with ZipFile(path) as archive:
            with io.TextIOWrapper(archive.open("SMSSpamCollection"), encoding="utf-8") as lines:
                rows = [line.rstrip("\r\n").split("\t", 1) for line in lines if line.strip()]
        frame = pd.DataFrame(rows, columns=["label", "message"])
        frame["MessageGroup"] = frame["message"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
        task = Task(case, "label", "average_precision", "group", group="MessageGroup", text="message")
    if len(frame) != spec["rows"]:
        raise ValueError(f"Unexpected row count for {case}: {len(frame)}")
    return frame, task


class SameFolds(BaseCrossValidator):
    def __init__(self, splits):
        self.splits = splits
        self.n_splits = len(splits)

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        for fit, valid in self.splits:
            yield fit, valid


def flaml_budget(seconds):
    def fit(x, y, development, holdout, inner, task, labels, seed):
        from flaml import AutoML
        from importlib.metadata import version

        model = AutoML()
        if task.titanic:
            x = x.drop(columns="Name")
        if task.spaceship:
            x = x.drop(columns="Cabin")
        start = perf_counter()
        train, test = x.iloc[development].reset_index(drop=True), x.iloc[holdout].reset_index(drop=True)
        for col in train.select_dtypes(exclude=np.number).columns:
            train[col] = train[col].astype("category")
            test[col] = pd.Categorical(test[col], categories=train[col].cat.categories)
        reindex = np.full(len(x), -1)
        reindex[development] = np.arange(len(development))
        split_type = SameFolds([(reindex[a], reindex[b]) for a, b in inner])
        target = y[development]
        inverse = None
        if task.metric == "log_rmse":
            target, inverse = np.log(target), np.exp
        if task.metric == "rmsle":
            target, inverse = np.log1p(target), np.expm1
        metrics = {"log_rmse": "rmse", "rmsle": "rmse", "auc": "roc_auc"}
        model.fit(X_train=train, y_train=target, task="classification" if task.classification else "regression",
                  metric=metrics.get(task.metric, task.metric), seed=seed, n_jobs=1, verbose=0,
                  estimator_list=["lgbm", "rf", "extra_tree"], time_budget=seconds, max_iter=40,
                  eval_method="cv", split_type=split_type, sample=False, retrain_full=True)
        fit_seconds = perf_counter() - start
        start = perf_counter()
        values = predictions(model, test, task, labels)
        if inverse:
            values = inverse(values)
        details = {"fit_seconds": fit_seconds, "predict_seconds": perf_counter() - start,
                   "estimator": model.best_estimator, "budget_seconds": seconds, "version": version("flaml")}
        return values, details
    return fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--case", choices=FILES, action="append")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--diverse", action="store_true", help="Run the model-family reservation policy")
    parser.add_argument("--profile-scope", choices=("raw", "base"), default="base",
                        help="Use raw to recreate the historical candidate ordering")
    parser.add_argument("--flaml-seconds", type=float, default=30)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    for case in args.case or (DIVERSITY_PANEL if args.diverse else ORIGINAL_PANEL):
        frame, task = load_source(case, args.cache)
        source = FILES[case]
        report = run(frame, task, args.out / case, seed=args.seed, index=args.index,
                     exclude=source["exclude"], source=source, include_diverse=args.diverse, profile_scope=args.profile_scope,
                     external=flaml_budget(args.flaml_seconds) if args.flaml_seconds and not task.text else None)
        print(case, report["scores"], flush=True)


if __name__ == "__main__":
    main()
