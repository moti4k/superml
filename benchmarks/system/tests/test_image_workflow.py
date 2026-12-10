"""Verify the ZIP image workflow's split, source and export boundaries."""

from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ml_system.fit_budget import sha
from ml_system.sealed import read
from ml_system.workflow import run

if not all(find_spec(name) for name in ("PIL", "torch")):
    raise unittest.SkipTest("The optional vision dependencies are not installed")

from PIL import Image
import torch

from ml_system.image_classification import orient
from ml_system.sealed_images import read_images


def encode(index, label):
    values = np.full((16, 16, 3), 32, dtype=np.uint8)
    values[3:12, :, label] = 192
    values[0, 0, :] = index
    stream = BytesIO()
    Image.fromarray(values).save(stream, format="PNG")
    return stream.getvalue()


class ImageWorkflowTests(unittest.TestCase):
    def test_square_group_preserves_pixels_and_generates_eight_orientations(self):
        image = torch.arange(16).reshape((1, 1, 4, 4))
        transformed = [orient(image, operation).flatten().tolist() for operation in range(8)]
        self.assertEqual(len({tuple(row) for row in transformed}), 8)
        self.assertTrue(all(sorted(row) == list(range(16)) for row in transformed))

    def test_zip_reader_rejects_duplicate_image_ids(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "images.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("a/a.png", encode(1, 0))
                archive.writestr("b/a.png", encode(2, 0))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_images(path, ["a.png"], 16)

    def test_image_holdout_and_export_use_the_declared_ids(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw"
            raw.mkdir()
            files = {}
            for role, indices in (("train", range(48)), ("test", range(60, 68))):
                rows = [(f"{role}-{i}.png", i % 2, i) for i in indices]
                if role == "test":
                    rows[0] = (rows[0][0], 0, 0)
                table = raw / f"{role}.csv"
                pd.DataFrame([(name, label) for name, label, _ in rows],
                             columns=["filename", "class"]).to_csv(table, index=False)
                zipped = raw / f"{role}.zip"
                with ZipFile(zipped, "w") as archive:
                    for name, label, i in rows:
                        archive.writestr(f"{role}/{name}", encode(i, label))
                for key, path in ((role, table), (f"{role}_images", zipped)):
                    files[key] = {"file": path.name, "sha256": sha(path)}
            contract = root / "contract.json"
            contract.write_text(json.dumps({
                "adapter": "images", "task": {"name": "fixture-images", "id": "filename", "target": "class",
                                              "metric": "auc", "split": "provided", "image_size": 16},
                "data": files, "search": {"seed": 41, "development_folds": 3, "epochs": 1, "batch_size": 8,
                                          "threads": 1, "bootstrap_trials": 20, "max_fits": 2,
                                          "recipes": ["color-logistic"]},
            }))
            location = root / "run"
            result = run(contract, raw, location, isolation="phases")
            receipt = read(location / "public" / "registration.json")
            self.assertEqual(receipt["removed_train_overlap_rows"], 1)
            self.assertEqual(list(pd.read_parquet(location / "public/test.parquet")), ["id", "group"])
            self.assertEqual(result["export"]["checks"], {"color-logistic": "exact"})
            self.assertEqual(result["evaluation"]["metric_value"], 1)
            self.assertEqual(result["evaluation"]["sealed"]["fit_budget"]["attempts"], 2)
