"""Prepare private, exam-grouped pixels for the public KneeMRI component benchmark."""

import argparse
from hashlib import md5, sha256
import io
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from PIL import Image
import py7zr
from py7zr.io import Py7zIO, WriterFactory
from sklearn.model_selection import StratifiedGroupKFold

from ml_system.fit_budget import sha
from ml_system.sealed import read, write


def latin1_bytes(value, encoding):
    if not isinstance(value, str) or encoding != "latin1":
        raise ValueError("Unexpected byte encoding in a KneeMRI volume")
    return value.encode("latin1")


class VolumeUnpickler(pickle.Unpickler):
    """Read the author's legacy array representation with a restricted class table."""

    def find_class(self, module, name):
        if (module, name) in {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct")}:
            return np._core.multiarray._reconstruct
        if (module, name) == ("numpy", "ndarray"):
            return np.ndarray
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        if (module, name) == ("_codecs", "encode"):
            return latin1_bytes
        raise pickle.UnpicklingError(f"Unexpected global in a KneeMRI volume: {module}.{name}")


def sample_pixels(raw, spec):
    pixels = VolumeUnpickler(raw, encoding="latin1").load()
    if (type(pixels) is not np.ndarray or pixels.ndim != 3 or min(pixels.shape) < 1
            or pixels.dtype.kind not in "ui" or pixels.nbytes > 128 * 1024**2
            or raw.read(1)):
        raise ValueError("The KneeMRI pickled object is not a single bounded integer volume")
    low, high = np.percentile(pixels[::2, ::4, ::4], spec["intensity_percentiles"])
    depth, height, width = pixels.shape
    centers = np.rint(np.linspace(0, depth - 1, spec["slices"])).astype(int)
    neighbors = np.clip(centers[:, None] + np.array([-1, 0, 1]), 0, depth - 1)
    crop = spec["crop_fraction_each_edge"]
    top, left = int(height * crop), int(width * crop)
    size = spec["image_size"]
    prepared = {}
    for z in np.unique(neighbors):
        image = pixels[z, top:height - top, left:width - left].astype(np.float32)
        image -= low
        if high > low:
            image *= 255 / (high - low)
        else:
            image.fill(0)
        image = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8))
        prepared[z] = np.asarray(image.resize((size, size), Image.Resampling.BILINEAR))
    result = np.stack([np.stack([prepared[z] for z in row]) for row in neighbors])
    return result, depth


class VolumeSink(Py7zIO):
    """Convert one complete archive member in memory without extracting raw files."""

    def __init__(self, expected, store):
        if not 0 < expected <= 128 * 1024**2:
            raise ValueError("Unsupported KneeMRI archive member size")
        self.buffer = io.BytesIO()
        self.expected = expected
        self.store = store
        self.finished = False

    def write(self, data):
        if self.finished or self.buffer.tell() + len(data) > self.expected:
            raise ValueError("Unexpected write to a KneeMRI archive member")
        return self.buffer.write(data)

    def read(self, size=None):
        return self.buffer.read(-1 if size is None else size)

    def seek(self, offset, whence=io.SEEK_SET):
        if self.finished:
            if offset != 0 or whence != io.SEEK_SET:
                raise ValueError("A completed volume must not be revisited")
            return 0
        if offset == 0 and whence == io.SEEK_SET and self.buffer.tell() == self.expected:
            self.buffer.seek(0)
            self.store(self.buffer)
            self.buffer.close()
            self.finished = True
            return 0
        return self.buffer.seek(offset, whence)

    def flush(self):
        if not self.finished:
            self.buffer.flush()

    def size(self):
        return self.expected if self.finished else len(self.buffer.getbuffer())


class VolumeFactory(WriterFactory):
    def __init__(self, files, positions, spec):
        self.files = files
        self.positions = positions
        self.spec = spec
        self.seen = set()
        size = spec["image_size"]
        self.x = np.empty((len(positions), spec["slices"], 3, size, size), dtype=np.uint8)
        self.depths = np.zeros(len(positions), dtype=int)

    def create(self, filename):
        name = Path(filename).name
        if name in self.seen:
            raise ValueError("Duplicate KneeMRI volume")
        self.seen.add(name)
        index = self.positions[name]

        def store(buffer):
            self.x[index], self.depths[index] = sample_pixels(buffer, self.spec)

        return VolumeSink(self.files[name], store)


def canonical_series(metadata, source):
    if sha(metadata) != source["metadata_sha256"]:
        raise ValueError("The KneeMRI metadata version changed")
    rows = pd.read_csv(metadata)
    if (len(rows) != source["metadata_volumes"] or rows["examId"].nunique() != source["metadata_exams"]
            or rows["volumeFilename"].duplicated().any()
            or not rows["volumeFilename"].str.fullmatch(r"[0-9]+-[0-9]+\.pck").all()
            or set(rows["aclDiagnosis"]) != {0, 1, 2}):
        raise ValueError("Invalid KneeMRI study, filename or diagnosis table")
    if (rows.groupby("examId")[["kneeLR", "aclDiagnosis"]].nunique().to_numpy() > 1).any():
        raise ValueError("An exam has inconsistent side or ACL labels across series")
    return rows.sort_values(["examId", "seriesNo"]).drop_duplicates("examId").reset_index(drop=True)


def prepare(archive, metadata, spec_path, out):
    spec = read(spec_path)
    source = spec["source"]
    rows = canonical_series(metadata, source)
    if archive.stat().st_size != source["archive_bytes"]:
        raise ValueError("The KneeMRI archive size differs from Zenodo")
    md5_hash, sha_hash = md5(usedforsecurity=False), sha256()
    with archive.open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024**2), b""):
            md5_hash.update(data)
            sha_hash.update(data)
    if md5_hash.hexdigest() != source["archive_md5"]:
        raise ValueError("The KneeMRI archive differs from Zenodo's checksum")
    positions = {name: index for index, name in enumerate(rows["volumeFilename"])}
    with py7zr.SevenZipFile(archive, mode="r") as compressed:
        selected = [member for member in compressed.list() if Path(member.filename).name in positions]
        files = {Path(member.filename).name: member.uncompressed for member in selected}
        if set(files) != set(positions) or len(files) != len(selected) or any(row.is_directory for row in selected):
            raise ValueError("Selected metadata cannot map one-to-one to image archive files")
        factory = VolumeFactory(files, positions, spec["input"])
        compressed.extract(targets=[member.filename for member in selected], factory=factory)
    if factory.seen != set(positions) or not np.all(factory.depths > 0):
        raise ValueError("Some source volumes failed to convert")

    x = factory.x
    groups = np.array([sha256(item.tobytes()).hexdigest() for item in x])
    labels = rows["aclDiagnosis"].to_numpy()
    y = (labels > 0).astype(np.uint8)
    split = StratifiedGroupKFold(spec["folds"], shuffle=True, random_state=spec["split_seed"])
    out.mkdir(parents=True, exist_ok=False)
    folds = []
    for index, (train, test) in enumerate(split.split(x, y, groups)):
        base = out / f"fold-{index}"
        private = base / "private"
        private.mkdir(parents=True, mode=0o700)
        if np.intersect1d(groups[train], groups[test]).size or len(np.unique(y[test])) != 2:
            raise ValueError("Overlapping duplicate groups or a single-class held fold")
        np.savez(base / "train.npz", ids=train, x=x[train], y=y[train])
        np.savez(base / "held.npz", ids=test, x=x[test])
        np.savez(private / "targets.npz", ids=test, y=y[test], grades=labels[test], groups=groups[test])
        folds.append({"fold": index, "fit_exams": len(train), "held_exams": len(test),
                      "train_sha256": sha(base / "train.npz"), "held_sha256": sha(base / "held.npz"),
                      "truth_sha256": sha(private / "targets.npz")})
    write(out / "registration.json", {"protocol_sha256": sha(spec_path), "source_sha256": sha_hash.hexdigest(),
                                      "preparer_sha256": sha(Path(__file__)), "folds": folds, "exams": len(x),
                                      "duplicate_pixel_groups": len(x) - len(np.unique(groups)),
                                      "depth_range": [int(factory.depths.min()), int(factory.depths.max())]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.metadata, args.protocol, args.output)


if __name__ == "__main__":
    main()
