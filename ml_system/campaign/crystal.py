"""Fixed crystal representations and fold-standardized additive kernel ridge."""

from dataclasses import dataclass
from itertools import combinations_with_replacement, product

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGETS = ["formation_energy_ev_natom", "bandgap_energy_ev"]
SYMMETRY = "spacegroup"
ELEMENTS = ("Al", "Ga", "In")
CONTACT_RADIUS = {"Al": 2.45, "Ga": 2.6, "In": 2.75}
NEIGHBOR_OFFSETS = tuple(product(range(-1, 2), repeat=3))


def parse_geometry(payload):
    cells, coordinates, elements = [], [], []
    for line in payload.decode("ascii").splitlines():
        pieces = line.split()
        if not pieces or pieces[0].startswith("#"):
            continue
        if pieces[0] == "lattice_vector" and len(pieces) == 4:
            cells.append([float(v) for v in pieces[1:]])
        elif pieces[0] == "atom" and len(pieces) == 5:
            coordinates.append([float(v) for v in pieces[1:4]])
            elements.append(pieces[4])
        else:
            raise ValueError("Unexpected NOMAD geometry record")
    cell, xyz = np.asarray(cells), np.asarray(coordinates)
    if (cell.shape != (3, 3) or xyz.ndim != 2 or not np.isfinite(cell).all() or not np.isfinite(xyz).all()
            or abs(np.linalg.det(cell)) <= 1e-8 or not set(elements) <= {*ELEMENTS, "O"}
            or "O" not in elements or set(elements) == {"O"}):
        raise ValueError("Incomplete or nonfinite lattice/atom input")
    return cell, xyz, np.asarray(elements)


def crystal_features(cell, xyz, elements):
    fractional = xyz @ np.linalg.inv(cell)
    displacement = fractional[:, None, :] - fractional[None, :, :]
    displacement -= np.rint(displacement)
    distance = np.full(displacement.shape[:2], np.inf)
    for offset in NEIGHBOR_OFFSETS:
        relative = (displacement + offset) @ cell
        distance = np.minimum(distance, np.linalg.norm(relative, axis=-1))

    metal = elements != "O"
    cations = elements[metal]
    oxygen_distances = distance[np.ix_(metal, ~metal)]
    contacts = oxygen_distances <= np.array([CONTACT_RADIUS[k] for k in cations])[:, None]
    common = contacts.astype(int) @ contacts.T
    i, j = np.triu_indices(len(elements), k=1)
    left, right = elements[i], elements[j]
    radial, graph = {}, {}
    for symbol in ELEMENTS:
        neighbors_per_atom = contacts[cations == symbol].sum(axis=1)
        for degree in range(3, 9):
            graph[f"graph_{symbol}_degree_{degree}"] = float((neighbors_per_atom == degree).sum() / len(cations))
    p, q = np.triu_indices(len(cations), k=1)
    lo, hi = cations[p], cations[q]
    for a, b in combinations_with_replacement((*ELEMENTS, "O"), 2):
        if a == b == "O":
            continue
        kind = ((left == a) & (right == b)) | ((left == b) & (right == a))
        distances = distance[i[kind], j[kind]]
        centers = np.linspace(1.6, 3.2, 9) if "O" in (a, b) else np.linspace(2.4, 5.2, 8)
        sigma = .17 if "O" in (a, b) else .25
        density = np.exp(-.5 * ((distances[:, None] - centers) / sigma) ** 2).sum(axis=0) / len(cations)
        radial.update({f"radial_{a}_{b}_{k}": value for k, value in enumerate(density)})
        if "O" not in (a, b):
            matching = ((lo == a) & (hi == b)) | ((lo == b) & (hi == a))
            count = common[p[matching], q[matching]]
            for order in range(1, 5):
                graph[f"graph_{a}_{b}_shared_{order}"] = float((count == order).sum() / len(cations))
    return {**radial, **graph}


def inputs(frame):
    features = frame.drop(columns=["id", *TARGETS], errors="ignore")
    numeric = [col for col in features if not col.startswith(("radial_", "graph_")) and col != SYMMETRY]
    return {"tabular": features[numeric].to_numpy(dtype=float), "symmetry": features[[SYMMETRY]].to_numpy(),
            **{name: features.filter(regex=f"^{name}_").to_numpy(dtype=float) for name in ("radial", "graph")}}


@dataclass
class KernelBlock:
    scaler: StandardScaler
    train: np.ndarray
    gamma: float
    weight: float


@dataclass
class Model:
    encoder: OneHotEncoder
    blocks: dict[str, KernelBlock]
    dual: np.ndarray
    mean: np.ndarray

    def predict(self, frame):
        raw = inputs(frame)
        raw["tabular"] = np.column_stack((raw["tabular"], self.encoder.transform(raw["symmetry"])))
        kernel = sum(b.weight * np.exp(-b.gamma * cdist(b.scaler.transform(raw[name]), b.train, "sqeuclidean"))
                     for name, b in self.blocks.items())
        return np.maximum(np.expm1(kernel @ self.dual + self.mean), 0)


def learn(frame, recipe, penalty):
    raw = inputs(frame)
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    raw["tabular"] = np.column_stack((raw["tabular"], encoder.fit_transform(raw["symmetry"])))
    kernel = np.zeros((len(frame), len(frame)))
    blocks = {}
    for name, weight in recipe.items():
        scaler = StandardScaler()
        features = scaler.fit_transform(raw[name])
        distances = cdist(features, features, "sqeuclidean")
        nonzero = distances[distances > 0]
        gamma = 1 / np.median(nonzero) if len(nonzero) else 1.0
        kernel += weight * np.exp(-gamma * distances)
        blocks[name] = KernelBlock(scaler, features, gamma, weight)
    kernel.flat[::len(frame) + 1] += penalty
    y = np.log1p(frame[TARGETS].to_numpy())
    mean = y.mean(axis=0)
    return Model(encoder, blocks, solve(kernel, y - mean, assume_a="pos"), mean)
