"""Find explicit ML data dependencies in pinned source snapshots without executing them."""

import argparse
import ast
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import re
from pathlib import Path
import sqlite3
import warnings

from . import keras_flow, vision_flow
from .harvest import RESTRICTED
from .techniques import CALLS, LIMIT, argument, code_units, provenance, source_receipts

LIBRARIES = {"sklearn", "catboost", "lightgbm", "xgboost", "scipy", "numpy", "pandas", "torch"}
TORCH_LAYERS = {
    "BatchNorm1d": "batch-normalization", "BatchNorm2d": "batch-normalization",
    "Dropout": "dropout", "Dropout1d": "dropout", "Dropout2d": "dropout",
    "Linear": "affine-layer", "ReLU": "relu", "GELU": "gelu",
    "LayerNorm": "layer-normalization", "Conv2d": "spatial-convolution",
    "AdaptiveAvgPool2d": "adaptive-average-pooling", "Flatten": "flatten-tensor",
    "Conv1d": "temporal-convolution", "Conv3d": "volumetric-convolution",
    "LSTM": "lstm", "GRU": "gru", "MaxPool1d": "max-pooling", "MaxPool2d": "max-pooling",
    "AvgPool1d": "average-pooling", "AvgPool2d": "average-pooling",
    "Embedding": "embedding-lookup", "Sigmoid": "sigmoid", "Softmax": "softmax",
    "LeakyReLU": "leaky-relu", "SiLU": "silu",

}
TORCH_FUNCTIONS = {
    "torch.relu": "relu", "torch.nn.functional.relu": "relu",
    "torch.nn.functional.gelu": "gelu", "torch.nn.functional.silu": "silu",
    "torch.nn.functional.leaky_relu": "leaky-relu", "torch.sigmoid": "sigmoid",
    "torch.softmax": "softmax", "torch.nn.functional.softmax": "softmax",
    "torch.flatten": "flatten-tensor", "torch.nn.functional.adaptive_avg_pool2d": "adaptive-average-pooling",
    "torch.nn.functional.max_pool2d": "max-pooling", "torch.nn.functional.avg_pool2d": "average-pooling",
}
TORCH_TENSOR_COPY = {"view", "reshape", "contiguous", "permute", "transpose", "unsqueeze", "squeeze"}
TORCH_JOIN = {"torch.cat", "torch.concat", "torch.stack"}
VALIDATORS = {"sklearn.model_selection.StratifiedKFold", "sklearn.model_selection.GroupKFold",
              "sklearn.model_selection.StratifiedGroupKFold", "sklearn.model_selection.TimeSeriesSplit",
              "sklearn.model_selection.KFold"}
TRANSFORMS = {"features", "preprocessing"}
ESTIMATORS = {"model", "ensemble", "postprocessing"}
MERGES = {"numpy.concatenate", "numpy.column_stack", "numpy.hstack",
          "scipy.sparse.hstack"}
TUPLE_WRAPPERS = {"numpy.asarray", "numpy.array", "lightgbm.Dataset", "xgboost.DMatrix",
                  "catboost.Pool"}
LOW_LEVEL_TRAIN = {"lightgbm.train": "lightgbm", "xgboost.train": "xgboost"}
MERGE_API = {"pandas.merge", "pandas.merge_asof", "DataFrame.merge"}
PANDAS_READ = {"pandas.read_csv", "pandas.read_table", "pandas.read_parquet", "pandas.read_feather"}
CROSS_VALIDATION = {
    "sklearn.model_selection.cross_val_predict": "validation:cross-fitted-predictions",
    "sklearn.model_selection.cross_val_score": "validation:cross-validated-scoring",
    "sklearn.model_selection.cross_validate": "validation:cross-validated-scoring",
}
PREDICTION_METRICS = {
    "roc_auc_score": ("validation:roc-auc", "y_score"),
    "average_precision_score": ("validation:average-precision", "y_score"),
    "log_loss": ("validation:log-loss", "y_pred"),
    "accuracy_score": ("validation:classification-accuracy", "y_pred"),
    "f1_score": ("validation:f1-score", "y_pred"),
    "mean_squared_error": ("validation:squared-error", "y_pred"),
    "root_mean_squared_error": ("validation:squared-error", "y_pred"),
    "mean_absolute_error": ("validation:absolute-error", "y_pred"),
}
FRAME_COPIES = {"astype", "copy", "drop", "dropna", "reset_index", "rename",
                "select_dtypes", "set_index", "sort_index", "sort_values"}
FRAME_METHODS = {"merge", "diff", "fillna", "shift"}
TABLE_WINDOWS = {"groupby", "rolling", "ewm", "resample"}
WINDOW_REDUCTIONS = {"agg", "aggregate", "count", "max", "mean", "median", "min", "quantile",
                     "size", "std", "sum", "transform", "var"}
SCHEMA = """
pragma foreign_keys=on;
create table source (
    id integer primary key, provider text not null, contest text not null,
    repository text not null, revision text not null, path text not null,
    url text not null, source_sha256 text not null, rank integer, rank_source text, cited_in text not null
);
create table dependency (
    source_id integer not null references source(id), relation text not null,
    upstream text not null, downstream text not null,
    upstream_site text not null, downstream_site text not null,
    primary key(source_id,relation,upstream_site,downstream_site,upstream,downstream)
) without rowid;
create index by_dependency on dependency(upstream,downstream);
"""


@dataclass(frozen=True)
class Site:
    method: str
    api: str
    cell: int | None
    line: int
    column: int
    end_line: int
    end_column: int

    def locator(self):
        return json.dumps({
            "api": self.api, "cell": self.cell, "line": self.line, "column": self.column,
            "end_line": self.end_line, "end_column": self.end_column,
        }, sort_keys=True)


@dataclass(frozen=True)
class Instance:
    constructor: Site
    fitted: Site | None = None


@dataclass(frozen=True)
class Tabular:
    sites: frozenset[Site] = frozenset()


@dataclass(frozen=True)
class Window:
    frame: Tabular
    stage: Site


@dataclass(frozen=True)
class OutputTuple:
    parts: tuple[frozenset[Site], ...]


@dataclass(frozen=True)
class SplitIndex:
    site: Site


def library_method(api):
    parts = api.split(".")
    if len(parts) < 2 or parts[0] not in LIBRARIES:
        return None
    return CALLS.get(parts[-1])


class Bindings(ast.NodeVisitor):
    """Names whose binding may change inside an opaque or repeated block."""

    def __init__(self):
        self.names = set()
        self.unknown = False

    def visit_Global(self, node):
        self.names.update(node.names)

    visit_Nonlocal = visit_Global

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.names.add(node.id)

    def visit_Import(self, node):
        for alias in node.names:
            if alias.name == "*":
                self.unknown = True
            else:
                self.names.add(alias.asname or alias.name.split(".")[0])

    visit_ImportFrom = visit_Import

    def visit_FunctionDef(self, node):
        self.names.add(node.name)

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef

    def visit_ExceptHandler(self, node):
        self.names.add(node.name)
        self.generic_visit(node)

    def visit_MatchAs(self, node):
        self.names.add(node.name)
        self.generic_visit(node)

    visit_MatchStar = visit_MatchAs

    def visit_MatchMapping(self, node):
        self.names.add(node.rest)
        self.generic_visit(node)


class Trace:
    def __init__(self):
        self.cell = None
        self.edges = set()

    def site(self, method, api, node):
        return Site(method, api, self.cell, node.lineno, node.col_offset, node.end_lineno, node.end_col_offset)

    def edge(self, relation, upstream, downstream):
        if upstream != downstream:
            self.edges.add((relation, upstream, downstream))

    def api(self, node, env):
        if isinstance(node, ast.Name):
            binding = env.get(node.id)
            return binding if isinstance(binding, str) else ""
        if isinstance(node, ast.Attribute):
            base = self.api(node.value, env)
            return f"{base}.{node.attr}" if base else ""
        return ""

    def sites(self, node, env, *, sequence=False):
        if sequence and isinstance(node, (ast.List, ast.Tuple)):
            return frozenset().union(*(self.sites(item, env) for item in node.elts))
        value = self.value(node, env)
        if isinstance(value, (Tabular, keras_flow.Tensor)):
            return value.sites
        return value if isinstance(value, frozenset) else frozenset()

    def data_operation(self, node, api, inputs, stage=None):
        stage = stage or ":".join(CALLS[api.split(".")[-1]])
        site = self.site(stage, api, node)
        for origin in inputs:
            self.edge("passes_explicit_value", origin, site)
        return frozenset({site})

    def frame_call(self, node, receiver, env):
        method = node.func.attr
        inplace = next((kw.value for kw in node.keywords if kw.arg in {"inplace", None}), None)
        if inplace is not None and not (isinstance(inplace, ast.Constant) and inplace.value is False):
            for name, binding in list(env.items()):
                if binding is receiver:
                    env.pop(name)
            return None
        if method in FRAME_COPIES:
            return receiver
        if method == "to_numpy":
            return receiver.sites
        if method in TABLE_WINDOWS:
            stage = ":".join(CALLS[method])
            return Window(receiver, self.site(stage, "DataFrame." + method, node))
        if method not in FRAME_METHODS:
            return None
        inputs = receiver.sites
        if method == "merge":
            inputs |= self.sites(argument(node, 0, "right"), env)
        return Tabular(self.data_operation(node, "DataFrame." + method, inputs))

    def apply_window(self, node, receiver):
        method = node.func.attr
        if method not in WINDOW_REDUCTIONS:
            return None
        result = self.data_operation(
            node, receiver.stage.api + "." + method, receiver.frame.sites, receiver.stage.method)
        return Tabular(result)

    def pipe(self, node, env, api):
        if api.endswith(".make_pipeline"):
            steps = node.args
        else:
            declaration = argument(node, 0, "steps")
            if not isinstance(declaration, (ast.List, ast.Tuple)):
                return None
            if any(not isinstance(item, ast.Tuple) or len(item.elts) != 2 or
                   not isinstance(item.elts[0], ast.Constant) or type(item.elts[0].value) is not str
                   for item in declaration.elts):
                return None
            if len({item.elts[0].value for item in declaration.elts}) != len(declaration.elts):
                return None
            steps = [item.elts[1] for item in declaration.elts]
        if any(isinstance(step, ast.Starred) for step in steps):
            return None
        values = [self.value(step, env) for step in steps]
        if len(values) < 2 or not all(isinstance(item, Instance) for item in values):
            return None
        if any(item.constructor.method.split(":")[0] not in TRANSFORMS for item in values[:-1]):
            return None
        for upstream, downstream in zip(values, values[1:]):
            self.edge("declared_step_order", upstream.constructor, downstream.constructor)
        return None

    def sequential(self, node, env):
        # Only accept a fully resolved sequence of explicitly registered layers.
        values = [self.value(step, env) for step in node.args]
        if (len(values) >= 2 and not node.keywords
                and all(isinstance(item, Instance) and item.constructor.api.startswith("torch.nn.")
                        for item in values)):
            sequence = self.site("architecture:sequential-layer-stack", "torch.nn.Sequential", node)
            for upstream, downstream in zip(values, values[1:]):
                self.edge("declared_step_order", upstream.constructor, downstream.constructor)
            for layer in values:
                self.edge("declared_component", layer.constructor, sequence)
            return Instance(sequence)
        return None

    def vision_recipe(self, node, env, api):
        steps = argument(node, 0, "transforms")
        if not isinstance(steps, (ast.List, ast.Tuple)):
            return None
        values = [self.value(step, env) for step in steps.elts]
        known = [value.constructor if isinstance(value, Instance) and self.vision_transform(value.constructor)
                 else None for value in values]
        method = ("preprocessing:image-transform-selection" if api in vision_flow.CHOICES
                  else "preprocessing:composed-image-transforms")
        recipe = self.site(method, api, node)
        if api in vision_flow.ORDERED:
            for upstream, downstream in zip(known, known[1:]):
                if upstream and downstream:
                    self.edge("declared_step_order", upstream, downstream)
        parts = [part for part in known if part is not None]
        if len(parts) >= 2:
            relation = "declared_candidate" if api in vision_flow.CHOICES else "declared_component"
            for part in parts:
                self.edge(relation, part, recipe)
        return Instance(recipe) if parts and len(parts) == len(values) else None

    @staticmethod
    def vision_transform(site):
        return site.api.startswith(vision_flow.PREFIXES)

    def apply_vision(self, node, env, recipe):
        input_name = "image" if recipe.api.startswith("albumentations.") else "img"
        origins = self.sites(argument(node, 0, input_name), env)
        site = self.site(recipe.method, recipe.api + ".__call__", node)
        self.edge("uses_declared_recipe", recipe, site)
        for origin in origins:
            self.edge("passes_explicit_value", origin, site)
        return frozenset({site})

    def split(self, node, env):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr != "split":
            return None
        validator = self.value(node.func.value, env)
        if not isinstance(validator, Instance) or validator.constructor.api not in VALIDATORS:
            return None
        api = validator.constructor.api
        site = self.site(validator.constructor.method, api + ".split", node)
        for origin in self.sites(argument(node, 0, "X"), env):
            self.edge("passes_explicit_value", origin, site)
        return site

    def fold_loop_bindings(self, loop, env):
        iterator, target = loop.iter, loop.target
        if isinstance(iterator, ast.Call) and self.api(iterator.func, env) == "builtins.enumerate":
            if (not isinstance(target, (ast.List, ast.Tuple)) or len(target.elts) != 2
                    or not isinstance(target.elts[0], ast.Name)):
                return {}
            iterator, target = argument(iterator, 0, "iterable"), target.elts[1]
        if (isinstance(target, (ast.List, ast.Tuple)) and len(target.elts) == 2
                and all(isinstance(item, ast.Name) for item in target.elts)
                and target.elts[0].id != target.elts[1].id
                and (split := self.split(iterator, env))):
            return {item.id: SplitIndex(split) for item in target.elts}
        return {}

    def torch_call(self, node, env, api):
        if api in TORCH_FUNCTIONS:
            origins = self.sites(argument(node, 0, "input"), env)
            return self.data_operation(node, api, origins, "architecture:" + TORCH_FUNCTIONS[api])
        if api in TORCH_JOIN:
            return self.sites(argument(node, 0, "tensors"), env, sequence=True)
        layer = self.value(node.func, env)
        if isinstance(layer, Instance) and layer.constructor.api.startswith("torch.nn."):
            api = layer.constructor.api + ".forward"
            value = self.data_operation(node, api, self.sites(argument(node, 0, "input"), env),
                                        layer.constructor.method)
            if layer.constructor.api == "torch.nn.Sequential":
                self.edge("uses_declared_recipe", layer.constructor, next(iter(value)))
            if layer.constructor.method in {"architecture:lstm", "architecture:gru"}:
                return OutputTuple((value, value))
            return value
        if isinstance(layer, Instance) and self.vision_transform(layer.constructor):
            return self.apply_vision(node, env, layer.constructor)
        return None

    def cross_validation(self, node, env, api):
        if (len(node.args) > 3 or any(kw.arg is None for kw in node.keywords)
                or any(isinstance(item, ast.Starred) for item in node.args)):
            return None
        site = self.site(CROSS_VALIDATION[api], api, node)
        estimator = self.value(argument(node, 0, "estimator"), env)
        if isinstance(estimator, Instance) and estimator.constructor.method.split(":")[0] in ESTIMATORS:
            self.edge("uses_declared_estimator", estimator.constructor, site)
        splitter = self.value(argument(node, 3, "cv"), env)
        if isinstance(splitter, Instance) and splitter.constructor.api in VALIDATORS:
            self.edge("uses_declared_splitter", splitter.constructor, site)
        inputs = self.sites(argument(node, 1, "X"), env) | self.sites(argument(node, 2, "y"), env)
        for origin in inputs:
            self.edge("passes_explicit_value", origin, site)
        if api.endswith(".cross_val_predict"):
            return frozenset({site})
        return None

    def call(self, node, env):
        api = self.api(node.func, env)
        keras_value = keras_flow.call(self, node, env, api)
        if keras_value is not keras_flow.UNHANDLED:
            return keras_value
        if api == "torch.nn.Sequential":
            return self.sequential(node, env)
        if api in vision_flow.ORDERED | vision_flow.CHOICES:
            return self.vision_recipe(node, env, api)
        if stage := vision_flow.method(api):
            return Instance(self.site(stage, api, node))
        if api in vision_flow.READERS:
            return self.data_operation(node, api, (), "data:image-file-input")
        if api == "cv2.cvtColor":
            return self.data_operation(node, api, self.sites(argument(node, 0, "src"), env),
                                       "preprocessing:image-color-conversion")
        if api == "sklearn.model_selection.train_test_split":
            if not node.args or any(isinstance(item, ast.Starred) for item in node.args):
                return None
            parts = []
            site = self.site("validation:holdout-split", api, node)
            for item in node.args:
                for origin in self.sites(item, env):
                    self.edge("passes_explicit_value", origin, site)
                parts.extend([frozenset({site})] * 2)
            return OutputTuple(tuple(parts))
        if api in {"sklearn.pipeline.Pipeline", "sklearn.pipeline.make_pipeline"}:
            return self.pipe(node, env, api)
        if api in CROSS_VALIDATION:
            return self.cross_validation(node, env, api)
        if api.startswith("sklearn.metrics.") and (metric := PREDICTION_METRICS.get(api.rsplit(".", 1)[-1])):
            stage, prediction_keyword = metric
            predictions = self.sites(argument(node, 1, prediction_keyword), env)
            for prediction in predictions:
                # The reference labels are outside this prediction edge.
                if prediction.api.endswith((".predict", ".predict_proba", ".decision_function", ".cross_val_predict")):
                    self.edge("scores_predictions", prediction, self.site(stage, api, node))
            return None
        if api in LOW_LEVEL_TRAIN:
            site = self.site("model:" + LOW_LEVEL_TRAIN[api], api, node)
            for origin in self.sites(argument(node, 1, "train_set", "dtrain"), env):
                self.edge("passes_explicit_value", origin, site)
            return Instance(site, fitted=site)
        if api in MERGES:
            return self.sites(argument(node, 0, "objs", "tup", "blocks", "arrays"), env, sequence=True)
        if api == "pandas.concat":
            inputs = argument(node, 0, "objs")
            if isinstance(inputs, (ast.List, ast.Tuple)) and len(inputs.elts) >= 2:
                frames = [self.value(item, env) for item in inputs.elts]
                if all(isinstance(frame, Tabular) for frame in frames):
                    origins = frozenset().union(*(frame.sites for frame in frames))
                    return Tabular(self.data_operation(node, api, origins, "features:table-concatenation"))
                return frozenset().union(*(frame.sites if isinstance(frame, Tabular) else frame
                                           for frame in frames if isinstance(frame, (Tabular, frozenset))))
            return self.sites(inputs, env)
        if api in TUPLE_WRAPPERS:
            return self.sites(argument(node, 0, "data", "a", "object"), env)
        method = library_method(api)
        if api.startswith("torch.nn.") and (layer := TORCH_LAYERS.get(api.split(".")[-1])):
            return Instance(self.site("architecture:" + layer, api, node))
        if api in VALIDATORS:
            return Instance(self.site(":".join(method), api, node))
        if api in PANDAS_READ:
            # With chunking or iteration, these CSV readers yield a reader rather than a DataFrame.
            if api in {"pandas.read_csv", "pandas.read_table"} and any(
                kw.arg in {None, "chunksize", "iterator"} for kw in node.keywords
            ):
                return None
            return Tabular(self.data_operation(node, api, (), "data:tabular-file-input"))
        if api == "pandas.DataFrame":
            return Tabular(self.sites(argument(node, 0, "data"), env))
        if api in MERGE_API:
            inputs = (self.sites(argument(node, 0, "left"), env)
                      | self.sites(argument(node, 1, "right"), env))
            return Tabular(self.data_operation(node, api, inputs))
        if api in {"pandas.get_dummies", "scipy.stats.rankdata"}:
            inputs = self.sites(argument(node, 0, "data", "a"), env)
            result = self.data_operation(node, api, inputs)
            return Tabular(result) if api == "pandas.get_dummies" else result
        if api in {"numpy.mean", "numpy.average"}:
            axis = argument(node, 1, "axis")
            data = argument(node, 0, "a")
            if not isinstance(data, (ast.List, ast.Tuple)):
                return None
            origins = self.sites(data, env, sequence=True)
            if (isinstance(axis, ast.Constant) and type(axis.value) is int and axis.value == 0
                    and all(self.sites(item, env) for item in data.elts)
                    and len(origins) >= 2 and all(site.api.endswith((".predict", ".predict_proba"))
                                                  for site in origins)):
                return self.data_operation(node, api, origins, "ensemble:score-averaging")
            return None
        if method and method[0] in TRANSFORMS | ESTIMATORS:
            return Instance(self.site(":".join(method), api, node))
        if isinstance(node.func, (ast.Name, ast.Attribute, ast.Call)) and (value := self.torch_call(node, env, api)) is not None:
            return value
        if not isinstance(node.func, ast.Attribute):
            return None
        receiver = self.value(node.func.value, env)
        if (isinstance(receiver, frozenset) and node.func.attr in TORCH_TENSOR_COPY and receiver
                and all(site.api.startswith("torch.") for site in receiver)):
            return receiver
        if isinstance(receiver, Tabular):
            return self.frame_call(node, receiver, env)
        if isinstance(receiver, Window):
            return self.apply_window(node, receiver)
        if not isinstance(receiver, Instance):
            return None
        operation = node.func.attr
        stage = receiver.constructor.method.split(":")[0]
        fit = (operation == "fit" or (operation == "fit_transform" and stage in TRANSFORMS)
               or (operation == "fit_predict" and stage in ESTIMATORS))
        transform = operation in {"transform", "fit_transform"} and stage in TRANSFORMS
        predict = operation in {"predict", "predict_proba", "decision_function", "fit_predict"} and stage in ESTIMATORS
        if not (fit or transform or predict):
            return None
        constructor = receiver.constructor
        qualified_operation = constructor.api.rsplit(".", 1)[0] + "." + operation if (
            constructor.api in LOW_LEVEL_TRAIN) else constructor.api + "." + operation
        site = self.site(constructor.method, qualified_operation, node)
        for origin in self.sites(argument(node, 0, "X", "x", "data", "raw_documents", "documents"), env):
            self.edge("passes_explicit_value", origin, site)
        if fit:
            fitted = Instance(constructor, site)
            # Replace bound aliases to the same estimator, leaving independent constructors alone.
            for name, binding in list(env.items()):
                if binding is receiver:
                    env[name] = fitted
        if transform or predict:
            if not fit and receiver.fitted:
                self.edge("uses_fitted_estimator", receiver.fitted, site)
            return frozenset({site})
        return fitted

    def value(self, node, env):
        if isinstance(node, ast.Name):
            return env.get(node.id)
        if isinstance(node, ast.Attribute):
            value = self.value(node.value, env) if node.attr == "values" else None
            if isinstance(value, Tabular):
                return value.sites
            if isinstance(node.value, ast.Name):
                model = env.get(node.value.id)
                if isinstance(model, keras_flow.Model):
                    return keras_flow.model_port(model, node.attr)
                member = env.get(f"{node.value.id}.{node.attr}")
                if member is not None:
                    return member
            return self.api(node, env) or None
        if isinstance(node, (ast.List, ast.Tuple)):
            return keras_flow.collection(self, node, env)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            left, right = self.value(node.left, env), self.value(node.right, env)
            if (isinstance(node.op, ast.Add) and isinstance(left, keras_flow.Collection)
                    and isinstance(right, keras_flow.Collection) and left.kind is right.kind):
                return keras_flow.Collection(left.items + right.items, left.kind)
            origins = frozenset().union(*(value for value in (left, right) if isinstance(value, frozenset)))
            if origins and all(site.api.startswith("torch.") for site in origins):
                return origins
            return None
        if isinstance(node, ast.Subscript):
            container = node.value
            if isinstance(container, ast.Attribute) and container.attr in {"iloc", "loc"}:
                container = container.value
            value = self.value(container, env)
            if isinstance(value, keras_flow.Collection) and isinstance(node.slice, ast.Constant):
                index = node.slice.value
                if type(index) is int and -len(value.items) <= index < len(value.items):
                    return value.items[index]
            indices = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            for index in indices:
                split_index = env.get(index.id) if isinstance(index, ast.Name) else None
                if isinstance(split_index, SplitIndex):
                    origins = frozenset({split_index.site})
                    if isinstance(value, Tabular):
                        return Tabular(value.sites | origins)
                    return (value if isinstance(value, frozenset) else frozenset()) | origins
            if isinstance(value, OutputTuple) and isinstance(node.slice, ast.Constant):
                offset = node.slice.value
                if type(offset) is int and -len(value.parts) <= offset < len(value.parts):
                    return value.parts[offset]
            return value if isinstance(value, (Tabular, Window, frozenset)) else None
        if isinstance(node, ast.Call):
            return self.call(node, env)
        return None

    def container(self, node, env):
        if isinstance(node, ast.ImportFrom) and (node.level or not node.module):
            imports = [(alias.asname or alias.name, "") for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            imports = [(alias.asname or alias.name, f"{node.module}.{alias.name}") for alias in node.names]
        else:
            imports = [(alias.asname or alias.name.split(".")[0],
                        alias.name if alias.asname else alias.name.split(".")[0])
                       for alias in node.names]
        for name, api in imports:
            if name == "*":
                env.clear()
            elif api.partition(".")[0] in LIBRARIES | keras_flow.ROOTS | vision_flow.ROOTS or api == "builtins.enumerate":
                env[name] = api
            else:
                env.pop(name, None)

    def block(self, statements, env):
        for node in statements:
            if isinstance(node, (ast.Break, ast.Continue, ast.Raise)):
                break
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self.container(node, env)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                value = self.value(node.value, env)
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        env[target.id] = value
                    elif (isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, OutputTuple)
                          and len(target.elts) == len(value.parts)
                          and all(isinstance(item, ast.Name) for item in target.elts)):
                        for item, part in zip(target.elts, value.parts, strict=True):
                            env[item.id] = part
                    else:
                        # Unresolved destructuring and mutation invalidate affected bindings.
                        for item in ast.walk(target):
                            if isinstance(item, ast.Name):
                                self.invalidate(item.id, env)
            elif isinstance(node, ast.Expr):
                expression = node.value
                self.value(expression, env)
                if isinstance(expression, ast.Call) and isinstance(expression.func, ast.Attribute):
                    if expression.func.attr in {"set_params", "load_model", "partial_fit", "update", "insert",
                                                "append", "extend", "pop", "clear", "reverse", "sort",
                                                "add_module", "set_submodule"}:
                        receiver = expression.func.value
                        if isinstance(receiver, ast.Attribute) and receiver.attr == "transforms":
                            receiver = receiver.value
                        if isinstance(receiver, ast.Name):
                            self.invalidate(receiver.id, env)
            elif isinstance(node, ast.Return):
                self.value(node.value, env)
                break
            else:
                self.nested(node, env)

    @staticmethod
    def invalidate(name, env):
        value = env.pop(name, None)
        if isinstance(value, (Instance, Tabular, keras_flow.Model, keras_flow.Collection)):
            for alias, bound in list(env.items()):
                if value is bound:
                    env.pop(alias)

    def torch_module(self, node, env):
        if node.decorator_list or len(node.bases) != 1 or self.api(node.bases[0], env) != "torch.nn.Module":
            return
        functions = {item.name: item for item in node.body if isinstance(item, ast.FunctionDef)}
        if not {"__init__", "forward"} <= functions.keys():
            return
        initializer, forward = functions["__init__"], functions["forward"]
        if initializer.decorator_list or forward.decorator_list or {"__setattr__", "__getattr__"} & functions.keys():
            return
        if not initializer.args.args or not forward.args.args:
            return
        constructor_env = self.function_env(initializer, env)
        fields = {}
        def attribute(attr, name):
            return isinstance(attr, ast.Attribute) and isinstance(attr.value, ast.Name) and attr.value.id == name
        constructor_self = initializer.args.args[0].arg
        for item in initializer.body:
            if isinstance(item, (ast.Break, ast.Continue, ast.Raise, ast.Return)):
                break
            if (isinstance(item, ast.Assign) and len(item.targets) == 1
                    and attribute(item.targets[0], constructor_self)):
                value = self.value(item.value, constructor_env)
                if isinstance(value, Instance) and value.constructor.api.startswith("torch.nn."):
                    fields[item.targets[0].attr] = value
                    continue
            for change in ast.walk(item):
                if attribute(change, constructor_self) and isinstance(change.ctx, (ast.Store, ast.Del)):
                    fields.pop(change.attr, None)
            self.block([item], constructor_env)
        for method in functions.values():
            if method is initializer:
                continue
            arguments = method.args.args
            if not arguments:
                continue
            receiver = arguments[0].arg
            for item in ast.walk(method):
                if attribute(item, receiver) and isinstance(item.ctx, (ast.Store, ast.Del)):
                    fields.pop(item.attr, None)
        if any(isinstance(item, ast.Call) and
               ((isinstance(item.func, ast.Name) and item.func.id in {"setattr", "delattr"})
                or (isinstance(item.func, ast.Attribute) and item.func.attr in {"add_module", "set_submodule"}))
               for item in ast.walk(node)):
            return
        forward_name = forward.args.args[0].arg
        if any(isinstance(item, ast.Name) and item.id == forward_name and isinstance(item.ctx, (ast.Store, ast.Del))
               for item in ast.walk(forward)):
            return
        inner = self.function_env(forward, env)
        inner.update({f"{forward_name}.{key}": binding for key, binding in fields.items()})
        self.block(forward.body, inner)

    @staticmethod
    def function_env(node, env):
        bindings = Bindings()
        for item in node.body:
            bindings.visit(item)
        parameters = {arg.arg for arg in ast.walk(node.args) if isinstance(arg, ast.arg)}
        return {name: value for name, value in env.items()
                if isinstance(value, str) and name not in bindings.names | parameters}

    def nested(self, node, env):
        changes = Bindings()
        changes.visit(node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.block(node.body, self.function_env(node, env))
        else:
            # Analyze blocks in isolation. Runtime ordering, branch merges, closure state and
            # dependencies across iterations remain outside this pass.
            inner = {name: value for name, value in env.items()
                     if isinstance(value, str) and name not in changes.names}
            if isinstance(node, ast.ClassDef):
                self.torch_module(node, inner)
                self.block(node.body, inner)
            else:
                loop_body = inner.copy()
                if isinstance(node, ast.For):
                    loop_body.update(self.fold_loop_bindings(node, env))
                for attr in ("body", "orelse", "finalbody"):
                    body = getattr(node, attr, None)
                    if isinstance(body, list):
                        self.block(body, loop_body if attr == "body" else inner.copy())
                for handler in getattr(node, "handlers", ()):
                    self.block(handler.body, inner.copy())
                for case in getattr(node, "cases", ()):
                    self.block(case.body, inner.copy())
        if changes.unknown:
            env.clear()
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            env.pop(node.name, None)
        else:
            # A control-flow join drops all prior value provenance, including possible mutations.
            for name, binding in list(env.items()):
                if name in changes.names or not isinstance(binding, str):
                    env.pop(name)


def trace_source(path, raw, trace):
    env = {"enumerate": "builtins.enumerate"}
    errors = 0
    notebook_cells = None
    if path.suffix == ".ipynb":
        notebook = json.loads(raw)
        if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
            raise ValueError("Invalid notebook cell structure")
        notebook_cells = notebook["cells"]
    for cell, code in code_units(path, raw):
        if notebook_cells is not None:
            # Claim notebook order only as stored. Magic cells may mutate the namespace.
            prior = notebook_cells[(trace.cell or 0):cell - 1]
            original = notebook_cells[cell - 1]["source"]
            original = "".join(original) if isinstance(original, list) else original
            if any(line.lstrip().startswith(("%", "!", "?")) for line in original.splitlines()):
                env.clear()
                trace.cell = cell
                continue
            if any(isinstance(item, dict) and item.get("cell_type") == "code" for item in prior):
                env.clear()
        trace.cell = cell
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(code)
            trace.block(tree.body, env)
        except (SyntaxError, RecursionError):
            errors += 1
            env.clear()
    return errors


def extract(path, raw):
    trace = Trace()
    errors = trace_source(path, raw, trace)
    return sorted((relation, up.method, down.method, up.locator(), down.locator())
                  for relation, up, down in trace.edges), errors


def summarize(db):
    result = {}
    for label, term in [("sources", "1"), ("contests", "distinct provider || '/' || contest")]:
        result[label] = db.execute(f"select count({term}) from source").fetchone()[0]
        result[label + "_with_edges"] = db.execute(
            f"select count({term}) from source where exists "
            "(select 1 from dependency where source_id=source.id)").fetchone()[0]
        result[label + "_with_cross_method_edges"] = db.execute(
            f"select count({term}) from source where exists "
            "(select 1 from dependency where source_id=source.id and upstream!=downstream)"
        ).fetchone()[0]
    result["edges_by_relation"] = dict(db.execute("select relation,count(*) from dependency group by relation"))
    result["cross_cell_edges"] = db.execute("""
        select count(*) from dependency
        where json_extract(upstream_site,'$.cell') != json_extract(downstream_site,'$.cell')
    """).fetchone()[0]
    for label, relation in [("explicit", "passes_explicit_value"), ("declared", "declared_step_order")]:
        result[label + "_sources"] = db.execute(
            "select count(distinct source_id) from dependency where relation=?", (relation,)).fetchone()[0]
    result["distinct_method_pair_dependencies"] = db.execute("""
        select count(*) from (select distinct upstream,downstream from dependency where upstream!=downstream)
    """).fetchone()[0]
    result["cited_sources"] = db.execute("select count(*) from source where cited_in!='[]'").fetchone()[0]
    result["cited_sources_with_edges"] = db.execute("""
        select count(distinct source.id) from source join dependency on source.id=source_id where cited_in!='[]'
    """).fetchone()[0]
    result["by_provider"] = [dict(zip(("provider", "sources", "contests", "rank_slots"), row))
                             for row in db.execute("""
        select provider,count(distinct source.id),count(distinct contest),count(distinct contest || '/' || rank)
        from source join dependency on source.id=source_id group by provider order by provider
    """)]
    return result


def build(manifest, cache, database, *, additional=()):
    database = Path(database)
    staging = database.with_suffix(database.suffix + ".building")
    if database.exists():
        raise FileExistsError(database)
    with staging.open("xb"):
        pass
    issues = Counter()
    seen = {}
    try:
        with sqlite3.connect(staging) as db:
            db.executescript(SCHEMA)
            for record, path in source_receipts([(manifest, cache), *additional]):
                if RESTRICTED.search(record["contest"] + " " + record["repository"]):
                    issues["restricted"] += 1
                    continue
                url = provenance(record)
                key = (record["provider"], record["contest"], url, record["commit"])
                try:
                    with path.open("rb") as stream:
                        raw = stream.read(LIMIT + 1)
                    if len(raw) > LIMIT:
                        issues["too_large"] += 1
                        continue
                    digest = hashlib.sha256(raw).hexdigest()
                    if digest != record["sha256"]:
                        raise RuntimeError(f"Source bytes changed: {url}")
                    if key not in seen:
                        rows, skipped_cells = extract(path, raw)
                        issues["unparsed_code_units"] += skipped_cells
                except (OSError, UnicodeError, ValueError, TypeError, KeyError) as error:
                    issues[type(error).__name__] += 1
                    continue
                citations = []
                for item in record.get("cited_in", []):
                    topic = item["topic"]
                    expected = f'https://www.kaggle.com/competitions/{record["contest"]}/discussion/{topic}'
                    if (item["url"] != expected or not all(type(item[key]) is int and item[key] > 0
                                                           for key in ("topic", "rank", "team_id"))
                            or item["rank"] > 10 or not re.fullmatch(r"[a-f0-9]{64}", item["body_sha256"])):
                        raise ValueError(f"Invalid source citation: {url}")
                    citations.append({field: item[field] for field in ("topic", "rank", "team_id", "url", "body_sha256")})
                if key in seen:
                    prior_id, prior_digest = seen[key]
                    if digest != prior_digest:
                        raise ValueError(f"Inconsistent source receipts: {url}")
                    prior_rank, rank_source, saved = db.execute(
                        "select rank,rank_source,cited_in from source where id=?", (prior_id,)
                    ).fetchone()
                    incoming = record.get("rank")
                    if prior_rank is not None and incoming is not None and prior_rank != incoming:
                        raise ValueError(f"Conflicting source rank receipts: {url}")
                    combined = {json.dumps(item, sort_keys=True) for item in [*json.loads(saved), *citations]}
                    db.execute("update source set rank=?,rank_source=?,cited_in=? where id=?", (
                        prior_rank or incoming, rank_source or record.get("rank_source"),
                        "[" + ",".join(sorted(combined)) + "]", prior_id,
                    ))
                    issues["duplicate_receipts_merged"] += 1
                    continue
                source_id = db.execute("insert into source values (null,?,?,?,?,?,?,?,?,?,?)", (
                    record["provider"], record["contest"], record["repository"], record["commit"],
                    record["path"], url, digest, record.get("rank"), record.get("rank_source"),
                    json.dumps(citations, sort_keys=True),
                )).lastrowid
                seen[key] = (source_id, digest)
                db.executemany("insert into dependency values (?,?,?,?,?,?)",
                               ((source_id, *row) for row in rows))
            summary = summarize(db)
            if db.execute("pragma integrity_check").fetchone()[0] != "ok" or db.execute(
                    "pragma foreign_key_check").fetchone():
                raise RuntimeError("Dependency database integrity check failed")
        database.hardlink_to(staging)
    finally:
        staging.unlink()
    return {**summary, "issues": dict(issues)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--additional", type=Path, action="append", nargs=2, default=[])
    args = parser.parse_args()
    print(json.dumps(build(args.manifest, args.cache, args.output, additional=args.additional), indent=2))


if __name__ == "__main__":
    main()
