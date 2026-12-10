"""Static bindings for explicit Keras layers, merges and model declarations."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from .techniques import argument

if TYPE_CHECKING:
    from .code_flow import Site

ROOTS = {"keras", "tensorflow", "tf_keras"}
LAYERS = {
    "Dense": "affine-layer", "Embedding": "embedding-lookup", "Flatten": "flatten-tensor",
    "Dropout": "dropout", "SpatialDropout1D": "spatial-dropout",
    "SpatialDropout2D": "spatial-dropout", "SpatialDropout3D": "spatial-dropout",
    "Conv1D": "temporal-convolution", "Convolution1D": "temporal-convolution",
    "Conv2D": "spatial-convolution", "Convolution2D": "spatial-convolution",
    "Conv3D": "volumetric-convolution", "Convolution3D": "volumetric-convolution",
    "DepthwiseConv2D": "depthwise-convolution", "SeparableConv2D": "separable-convolution",
    "Conv2DTranspose": "transposed-convolution", "Conv3DTranspose": "transposed-convolution",
    "ZeroPadding1D": "zero-padding", "ZeroPadding2D": "zero-padding", "ZeroPadding3D": "zero-padding",
    "BatchNormalization": "batch-normalization", "LayerNormalization": "layer-normalization",
    "GRU": "gru", "LSTM": "lstm", "MultiHeadAttention": "multihead-attention",
    "MaxPooling1D": "max-pooling", "MaxPooling2D": "max-pooling", "MaxPooling3D": "max-pooling",
    "MaxPool1D": "max-pooling", "MaxPool2D": "max-pooling", "MaxPool3D": "max-pooling",
    "AveragePooling1D": "average-pooling", "AveragePooling2D": "average-pooling", "AveragePooling3D": "average-pooling",
    "AvgPool1D": "average-pooling", "AvgPool2D": "average-pooling", "AvgPool3D": "average-pooling",
    "GlobalAveragePooling1D": "global-average-pooling", "GlobalAveragePooling2D": "global-average-pooling",
    "GlobalAveragePooling3D": "global-average-pooling", "GlobalMaxPooling1D": "global-max-pooling",
    "GlobalMaxPooling2D": "global-max-pooling", "GlobalMaxPooling3D": "global-max-pooling",
    "GlobalAvgPool1D": "global-average-pooling", "GlobalAvgPool2D": "global-average-pooling",
    "GlobalMaxPool1D": "global-max-pooling", "GlobalMaxPool2D": "global-max-pooling",
    "ReLU": "relu", "LeakyReLU": "leaky-relu", "Softmax": "softmax",
    "Activation": "activation-layer", "Reshape": "tensor-reshape", "Permute": "tensor-permutation",
    "UpSampling1D": "upsampling", "UpSampling2D": "upsampling", "UpSampling3D": "upsampling",
}
MERGES = {
    "Concatenate": "tensor-concatenation", "Add": "elementwise-addition",
    "Multiply": "elementwise-multiplication", "Average": "elementwise-average",
    "Maximum": "elementwise-maximum", "Minimum": "elementwise-minimum",
    "Subtract": "elementwise-subtraction", "Dot": "tensor-dot-product",
}
WRAPPERS = {"Bidirectional": "bidirectional-recurrence", "TimeDistributed": "time-distributed-layer"}
ACTIVATIONS = {
    "relu": "relu", "gelu": "gelu", "sigmoid": "sigmoid", "softmax": "softmax",
    "silu": "silu", "swish": "silu", "leaky_relu": "leaky-relu",
}
APPLICATIONS = {
    "DenseNet121", "DenseNet169", "DenseNet201", "Xception", "InceptionV3", "InceptionResNetV2",
    "MobileNet", "MobileNetV2", "MobileNetV3Small", "MobileNetV3Large",
    "ResNet50", "ResNet101", "ResNet152", "ResNet50V2", "ResNet101V2", "ResNet152V2",
    "VGG16", "VGG19", "NASNetMobile", "NASNetLarge", "EfficientNetV2S", "EfficientNetV2M", "EfficientNetV2L",
    *(f"EfficientNetB{i}" for i in range(8)), *(f"EfficientNetV2B{i}" for i in range(4)),
}
TRAINING_SETTINGS = {
    "optimizers": {
        "Adam": "adam", "AdamW": "adamw", "SGD": "stochastic-gradient-descent", "RMSprop": "rmsprop",
        "Adagrad": "adagrad", "Adadelta": "adadelta", "Nadam": "nadam",
    },
    "losses": {
        "BinaryCrossentropy": "binary-cross-entropy", "CategoricalCrossentropy": "cross-entropy",
        "SparseCategoricalCrossentropy": "cross-entropy", "MeanSquaredError": "mean-squared-error-loss",
        "MeanAbsoluteError": "mean-absolute-error-loss", "Huber": "huber-loss",
    },
    "callbacks": {
        "EarlyStopping": "early-stopping", "ModelCheckpoint": "model-checkpointing",
        "ReduceLROnPlateau": "plateau-learning-rate-reduction",
    },
}
SETTINGS_BY_NAME = {
    "optimizers": {name.lower(): value for name, value in TRAINING_SETTINGS["optimizers"].items()},
    "losses": {
        "binary_crossentropy": "binary-cross-entropy", "categorical_crossentropy": "cross-entropy",
        "sparse_categorical_crossentropy": "cross-entropy", "mse": "mean-squared-error-loss",
        "mean_squared_error": "mean-squared-error-loss", "mae": "mean-absolute-error-loss",
        "mean_absolute_error": "mean-absolute-error-loss", "huber": "huber-loss",
    },
}
FIT_APIS = {"fit", "fit_generator"}
PREDICT_APIS = {"predict", "predict_generator"}
MODEL_MUTATIONS = {"load_weights", "set_weights", "pop"}
INPUT_APIS = {"Input", "layers.Input"}
UNHANDLED = object()


@dataclass(frozen=True)
class Tensor:
    sites: frozenset[Site] = frozenset()
    roots: frozenset[Site] | None = None


@dataclass(frozen=True)
class Collection:
    items: tuple
    kind: type


@dataclass(frozen=True)
class Layer:
    site: Site
    multiple: bool = False


@dataclass(frozen=True)
class Model:
    site: Site
    sequential: bool = False
    tail: Site | None = None
    fitted: Site | None = None
    inputs: tuple[Tensor, ...] = ()
    outputs: tuple[Tensor, ...] = ()
    settings: tuple[Site, ...] = ()


@dataclass(frozen=True)
class Setting:
    site: Site
    kind: str


def relative_api(api):
    for prefix in ("keras.", "tensorflow.keras.", "tf_keras."):
        if api.startswith(prefix):
            return api[len(prefix):]
    return ""


def tensor_values(trace, node, env):
    if isinstance(node, (ast.List, ast.Tuple)):
        children = node.elts
    elif isinstance(node, ast.Dict) and all(isinstance(key, ast.Constant) for key in node.keys):
        children = node.values
    else:
        value = trace.value(node, env)
        if isinstance(value, Collection):
            yield from (item if isinstance(item, Tensor) else Tensor() for item in value.items)
        else:
            yield value if isinstance(value, Tensor) else Tensor()
        return
    for child in children:
        yield from tensor_values(trace, child, env)


def collection(trace, node, env):
    values = tuple(trace.value(child, env) for child in node.elts)
    if any(isinstance(item, (Tensor, Layer, Setting, Model)) for item in values):
        return Collection(values, type(node))
    return None

def connect_tensor(trace, node, api, key, values):
    values = tuple(values)
    site = trace.site(key, api, node)
    for origin in frozenset().union(*(value.sites for value in values)):
        trace.edge("passes_explicit_value", origin, site)
    roots = (frozenset().union(*(value.roots for value in values))
             if values and all(value.roots is not None for value in values) else None)
    return Tensor(frozenset({site}), roots)


def sequence(trace, node, env, api):
    site = trace.site("model:keras-sequential-model", api, node)
    layers = argument(node, 0, "layers")
    tail = None
    bound = trace.value(layers, env)
    if isinstance(bound, Collection):
        for next_layer in bound.items:
            if isinstance(next_layer, Layer) and not next_layer.multiple:
                if tail:
                    trace.edge("declared_step_order", tail, next_layer.site)
                tail = next_layer.site
            else:
                tail = None
    return Model(site, sequential=True, tail=tail)


def functional(trace, node, env, api):
    inputs = tuple(tensor_values(trace, argument(node, 0, "inputs", "input"), env))
    outputs = tuple(tensor_values(trace, argument(node, 1, "outputs", "output"), env))
    site = trace.site("model:keras-functional-model", api, node)
    input_roots = frozenset().union(*(value.roots or frozenset() for value in inputs))
    output_roots = frozenset().union(*(value.roots or frozenset() for value in outputs))
    if (input_roots and input_roots == output_roots
            and all(value.roots and not value.sites for value in inputs)
            and all(value.roots for value in outputs)):
        for origin in frozenset().union(*(value.sites for value in outputs)):
            trace.edge("declared_model_output", origin, site)
        return Model(site, inputs=inputs, outputs=outputs)
    return Model(site)


def application(trace, node, env, api):
    # Application factories have different positional signatures. Match explicit input_tensor
    # or the ordinary, keyword-only call that creates its own symbolic input.
    site = trace.site("model:keras-application", api, node)
    explicit = next((kw.value for kw in node.keywords if kw.arg == "input_tensor"), None)
    if explicit is None or isinstance(explicit, ast.Constant) and explicit.value is None:
        if node.args or any(kw.arg is None for kw in node.keywords):
            return Model(site)
        roots = frozenset({site})
    else:
        value = trace.value(explicit, env)
        if not isinstance(value, Tensor) or not value.roots:
            return Model(site)
        for origin in value.sites:
            trace.edge("passes_explicit_value", origin, site)
        roots = value.roots
    inputs = tuple(Tensor(roots=frozenset({root})) for root in sorted(roots, key=lambda node: node.locator()))
    return Model(site, inputs=inputs, outputs=(Tensor(frozenset({site}), roots),))


def model_port(model, name):
    if name in {"inputs", "outputs"}:
        ports = getattr(model, name)
        return Collection(ports, ast.List) if ports else None
    if name in {"input", "output"}:
        ports = getattr(model, name + "s")
        return ports[0] if len(ports) == 1 else None
    return None


def constructor(trace, node, env, api, path):
    if path in INPUT_APIS:
        site = trace.site("model:keras-functional-model", api, node)
        return Tensor(roots=frozenset({site}))
    if path in {"Sequential", "models.Sequential"}:
        return sequence(trace, node, env, api)
    if path in {"Model", "models.Model", "models.Functional"}:
        return functional(trace, node, env, api)
    namespace, _, name = path.rpartition(".")
    kind = namespace.partition(".")[0]
    if kind in TRAINING_SETTINGS and (method := TRAINING_SETTINGS[kind].get(name)):
        return Setting(trace.site("training:" + method, api, node), kind)
    if (namespace == "applications" or namespace.startswith("applications.")) and name in APPLICATIONS:
        return application(trace, node, env, api)
    if namespace == "activations" and name in ACTIVATIONS:
        return connect_tensor(trace, node, api, "architecture:" + ACTIVATIONS[name],
                              tensor_values(trace, argument(node, 0, "x"), env))
    if namespace.startswith("layers.") or namespace == "layers":
        if name in WRAPPERS:
            layer = trace.value(argument(node, 0, "layer"), env)
            result = Layer(trace.site("architecture:" + WRAPPERS[name], api, node))
            if isinstance(layer, Layer) and not layer.multiple:
                trace.edge("wraps_declared_layer", layer.site, result.site)
            return result
        if name in MERGES:
            return Layer(trace.site("architecture:" + MERGES[name], api, node), multiple=True)
        if name in LAYERS:
            method = LAYERS[name]
            activation = argument(node, 0, "activation") if name == "Activation" else None
            if isinstance(activation, ast.Constant) and isinstance(activation.value, str):
                method = ACTIVATIONS.get(activation.value, method)
            return Layer(trace.site("architecture:" + method, api, node))
        if name in ACTIVATIONS:
            return connect_tensor(trace, node, api, "architecture:" + ACTIVATIONS[name],
                                  tensor_values(trace, argument(node, 0, "x", "inputs"), env))
        if name.capitalize() in MERGES:
            return connect_tensor(trace, node, api, "architecture:" + MERGES[name.capitalize()],
                                  tensor_values(trace, argument(node, 0, "inputs"), env))
    return UNHANDLED


def bind_aliases(env, old, updated):
    for name, binding in list(env.items()):
        if binding is old:
            env[name] = updated


def settings(trace, node, value, env, model, field, kind):
    if isinstance(value, (ast.List, ast.Tuple)):
        for entry in value.elts:
            yield from settings(trace, node, entry, env, model, field, kind)
    elif isinstance(value, ast.Dict) and all(isinstance(key, ast.Constant) for key in value.keys):
        for entry in value.values:
            yield from settings(trace, node, entry, env, model, field, kind)
    elif isinstance(value, ast.Constant) and isinstance(value.value, str):
        method = SETTINGS_BY_NAME.get(kind, {}).get(value.value.lower())
        if method:
            yield trace.site("training:" + method, f"{model.site.api}.compile[{field}]", node)
    else:
        binding = trace.value(value, env)
        if isinstance(binding, Setting) and binding.kind == kind:
            yield binding.site
        if isinstance(binding, Collection):
            yield from (item.site for item in binding.items if isinstance(item, Setting) and item.kind == kind)


def operation(trace, node, env, model, method):
    api = model.site.api + "." + method
    if method == "add" and model.sequential:
        layer = trace.value(argument(node, 0, "layer"), env)
        tail = layer.site if isinstance(layer, Layer) and not layer.multiple else None
        if tail and model.tail:
            trace.edge("declared_step_order", model.tail, tail)
        bind_aliases(env, model, replace(model, tail=tail, fitted=None, settings=()))
        return None
    if method in MODEL_MUTATIONS:
        updates = {"tail": None, "settings": ()} if method == "pop" else {}
        bind_aliases(env, model, replace(model, fitted=None, **updates))
        return None
    if method == "compile":
        optimizer = settings(trace, node, argument(node, 0, "optimizer"), env, model, "optimizer", "optimizers")
        loss = settings(trace, node, argument(node, 1, "loss"), env, model, "loss", "losses")
        bind_aliases(env, model, replace(model, settings=(*optimizer, *loss)))
        return None
    if method not in FIT_APIS | PREDICT_APIS:
        return UNHANDLED
    site = trace.site(model.site.method, api, node)
    for origin in trace.sites(argument(node, 0, "x", "generator"), env):
        trace.edge("passes_explicit_value", origin, site)
    if method in FIT_APIS:
        callbacks = next((kw.value for kw in node.keywords if kw.arg == "callbacks"), None)
        declared_callbacks = settings(trace, node, callbacks, env, model, "callbacks", "callbacks")
        for configured in (*model.settings, *declared_callbacks):
            trace.edge("declared_training_setting", configured, site)
        bind_aliases(env, model, replace(model, fitted=site))
        return None
    if model.fitted:
        trace.edge("uses_fitted_estimator", model.fitted, site)
    return Tensor(frozenset({site}))


def call(trace, node, env, api):
    if path := relative_api(api):
        return constructor(trace, node, env, api, path)

    function = node.func
    if isinstance(function, ast.Name):
        layer = env.get(function.id)
    elif isinstance(function, ast.Call) and relative_api(trace.api(function.func, env)):
        layer = trace.value(function, env)
    elif isinstance(function, ast.Attribute) and isinstance(function.value, ast.Name):
        receiver = env.get(function.value.id)
        if isinstance(receiver, Model):
            return operation(trace, node, env, receiver, function.attr)
        if isinstance(receiver, Collection) and function.attr in {
                "append", "extend", "insert", "pop", "remove", "clear", "sort", "reverse"}:
            trace.invalidate(function.value.id, env)
            return None
        return UNHANDLED
    else:
        return UNHANDLED
    if not isinstance(layer, (Layer, Model)):
        return UNHANDLED
    values = tensor_values(trace, argument(node, 0, "inputs", "input", "query"), env)
    if isinstance(layer, Layer) and layer.site.method == "architecture:multihead-attention":
        values = (*values, *tensor_values(trace, argument(node, 1, "value"), env))
        key = argument(node, 2, "key")
        if key is not None:
            values = (*values, *tensor_values(trace, key, env))
    return connect_tensor(trace, node, layer.site.api + ".call", layer.site.method, values)
