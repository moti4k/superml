from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
import json
import unittest

from ml_system.campaign import research_index
from ml_system.campaign.code_flow import build, extract


def graph(code):
    rows, errors = extract(Path("submitted.py"), dedent(code).encode())
    if errors:
        raise AssertionError(f"Fixture has {errors} parse errors")
    return {(relation, upstream, downstream) for relation, upstream, downstream, *_ in rows}


class KerasFlowTests(unittest.TestCase):
    def test_functional_aliases_connect_both_branches_and_declared_output(self):
        actual = graph("""
            import tensorflow as tf
            from tensorflow.keras import layers as L
            first = tf.keras.Input(shape=(10,))
            second = tf.keras.Input(shape=(20,))
            a = L.Dense(8)(first)
            conv = L.Conv1D(8, 3)
            b = conv(second)
            branch = L.Flatten()(b)
            merged = L.Concatenate()([a, branch])
            output = L.Activation("sigmoid")(merged)
            model = tf.keras.Model(inputs=[first, second], outputs=output)
            net = model
            net.fit(x_train, y_train)
            answer = model.predict(x_test)
        """)
        self.assertIn(("passes_explicit_value", "architecture:affine-layer", "architecture:tensor-concatenation"), actual)
        self.assertIn(("passes_explicit_value", "architecture:flatten-tensor", "architecture:tensor-concatenation"), actual)
        self.assertIn(("declared_model_output", "architecture:sigmoid", "model:keras-functional-model"), actual)
        self.assertIn(("uses_fitted_estimator", "model:keras-functional-model", "model:keras-functional-model"), actual)

    def test_unrelated_root_and_unknown_merge_input_do_not_prove_a_model(self):
        actual = graph("""
            from keras import Input, Model
            from keras.layers import Dense, concatenate
            branch_a = Input((8,))
            branch_b = Input((8,))
            x = Dense(3)(branch_a)
            wrong_inputs = Model(inputs=branch_b, outputs=x)
            y = concatenate([x, custom.branch(branch_b)])
            incomplete = Model(inputs=[branch_a, branch_b], outputs=y)
        """)
        self.assertNotIn(("declared_model_output", "architecture:affine-layer", "model:keras-functional-model"), actual)
        self.assertNotIn(("declared_model_output", "architecture:tensor-concatenation", "model:keras-functional-model"), actual)

    def test_sequential_incremental_aliases_and_mutations(self):
        actual = graph("""
            from keras.models import Sequential
            from keras.layers import Input, Conv2D, Flatten, Dense, Dropout, BatchNormalization
            net = Sequential([Input((32, 32, 3)), Conv2D(8, 3), Flatten()])
            alias = net
            alias.add(Dense(3))
            net.add(make_custom_layer())
            net.add(Dropout(0.1))
            net.add(BatchNormalization())
            alias.fit(train, labels)
            net.load_weights("other.keras")
            answer = alias.predict(test)
        """)
        self.assertEqual(actual, {
            ("declared_step_order", "architecture:spatial-convolution", "architecture:flatten-tensor"),
            ("declared_step_order", "architecture:flatten-tensor", "architecture:affine-layer"),
            ("declared_step_order", "architecture:dropout", "architecture:batch-normalization"),
        })

    def test_public_application_output_and_indexed_model_output(self):
        actual = graph("""
            import keras
            from keras.applications.resnet50 import ResNet50
            from keras.layers import Dense, GlobalAveragePooling2D
            stem = ResNet50(weights=None, include_top=False)
            pool = GlobalAveragePooling2D()(stem.output)
            model = keras.Model(stem.inputs, [Dense(8)(pool), Dense(3)(pool)])
            readout = keras.layers.Activation("softmax")(model.outputs[0])
        """)
        self.assertIn(("passes_explicit_value", "model:keras-application", "architecture:global-average-pooling"), actual)
        self.assertIn(("declared_model_output", "architecture:affine-layer", "model:keras-functional-model"), actual)
        self.assertIn(("passes_explicit_value", "architecture:affine-layer", "architecture:softmax"), actual)

    def test_explicit_tensor_input_for_application(self):
        actual = graph("""
            from tensorflow import keras
            x = keras.Input(shape=(64, 64, 3))
            conv = keras.layers.Conv2D(3, 3)(x)
            model = keras.applications.MobileNetV2(input_tensor=conv, include_top=False)
            pooled = keras.layers.GlobalAveragePooling2D()(model.output)
            complete = keras.Model(x, pooled)
        """)
        self.assertIn(("passes_explicit_value", "architecture:spatial-convolution", "model:keras-application"), actual)
        self.assertIn(("declared_model_output", "architecture:global-average-pooling", "model:keras-functional-model"), actual)

    def test_wrapper_provenance_and_exact_notebook_cells(self):
        cells = [
            {"cell_type": "code", "source": "from keras.layers import Input, Bidirectional, LSTM, Dense\nx = Input((10, 4))"},
            {"cell_type": "code", "source": "h = Bidirectional(LSTM(4))(x)"},
            {"cell_type": "code", "source": "y = Dense(2)(h)"},
        ]
        rows, errors = extract(Path("submitted.ipynb"), json.dumps({"cells": cells}).encode())
        self.assertEqual(errors, 0)
        wrapped, = [row for row in rows if row[0] == "wraps_declared_layer"]
        self.assertEqual(wrapped[1:3], ("architecture:lstm", "architecture:bidirectional-recurrence"))
        actual, = [row for row in rows if row[0] == "passes_explicit_value"]
        self.assertEqual([json.loads(item)["cell"] for item in actual[3:]], [2, 3])

    def test_compile_settings_link_to_fit_and_superseded_compile_is_removed(self):
        actual = graph("""
            import keras
            from keras.callbacks import EarlyStopping
            opt = keras.optimizers.Adam()
            net = keras.Sequential([keras.layers.Dense(2)])
            alias = net
            net.compile(optimizer="rmsprop", loss="mse")
            alias.compile(optimizer=opt, loss=keras.losses.BinaryCrossentropy())
            net.fit(x, y, callbacks=[EarlyStopping(patience=5)])
        """)
        settings = {upstream for relation, upstream, _ in actual if relation == "declared_training_setting"}
        self.assertEqual(settings, {"training:adam", "training:binary-cross-entropy", "training:early-stopping"})

    def test_symbolic_operand_and_callback_lists_and_mutation_boundary(self):
        actual = graph("""
            import keras
            source = keras.Input((8,))
            left = keras.layers.Dense(3)(source)
            right = keras.layers.Flatten()(source)
            operands = [left]
            combined = keras.layers.Concatenate()(operands + [right])
            model = keras.Model(source, combined)
            callbacks = [keras.callbacks.ModelCheckpoint("best.keras")]
            model.fit(x, y, callbacks=callbacks)
            alias = operands
            alias.append(other)
            x = keras.layers.Add()(operands)
        """)
        self.assertIn(("passes_explicit_value", "architecture:affine-layer", "architecture:tensor-concatenation"), actual)
        self.assertIn(("passes_explicit_value", "architecture:flatten-tensor", "architecture:tensor-concatenation"), actual)
        self.assertIn(("declared_training_setting", "training:model-checkpointing", "model:keras-functional-model"), actual)
        self.assertNotIn(("passes_explicit_value", "architecture:affine-layer", "architecture:elementwise-addition"), actual)

    def test_database_keeps_distinct_losses_at_one_source_call(self):
        code = b"""
from keras import Input, Model
from keras.layers import Dense
source = Input((8,))
net = Model(source, [Dense(1)(source), Dense(1)(source)])
net.compile(optimizer="adam", loss=["mae", "mse"])
net.fit(x, y)
"""
        with TemporaryDirectory() as location:
            root = Path(location)
            path = root / "train.py"
            path.write_bytes(code)
            receipts = root / "receipts.json"
            receipts.write_text(json.dumps([{
                "provider": "kaggle", "contest": "example", "repository": "team/pipeline",
                "commit": "f" * 40, "path": path.name, "local": path.name, "sha256": sha256(code).hexdigest(),
            }]))
            flows = root / "flow.sqlite3"
            result = build(receipts, root, flows)
            self.assertEqual(result["edges_by_relation"]["declared_training_setting"], 3)
            output = root / "index.sqlite3"
            research_index.build(output, flows=flows)
            with research_index.connect(output) as db:
                model, = research_index.code_graphs(db, "example")
                methods = {node["method"] for node in model["nodes"]}
                self.assertTrue({"training:mean-absolute-error-loss", "training:mean-squared-error-loss"} <= methods)

    def test_local_shadow_and_opaque_layer_break_provenance(self):
        actual = graph("""
            from keras.layers import Dense, Dropout
            def unavailable(Dense):
                x = Dense(4)(raw)
                return Dropout(0.2)(x)
            first = Dense(4)(raw)
            x = custom_transform(first)
            y = Dropout(0.2)(x)
        """)
        self.assertFalse(actual)
