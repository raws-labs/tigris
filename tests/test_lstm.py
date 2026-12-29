"""ONNX LSTM runs as the runtime's float32 Lstm without state; what Lstm cannot
state is refused by name."""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from click.testing import CliRunner
from onnx import TensorProto, helper, numpy_helper

from tigris.analysis.validation import validate_operator_support
from tigris.cli import cli
from tigris.loaders import load_model
from tigris.runtime import Session

from scripts.contract_cases.fixtures import recurrent_between_qdq

STEPS, BATCH, FEATURES, HIDDEN = 4, 2, 3, 5


def _lstm_model(attrs=None, operands=None, extra=(), results=("y", "y_h", "y_c"), layout=0):
    """A forward LSTM over x [steps, batch, features], or [batch, steps,
    features] for ``layout`` 1."""
    rng = np.random.default_rng(11)
    dirs = 2 if (attrs or {}).get("direction") == "bidirectional" else 1
    constants = [
        numpy_helper.from_array(rng.normal(0.0, 0.5, (dirs, 4 * HIDDEN, FEATURES)).astype(np.float32), "W"),
        numpy_helper.from_array(rng.normal(0.0, 0.5, (dirs, 4 * HIDDEN, HIDDEN)).astype(np.float32), "R"),
        numpy_helper.from_array(rng.normal(0.0, 0.3, (dirs, 8 * HIDDEN)).astype(np.float32), "B"),
        *extra]
    time_major = layout == 0
    shapes = {"y": [STEPS, dirs, BATCH, HIDDEN] if time_major else [BATCH, STEPS, dirs, HIDDEN],
              "y_h": [dirs, BATCH, HIDDEN] if time_major else [BATCH, dirs, HIDDEN]}
    shapes["y_c"] = shapes["y_h"]
    node = helper.make_node("LSTM", operands or ["x", "W", "R", "B"], list(results),
                            hidden_size=HIDDEN, layout=layout, **(attrs or {}))
    graph = helper.make_graph(
        [node], "lstm",
        [helper.make_tensor_value_info(
            "x", TensorProto.FLOAT, [STEPS, BATCH, FEATURES] if time_major else [BATCH, STEPS, FEATURES])],
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, shapes[n]) for n in results if n],
        constants)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 8
    return model


def _initial(name, layout, seed):
    shape = (1, BATCH, HIDDEN) if layout == 0 else (BATCH, 1, HIDDEN)
    return numpy_helper.from_array(
        np.random.default_rng(seed).uniform(-1, 1, shape).astype(np.float32), name)


def _compile(tmp_path, model, *budget):
    source, plan = tmp_path / "lstm.onnx", tmp_path / "lstm.tgrs"
    onnx.save(model, source)
    result = CliRunner().invoke(cli, ["compile", str(source), *(budget or ("-m", "64K")),
                                      "-o", str(plan)])
    return result, plan


def _onnx_runtime_reference(model, x):
    """ONNX Runtime runs the time-major layout only, so a batch-first LSTM is
    run on the transposed sequence and its results transposed back."""
    if int(next(a.i for a in model.graph.node[0].attribute if a.name == "layout")) == 0:
        return ort.InferenceSession(model.SerializeToString(),
                                    providers=["CPUExecutionProvider"]).run(None, {"x": x})
    steps_first = onnx.ModelProto()
    steps_first.CopyFrom(model)
    graph = steps_first.graph
    node = graph.node[0]
    for attribute in node.attribute:
        if attribute.name == "layout":
            attribute.i = 0
    for k in (5, 6):
        if len(node.input) > k and node.input[k]:
            initial = next(i for i in graph.initializer if i.name == node.input[k])
            initial.CopyFrom(numpy_helper.from_array(
                numpy_helper.to_array(initial).transpose(1, 0, 2).copy(), initial.name))
    del graph.input[:], graph.output[:]
    graph.input.append(helper.make_tensor_value_info("x", TensorProto.FLOAT, [STEPS, BATCH, FEATURES]))
    graph.output.extend(helper.make_tensor_value_info(n, TensorProto.FLOAT, None)
                        for n in node.output if n)
    results = ort.InferenceSession(steps_first.SerializeToString(),
                                   providers=["CPUExecutionProvider"]).run(None, {"x": x.transpose(1, 0, 2)})
    return [r.transpose(2, 0, 1, 3) if r.ndim == 4 else r.transpose(1, 0, 2) for r in results]


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("layout", [0, 1])
@pytest.mark.parametrize("initial", [False, True], ids=["zero", "initial"])
@pytest.mark.parametrize("budget", [("-m", "64K"), ("-m", "256", "-m", "64K")],
                         ids=["whole", "bands"])
def test_an_lstm_matches_onnx_runtime(tmp_path, layout, initial, budget):
    extra = [_initial("h0", layout, 12), _initial("c0", layout, 13)] if initial else []
    operands = ["x", "W", "R", "B", "", "h0", "c0"] if initial else None
    model = _lstm_model(operands=operands, extra=extra, layout=layout)
    result, plan = _compile(tmp_path, model, *budget)
    assert result.exit_code == 0, result.output
    shape = (STEPS, BATCH, FEATURES) if layout == 0 else (BATCH, STEPS, FEATURES)
    x = np.random.default_rng(14).uniform(-2, 2, shape).astype(np.float32)
    expected = _onnx_runtime_reference(model, x)
    with Session(plan) as session:
        # Rank-3 and rank-4 boundaries are stored channels-last.
        actual = session.run({"x": np.moveaxis(x, 1, -1).copy()})
        # The plan keeps no state: a second run gives the same results.
        again = session.run({"x": np.moveaxis(x, 1, -1).copy()})
    for name, wanted in zip(("y", "y_h", "y_c"), expected):
        np.testing.assert_allclose(np.moveaxis(actual[name], -1, 1), wanted, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(again[name], actual[name])


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("layout", [0, 1])
@pytest.mark.parametrize("budget", [("-m", "64K"), ("-m", "320", "-m", "64K")],
                         ids=["whole", "bands"])
def test_an_lstm_starts_from_states_the_caller_passes(tmp_path, layout, budget):
    """A streaming model takes its states as inputs and gives them back; the
    second run starts from the results of the first."""
    operands = ["x", "W", "R", "B", "", "h0", "c0"]
    model, steps_first = (_lstm_model(operands=operands, layout=k) for k in (layout, 0))
    for m, shape in ((model, (1, BATCH, HIDDEN) if layout == 0 else (BATCH, 1, HIDDEN)),
                     (steps_first, (1, BATCH, HIDDEN))):
        m.graph.input.extend(helper.make_tensor_value_info(n, TensorProto.FLOAT, shape)
                             for n in ("h0", "c0"))
    result, plan = _compile(tmp_path, model, *budget)
    assert result.exit_code == 0, result.output
    reference = ort.InferenceSession(steps_first.SerializeToString(), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(17)
    states = rng.uniform(-1, 1, (2, 1, BATCH, HIDDEN)).astype(np.float32)
    # ONNX Runtime runs the time-major layout only.
    swap = (lambda v: v) if layout == 0 else (lambda v: np.swapaxes(v, 0, 1))
    with Session(plan) as session:
        for _ in range(2):
            x = rng.uniform(-2, 2, (STEPS, BATCH, FEATURES)).astype(np.float32)
            y, *results = reference.run(None, {"x": x, "h0": states[0], "c0": states[1]})
            actual = session.run({n: np.moveaxis(swap(v), 1, -1).copy()
                                  for n, v in (("x", x), ("h0", states[0]), ("c0", states[1]))})
            for name, wanted in zip(("y_h", "y_c"), results):
                np.testing.assert_allclose(np.moveaxis(actual[name], -1, 1), swap(wanted),
                                           rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(np.moveaxis(actual["y"], -1, 1),
                                       y if layout == 0 else y.transpose(2, 0, 1, 3),
                                       rtol=1e-5, atol=1e-5)
            states = results


def test_the_gates_reach_lstm_in_its_order(tmp_path):
    """ONNX's i, o, f, c blocks become Lstm's i, f, c, o constants, each
    bias the sum of the input and the recurrent one."""
    model = _lstm_model()
    onnx.save(model, tmp_path / "lstm.onnx")
    ag = load_model(tmp_path / "lstm.onnx")
    (lstm,) = [op for op in ag.ops if op.op_type == "Lstm"]
    assert len(lstm.inputs) == 13
    w = numpy_helper.to_array(model.graph.initializer[0])[0]
    b = numpy_helper.to_array(model.graph.initializer[2])[0]
    blocks = [slice(k * HIDDEN, (k + 1) * HIDDEN) for k in range(4)]
    for position, onnx_gate in zip(range(4), (0, 2, 3, 1)):
        np.testing.assert_array_equal(ag.weight_data[lstm.inputs[1 + position]], w[blocks[onnx_gate]])
        np.testing.assert_array_equal(ag.weight_data[lstm.inputs[9 + position]],
                                      b[blocks[onnx_gate]] + b[4 * HIDDEN:][blocks[onnx_gate]])
    assert validate_operator_support(ag).supported


def test_zero_initial_states_and_peepholes_are_no_constants(tmp_path):
    zeros = [numpy_helper.from_array(np.zeros(shape, np.float32), name)
             for name, shape in (("h0", (1, BATCH, HIDDEN)), ("c0", (1, BATCH, HIDDEN)),
                                 ("P", (1, 3 * HIDDEN)))]
    onnx.save(_lstm_model(operands=["x", "W", "R", "B", "", "h0", "c0", "P"], extra=zeros),
              tmp_path / "lstm.onnx")
    (lstm,) = [op for op in load_model(tmp_path / "lstm.onnx").ops if op.op_type == "Lstm"]
    assert len(lstm.inputs) == 13


@pytest.mark.usefixtures("require_host_library")
def test_an_initial_cell_state_alone_starts_the_hidden_state_at_zero(tmp_path):
    model = _lstm_model(operands=["x", "W", "R", "B", "", "", "c0"], extra=[_initial("c0", 0, 15)],
                        results=("", "y_h"))
    result, plan = _compile(tmp_path, model)
    assert result.exit_code == 0, result.output
    x = np.random.default_rng(16).uniform(-2, 2, (STEPS, BATCH, FEATURES)).astype(np.float32)
    (expected,) = _onnx_runtime_reference(model, x)
    with Session(plan) as session:
        (actual,) = session.run({"x": np.moveaxis(x, 1, -1).copy()}).values()
    np.testing.assert_allclose(np.moveaxis(actual, -1, 1), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("attrs,operands,extra,reason", [
    ({"direction": "reverse"}, None, (),
     "LSTM runs forward only; reverse and bidirectional are not supported"),
    ({"direction": "bidirectional"}, None, (),
     "LSTM runs forward only; reverse and bidirectional are not supported"),
    ({"activations": ["Sigmoid", "Tanh", "Relu"]}, None, (),
     "LSTM activations other than Sigmoid, Tanh and Tanh are not supported"),
    ({"activations": ["Sigmoid", "Tanh", "Tanh"], "activation_alpha": [1.0]}, None, (),
     "LSTM activation_alpha and activation_beta are not supported"),
    ({"clip": 3.0}, None, (),
     "LSTM clip is not supported; it bounds the activation inputs, where the runtime bounds "
     "the cell state"),
    ({"input_forget": 1}, None, (), "LSTM input_forget is not supported"),
    ({}, ["x", "W", "R", "B", "", "", "", "P"],
     [numpy_helper.from_array(np.full((1, 3 * HIDDEN), 0.1, np.float32), "P")],
     "LSTM peepholes are not supported"),
    ({}, ["x", "W", "R", "B", "lengths"],
     [numpy_helper.from_array(np.asarray([STEPS, STEPS - 1], np.int32), "lengths")],
     "LSTM sequence_lens must be absent or a constant full length"),
], ids=["reverse", "bidirectional", "activations", "alpha", "clip", "input_forget", "peepholes",
        "sequence_lens"])
def test_an_lstm_outside_the_lstm_operator_is_refused_by_name(tmp_path, attrs, operands, extra,
                                                              reason):
    result, _ = _compile(tmp_path, _lstm_model(attrs, operands, extra))
    assert result.exit_code != 0
    assert f"LSTM_0 (LSTM: {reason})" in " ".join(result.output.split())


@pytest.mark.parametrize("position,shape,reason", [
    (5, [1, BATCH, HIDDEN], "LSTM initial_h and initial_c must both be computed or both be constant"),
    (6, [1, BATCH, HIDDEN], "LSTM initial_h and initial_c must both be computed or both be constant"),
    (7, [1, 3 * HIDDEN], "LSTM peepholes are not supported"),
], ids=["initial_h", "initial_c", "peepholes"])
def test_one_computed_operand_is_refused(tmp_path, position, shape, reason):
    operands = ["x", "W", "R", "B", "", "", "", ""][:position] + ["computed"]
    model = _lstm_model(operands=operands)
    model.graph.input.append(helper.make_tensor_value_info("computed", TensorProto.FLOAT, shape))
    result, _ = _compile(tmp_path, model)
    assert f"LSTM_0 (LSTM: {reason})" in " ".join(result.output.split())


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("encoded_input", [False, True], ids=["float_input", "int8_input"])
@pytest.mark.parametrize("encoded_weights", [False, True], ids=["float_weights", "int8_weights"])
def test_an_lstm_in_an_int8_model_runs_in_float32(tmp_path, encoded_input, encoded_weights):
    """The Lstm computes in float32 on the values the DequantizeLinear operators
    give, as ONNX Runtime does; its sequence is quantized after it."""
    model = recurrent_between_qdq(_lstm_model(results=("y", "", "")), encoded_input, encoded_weights)
    result, plan = _compile(tmp_path, model)
    assert result.exit_code == 0, result.output
    assert "Lstm 1" in next(line for line in result.output.splitlines() if "run in float32" in line)
    x = np.random.default_rng(14).uniform(-2, 2, (STEPS, BATCH, FEATURES)).astype(np.float32)
    (expected,) = ort.InferenceSession(model.SerializeToString(),
                                       providers=["CPUExecutionProvider"]).run(None, {"x": x})
    with Session(plan) as session:
        actual = session.run({"x": np.moveaxis(x, 1, -1).copy()})["out"]
    # A float32 sum in another order can land on the other side of a rounding step.
    assert np.abs(np.moveaxis(actual, -1, 1) - expected).max() <= 1.001 / 127
