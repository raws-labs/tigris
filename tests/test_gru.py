"""ONNX GRU runs as the runtime's float32 Gru; what Gru cannot state is refused by name."""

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


def _gru_model(attrs=None, operands=None, extra=(), results=("y", "y_h"), opset=14,
               reorder=False):
    """A forward GRU over x [steps, batch, features]. With ``reorder`` the
    recurrent weights reach it as an exporter writes them: gate blocks sliced
    out of one initializer and concatenated in ONNX's order."""
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.5, (1, 3 * HIDDEN, FEATURES)).astype(np.float32)
    r = rng.normal(0.0, 0.5, (1, 3 * HIDDEN, HIDDEN)).astype(np.float32)
    b = rng.normal(0.0, 0.3, (1, 6 * HIDDEN)).astype(np.float32)
    constants = [numpy_helper.from_array(w, "W"), numpy_helper.from_array(b, "B"), *extra]
    nodes = []
    if reorder:
        torch_order = np.concatenate([r[0, HIDDEN:2 * HIDDEN], r[0, :HIDDEN], r[0, 2 * HIDDEN:]])
        constants.append(numpy_helper.from_array(torch_order, "R_torch"))
        bounds = [0, HIDDEN, 2 * HIDDEN, 3 * HIDDEN]
        for k, (start, end) in enumerate(zip(bounds, bounds[1:])):
            constants += [numpy_helper.from_array(np.asarray([start], np.int64), f"start{k}"),
                          numpy_helper.from_array(np.asarray([end], np.int64), f"end{k}")]
            nodes.append(helper.make_node("Slice", ["R_torch", f"start{k}", f"end{k}"], [f"r{k}"]))
        constants.append(numpy_helper.from_array(np.asarray([0], np.int64), "axis0"))
        nodes += [helper.make_node("Concat", ["r1", "r0", "r2"], ["r_onnx"], axis=0),
                  helper.make_node("Unsqueeze", ["r_onnx", "axis0"], ["R"])]
    else:
        constants.append(numpy_helper.from_array(r, "R"))
    nodes.append(helper.make_node("GRU", operands or ["x", "W", "R", "B"], list(results),
                                  hidden_size=HIDDEN, **(attrs or {})))
    shapes = {"y": [STEPS, 1, BATCH, HIDDEN], "y_h": [1, BATCH, HIDDEN]}
    graph = helper.make_graph(
        nodes, "gru", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [STEPS, BATCH, FEATURES])],
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, shapes[n]) for n in results if n],
        constants)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 8
    return model


def _compile(tmp_path, model, *budget):
    source, plan = tmp_path / "gru.onnx", tmp_path / "gru.tgrs"
    onnx.save(model, source)
    result = CliRunner().invoke(cli, ["compile", str(source), *(budget or ("-m", "64K")),
                                      "-o", str(plan)])
    return result, plan


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("linear_before_reset", [0, 1])
@pytest.mark.parametrize("budget", [("-m", "64K"), ("-m", "256", "-m", "64K")],
                         ids=["whole", "bands"])
def test_a_gru_matches_onnx_runtime(tmp_path, linear_before_reset, budget):
    initial = numpy_helper.from_array(
        np.random.default_rng(8).uniform(-1, 1, (1, BATCH, HIDDEN)).astype(np.float32), "h0")
    model = _gru_model({"linear_before_reset": linear_before_reset},
                       ["x", "W", "R", "B", "", "h0"], extra=[initial], reorder=True)
    result, plan = _compile(tmp_path, model, *budget)
    assert result.exit_code == 0, result.output
    x = np.random.default_rng(9).uniform(-2, 2, (STEPS, BATCH, FEATURES)).astype(np.float32)
    expected = ort.InferenceSession(model.SerializeToString(),
                                    providers=["CPUExecutionProvider"]).run(None, {"x": x})
    with Session(plan) as session:
        # Rank-3 and rank-4 boundaries are stored channels-last.
        actual = session.run({"x": np.moveaxis(x, 1, -1).copy()})
    np.testing.assert_allclose(np.moveaxis(actual["y"], -1, 1), expected[0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.moveaxis(actual["y_h"], -1, 1), expected[1], rtol=1e-5, atol=1e-5)


def test_the_exporters_gate_reorder_folds_into_one_constant(tmp_path):
    """The Slice and Concat over the recurrent weights hold more elements than a
    shape vector, and fold all the same."""
    onnx.save(_gru_model(reorder=True), tmp_path / "gru.onnx")
    ag = load_model(tmp_path / "gru.onnx")
    assert [op.op_type for op in ag.ops] == ["Transpose", "Gru", "Reshape", "Reshape",
                                             "Transpose", "Transpose"]
    assert validate_operator_support(ag).supported


def test_a_zero_initial_state_is_no_constant(tmp_path):
    zero = numpy_helper.from_array(np.zeros((1, BATCH, HIDDEN), np.float32), "h0")
    onnx.save(_gru_model(operands=["x", "W", "R", "B", "", "h0"], extra=[zero]),
              tmp_path / "gru.onnx")
    (gru,) = [op for op in load_model(tmp_path / "gru.onnx").ops if op.op_type == "Gru"]
    assert len(gru.inputs) == 4


def _input(name, shape, dtype=TensorProto.FLOAT):
    return helper.make_tensor_value_info(name, dtype, shape)


@pytest.mark.parametrize("attrs,operands,extra,reason", [
    ({"direction": "reverse"}, None, (), "GRU runs forward only; reverse and bidirectional are not supported"),
    ({"activations": ["Relu", "Tanh"]}, None, (),
     "GRU activations other than Sigmoid and Tanh are not supported"),
    ({"activations": ["Sigmoid", "Tanh"], "activation_alpha": [1.0]}, None, (),
     "GRU activation_alpha and activation_beta are not supported"),
    ({"clip": 1.0}, None, (), "GRU clip is not supported"),
    ({}, ["x", "W", "R", "B", "lengths"],
     [numpy_helper.from_array(np.asarray([STEPS, STEPS - 1], np.int32), "lengths")],
     "GRU sequence_lens must be absent or a constant full length"),
], ids=["reverse", "activations", "alpha", "clip", "sequence_lens"])
def test_a_gru_outside_the_gru_operator_is_refused_by_name(tmp_path, attrs, operands, extra,
                                                           reason):
    result, _ = _compile(tmp_path, _gru_model(attrs, operands, extra))
    assert result.exit_code != 0
    assert f"GRU_0 (GRU: {reason})" in " ".join(result.output.split())


def test_explicit_default_activations_and_full_lengths_compile(tmp_path):
    lengths = numpy_helper.from_array(np.full(BATCH, STEPS, np.int32), "lengths")
    result, _ = _compile(tmp_path, _gru_model({"activations": ["Sigmoid", "Tanh"]},
                                              ["x", "W", "R", "B", "lengths"], [lengths]))
    assert result.exit_code == 0, result.output


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("budget", [("-m", "64K"), ("-m", "320", "-m", "64K")],
                         ids=["whole", "bands"])
def test_a_gru_starts_from_a_state_the_caller_passes(tmp_path, budget):
    model = _gru_model(operands=["x", "W", "R", "B", "", "h0"])
    model.graph.input.append(_input("h0", [1, BATCH, HIDDEN]))
    result, plan = _compile(tmp_path, model, *budget)
    assert result.exit_code == 0, result.output
    reference = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(18)
    state = rng.uniform(-1, 1, (1, BATCH, HIDDEN)).astype(np.float32)
    with Session(plan) as session:
        for _ in range(2):
            x = rng.uniform(-2, 2, (STEPS, BATCH, FEATURES)).astype(np.float32)
            y, following = reference.run(None, {"x": x, "h0": state})
            actual = session.run({"x": np.moveaxis(x, 1, -1).copy(),
                                  "h0": np.moveaxis(state, 1, -1).copy()})
            np.testing.assert_allclose(np.moveaxis(actual["y"], -1, 1), y, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(np.moveaxis(actual["y_h"], -1, 1), following,
                                       rtol=1e-5, atol=1e-5)
            state = following


@pytest.mark.parametrize("shape,dtype,reason", [
    ([1, BATCH, HIDDEN + 1], TensorProto.FLOAT, "GRU initial_h shape does not agree with its sequence"),
    ([1, BATCH, HIDDEN], TensorProto.DOUBLE, "GRU initial_h must be float32"),
], ids=["shape", "dtype"])
def test_a_computed_state_that_does_not_fit_is_refused(tmp_path, shape, dtype, reason):
    model = _gru_model(operands=["x", "W", "R", "B", "", "h0"])
    model.graph.input.append(_input("h0", shape, dtype))
    result, _ = _compile(tmp_path, model)
    assert f"GRU_0 (GRU: {reason})" in " ".join(result.output.split())


@pytest.mark.usefixtures("require_host_library")
def test_a_gru_in_an_int8_model_runs_in_float32(tmp_path):
    """The GRU sits between a DequantizeLinear and a QuantizeLinear and reads
    int8 weights a DequantizeLinear gives; it computes in float32 on their
    values, as ONNX Runtime does."""
    model = recurrent_between_qdq(_gru_model(results=("y", "")), True, True)
    result, plan = _compile(tmp_path, model)
    assert result.exit_code == 0, result.output
    assert "Gru 1" in next(line for line in result.output.splitlines() if "run in float32" in line)
    x = np.random.default_rng(9).uniform(-2, 2, (STEPS, BATCH, FEATURES)).astype(np.float32)
    (expected,) = ort.InferenceSession(model.SerializeToString(),
                                       providers=["CPUExecutionProvider"]).run(None, {"x": x})
    with Session(plan) as session:
        actual = session.run({"x": np.moveaxis(x, 1, -1).copy()})["out"]
    assert np.abs(np.moveaxis(actual, -1, 1) - expected).max() <= 1.001 / 127


@pytest.mark.usefixtures("require_host_library")
def test_the_runtime_loader_refuses_an_int8_gru(tmp_path):
    """The runtime has no int8 Gru, so a plan stating one does not load. The
    compiler refuses to write one, so the test writes it unchecked."""
    from tigris.emitters.binary.writer import _emit, emit_binary_bytes
    from tigris.graph.ir import QuantParam
    from tigris.pipeline import plan_model
    from tigris.runtime import RuntimeError as HostError, check_plan

    onnx.save(_gru_model(), tmp_path / "gru.onnx")
    ag = plan_model(tmp_path / "gru.onnx", (64 * 1024,))
    assert isinstance(check_plan(emit_binary_bytes(ag)), dict)
    ag.is_quantized = True
    for info in ag.tensors.values():
        if not info.is_constant:
            info.dtype = 3
            info.quant = QuantParam(scale=np.asarray([0.02], np.float32),
                                    zero_point=np.asarray([0], np.int64))
    assert not validate_operator_support(ag).supported
    with pytest.raises(HostError) as refused:
        check_plan(_emit(ag, compress=None, validate=False))
    assert str(refused.value) == "the runtime loader refuses the plan: operator contract is not executable"
