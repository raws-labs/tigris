"""HardSigmoid in float32 and int8, its fold into a quantized Conv, the fold of
a Max or Min bound into one, and the quantization of a value a quantizer leaves
out before a layout step."""

import struct

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from tigris.emitters.binary.defs import OP_ATTR_HARD_SIGMOID
from tigris.emitters.binary.reader import read_binary_plan
from tigris.emitters.binary.writer import emit_binary_bytes
from tigris.loaders import load_model
from tigris.pipeline import plan_model
from tigris.runtime import Session

pytestmark = pytest.mark.usefixtures("require_host_library")

SHAPE = [1, 4, 6, 8]


def _save(tmp_path, nodes, initializers, output_shape=SHAPE, opset=13):
    model = helper.make_model(
        helper.make_graph(nodes, "hard_sigmoid",
                          [helper.make_tensor_value_info("input", TensorProto.FLOAT, SHAPE)],
                          [helper.make_tensor_value_info("output", TensorProto.FLOAT, output_shape)],
                          initializers),
        opset_imports=[helper.make_opsetid("", opset)], ir_version=8)
    onnx.checker.check_model(model)
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    return model, path


def _scalars(**values):
    return [tensor for key, (scale, zero) in values.items() for tensor in (
        numpy_helper.from_array(np.array(scale, np.float32), f"{key}_s"),
        numpy_helper.from_array(np.array(zero, np.int8), f"{key}_z"))]


def _qdq(source, key, out):
    return [helper.make_node("QuantizeLinear", [source, f"{key}_s", f"{key}_z"], [f"{out}_q"]),
            helper.make_node("DequantizeLinear", [f"{out}_q", f"{key}_s", f"{key}_z"], [out])]


def _reference(model, values):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(model.SerializeToString(), options,
                                   providers=["CPUExecutionProvider"])
    return session.run(None, {"input": values})[0]


def _run(ag, tmp_path, values, name):
    binary = emit_binary_bytes(ag)
    plan = tmp_path / f"{name}.tgrs"
    plan.write_bytes(binary)
    with Session(plan, slow_capacity=8 * 1024 * 1024) as session:
        stored = session.run({"input": values.transpose(0, 2, 3, 1)})["output"]
    return binary, stored.transpose(0, 3, 1, 2) if stored.ndim == 4 else stored


def _attribute(binary, kind):
    plan = read_binary_plan(binary)
    return [record for record in plan["op_attributes"] if record["type"] == kind]


@pytest.mark.parametrize("alpha", [None, 1.0 / 6.0])
def test_float_hard_sigmoid_matches_onnx_runtime_tiled_and_untiled(alpha, tmp_path):
    attrs = {} if alpha is None else {"alpha": alpha, "beta": 0.5}
    model, path = _save(tmp_path, [helper.make_node("HardSigmoid", ["input"], ["output"], **attrs)], [])
    values = np.linspace(-6.0, 6.0, int(np.prod(SHAPE)), dtype=np.float32).reshape(SHAPE)
    expected = _reference(model, values)
    produced = []
    for budget in ("256", "1M"):
        ag = plan_model(str(path), (budget, "8M"))
        assert [op.op_type for op in ag.ops] == ["HardSigmoid"]
        binary, actual = _run(ag, tmp_path, values, budget)
        record = _attribute(binary, OP_ATTR_HARD_SIGMOID)
        assert len(record) == 1
        assert struct.unpack("<2f", record[0]["data"]) == (
            np.float32(0.2 if alpha is None else alpha), 0.5)
        if budget == "256":
            assert any(t["tileable"] and t["num_tiles"] > 1 for t in read_binary_plan(binary)["tile_plans"])
        np.testing.assert_array_equal(actual, expected)
        produced.append(actual)
    np.testing.assert_array_equal(*produced)


@pytest.mark.parametrize("alpha,beta,scales", [
    (0.2, 0.5, ((0.05, 3), (1.0 / 255.0, -128))),
    (1.0 / 6.0, 0.5, ((0.04, -7), (0.005, -100))),
    # Every odd input code lands on a tie between two output codes.
    (0.5, 0.5, ((0.25, 0), (0.25, 0))),
])
def test_int8_hard_sigmoid_matches_onnx_runtime_exactly(alpha, beta, scales, tmp_path):
    (in_scale, in_zero), (out_scale, out_zero) = scales
    nodes = [*_qdq("input", "inp", "x"),
             helper.make_node("HardSigmoid", ["x"], ["raw"], alpha=alpha, beta=beta),
             *_qdq("raw", "out", "output")]
    model, path = _save(tmp_path, nodes, _scalars(inp=(in_scale, in_zero), out=(out_scale, out_zero)))
    codes = np.arange(-128, 128, dtype=np.float32)
    values = np.resize(codes * np.float32(in_scale), int(np.prod(SHAPE))).reshape(SHAPE)
    values = (values - np.float32(in_zero * in_scale)).astype(np.float32)
    ag = plan_model(str(path), ("256", "8M"))
    assert [op.op_type for op in ag.ops] == ["HardSigmoid"]
    _, actual = _run(ag, tmp_path, values, "int8")
    np.testing.assert_array_equal(actual, _reference(model, values))


def _conv_then(tmp_path, out_scale, out_zero, op, *extra):
    """Conv -> op -> QuantizeLinear, the Conv result unencoded."""
    rng = np.random.default_rng(5)
    weight = rng.integers(-60, 60, size=(4, 4, 3, 3)).astype(np.int8)
    bias = rng.integers(-2000, 2000, size=4).astype(np.int32)
    initializers = [
        numpy_helper.from_array(weight, "w_q"),
        numpy_helper.from_array(bias, "b_q"),
        numpy_helper.from_array(np.array(0.02 * 0.01, np.float32), "b_s"),
        numpy_helper.from_array(np.array(0, np.int32), "b_z"),
        *_scalars(inp=(0.02, 0), w=(0.01, 0), out=(out_scale, out_zero)),
        *extra,
    ]
    nodes = [*_qdq("input", "inp", "x"),
             helper.make_node("DequantizeLinear", ["w_q", "w_s", "w_z"], ["w"]),
             helper.make_node("DequantizeLinear", ["b_q", "b_s", "b_z"], ["b"]),
             helper.make_node("Conv", ["x", "w", "b"], ["conv"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
             op,
             *_qdq("raw", "out", "output")]
    return _save(tmp_path, nodes, initializers)


def _conv_hard_sigmoid(tmp_path, out_scale, out_zero):
    return _conv_then(tmp_path, out_scale, out_zero,
                      helper.make_node("HardSigmoid", ["conv"], ["raw"], alpha=1.0 / 6.0, beta=0.5))


@pytest.mark.parametrize("out_scale,out_zero,kept", [
    # The encoding spans [0, 1]: int8 saturation clamps and the HardSigmoid goes.
    (1.0 / 255.0, -128, False),
    # The encoding reaches below 0 and above 1: a clamp stays.
    (0.01, -28, True),
])
def test_hard_sigmoid_folds_into_the_quantized_conv(out_scale, out_zero, kept, tmp_path):
    model, path = _conv_hard_sigmoid(tmp_path, out_scale, out_zero)
    ag = load_model(str(path))
    kinds = [op.op_type for op in ag.ops]
    assert kinds == (["Conv", "HardSigmoid"] if kept else ["Conv"])
    conv = ag.ops[0]
    assert ag.tensors[conv.outputs[0]].quant.scale[0] == np.float32(out_scale)
    if kept:
        assert (ag.ops[1].attrs["alpha"], ag.ops[1].attrs["beta"]) == (1.0, 0.0)
    values = np.random.default_rng(6).uniform(-4.0, 4.0, size=SHAPE).astype(np.float32)
    _, actual = _run(plan_model(str(path), ("1M", "8M")), tmp_path, values, "fold")
    # The fold rounds the bias once and requantizes in fixed point: one step.
    np.testing.assert_allclose(actual, _reference(model, values), rtol=0, atol=out_scale * 1.001)


@pytest.mark.parametrize("kind,bound,out_scale,out_zero,kept", [
    # The lowest code reads -2.0: the bound at -3 is int8 saturation and goes.
    ("Max", -3.0, 0.02, -28, False),
    # The lowest code reads -6.4: the bound stays as an int8 Max at code -60.
    ("Max", -3.0, 0.05, 0, True),
    ("Min", 0.5, 0.01, 0, True),
    ("Min", 5.0, 0.02, 0, False),
])
def test_clamp_bound_folds_into_the_quantized_conv(kind, bound, out_scale, out_zero, kept, tmp_path):
    model, path = _conv_then(tmp_path, out_scale, out_zero,
                             helper.make_node(kind, ["conv", "bound"], ["raw"]),
                             numpy_helper.from_array(np.array(bound, np.float32), "bound"))
    ag = load_model(str(path))
    assert [op.op_type for op in ag.ops] == (["Conv", kind] if kept else ["Conv"])
    conv = ag.ops[0]
    assert ag.tensors[conv.outputs[0]].dtype == 3
    assert ag.tensors[conv.outputs[0]].quant.scale[0] == np.float32(out_scale)
    if kept:
        constant = next(n for n in ag.ops[1].inputs if n in ag.weight_data)
        assert ag.weight_data[constant].dtype == np.int8
        assert ag.weight_data[constant].item() == round(bound / out_scale) + out_zero
    values = np.random.default_rng(8).uniform(-4.0, 4.0, size=SHAPE).astype(np.float32)
    _, actual = _run(plan_model(str(path), ("1M", "8M")), tmp_path, values, "clamp")
    # The same Conv writing that encoding, then the bound applied to its codes.
    _, plain_path = _conv_then(tmp_path, out_scale, out_zero, helper.make_node("Identity", ["conv"], ["raw"]))
    _, plain = _run(plan_model(str(plain_path), ("1M", "8M")), tmp_path, values, "plain")
    level = np.float32((np.clip(round(bound / out_scale) + out_zero, -128, 127) - out_zero) * np.float32(out_scale))
    np.testing.assert_array_equal(actual, (np.maximum if kind == "Max" else np.minimum)(plain, level))
    # The Conv requantization rounds a tie up where ONNX Runtime rounds it to even: one step.
    np.testing.assert_allclose(actual, _reference(model, values), rtol=0, atol=out_scale * 1.001)


def test_value_a_quantizer_leaves_out_takes_the_encoding_after_a_reshape(tmp_path):
    nodes = [*_qdq("input", "inp", "x"),
             helper.make_node("ReduceMean", ["x"], ["mean"], axes=[2, 3], keepdims=1),
             helper.make_node("Reshape", ["mean", "shape"], ["flat"]),
             *_qdq("flat", "out", "output")]
    initializers = [numpy_helper.from_array(np.array([1, 4], np.int64), "shape"),
                    *_scalars(inp=(0.03, 2), out=(0.01, -5))]
    model, path = _save(tmp_path, nodes, initializers, output_shape=[1, 4])
    ag = load_model(str(path))
    assert all(ag.tensors[name].dtype == 3 for op in ag.ops for name in op.inputs + op.outputs
               if name in ag.tensors and not ag.tensors[name].is_constant)
    values = np.random.default_rng(7).uniform(-3.0, 3.0, size=SHAPE).astype(np.float32)
    _, actual = _run(plan_model(str(path), ("1M", "8M")), tmp_path, values, "mean")
    np.testing.assert_allclose(actual, _reference(model, values), rtol=0, atol=0.01 * 1.001)
