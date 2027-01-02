"""Fused QOperator nodes run as the float operators between the quantizers they name."""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from click.testing import CliRunner
from onnx import TensorProto, helper, numpy_helper

from tigris.cli import cli
from tigris.loaders.onnx.loader import load_model
from tigris.runtime import Session

pytestmark = pytest.mark.usefixtures("require_host_library")

_RNG = np.random.default_rng(11)
_MS = {"domain": "com.microsoft"}
_X, _Y = ["xs", "xz"], ["ys", "yz"]


def _nodes(form):
    """(nodes from the codes "a" and "b" to "c", input shape)."""
    if form == "conv":
        return [helper.make_node("QLinearConv", ["a", *_X, "w", "ws", "wz", *_Y, "bias"], ["c"],
                                 pads=[1, 1, 1, 1])], (1, 4, 6, 8)
    if form == "matmul":
        return [helper.make_node("QLinearMatMul", ["a", *_X, "m", "ms", "mz", *_Y], ["c"])], (3, 8)
    if form == "gemm":
        return [helper.make_node("QGemm", ["a", *_X, "m", "ms", "mz", "bias", *_Y], ["c"], **_MS)], (3, 8)
    if form in ("Add", "Mul"):
        return [helper.make_node(f"QLinear{form}", ["a", *_X, "b", *_X, *_Y], ["c"], **_MS)], (1, 4, 6, 8)
    if form == "concat":
        return [helper.make_node("QLinearConcat", [*_Y, "a", *_X, "b", *_X], ["c"], axis=1, **_MS)], (1, 4, 6, 8)
    if form == "moves":
        return [helper.make_node("MaxPool", ["a"], ["p"], kernel_shape=[2, 2], strides=[2, 2]),
                helper.make_node("Split", ["p"], ["u", "v"], axis=1),
                helper.make_node("QLinearAdd", ["u", *_X, "v", *_X, *_Y], ["c"], **_MS)], (1, 4, 6, 8)
    attrs = {"AveragePool": {"kernel_shape": [3, 3]}, "LeakyRelu": {"alpha": 0.2}}.get(form, {})
    return [helper.make_node(f"QLinear{form}", ["a", *_X, *_Y], ["c"], **attrs, **_MS)], (1, 4, 6, 8)


def _model(form, signed):
    nodes, shape = _nodes(form)
    code = np.int8 if signed else np.uint8
    scale, zero = {"Sigmoid": (1 / 256, 0), "GlobalAveragePool": (0.005, 120)}.get(form, (0.05, 120))
    values = {
        "xs": np.float32(0.03), "xz": code(-9 if signed else 119), "ys": np.float32(scale),
        "yz": code(zero - 128 if signed else zero),
        "w": _RNG.integers(-127, 128, (5, 4, 3, 3)).astype(np.int8), "wz": np.zeros(5, np.int8),
        "ws": np.linspace(0.002, 0.01, 5, dtype=np.float32), "bias": _RNG.integers(-3000, 3000, 5).astype(np.int32),
        "m": _RNG.integers(-127, 128, (8, 5)).astype(np.int8), "ms": np.float32([0.004]), "mz": np.int8([0])}
    used = {name for node in nodes for name in node.input} | {"xs", "xz", "ys", "yz"}
    given = [name for name in ("x", "z") if {"x": "a", "z": "b"}[name] in used]
    graph = helper.make_graph(
        [*(helper.make_node("QuantizeLinear", [name, "xs", "xz"], [{"x": "a", "z": "b"}[name]]) for name in given),
         *nodes, helper.make_node("DequantizeLinear", ["c", "ys", "yz"], ["y"])],
        "fused", [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name in given],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(np.asarray(value), name) for name, value in values.items() if name in used])
    model = helper.make_model(graph, ir_version=7, opset_imports=[
        helper.make_opsetid("", 12), helper.make_opsetid("com.microsoft", 1)])
    return model, {name: _RNG.normal(size=shape).astype(np.float32) for name in given}, scale


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("form", ["conv", "matmul", "gemm", "Add", "Mul", "concat", "AveragePool",
                                  "GlobalAveragePool", "LeakyRelu", "Sigmoid", "moves"])
def test_a_fused_operator_matches_onnx_runtime_within_a_step(tmp_path, form, signed):
    model, feeds, scale = _model(form, signed)
    path, plan = tmp_path / "fused.onnx", tmp_path / "fused.tgrs"
    onnx.save(model, path)
    options = ort.SessionOptions()
    # Without it, products of uint8 and int8 saturate on x86 CPUs that lack VNNI; for int8 inputs it has no kernels.
    options.add_session_config_entry("session.x64quantprecision", "0" if signed else "1")
    expected, = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"]).run(None, feeds)
    result = CliRunner().invoke(cli, ["compile", str(path), "-m", "16K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    last = lambda x: np.moveaxis(x, 1, -1) if x.ndim == 4 else x  # noqa: E731
    with Session(plan) as session:
        actual, = session.run({name: last(value) for name, value in feeds.items()}).values()
    assert np.ptp(expected) > 10 * scale
    assert np.abs(actual - last(expected)).max() <= 1.01 * scale


def test_a_fused_operator_with_a_computed_scale_is_refused(tmp_path):
    model, _, _ = _model("Add", False)
    scale = next(t for t in model.graph.initializer if t.name == "ys")
    model.graph.initializer.remove(scale)
    model.graph.input.append(helper.make_tensor_value_info("ys", TensorProto.FLOAT, []))
    onnx.save(model, tmp_path / "fused.onnx")
    with pytest.raises(ValueError, match=r"^ONNX QOperator format \(QLinearAdd\); "):
        load_model(tmp_path / "fused.onnx")
