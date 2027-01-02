"""Constant parts of a Concat: any position, axis and rank, float and int8."""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from click.testing import CliRunner
from onnx import TensorProto, helper, numpy_helper

from tigris.cli import cli
from tigris.runtime import Session

pytestmark = pytest.mark.usefixtures("require_host_library")

_RNG = np.random.default_rng(3)
_X, _Y = ["xs", "xz"], ["ys", "yz"]


def _model(shape, axis, order, quantized):
    """Concat of the input and constants: ``order`` is a word of x and c."""
    extents = [3 + 2 * i for i in range(order.count("c"))]
    initializers = [numpy_helper.from_array(np.asarray(value), name) for name, value in {
        "xs": np.float32(0.03), "xz": np.int8(4), "cs": np.float32(0.02), "cz": np.int8(-3),
        "ys": np.float32(0.035), "yz": np.int8(9)}.items()] if quantized else []
    nodes = [helper.make_node("QuantizeLinear", ["x", *_X], ["xq"]),
             helper.make_node("DequantizeLinear", ["xq", *_X], ["a"])] if quantized else []
    names, used = [], iter(extents)
    for letter in order:
        if letter == "x":
            names.append("a" if quantized else "x")
            continue
        extent = next(used)
        size = [extent if i == axis % len(shape) else n for i, n in enumerate(shape)]
        values, name = _RNG.normal(size=size).astype(np.float32), f"c{extent}"
        if quantized:
            codes = np.clip(np.rint(values / 0.02) - 3, -128, 127).astype(np.int8)
            initializers.append(numpy_helper.from_array(codes, f"{name}_codes"))
            nodes.append(helper.make_node("DequantizeLinear", [f"{name}_codes", "cs", "cz"], [name]))
        else:
            initializers.append(numpy_helper.from_array(values, name))
        names.append(name)
    nodes.append(helper.make_node("Concat", names, ["w" if quantized else "y"], axis=axis))
    if quantized:
        nodes += [helper.make_node("QuantizeLinear", ["w", *_Y], ["wq"]),
                  helper.make_node("DequantizeLinear", ["wq", *_Y], ["y"])]
    graph = helper.make_graph(nodes, "joined", [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)], initializers)
    return helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])


@pytest.mark.parametrize("quantized", [False, True], ids=["float", "int8"])
@pytest.mark.parametrize("order", ["cx", "xc", "cxc", "cc" + "x"])
@pytest.mark.parametrize("shape, axis", [
    ((2, 5), 0), ((2, 5), 1), ((2, 6, 13), 0), ((2, 6, 13), -2), ((2, 6, 13), 2),
    ((1, 4, 19, 23), 1), ((1, 4, 19, 23), 2), ((1, 4, 19, 23), -1)])
def test_constant_parts_match_onnx_runtime(tmp_path, shape, axis, order, quantized):
    path, plan = tmp_path / "joined.onnx", tmp_path / "joined.tgrs"
    onnx.save(_model(shape, axis, order, quantized), path)
    data = _RNG.normal(size=shape).astype(np.float32)
    expected, = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": data})
    result = CliRunner().invoke(cli, ["compile", str(path), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    with Session(plan) as session:
        last = tuple(session.inputs[0]["shape"]) != shape
        actual, = session.run({"x": np.moveaxis(data, 1, -1) if last else data}).values()
    if actual.shape != expected.shape:
        expected = np.moveaxis(expected, 1, -1)
    # Codes are rounded to the output's scale once on both sides, ties aside.
    np.testing.assert_allclose(actual, expected, atol=0.0351 if quantized else 0, rtol=0)
