"""Int8 Where with operands in encodings of their own, and comparisons with a number."""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from click.testing import CliRunner
from onnx import TensorProto, helper, numpy_helper

from tigris.cli import cli
from tigris.runtime import Session

pytestmark = pytest.mark.usefixtures("require_host_library")


@pytest.mark.parametrize("other", ["activation", "constant", "encoded constant"])
@pytest.mark.parametrize("number", [0.0, 0.31, -2.5])
@pytest.mark.parametrize("kind", ["Greater", "LessOrEqual"])
@pytest.mark.parametrize("shape", [(2, 7), (1, 5, 6, 11)], ids=["rank2", "rank4"])
def test_where_over_a_comparison_matches_onnx_runtime(tmp_path, shape, kind, number, other):
    one, scales = helper.make_node, {"xs": 0.03, "ms": 0.004, "ys": 0.02}
    constants = {**{name: np.float32(value) for name, value in scales.items()}, "xz": np.int8(4), "mz": np.int8(-7),
                 "yz": np.int8(-90), "number": np.float32(number), "slope": np.float32(0.125)}

    def encoded(source, result, scale, zero):
        return [one("QuantizeLinear", [source, scale, zero], [f"{result}_q"]),
                one("DequantizeLinear", [f"{result}_q", scale, zero], [result])]

    nodes = [*encoded("x", "a", "xs", "xz"), one(kind, ["a", "number"], ["mask"])]
    if other == "activation":
        nodes += [one("LeakyRelu", ["a"], ["b"], alpha=0.125), *encoded("b", "c", "ms", "mz")]
    elif other == "constant":
        constants["c"] = np.float32(0.7)
    else:
        constants["code"] = np.int8(100)
        nodes.append(one("DequantizeLinear", ["code", "ms", "mz"], ["c"]))
    nodes += [one("Where", ["mask", "a", "c"], ["w"]), *encoded("w", "y", "ys", "yz")]
    used = {name for node in nodes for name in node.input}
    graph = helper.make_graph(nodes, "where", [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
                              [numpy_helper.from_array(np.asarray(v), n) for n, v in constants.items() if n in used])
    path, plan = tmp_path / "where.onnx", tmp_path / "where.tgrs"
    onnx.save(helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)]), path)
    data = np.random.default_rng(1).normal(size=shape).astype(np.float32) * 1.5
    expected, = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": data})
    result = CliRunner().invoke(cli, ["compile", str(path), "-m", "16K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    with Session(plan) as session:
        held = data if len(shape) == 2 else np.moveaxis(data, 1, -1)
        actual, = session.run({"x": held}).values()
    expected = expected if len(shape) == 2 else np.moveaxis(expected, 1, -1)
    assert np.abs(actual - expected).max() <= (0.0201 if other == "activation" else 1e-6)
