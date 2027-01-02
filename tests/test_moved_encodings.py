"""An int8 value moved and encoded anew, as a quantizer leaves it when it drops a Relu."""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from click.testing import CliRunner
from onnx import TensorProto, helper, numpy_helper

from tigris.cli import cli
from tigris.runtime import Session

pytestmark = pytest.mark.usefixtures("require_host_library")

_MOVES = {
    "transpose": ("Transpose", {"perm": "roll"}, {}),
    "slice": ("Slice", {}, {"from": [0, 1], "to": [9, 5]}),
    "split": ("Split", {"axis": 1}, {"sizes": [2, 4]}),
    "gather": ("Gather", {"axis": 1}, {"picked": [3, 0, 2]}),
    "pad": ("Pad", {}, {"amounts": "last"}),
    "reflect": ("Pad", {"mode": "reflect"}, {"amounts": "last"}),
    "reshape": ("Reshape", {}, {"shape": [0, -1]}),
}


@pytest.mark.parametrize("scale, zero", [(0.02, -128), (0.06, 10)], ids=["clips", "widens"])
@pytest.mark.parametrize("shape", [(5, 6), (1, 6, 13), (1, 6, 9, 11)], ids=["rank2", "rank3", "rank4"])
@pytest.mark.parametrize("move", _MOVES)
def test_a_moved_value_is_encoded_anew(tmp_path, move, shape, scale, zero):
    kind, attrs, operands = _MOVES[move]
    rank = len(shape)
    if "perm" in attrs:
        attrs = {"perm": [0, *range(2, rank), 1]}
    values = {name: [0] * (rank - 1) + [1] + [0] * (rank - 1) + [2] if value == "last" else value
              for name, value in operands.items()}
    constants = {"xs": np.float32(0.03), "xz": np.int8(4), "ys": np.float32(scale), "yz": np.int8(zero),
                 **{name: np.int64(value) for name, value in values.items()}}
    one, x, y = helper.make_node, ["xs", "xz"], ["ys", "yz"]
    nodes = [one("QuantizeLinear", ["x", *x], ["aq"]), one("DequantizeLinear", ["aq", *x], ["a"]),
             one("LeakyRelu", ["a"], ["b"], alpha=0.5),
             one("QuantizeLinear", ["b", *x], ["bq"]), one("DequantizeLinear", ["bq", *x], ["c"]),
             one(kind, ["c", *operands], ["d", "rest"] if kind == "Split" else ["d"], **attrs),
             one("QuantizeLinear", ["d", *y], ["dq"]), one("DequantizeLinear", ["dq", *y], ["y"])]
    graph = helper.make_graph(nodes, "moved", [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
                              [numpy_helper.from_array(value, name) for name, value in constants.items()])
    path, plan = tmp_path / "moved.onnx", tmp_path / "moved.tgrs"
    onnx.save(helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)]), path)
    data = np.random.default_rng(rank).normal(size=shape).astype(np.float32)
    expected, = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": data})
    result = CliRunner().invoke(cli, ["compile", str(path), "-m", "16K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    with Session(plan) as session:
        held = data if tuple(session.inputs[0]["shape"]) == shape else np.moveaxis(data, 1, -1)
        actual, = session.run({"x": held}).values()
    expected = expected if actual.shape == expected.shape else np.moveaxis(expected, 1, -1)
    assert np.abs(actual - expected).max() <= 1.01 * scale
