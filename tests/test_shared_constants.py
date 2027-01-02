"""One constant read by two operators: each gets the values and the order it needs."""

import itertools

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from click.testing import CliRunner
from onnx import TensorProto, helper, numpy_helper

from tigris.cli import cli
from tigris.loaders.onnx.loader import load_model
from tigris.loaders.onnx.normalize import normalize
from tigris.runtime import Session

pytestmark = pytest.mark.usefixtures("require_host_library")

_RNG = np.random.default_rng(5)
_PICTURE, _MATRIX = (6, 6, 3, 3), (54, 54)


def _reader(kind, source, result):
    """(nodes, input shape, own constants) of an operator that reads "c"."""
    middle, own = f"{result}_middle", f"{result}_own"
    one = helper.make_node
    return {
        "conv": ([one("Conv", [source, "c"], [result])], (1, 6, 7, 11), {}),
        "conv_scaled": ([one("Conv", [source, "c"], [middle]), one("Mul", [middle, own], [result])],
                        (1, 6, 7, 11), {own: (1, 6, 1, 1)}),
        "transposed": ([one("ConvTranspose", [source, "c"], [result])], (1, 6, 7, 11), {}),
        "add": ([one("Add", [source, "c"], [result])], _PICTURE, {}),
        "add_rows": ([one("MatMul", [source, own], [middle]), one("Add", [middle, "c"], [result])],
                     _PICTURE, {own: (3, 3)}),
        "sub": ([one("Sub", [source, "c"], [result])], _PICTURE, {}),
        "div": ([one("Div", [source, "c"], [result])], _PICTURE, {}),
        "join": ([one("Concat", ["c", source], [result], axis=1)], (6, 5, 3, 3), {}),
        "product": ([one("MatMul", [source, "c"], [result])], (5, 54), {}),
        "product_t": ([one("Gemm", [source, "c"], [result], transB=1)], (5, 54), {}),
        "head": ([one("MaxPool", [source], [own], kernel_shape=[1, 1]), one("Flatten", [own], [middle]),
                  one("Gemm", [middle, "c"], [result], transB=1)], (1, 6, 3, 3), {}),
        "wide_head": ([one("MaxPool", [source], [own], kernel_shape=[1, 1]), one("Flatten", [own], [middle]),
                       one("Gemm", [middle, "c"], [result], transB=1)], (1, 2, 9, 3), {}),
    }[kind]


def _check(tmp_path, nodes, shapes, constants, outputs):
    graph = helper.make_graph(
        nodes, "shared", [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in shapes.items()],
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, None) for n in outputs],
        [numpy_helper.from_array(value, name) for name, value in constants.items()])
    path, plan = tmp_path / "shared.onnx", tmp_path / "shared.tgrs"
    onnx.save(helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)]), path)
    feeds = {name: _RNG.normal(size=shape).astype(np.float32) for name, shape in shapes.items()}
    expected = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, feeds)
    result = CliRunner().invoke(cli, ["compile", str(path), "-m", "256K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    with Session(plan) as session:
        held = {i["name"]: tuple(i["shape"]) for i in session.inputs}
        actual = session.run({name: value if held[name] == value.shape else np.moveaxis(value, 1, -1)
                              for name, value in feeds.items()})
    for name, value in zip(outputs, expected):
        value = value if actual[name].shape == value.shape else np.moveaxis(value, 1, -1)
        np.testing.assert_allclose(actual[name], value, atol=2e-5 * np.abs(value).max(), rtol=0)
    return path


@pytest.mark.parametrize("first, second", [
    *itertools.product(["conv", "conv_scaled", "transposed", "add", "add_rows", "sub", "div", "join"], repeat=2),
    *itertools.product(["product", "product_t", "head", "wide_head"], repeat=2)])
def test_two_readers_of_one_constant_match_onnx_runtime(tmp_path, first, second):
    shape = _MATRIX if first in ("product", "product_t", "head", "wide_head") else _PICTURE
    shared = _RNG.normal(size=shape)
    constants = {"c": np.where(np.abs(shared) < 0.2, 0.2, shared).astype(np.float32)}
    nodes, shapes = [], {}
    for number, kind in enumerate((first, second)):
        made, shapes[f"x{number}"], own = _reader(kind, f"x{number}", f"y{number}")
        nodes += made
        constants |= {name: _RNG.normal(size=size).astype(np.float32) for name, size in own.items()}
    _check(tmp_path, nodes, shapes, constants, ["y0", "y1"])


def test_a_shared_channel_offset_folds_into_one_bias_only(tmp_path):
    """Two convolutions share their bias and the offset added behind them."""
    nodes = [node for i in "01" for node in (
        helper.make_node("Conv", [f"x{i}", "w", "b"], [f"m{i}"]),
        helper.make_node("Add", [f"m{i}", "offset"], [f"y{i}"]))]
    constants = {"w": _RNG.normal(size=_PICTURE), "b": _RNG.normal(size=6), "offset": _RNG.normal(size=(1, 6, 1, 1))}
    _check(tmp_path, nodes, {"x0": (1, 6, 7, 11), "x1": (1, 6, 7, 11)},
           {name: value.astype(np.float32) for name, value in constants.items()}, ["y0", "y1"])


def test_readers_of_one_order_keep_one_constant(tmp_path):
    nodes = [helper.make_node("Conv", [f"x{i}", "w"], [f"y{i}"]) for i in "01"]
    path = _check(tmp_path, nodes, {"x0": (1, 6, 7, 11), "x1": (1, 6, 7, 11)},
                  {"w": _RNG.normal(size=_PICTURE).astype(np.float32)}, ["y0", "y1"])
    assert list(normalize(load_model(path)).weight_data) == ["w"]


def test_quantized_batch_normalization_folds_by_value(tmp_path):
    """Its scale is int8 codes behind a DequantizeLinear, its offset int32."""
    weights = np.float32(0.02) * _RNG.integers(-127, 128, _PICTURE).astype(np.float32)
    scale, offset = _RNG.integers(20, 128, 6).astype(np.int8), _RNG.integers(-900, 900, 6).astype(np.int32)
    constants = {"w": np.rint(weights / 0.02).astype(np.int8), "ws": np.float32(0.02), "wz": np.int8(0),
                 "g": scale, "gs": np.float32(0.011), "gz": np.int8(-5), "o": offset, "os": np.float32(0.002),
                 "mean": _RNG.normal(size=6).astype(np.float32), "var": np.linspace(0.5, 2, 6, dtype=np.float32),
                 "xs": np.float32(0.03), "ms": np.float32(1.2), "ys": np.float32(1.0), "z": np.int8(3)}
    one = helper.make_node
    nodes = [one("QuantizeLinear", ["x", "xs", "z"], ["xq"]), one("DequantizeLinear", ["xq", "xs", "z"], ["a"]),
             one("DequantizeLinear", ["w", "ws", "wz"], ["wf"]), one("Conv", ["a", "wf"], ["m"]),
             one("QuantizeLinear", ["m", "ms", "z"], ["mq"]), one("DequantizeLinear", ["mq", "ms", "z"], ["mf"]),
             one("DequantizeLinear", ["g", "gs", "gz"], ["gf"]), one("DequantizeLinear", ["o", "os"], ["of"]),
             one("BatchNormalization", ["mf", "gf", "of", "mean", "var"], ["n"]),
             one("QuantizeLinear", ["n", "ys", "z"], ["nq"]), one("DequantizeLinear", ["nq", "ys", "z"], ["y"])]
    graph = helper.make_graph(nodes, "bn", [helper.make_tensor_value_info("x", TensorProto.FLOAT, (1, 6, 7, 11))],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
                              [numpy_helper.from_array(np.asarray(v), n) for n, v in constants.items()])
    path, plan = tmp_path / "bn.onnx", tmp_path / "bn.tgrs"
    onnx.save(helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)]), path)
    data = _RNG.normal(size=(1, 6, 7, 11)).astype(np.float32)
    options = ort.SessionOptions()
    # Without it, int8 products saturate on x86 CPUs that lack VNNI.
    options.add_session_config_entry("session.x64quantprecision", "1")
    expected, = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"]).run(None, {"x": data})
    result = CliRunner().invoke(cli, ["compile", str(path), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    with Session(plan) as session:
        actual, = session.run({"x": np.moveaxis(data, 1, -1)}).values()
    # The step behind the convolution is folded away, half a step of its own scale.
    assert np.ptp(expected) > 30
    assert np.abs(actual - np.moveaxis(expected, 1, -1)).max() <= 2.01


@pytest.mark.parametrize("budget", ["64K", "1K+64K"])
@pytest.mark.parametrize("shape", [(1, 6, 40), (1, 6, 24, 11)], ids=["rank3", "rank4"])
def test_quantized_batch_normalization_runs_alone(tmp_path, shape, budget):
    """No convolution in front takes it: one channel has scale 0, one a shift far above its scale."""
    scale, offset = _RNG.normal(size=6).astype(np.float32), _RNG.normal(size=6).astype(np.float32)
    scale[2], scale[4], offset[4] = 0, 1e-9, 1.5
    constants = {"g": scale, "o": offset, "mean": _RNG.normal(size=6).astype(np.float32),
                 "var": np.linspace(0.5, 2, 6, dtype=np.float32), "xs": np.float32(0.03), "ys": np.float32(0.04),
                 "z": np.int8(3)}
    one = helper.make_node
    nodes = [one("QuantizeLinear", ["x", "xs", "z"], ["xq"]), one("DequantizeLinear", ["xq", "xs", "z"], ["a"]),
             one("LeakyRelu", ["a"], ["b"], alpha=0.5),
             one("QuantizeLinear", ["b", "xs", "z"], ["bq"]), one("DequantizeLinear", ["bq", "xs", "z"], ["c"]),
             one("BatchNormalization", ["c", "g", "o", "mean", "var"], ["n"]),
             one("QuantizeLinear", ["n", "ys", "z"], ["nq"]), one("DequantizeLinear", ["nq", "ys", "z"], ["y"])]
    graph = helper.make_graph(nodes, "bn", [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
                              [numpy_helper.from_array(np.asarray(v), n) for n, v in constants.items()])
    path, plan = tmp_path / "bn.onnx", tmp_path / "bn.tgrs"
    onnx.save(helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)]), path)
    data = _RNG.normal(size=shape).astype(np.float32)
    expected, = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": data})
    result = CliRunner().invoke(cli, ["compile", str(path), "-m", budget, "-o", str(plan)])
    assert result.exit_code == 0, result.output
    with Session(plan) as session:
        actual, = session.run({"x": np.moveaxis(data, 1, -1)}).values()
    assert np.abs(actual - np.moveaxis(expected, 1, -1)).max() <= 0.0401
