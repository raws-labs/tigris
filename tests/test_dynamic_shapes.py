"""Resolution of unresolved ONNX deployment shapes."""

import re

import numpy as np
import onnx
import pytest
from click.testing import CliRunner
from onnx import TensorProto, helper, numpy_helper

from tigris.cli import cli
from tigris.loaders import load_model
from tigris.loaders.onnx.loader import resolve_shapes
from tigris.loaders.onnx.shapes import MAX_FOLDED_ELEMENTS, bind_free_dims, static_value

from conftest import save_onnx


def _save_relu_model(tmp_path, input_shape, output_shape):
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, input_shape)
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, output_shape)
    relu = helper.make_node("Relu", ["input"], ["output"], name="relu")
    return save_onnx(tmp_path, "dynamic_relu", [relu], [inp], [out], opset=17, ir_version=8)


def _save_shape_subgraph_model(tmp_path):
    """A Relu whose output is flattened through a runtime-computed shape.

    ``Shape -> Gather -> Unsqueeze -> Concat -> Reshape`` is what exporters
    emit for a classifier head.  This is the opset-12 spelling, where
    ``Unsqueeze`` carries its axes as an attribute; ONNX data propagation
    does not carry values through it, so the Reshape output stays at unknown
    rank until the shape arithmetic is folded.
    """
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 1, 4, 4])
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, None)
    initializers = [numpy_helper.from_array(np.array([-1], dtype=np.int64), "rest")]
    nodes = [
        helper.make_node("Relu", ["input"], ["act"], name="relu"),
        helper.make_node(
            "Constant", [], ["axis"], name="const_axis",
            value=numpy_helper.from_array(np.array(0, dtype=np.int64), "axis_value"),
        ),
        helper.make_node("Shape", ["act"], ["dims"], name="shape"),
        helper.make_node("Gather", ["dims", "axis"], ["batch"], name="gather", axis=0),
        helper.make_node("Unsqueeze", ["batch"], ["batch_1d"], name="unsqueeze", axes=[0]),
        helper.make_node("Concat", ["batch_1d", "rest"], ["target"], name="concat", axis=0),
        helper.make_node("Reshape", ["act", "target"], ["output"], name="reshape"),
    ]
    return save_onnx(tmp_path, "shape_subgraph", nodes, [inp], [out], initializers, opset=12,
                     ir_version=7)


@pytest.mark.parametrize("declared, label", [(["batch", 64], "batch"), ([None, 64], "unknown")],
                         ids=["batch", "unknown"])
def test_an_unset_dimension_is_bound_to_one(tmp_path, declared, label):
    path = _save_relu_model(tmp_path, declared, declared)

    graph = load_model(path)

    assert graph.tensors["input"].shape == (1, 64)
    assert graph.tensors["output"].shape == (1, 64)
    assert graph.shape_bindings == [
        f"input axis 0 ({label}) is unset; using 1 (--input-shape overrides)"
    ]


@pytest.mark.parametrize("declared, shape", [(["batch", 64], (4, 64)), ([1, 64], (8, 64))],
                         ids=["named_dimension", "concrete_dimension"])
def test_input_shape_sets_the_dimension_and_is_not_reported_as_a_binding(tmp_path, declared, shape):
    """A shape the caller named is not a dimension the compiler guessed."""
    path = _save_relu_model(tmp_path, declared, declared)

    graph = load_model(path, {"input": shape})

    assert graph.tensors["input"].shape == shape
    assert graph.tensors["output"].shape == shape
    assert graph.shape_bindings == []


def test_binding_is_reported_for_an_input_no_override_names(tmp_path):
    """One input named on the command line does not silence another."""
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 64])
    other = helper.make_tensor_value_info("other", TensorProto.FLOAT, ["batch", 64])
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, None)
    nodes = [helper.make_node("Add", ["input", "other"], ["output"], name="add")]
    path = save_onnx(tmp_path, "two_inputs", nodes, [inp, other], [out], opset=17, ir_version=8)

    ag = load_model(path, {"input": (4, 64)})

    assert ag.tensors["input"].shape == (4, 64)
    assert ag.shape_bindings == [
        "other axis 0 (batch) is unset; using 1 (--input-shape overrides)"
    ]


def test_input_shape_of_wrong_rank_is_rejected(tmp_path):
    path = _save_relu_model(tmp_path, ["batch", 64], ["batch", 64])

    with pytest.raises(ValueError, match=r"has rank 2, but the given shape has rank 3"):
        load_model(path, {"input": (1, 1, 64)})


def test_input_shape_for_unknown_input_is_rejected(tmp_path):
    path = _save_relu_model(tmp_path, ["batch", 64], ["batch", 64])

    with pytest.raises(ValueError, match=r"No such model input: images"):
        load_model(path, {"images": (1, 64)})


def test_concrete_shape_loads_without_a_binding(tmp_path):
    path = _save_relu_model(tmp_path, [1, 64], [1, 64])

    graph = load_model(path)

    assert graph.tensors["input"].shape == (1, 64)
    assert graph.shape_bindings == []


UNKNOWN_RANK = "Input 'input' has unknown rank; give its shape, e.g. --input-shape input:1x3x224x224"


def test_unknown_rank_input_is_rejected_naming_input_shape(tmp_path):
    path = _save_relu_model(tmp_path, None, None)

    with pytest.raises(ValueError) as refused:
        load_model(path)

    assert str(refused.value) == UNKNOWN_RANK


def test_input_shape_gives_an_unknown_rank_input_its_shape(tmp_path):
    path = _save_relu_model(tmp_path, None, None)

    graph = load_model(path, {"input": (1, 2, 64)})

    assert graph.tensors["input"].shape == (1, 2, 64)
    assert graph.tensors["output"].shape == (1, 2, 64)
    assert graph.shape_bindings == []


def test_shape_subgraph_is_folded(tmp_path):
    path = _save_shape_subgraph_model(tmp_path)
    model = onnx.load(str(path))

    bindings = resolve_shapes(model)

    assert bindings == ["input axis 0 (batch) is unset; using 1 (--input-shape overrides)"]
    remaining = {node.op_type for node in model.graph.node}
    assert remaining == {"Relu", "Reshape"}
    shapes = {vi.name: vi for vi in list(model.graph.value_info) + list(model.graph.output)}
    dims = shapes["output"].type.tensor_type.shape.dim
    assert [d.dim_value for d in dims] == [1, 16]


def test_binding_alone_leaves_the_shape_subgraph_unresolved(tmp_path):
    """The fold is required: binding the input dimensions does not suffice."""
    path = _save_shape_subgraph_model(tmp_path)
    model = onnx.load(str(path))

    bind_free_dims(model)
    inferred = onnx.shape_inference.infer_shapes(model, data_prop=True)

    shapes = {vi.name: vi for vi in list(inferred.graph.value_info) + list(inferred.graph.output)}
    assert not shapes["output"].type.tensor_type.HasField("shape")


def test_folded_model_loads_end_to_end(tmp_path):
    path = _save_shape_subgraph_model(tmp_path)

    graph = load_model(path)

    assert graph.tensors["output"].shape == (1, 16)


def test_each_shape_may_follow_from_the_one_before(tmp_path):
    """A network of channel shuffles reads the shape each shuffle leaves."""
    nodes, value = [], "x"
    for i in range(9):
        nodes += [helper.make_node("Shape", [value], [f"s{i}"]),
                  helper.make_node("Gather", [f"s{i}", "one"], [f"c{i}"], axis=0),
                  helper.make_node("Concat", ["batch", f"c{i}", "rest"], [f"to{i}"], axis=0),
                  helper.make_node("Reshape", [value, f"to{i}"], [f"r{i}"]),
                  helper.make_node("Relu", [f"r{i}"], [f"v{i}"])]
        value = f"v{i}"
    constants = [numpy_helper.from_array(np.asarray(v, np.int64), n)
                 for n, v in (("one", [1]), ("batch", [1]), ("rest", [-1]))]
    path = save_onnx(tmp_path, "shuffles", nodes, [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 6, 4])],
                     [helper.make_tensor_value_info(value, TensorProto.FLOAT, ["n", 6, 4])], constants)
    graph = load_model(path)
    assert graph.tensors[value].shape == (1, 6, 4)
    assert {op.op_type for op in graph.ops} == {"Reshape", "Relu"}


def test_pads_built_from_a_constant_of_shape_are_folded(tmp_path):
    """The chain PyTorch's exporter writes for a reflect pad of (0, 2) on a rank-3 tensor."""
    ints = {"given": [0, 2], "missing": [4], "pairs": [-1, 2], "flat": [-1],
            "last": [-1], "before_first": [-9223372036854775807], "axis": [0], "back": [-1]}
    initializers = [numpy_helper.from_array(np.array(value, np.int64), name)
                    for name, value in ints.items()]
    zero = numpy_helper.from_array(np.zeros(1, np.int64))
    nodes = [
        helper.make_node("ConstantOfShape", ["missing"], ["zeros"], value=zero),
        helper.make_node("Concat", ["given", "zeros"], ["all"], axis=0),
        helper.make_node("Reshape", ["all", "pairs"], ["table"]),
        helper.make_node("Slice", ["table", "last", "before_first", "axis", "back"], ["reversed"]),
        helper.make_node("Transpose", ["reversed"], ["columns"], perm=[1, 0]),
        helper.make_node("Reshape", ["columns", "flat"], ["row"]),
        helper.make_node("Cast", ["row"], ["pads"], to=TensorProto.INT64),
        helper.make_node("Pad", ["input", "pads"], ["output"], mode="reflect"),
    ]
    path = save_onnx(
        tmp_path, "pad_chain", nodes,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 8])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
        initializers, opset=17, ir_version=8)

    model = onnx.load(str(path))
    resolve_shapes(model)

    assert [node.op_type for node in model.graph.node] == ["Pad"]
    assert [d.dim_value for d in model.graph.output[0].type.tensor_type.shape.dim] == [1, 1, 10]


@pytest.mark.parametrize("extents, attrs, expected", [
    ([2, 3], {}, np.zeros((2, 3), np.float32)),
    ([3], {"value": numpy_helper.from_array(np.array([7], np.int64))}, np.full(3, 7, np.int64)),
    ([], {}, np.zeros((), np.float32)),
    ([MAX_FOLDED_ELEMENTS], {}, np.zeros(MAX_FOLDED_ELEMENTS, np.float32)),
    ([MAX_FOLDED_ELEMENTS + 1], {}, None),
    ([1 << 40, 1 << 40], {}, None),
    ([-1], {}, None),
], ids=["default fill", "int64 fill", "scalar", "at the limit", "above the limit", "huge", "negative"])
def test_constant_of_shape_value(extents, attrs, expected):
    value = static_value("ConstantOfShape", attrs, ["shape"],
                         {"shape": np.array(extents, np.int64)}.get, lambda name: None)

    if expected is None:
        assert value is None
    else:
        assert value.dtype == expected.dtype
        np.testing.assert_array_equal(value, expected, strict=True)


def test_cli_warns_about_a_bound_dimension(tmp_path):
    path = _save_relu_model(tmp_path, ["batch", 64], ["batch", 64])

    result = CliRunner().invoke(cli, ["analyze", str(path), "-m", "4K"])

    assert result.exit_code == 0, result.output
    assert "input axis 0 (batch) is unset; using 1 (--input-shape overrides)" in result.output
    assert "--input-shape" in result.output


def test_cli_reports_an_input_shape_override_without_warning(tmp_path):
    """The interface row states the shape, so the override needs no echo."""
    path = _save_relu_model(tmp_path, ["batch", 64], ["batch", 64])

    result = CliRunner().invoke(
        cli, ["analyze", str(path), "-m", "4K", "--input-shape", "input:4x64"]
    )

    assert result.exit_code == 0, result.output
    assert re.search(r"input +input +4x64 float32", result.output)
    assert "warning" not in result.output
    assert "--input-shape" not in result.output


def test_cli_does_not_warn_when_an_override_pins_a_concrete_shape(tmp_path):
    path = _save_relu_model(tmp_path, [1, 64], [1, 64])

    result = CliRunner().invoke(
        cli, ["analyze", str(path), "-m", "4K", "--input-shape", "input:8x64"]
    )

    assert result.exit_code == 0, result.output
    assert re.search(r"input +input +8x64 float32", result.output)
    assert "is unset" not in result.output


def test_cli_rejects_a_malformed_input_shape(tmp_path):
    path = _save_relu_model(tmp_path, ["batch", 64], ["batch", 64])

    result = CliRunner().invoke(
        cli, ["analyze", str(path), "-m", "4K", "--input-shape", "input:1xNx64"]
    )

    assert result.exit_code != 0
    assert "dimensions must be integers" in result.output
    assert "Traceback" not in result.output


def test_cli_reports_an_unresolvable_shape_without_traceback(tmp_path):
    path = _save_relu_model(tmp_path, None, None)

    result = CliRunner().invoke(cli, ["analyze", str(path), "-m", "4K"])

    assert result.exit_code != 0
    assert f"Error: {UNKNOWN_RANK}" in result.output
    assert "Traceback" not in result.output


def test_cli_takes_the_unknown_rank_input_in_the_suggested_syntax(tmp_path):
    path = _save_relu_model(tmp_path, None, None)
    suggested = UNKNOWN_RANK.rpartition("--input-shape ")[2]

    result = CliRunner().invoke(
        cli, ["analyze", str(path), "-m", "4K", "--input-shape", suggested.replace("1x3x224x224", "1x2x64")]
    )

    assert result.exit_code == 0, result.output
    assert re.search(r"input +input +1x2x64 float32", result.output)
