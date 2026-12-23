"""Layout as a tensor property rather than a rule inferred from rank."""

import numpy as np
import pytest
from onnx import helper, numpy_helper

from tigris.emitters.binary.reader import read_binary_plan
from tigris.emitters.binary.writer import emit_binary_bytes
from tigris.graph.ir import Layout, TensorInfo, serialized_axis_map
from tigris.pipeline import plan_model
from tigris.runtime import Session

from conftest import save_onnx, vi


def _plan(tmp_path, name, nodes, inputs, outputs, init=(), budget="64K"):
    path = save_onnx(tmp_path, name, nodes, inputs, outputs, init)
    ag = plan_model(str(path), (budget,))
    return ag, read_binary_plan(emit_binary_bytes(ag))


def test_tensors_are_spatial_by_default():
    assert TensorInfo("a", (1, 3, 4, 4), 1).layout is Layout.SPATIAL


def test_serialized_axis_map_follows_the_layout():
    # Spatial tensors are held channels-last; linear ones are already in order.
    assert serialized_axis_map(4, Layout.SPATIAL) == [0, 3, 1, 2]
    assert serialized_axis_map(3, Layout.SPATIAL) == [0, 2, 1]
    assert serialized_axis_map(4, Layout.LINEAR) == [0, 1, 2, 3]
    assert serialized_axis_map(3, Layout.LINEAR) == [0, 1, 2]
    # Rank 2 and below cannot disagree.
    assert serialized_axis_map(2, Layout.SPATIAL) == [0, 1]


def test_spatial_activation_is_stored_channels_last(tmp_path):
    ag, plan = _plan(
        tmp_path, "spatial",
        [helper.make_node("Conv", ["x", "w"], ["y"],
                          kernel_shape=[3, 3], pads=[1, 1, 1, 1], name="conv1")],
        [vi("x", [1, 2, 5, 7])], [vi("y", [1, 4, 5, 7])],
        [numpy_helper.from_array(np.zeros((4, 2, 3, 3), np.float32), "w")])

    assert ag.tensors["y"].layout is Layout.SPATIAL
    stored = next(t for t in plan["tensors"] if t["name"] == "y")
    assert tuple(stored["shape"]) == (1, 5, 7, 4)   # NCHW [1,4,5,7] -> NHWC


def test_terminal_transpose_output_is_linear_and_keeps_onnx_shape(tmp_path):
    """The boundary a model observes keeps ONNX order, so it is a linear tensor."""
    ag, plan = _plan(
        tmp_path, "terminal_transpose",
        [
            helper.make_node("Conv", ["x", "w"], ["c"],
                             kernel_shape=[3, 3], pads=[1, 1, 1, 1], name="conv1"),
            helper.make_node("Transpose", ["c"], ["y"], perm=[0, 2, 3, 1],
                             name="t1"),
        ],
        [vi("x", [1, 2, 5, 7])], [vi("y", [1, 5, 7, 4])],
        [numpy_helper.from_array(np.zeros((4, 2, 3, 3), np.float32), "w")])

    assert ag.tensors["c"].layout is Layout.SPATIAL
    assert ag.tensors["y"].layout is Layout.LINEAR
    stored = next(t for t in plan["tensors"] if t["name"] == "y")
    assert tuple(stored["shape"]) == (1, 5, 7, 4)   # unpermuted, as declared


def _operand_layouts(ag, op):
    return [
        ag.tensors[name].layout
        for name in op.inputs
        if name and name in ag.tensors
        and not ag.tensors[name].is_constant
        and len(ag.tensors[name].shape) >= 3
    ]


@pytest.mark.parametrize("add_is_output", [True, False], ids=["add-at-output", "add-inside"])
def test_every_layout_agnostic_operator_has_operands_that_agree(tmp_path, add_is_output):
    """The skip arrives in storage order and the product's output does not.

    An elementwise Add reads both operands at the same offset, so two operands
    held in different axis orders add unrelated elements. Where the two shapes
    differ the loader catches it; where they match, as they do whenever the
    sequence length equals the width, nothing does and the answer is wrong.
    """
    tokens, width = 8, 8
    nodes = [
        helper.make_node("MatMul", ["x", "w"], ["p"], name="mm"),
        helper.make_node("Add", ["x", "p"], ["y" if add_is_output else "s"], name="add"),
    ]
    if not add_is_output:
        nodes += [
            helper.make_node("Mul", ["s", "x"], ["m"], name="mul"),
            helper.make_node("Softmax", ["m"], ["sm"], axis=-1, name="sm"),
            helper.make_node("Sub", ["sm", "x"], ["y"], name="sub"),
        ]
    ag, _ = _plan(
        tmp_path, "mixed", nodes,
        [vi("x", [1, tokens, width])], [vi("y", [1, tokens, width])],
        [numpy_helper.from_array(
            np.zeros((width, width), np.float32), "w")],
        budget="4M")

    for op in ag.ops:
        if op.op_type not in ("Add", "Sub", "Mul", "Concat"):
            continue
        layouts = _operand_layouts(ag, op)
        if op.op_type == "Add":
            assert len(layouts) == 2
        assert len(set(layouts)) <= 1, (
            f"{op.name} ({op.op_type}) operands disagree: {layouts}")


def test_a_reshape_that_regroups_rows_into_a_product_is_held_in_model_order(tmp_path):
    """Only a flatten that keeps the batch axis can be absorbed by permuting
    weight columns; (1, 6, 8) -> (6, 8) regroups rows, so its operand must be
    converted to the model's own order first."""
    ag, _ = _plan(
        tmp_path, "row_regroup",
        [
            helper.make_node("Reshape", ["x", "shape"], ["rows"], name="rows"),
            helper.make_node("Gemm", ["rows", "w"], ["y"], transB=1, name="fc"),
        ],
        [vi("x", [1, 6, 8])], [vi("y", [6, 5])],
        [numpy_helper.from_array(np.array([6, 8], np.int64), "shape"),
         numpy_helper.from_array(np.ones((5, 8), np.float32), "w")])

    reshape = next(op for op in ag.ops if op.op_type == "Reshape")
    assert ag.tensors[reshape.inputs[0]].layout is Layout.LINEAR


_TO_LAST, _TO_FIRST = [0, 2, 3, 1], [0, 3, 1, 2]


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("first, second, other_reader, transposes", [
    pytest.param(_TO_LAST, _TO_FIRST, False, 0, id="undone"),
    pytest.param(_TO_LAST, _TO_FIRST, True, 3, id="undone_with_another_reader"),
    pytest.param(_TO_LAST, _TO_LAST, False, 1, id="composed"),
    pytest.param([0, 1, 3, 2], _TO_FIRST, False, 2, id="no_band"),
])
def test_a_transpose_of_a_transpose_runs_as_one_or_none(tmp_path, first, second, other_reader, transposes):
    """The pool reads channels-last storage. "no_band" composes to an order that swaps
    no two groups of axes, which no stage can run in bands; there both steps stay."""
    ort = pytest.importorskip("onnxruntime")
    shape = [1, 3, 4, 5]
    middle = [shape[axis] for axis in first]
    last = [middle[axis] for axis in second]
    nodes = [
        helper.make_node("Relu", ["x"], ["a"], name="relu"),
        helper.make_node("Transpose", ["a"], ["b"], perm=first, name="first"),
        helper.make_node("Transpose", ["b"], ["c"], perm=second, name="second"),
        helper.make_node("MaxPool", ["c"], ["y"], kernel_shape=[1, 1], name="pool"),
    ]
    outputs = [vi("y", last)]
    if other_reader:
        nodes.append(helper.make_node("Tanh", ["b"], ["z"], name="tanh"))
        outputs.append(vi("z", middle))
    path = save_onnx(tmp_path, "pair", nodes, [vi("x", shape)], outputs, ir_version=8)
    ag = plan_model(str(path), ("64K",))
    assert sum(op.op_type == "Transpose" for op in ag.ops) == transposes

    plan = tmp_path / "pair.tgrs"
    plan.write_bytes(emit_binary_bytes(ag))
    x = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    expected = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": x})
    with Session(plan) as session:
        got = session.run({"x": x.transpose(_TO_LAST)})
    for info, value in zip(outputs, expected):
        np.testing.assert_allclose(got[info.name], value.transpose(_TO_LAST), atol=1e-6)
