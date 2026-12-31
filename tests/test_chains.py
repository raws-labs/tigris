"""Tests for streamable chain detection and tile-through execution."""

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from tigris.analysis.partition_spatial import (
    _back_propagate_tile_heights,
    _chain_fast_bytes,
    _ag_weight_shapes,
    _external_outputs_keep_their_rows,
    _get_stage_spatial_params,
    _ops_read_the_running_band,
    _stage_2d_eligible,
)
from tigris.analysis.planner import _CALL, Planner
from tigris.analysis.validation import plan_gate
from tigris.emitters.binary.defs import TILE_BAND_KIND_HW, TILE_BAND_KIND_STRIPE
from tigris.emitters.binary.reader import read_binary_plan
from tigris.emitters.binary.writer import emit_binary_bytes
from tigris.graph.ir import AnalyzedGraph, OpNode, Stage, TensorInfo
from tigris.loaders import load_model
from tigris.pipeline import load, plan_model

from conftest import save_onnx
from scripts.contract_cases.common import lay_out


# Fixtures


@pytest.fixture
def three_conv_chain_path(tmp_path):
    """3 consecutive Conv3x3(pad=1)+Relu on [1,3,64,64].

    With a budget smaller than the peak intermediate tensor (65536 bytes)
    but larger than the chain tile buffer for tile_h=1 (~24 KB),
    the partitioner creates 5 stages that form a streamable chain.
    """
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 64, 64])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 8, 64, 64])

    # Conv0: 3->4 channels
    w0 = helper.make_tensor("w0", TensorProto.FLOAT, [4, 3, 3, 3],
                            np.random.randn(4, 3, 3, 3).astype(np.float32).flatten().tolist())
    b0 = helper.make_tensor("b0", TensorProto.FLOAT, [4],
                            np.zeros(4, dtype=np.float32).tolist())

    # Conv1: 4->4 channels
    w1 = helper.make_tensor("w1", TensorProto.FLOAT, [4, 4, 3, 3],
                            np.random.randn(4, 4, 3, 3).astype(np.float32).flatten().tolist())
    b1 = helper.make_tensor("b1", TensorProto.FLOAT, [4],
                            np.zeros(4, dtype=np.float32).tolist())

    # Conv2: 4->8 channels
    w2 = helper.make_tensor("w2", TensorProto.FLOAT, [8, 4, 3, 3],
                            np.random.randn(8, 4, 3, 3).astype(np.float32).flatten().tolist())
    b2 = helper.make_tensor("b2", TensorProto.FLOAT, [8],
                            np.zeros(8, dtype=np.float32).tolist())

    conv0 = helper.make_node("Conv", ["input", "w0", "b0"], ["t0"], name="conv0",
                             kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1])
    relu0 = helper.make_node("Relu", ["t0"], ["t1"], name="relu0")
    conv1 = helper.make_node("Conv", ["t1", "w1", "b1"], ["t2"], name="conv1",
                             kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1])
    relu1 = helper.make_node("Relu", ["t2"], ["t3"], name="relu1")
    conv2 = helper.make_node("Conv", ["t3", "w2", "b2"], ["output"], name="conv2",
                             kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1])

    return save_onnx(tmp_path, "three_conv_chain", [conv0, relu0, conv1, relu1, conv2], [X], [Y],
                     [w0, b0, w1, b1, w2, b2], opset=17, ir_version=8)


@pytest.fixture
def chain_with_fanout_path(tmp_path):
    """Conv -> Relu -> Conv, but the Relu output is also consumed by an Add.

    This breaks the chain because the intermediate tensor has fan-out.
    """
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 64, 64])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 64, 64])

    w0 = helper.make_tensor("w0", TensorProto.FLOAT, [4, 3, 3, 3],
                            np.zeros((4, 3, 3, 3), dtype=np.float32).flatten().tolist())
    b0 = helper.make_tensor("b0", TensorProto.FLOAT, [4],
                            np.zeros(4, dtype=np.float32).tolist())
    w1 = helper.make_tensor("w1", TensorProto.FLOAT, [4, 4, 3, 3],
                            np.zeros((4, 4, 3, 3), dtype=np.float32).flatten().tolist())
    b1 = helper.make_tensor("b1", TensorProto.FLOAT, [4],
                            np.zeros(4, dtype=np.float32).tolist())

    conv0 = helper.make_node("Conv", ["input", "w0", "b0"], ["t0"], name="conv0",
                             kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1])
    relu = helper.make_node("Relu", ["t0"], ["t1"], name="relu0")
    conv1 = helper.make_node("Conv", ["t1", "w1", "b1"], ["t2"], name="conv1",
                             kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1])
    # Add uses t1 (fan-out) and t2
    add = helper.make_node("Add", ["t1", "t2"], ["output"], name="add0")

    return save_onnx(tmp_path, "chain_fanout", [conv0, relu, conv1, add], [X], [Y],
                     [w0, b0, w1, b1], opset=17, ir_version=8)


@pytest.fixture
def chain_with_pool_path(tmp_path):
    """Conv -> Relu -> MaxPool(stride2) -> Conv.

    The pool stage must participate in the streamable chain with its stride and
    receptive field represented in the chain geometry.
    """
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 64, 64])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 8, 32, 32])
    w0 = helper.make_tensor("w0", TensorProto.FLOAT, [4, 3, 3, 3],
                            np.zeros((4, 3, 3, 3), dtype=np.float32).flatten().tolist())
    b0 = helper.make_tensor("b0", TensorProto.FLOAT, [4], np.zeros(4, dtype=np.float32).tolist())
    w1 = helper.make_tensor("w1", TensorProto.FLOAT, [8, 4, 3, 3],
                            np.zeros((8, 4, 3, 3), dtype=np.float32).flatten().tolist())
    b1 = helper.make_tensor("b1", TensorProto.FLOAT, [8], np.zeros(8, dtype=np.float32).tolist())
    conv0 = helper.make_node("Conv", ["input", "w0", "b0"], ["t0"], name="conv0",
                             kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1])
    relu = helper.make_node("Relu", ["t0"], ["t1"], name="relu0")
    pool = helper.make_node("MaxPool", ["t1"], ["t2"], name="pool0",
                            kernel_shape=[2, 2], strides=[2, 2])
    conv1 = helper.make_node("Conv", ["t2", "w1", "b1"], ["output"], name="conv1",
                             kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1])
    return save_onnx(tmp_path, "chain_pool", [conv0, relu, pool, conv1], [X], [Y], [w0, b0, w1, b1],
                     opset=17, ir_version=8)


@pytest.fixture
def chain_with_model_output_mid_path(tmp_path):
    """3 convs where the middle conv's output (t2) is ALSO a model output. The
    chain intermediate is streamed tile-by-tile and never materialized to slow
    memory, so chaining across t2 would leave that model output unwritten. The
    chain must break at t2."""
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 64, 64])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 8, 64, 64])
    Y2 = helper.make_tensor_value_info("t2", TensorProto.FLOAT, [1, 4, 64, 64])
    w0 = helper.make_tensor("w0", TensorProto.FLOAT, [4, 3, 3, 3],
                            np.zeros((4, 3, 3, 3), dtype=np.float32).flatten().tolist())
    b0 = helper.make_tensor("b0", TensorProto.FLOAT, [4], np.zeros(4, dtype=np.float32).tolist())
    w1 = helper.make_tensor("w1", TensorProto.FLOAT, [4, 4, 3, 3],
                            np.zeros((4, 4, 3, 3), dtype=np.float32).flatten().tolist())
    b1 = helper.make_tensor("b1", TensorProto.FLOAT, [4], np.zeros(4, dtype=np.float32).tolist())
    w2 = helper.make_tensor("w2", TensorProto.FLOAT, [8, 4, 3, 3],
                            np.zeros((8, 4, 3, 3), dtype=np.float32).flatten().tolist())
    b2 = helper.make_tensor("b2", TensorProto.FLOAT, [8], np.zeros(8, dtype=np.float32).tolist())
    conv0 = helper.make_node("Conv", ["input", "w0", "b0"], ["t0"], name="conv0",
                             kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1])
    relu = helper.make_node("Relu", ["t0"], ["t1"], name="relu0")
    conv1 = helper.make_node("Conv", ["t1", "w1", "b1"], ["t2"], name="conv1",
                             kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1])
    conv2 = helper.make_node("Conv", ["t2", "w2", "b2"], ["output"], name="conv2",
                             kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1])
    return save_onnx(tmp_path, "chain_mid_output", [conv0, relu, conv1, conv2], [X], [Y, Y2],
                     [w0, b0, w1, b1, w2, b2], opset=17, ir_version=8)


_POOL_OP_TYPES = {"MaxPool", "AveragePool"}


def _stages_then_chains(path, budget):
    """The planned graph and the stage indices of each of its chains."""
    ag = plan_model(path, (budget,))
    return ag, [list(range(s.stage_id, s.stage_id + s.chain_len))
                for s in ag.stages if s.chain_len and s.chain_id == s.stage_id]


def _chain_boundary_tensors(ag, chains):
    """Tensors streamed between consecutive chained stages (never materialized)."""
    boundaries: set[str] = set()
    for group in chains:
        for a, b in zip(group, group[1:]):
            boundaries |= set(ag.stages[a].output_tensors) & set(ag.stages[b].input_tensors)
    return boundaries


def test_pool_stage_is_chained_with_spatial_geometry(chain_with_pool_path):
    ag, chains = _stages_then_chains(chain_with_pool_path, budget=24000)
    pooled_stages = {
        si
        for group in chains
        for si in group
        if {
            ag.ops[oi].op_type for oi in ag.stages[si].op_indices
        } & _POOL_OP_TYPES
    }

    assert pooled_stages, "expected the MaxPool stage in a streamable chain"
    for si in pooled_stages:
        assert _get_stage_spatial_params(ag, ag.stages[si], _ag_weight_shapes(ag)) == (2, 2)


def test_chain_does_not_span_model_output(chain_with_model_output_mid_path):
    """A chain intermediate that is also a model output must not be absorbed into
    a chain (#7), else it is never written."""
    ag, chains = _stages_then_chains(chain_with_model_output_mid_path, budget=24000)
    boundaries = _chain_boundary_tensors(ag, chains)
    assert not (boundaries & set(ag.model_outputs)), (
        f"model output streamed as chain intermediate: {boundaries & set(ag.model_outputs)}")


class TestExternalOutputRows:
    """A stage output written before a spatial op keeps that op's input rows."""

    @staticmethod
    def _stage(stride):
        ops = [
            OpNode("point", "Conv", ["x"], ["skip"],
                   {"kernel_shape": [1, 1], "strides": [1, 1]}),
            OpNode("deep", "Conv", ["skip"], ["wide"],
                   {"kernel_shape": [3, 3], "strides": [stride, stride],
                    "pads": [1, 1, 1, 1]}),
        ]
        stage = Stage(0, [0, 1], ["x"], ["skip", "wide"])
        return stage, ops

    def test_unit_stride_after_an_escaping_output_is_admitted(self):
        stage, ops = self._stage(1)
        assert _external_outputs_keep_their_rows(stage, ops)

    def test_a_stride_after_an_escaping_output_is_refused(self):
        """At stride 2 the tiles never read the rows the strided op drops, so
        nothing would ever write them into the escaping tensor."""
        stage, ops = self._stage(2)
        assert not _external_outputs_keep_their_rows(stage, ops)

    def test_a_stride_before_the_only_escaping_output_is_admitted(self):
        ops = [
            OpNode("deep", "Conv", ["x"], ["wide"],
                   {"kernel_shape": [3, 3], "strides": [2, 2],
                    "pads": [1, 1, 1, 1]}),
            OpNode("act", "Relu", ["wide"], ["out"], {}),
        ]
        stage = Stage(0, [0, 1], ["x"], ["out"])
        assert _external_outputs_keep_their_rows(stage, ops)


def _gate_model(path, *, between_changes_rows: bool, gate_escapes: bool = False):
    """Conv -> Sigmoid -> Mul(conv, sigmoid) -> Conv, the shape of a SiLU.

    The Mul reads the tensor the Sigmoid read, so the chain has to carry it
    past the Sigmoid. `between_changes_rows` puts a strided convolution in
    that span instead, which leaves the two operands describing different
    rows. `gate_escapes` gives the Sigmoid's output a second reader after the
    chain, which nothing streams to.
    """
    c, side = 8, 24
    rng = np.random.default_rng(0)
    first = rng.normal(size=(c, c, 3, 3)).astype(np.float32) * 0.2
    second = rng.normal(size=(c, c, 3, 3)).astype(np.float32) * 0.2
    inits = [
        helper.make_tensor("first", TensorProto.FLOAT, [c, c, 3, 3],
                           first.flatten().tolist()),
        helper.make_tensor("second", TensorProto.FLOAT, [c, c, 3, 3],
                           second.flatten().tolist()),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "first"], ["gated"],
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
    ]
    if between_changes_rows:
        nodes.append(helper.make_node("MaxPool", ["gated"], ["pooled"],
                                      kernel_shape=[2, 2], strides=[2, 2]))
        nodes.append(helper.make_node("Sigmoid", ["pooled"], ["gate"]))
        nodes.append(helper.make_node("Mul", ["gated", "gate"], ["silu"]))
    else:
        nodes.append(helper.make_node("Sigmoid", ["gated"], ["gate"]))
        nodes.append(helper.make_node("Mul", ["gated", "gate"], ["silu"]))
    nodes.append(helper.make_node("Conv", ["silu", "second"], ["convolved"],
                                 kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
    if gate_escapes:
        nodes.append(helper.make_node("Add", ["convolved", "gate"], ["output"]))
    else:
        nodes.append(helper.make_node("Relu", ["convolved"], ["output"]))

    return save_onnx(path.parent, "gate", nodes,
                     [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, c, side, side])],
                     [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, c, side, side])],
                     inits, opset=17, ir_version=8, filename=path.name)


class TestCarriedOperand:
    """A chain may carry one stage's output past the next stage."""

    def test_a_gate_is_carried_through_the_chain(self, tmp_path):
        path = _gate_model(tmp_path / "gate.onnx", between_changes_rows=False)
        ag, chains = _stages_then_chains(path, budget=16 * 1024)
        assert [[ag.ops[o].op_type for o in ag.stages[i].op_indices] for i in chains[0]] == [
            ["Conv"], ["Sigmoid", "Mul"]]

    def test_a_row_change_in_between_refuses_the_carry(self, tmp_path):
        """The Mul's stage holds the Conv's rows, so anything that
        changes rows in between leaves the two operands disagreeing."""
        path = _gate_model(tmp_path / "pooled.onnx", between_changes_rows=True)
        ag, chains = _stages_then_chains(path, budget=16 * 1024)
        for group in chains:
            for index in group[1:]:
                assert len(ag.stages[index].input_tensors) <= 1

    def test_a_reader_after_the_chain_refuses_the_carry(self, tmp_path):
        """Nothing writes a streamed tensor to slow memory, so a reader past
        the chain would find nothing there."""
        path = _gate_model(
            tmp_path / "escapes.onnx", between_changes_rows=False,
            gate_escapes=True)
        ag, chains = _stages_then_chains(path, budget=16 * 1024)
        readers: dict[str, set[int]] = {}
        for index, stage in enumerate(ag.stages):
            for name in stage.input_tensors:
                readers.setdefault(name, set()).add(index)
        for group in chains:
            inside = set(group)
            for index in group[:-1]:
                for name in ag.stages[index].output_tensors:
                    assert readers.get(name, set()) <= inside


def _branch_model(path, *, strided):
    """A stem, then a convolution whose input a second convolution also reads.

    Strided, it is the root of a DLA: Conv(stride 2) -> MaxPool -> Conv 1x1,
    and a Conv 1x1 off the strided output that a stride-2 Conv takes to the
    Add. At unit stride both the middle op and the branch are 3x3 Convs.
    Ops: 0 and 1 the stem, 2 the shared producer, 3 and 4 the main path, 5
    the branch, 6 and 7 the join.
    """
    if strided:
        side, c0, c1, c2, stride, branch = 32, 16, 32, 64, 2, 1
    else:
        side, c0, c1, c2, stride, branch = 32, 4, 8, 8, 1, 3
    rng = np.random.default_rng(0)
    inits = []

    def weight(name, shape):
        values = rng.standard_normal(shape).astype(np.float32) * 0.3
        inits.append(helper.make_tensor(name, TensorProto.FLOAT, shape, values.ravel().tolist()))
        return name

    def conv(source, name, cin, cout, kernel, output, step=1):
        return helper.make_node(
            "Conv", [source, weight(name, [cout, cin, kernel, kernel])], [output],
            kernel_shape=[kernel, kernel], strides=[step, step], pads=[kernel // 2] * 4)

    middle = (helper.make_node("MaxPool", ["shared"], ["pooled"], kernel_shape=[2, 2], strides=[2, 2])
              if strided else conv("shared", "wm", c1, c1, 3, "pooled"))
    nodes = [
        conv("input", "w0", 3, c0, 7, "a"),
        conv("a", "w1", c0, c0, 3, "b"),
        conv("b", "w2", c0, c1, 3, "shared", stride),
        middle,
        conv("pooled", "w3", c1, c2, 1, "main"),
        conv("shared", "w4", c1, c2, branch, "branch"),
        conv("branch", "w5", c2, c2, 3, "joined", stride),
        helper.make_node("Add", ["main", "joined"], ["output"]),
    ]
    out = side // stride // stride
    graph = helper.make_graph(
        nodes, "branch",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, side, side])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, c2, out, out])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def _fire_model(path):
    """A Conv stem, then a SqueezeNet fire module: Conv 1x1 squeeze, Conv 1x1
    and Conv 3x3 expands that both read the squeeze, Concat, then a Conv.
    Ops: 0 the stem, 1 the squeeze, 2 and 3 the expands, 4 the Concat, 5 the Conv.
    """
    rng = np.random.default_rng(0)
    inits = []

    def conv(source, name, cin, cout, kernel, output):
        values = rng.standard_normal((cout, cin, kernel, kernel)).astype(np.float32) * 0.3
        inits.append(helper.make_tensor(name, TensorProto.FLOAT, values.shape, values.ravel().tolist()))
        return helper.make_node("Conv", [source, name], [output], kernel_shape=[kernel, kernel],
                                pads=[kernel // 2] * 4)

    nodes = [
        conv("input", "w0", 3, 8, 3, "stem"),
        conv("stem", "w1", 8, 4, 1, "squeeze"),
        conv("squeeze", "w2", 4, 8, 1, "wide"),
        conv("squeeze", "w3", 4, 8, 3, "deep"),
        helper.make_node("Concat", ["wide", "deep"], ["joined"], axis=1),
        conv("joined", "w4", 16, 8, 3, "output"),
    ]
    graph = helper.make_graph(
        nodes, "fire",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 32, 32])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 8, 32, 32])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def _batch_constant_model(path):
    """Relu, an Add of one image to every image of the batch, Tanh."""
    constant = np.random.default_rng(0).standard_normal((1, 4, 16, 16)).astype(np.float32)
    shape = [3, 4, 16, 16]
    return save_onnx(path.parent, "batch_constant",
                     [helper.make_node("Relu", ["input"], ["a"]), helper.make_node("Add", ["a", "k"], ["b"]),
                      helper.make_node("Tanh", ["b"], ["output"])],
                     [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
                     [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)],
                     [numpy_helper.from_array(constant, "k")], filename=path.name)


# A Conv with a 1 x k kernel: (k, width stride, width pad).
_ROW_CONVS = {"conv1x1s2": (1, 2, 0), "conv1x3": (3, 1, 0), "conv1x3p1": (3, 1, 1)}


def _stripe_model(path, middle):
    """A Conv stem to x, then `middle` to b with a Relu of x to c, then b + c.

    Ops: 0 the stem, 1 the middle op, 2 the Relu, 3 the join (a Resize of c
    first when the middle op is a Resize, and a MaxPool of c with the same
    window when it is a 1 x k Conv, so the operands agree).
    """
    rng = np.random.default_rng(0)
    inits = []

    def conv(source, name, cin, cout, kernel, output):
        values = rng.standard_normal((cout, cin, kernel, kernel)).astype(np.float32) * 0.3
        inits.append(helper.make_tensor(name, TensorProto.FLOAT, values.shape, values.ravel().tolist()))
        return helper.make_node("Conv", [source, name], [output], kernel_shape=[kernel, kernel],
                                pads=[kernel // 2] * 4)

    def resize(source, output):
        return helper.make_node("Resize", [source, "", "scales"], [output], mode="nearest",
                                coordinate_transformation_mode="asymmetric", nearest_mode="floor")

    side = width = 32
    nodes = [conv("input", "w0", 3, 8, 3, "x")]
    if middle in _ROW_CONVS:
        kernel, stride, pad = _ROW_CONVS[middle]
        window = {"kernel_shape": [1, kernel], "strides": [1, stride], "pads": [0, pad, 0, pad]}
        width = (32 + 2 * pad - kernel) // stride + 1
        values = rng.standard_normal((8, 8, 1, kernel)).astype(np.float32) * 0.3
        inits.append(helper.make_tensor("w1", TensorProto.FLOAT, values.shape, values.ravel().tolist()))
        nodes += [helper.make_node("Conv", ["x", "w1"], ["b"], **window),
                  helper.make_node("Relu", ["x"], ["c"]),
                  helper.make_node("MaxPool", ["c"], ["narrow"], **window),
                  helper.make_node("Add", ["b", "narrow"], ["output"])]
    elif middle == "resize":
        side = width = 64
        inits.append(helper.make_tensor("scales", TensorProto.FLOAT, [4], [1.0, 1.0, 2.0, 2.0]))
        nodes += [resize("x", "b"), helper.make_node("Relu", ["x"], ["c"]), resize("c", "wide"),
                  helper.make_node("Add", ["b", "wide"], ["output"])]
    else:
        kernel = {"conv3": 3, "conv1": 1}[middle]
        nodes += [conv("x", "w1", 8, 8, kernel, "b"), helper.make_node("Relu", ["x"], ["c"]),
                  helper.make_node("Add", ["b", "c"], ["output"])]
    return save_onnx(path.parent, "stripe", nodes,
                     [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 32, 32])],
                     [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 8, side, width])],
                     inits, ir_version=8, filename=path.name)


def _wide_model(path, kernel):
    """A Conv stem to x of 4 x 256, then a 1 x `kernel` Conv that keeps the
    width to b with a Relu of x to c, then b + c. Ops as in _stripe_model."""
    rng = np.random.default_rng(0)
    inits = []
    for name, shape in (("w0", (16, 3, 3, 3)), ("w1", (16, 16, 1, kernel))):
        values = rng.standard_normal(shape).astype(np.float32) * 0.3
        inits.append(helper.make_tensor(name, TensorProto.FLOAT, values.shape, values.ravel().tolist()))
    nodes = [helper.make_node("Conv", ["input", "w0"], ["x"], kernel_shape=[3, 3], pads=[1] * 4),
             helper.make_node("Conv", ["x", "w1"], ["b"], kernel_shape=[1, kernel],
                              pads=[0, kernel // 2, 0, kernel // 2]),
             helper.make_node("Relu", ["x"], ["c"]),
             helper.make_node("Add", ["b", "c"], ["output"])]
    return save_onnx(path.parent, "wide", nodes,
                     [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 256])],
                     [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 16, 4, 256])],
                     inits, ir_version=8, filename=path.name)


# A 2D window without pads: (kernel height, kernel width).
_PRE_SPATIAL_WINDOWS = {"narrow": (1, 3), "short": (3, 1), "small": (3, 3)}


def _tile_model(path, variant):
    """A Conv stem to x, a stage of ops 1 and 2, then a join.

    "narrow", "short" and "small": a Sigmoid of x to y, a Conv of y without
    pads to z, a MaxPool of y on the same window and z + pooled. "transpose":
    a ConvTranspose of x (2x2, stride 2) to b with a Relu of x to r, a Resize
    of r and b + resized. "transpose_output": a Sigmoid of x to y, a
    ConvTranspose of y to z, a Resize of y and z + resized.
    "transpose_on_band": a ConvTranspose of x to b, a Relu of b to r, a
    Resize of x and r + resized. "wide": x of 4 x 256, a Sigmoid of x to y, a
    3x3 Conv of y to z and z + y. "length": x of length 4096, a Conv1D of x
    (kernel 3) to b with a Relu of x to r, and b + r.
    """
    rng = np.random.default_rng(0)
    inits = []

    def weight(name, shape):
        values = rng.standard_normal(shape).astype(np.float32) * 0.3
        inits.append(helper.make_tensor(name, TensorProto.FLOAT, values.shape, values.ravel().tolist()))

    def resize(source, output):
        return helper.make_node("Resize", [source, "", "scales"], [output], mode="nearest",
                                coordinate_transformation_mode="asymmetric", nearest_mode="floor")

    def transpose(source, output):
        weight("w1", (8, 8, 2, 2))
        return helper.make_node("ConvTranspose", [source, "w1"], [output], kernel_shape=[2, 2],
                                strides=[2, 2])

    if variant == "length":
        weight("w0", (8, 3, 3))
        weight("w1", (8, 8, 3))
        nodes = [helper.make_node("Conv", ["input", "w0"], ["x"], kernel_shape=[3], pads=[1, 1]),
                 helper.make_node("Conv", ["x", "w1"], ["b"], kernel_shape=[3], pads=[1, 1]),
                 helper.make_node("Relu", ["x"], ["r"]), helper.make_node("Add", ["b", "r"], ["output"])]
        return save_onnx(path.parent, variant, nodes,
                         [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4096])],
                         [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 8, 4096])],
                         inits, ir_version=8, filename=path.name)
    channels, height, width = (16, 4, 256) if variant == "wide" else (8, 32, 32)
    weight("w0", (channels, 3, 3, 3))
    nodes = [helper.make_node("Conv", ["input", "w0"], ["x"], kernel_shape=[3, 3], pads=[1] * 4)]
    out_h, out_w = height, width
    if variant in _PRE_SPATIAL_WINDOWS:
        kh, kw = _PRE_SPATIAL_WINDOWS[variant]
        out_h, out_w = height - kh + 1, width - kw + 1
        weight("w1", (8, 8, kh, kw))
        nodes += [helper.make_node("Sigmoid", ["x"], ["y"]),
                  helper.make_node("Conv", ["y", "w1"], ["z"], kernel_shape=[kh, kw], pads=[0] * 4),
                  helper.make_node("MaxPool", ["y"], ["pooled"], kernel_shape=[kh, kw]),
                  helper.make_node("Add", ["z", "pooled"], ["output"])]
    elif variant == "wide":
        weight("w1", (16, 16, 3, 3))
        nodes += [helper.make_node("Sigmoid", ["x"], ["y"]),
                  helper.make_node("Conv", ["y", "w1"], ["z"], kernel_shape=[3, 3], pads=[1] * 4),
                  helper.make_node("Add", ["z", "y"], ["output"])]
    else:
        out_h, out_w = 2 * height, 2 * width
        inits.append(helper.make_tensor("scales", TensorProto.FLOAT, [4], [1.0, 1.0, 2.0, 2.0]))
        if variant == "transpose":
            nodes += [transpose("x", "b"), helper.make_node("Relu", ["x"], ["r"]),
                      resize("r", "resized"), helper.make_node("Add", ["b", "resized"], ["output"])]
        elif variant == "transpose_output":
            nodes += [helper.make_node("Sigmoid", ["x"], ["y"]), transpose("y", "z"),
                      resize("y", "resized"), helper.make_node("Add", ["z", "resized"], ["output"])]
        else:
            nodes += [transpose("x", "b"), helper.make_node("Relu", ["b"], ["r"]),
                      resize("x", "resized"), helper.make_node("Add", ["r", "resized"], ["output"])]
    return save_onnx(path.parent, variant, nodes,
                     [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, height, width])],
                     [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                                    [1, channels, out_h, out_w])],
                     inits, ir_version=8, filename=path.name)


def _extents_model(path, y_shape, add=False):
    """x [1, 1, 8, 4] and y of `y_shape`, both model inputs: a Relu of x to a,
    then a Relu of y or, with `add`, a + y to b."""
    second = (helper.make_node("Add", ["a", "y"], ["b"]) if add
              else helper.make_node("Relu", ["y"], ["b"]))
    return save_onnx(path.parent, "extents", [helper.make_node("Relu", ["x"], ["a"]), second],
                     [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 8, 4]),
                      helper.make_tensor_value_info("y", TensorProto.FLOAT, list(y_shape))],
                     [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 1, 8, 4]),
                      helper.make_tensor_value_info("b", TensorProto.FLOAT,
                                                    [1, 1, 8, 4] if add else list(y_shape))],
                     ir_version=8, filename=path.name)


def _narrow_input_model(path):
    """Model inputs x [1, 8, 32, 32] and y [1, 8, 32, 16]: a Relu of each, to
    a and b, a 1x2 MaxPool of a (stride 1x2), and its sum with b. The loader
    schedules the Relu of y first, then the Relu of x."""
    window = {"kernel_shape": [1, 2], "strides": [1, 2]}
    nodes = [helper.make_node("Relu", ["x"], ["a"]), helper.make_node("Relu", ["y"], ["b"]),
             helper.make_node("MaxPool", ["a"], ["pooled"], **window),
             helper.make_node("Add", ["pooled", "b"], ["output"])]
    return save_onnx(path.parent, "narrow_input", nodes,
                     [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 32, 32]),
                      helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, 32, 16])],
                     [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 8, 32, 16])],
                     ir_version=8, filename=path.name)


def _stripe_stages(path, budget, first=1, chain=False):
    """Ops `first` and `first` + 1 in one stage and every other op in its own
    (by default {0}, {1, 2} and the rest), tiled at `budget`. With `chain`,
    the first two stages stream as one chain where they can. The planner
    never tiles a stage of more than one op, so this is the only way such a
    stage is tiled."""
    ag = load(path)
    spans = [str(i) for i in range(len(ag.ops)) if i != first + 1]
    spans[first] = f"{first}-{first + 1}"
    units = " ".join(spans)
    return lay_out(ag, budget, units.replace(" ", "+", 1) if chain else units)


def _run_against_onnxruntime(path, plan):
    import onnxruntime as ort
    from tigris.runtime import Session

    reference = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(1).standard_normal(reference.get_inputs()[0].shape).astype(np.float32)
    expected = reference.run(None, {"input": x})[0].transpose(0, 2, 3, 1)
    with Session(plan) as session:
        actual = session.run({"input": np.ascontiguousarray(x.transpose(0, 2, 3, 1))})["output"]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5 * np.abs(expected).max())


_RUNNING_BAND_MODELS = {
    "strided": lambda path: _branch_model(path, strided=True),
    "unit_stride": lambda path: _branch_model(path, strided=False),
    "fire": _fire_model,
    "batch_constant": _batch_constant_model,
}

# Partitions whose chains read off the band unless the compiler keeps them out.
_OFF_BAND_CHAINS = [
    ("strided", "0+1+2-7", 120 * 1024),
    ("unit_stride", "0+1+2-5 6-7", 100 * 1024),
    ("fire", "0+1-4+5", 160 * 1024),
    ("batch_constant", "0+1+2", 8 * 1024),
]


class TestRunningBand:
    """Every op of a chained or tiled stage reads the band its executor holds."""

    @pytest.mark.parametrize("strided", [True, False])
    def test_a_branch_off_an_earlier_band_is_refused(self, tmp_path, strided):
        ag = load_model(_branch_model(tmp_path / "branch.onnx", strided=strided))
        stage = Stage(0, [2, 3, 4, 5], ["b"], ["main", "branch"])
        assert not _ops_read_the_running_band(ag, stage)
        assert _ops_read_the_running_band(ag, Stage(0, [2, 3, 4], ["b"], ["shared", "main"]))

    @pytest.mark.parametrize("constant, stripe, tile", [
        ((3, 1, 1), True, True), ((), True, True), ((1, 3, 1, 4), True, False), ((3, 1, 4), True, False),
        ((1, 3, 8, 4), False, False), ((3, 8, 4), False, False), ((8, 1), False, False),
        ((2, 1, 1, 1), False, False), ((4,), False, False)])
    def test_a_constant_reads_alike_all_over_the_band(self, constant, stripe, tile):
        """No executor offsets a constant: a stripe and a chain cut the batch and
        the rows, a 2D tile the columns too, and the kernel repeats the
        constant over the rest, with the channels last."""
        tensors = {name: TensorInfo(name, (2, 3, 8, 4), dtype=1) for name in ("x", "a", "b")}
        tensors["k"] = TensorInfo("k", constant, dtype=1, is_constant=True)
        ag = AnalyzedGraph(ops=[OpNode("relu", "Relu", ["x"], ["a"]), OpNode("add", "Add", ["a", "k"], ["b"])],
                           tensors=tensors, weight_data={"k": np.ones(constant, dtype=np.float32)})
        stage = Stage(0, [0, 1], ["x"], ["b"])
        assert _ops_read_the_running_band(ag, stage) is stripe
        assert _ops_read_the_running_band(ag, stage, carries_operands=False) is stripe
        assert _ops_read_the_running_band(ag, stage, carries_operands=False, columns=True) is tile

    def test_a_one_to_one_convolution_keeps_the_band(self, tmp_path):
        """The 1x1 expand leaves the rows where they are, so the 3x3 expand
        after it still reads the band; the Concat then joins the 1x1 output,
        which holds the 3x3's input rows, with the 3x3 output."""
        ag = load_model(_fire_model(tmp_path / "fire.onnx"))
        assert _ops_read_the_running_band(ag, Stage(0, [1, 2, 3], ["stem"], ["wide", "deep"]))
        assert not _ops_read_the_running_band(ag, Stage(0, [1, 2, 3, 4], ["stem"], ["joined"]))

    def test_a_residual_operand_is_carried(self, chain_with_fanout_path):
        """The Add reads the Relu's output from before the second Conv; the
        executor offsets a binary op's operand to the band's rows."""
        ag = load_model(chain_with_fanout_path)
        stage = Stage(0, list(range(len(ag.ops))), ["input"], ["output"])
        assert ag.ops[-1].op_type == "Add"
        assert _ops_read_the_running_band(ag, stage)

    def test_the_strided_branch_stage_is_not_chained(self, tmp_path):
        planner = Planner(load(_branch_model(tmp_path / "branch.onnx", strided=True)), 120 * 1024)
        assert any(planner.chains(first) for first in planner.ops)
        assert not any(low <= 3 and high >= 5 for first in planner.ops
                       for stages in planner.chains(first) for low, high in stages)

    @pytest.mark.parametrize("model, units, budget", _OFF_BAND_CHAINS)
    def test_the_runtime_refuses_a_chain_off_its_band(self, tmp_path, require_host_library,
                                                       monkeypatch, model, units, budget):
        """A compiler without the check chains these stages. The runtime loader
        refuses that plan rather than run it with wrong output, and loads the
        plan the compiler writes."""
        from tigris.analysis import partition_spatial as spatial
        from tigris.runtime import RuntimeError as HostError, check_plan

        path = _RUNNING_BAND_MODELS[model](tmp_path / "model.onnx")

        def plan():
            return emit_binary_bytes(lay_out(load(path), budget, units))

        assert isinstance(check_plan(plan()), dict)
        monkeypatch.setattr(spatial, "_ops_read_the_running_band", lambda *args, **kwargs: True)
        with pytest.raises(HostError) as refused:
            check_plan(plan())
        assert str(refused.value) == ("the runtime loader refuses the plan: chained stage reads a "
                                      "tensor outside its band; recompile the model with this "
                                      "TiGrIS release")

    def test_a_stripe_offsets_no_operand(self, chain_with_fanout_path):
        """The height stripe carries no operand, so the residual Add that a
        chain admits reads off the stripe's band."""
        ag = load_model(chain_with_fanout_path)
        stage = Stage(0, list(range(len(ag.ops))), ["input"], ["output"])
        assert _ops_read_the_running_band(ag, stage)
        assert not _ops_read_the_running_band(ag, stage, carries_operands=False)

    @pytest.mark.parametrize("middle", ["conv3", "resize", "conv1x1s2", "conv1x3"])
    def test_a_stripe_off_its_band_is_not_tiled(self, tmp_path, middle):
        """The Relu after the spatial op reads x, which the stripe holds at
        the spatial op's input rows and width. Tiled, the plan would run with
        wrong output (Conv 3x3, and the 1 x k Convs that narrow the width) or
        write past the Relu's output (Resize)."""
        ag = _stripe_stages(_stripe_model(tmp_path / "stripe.onnx", middle), 48 * 1024)
        stage = next(s for s in ag.stages if s.op_indices == [1, 2])
        assert not stage.tile_plan.tileable
        assert stage.tile_plan.warnings == [f"Stage {stage.stage_id} reads rows a tile does not hold"]

    def test_a_one_to_one_stripe_runs_as_the_model(self, tmp_path, require_host_library):
        """A 1x1 convolution leaves the rows where they are, so the stripe
        still tiles the stage and the Relu reads the right rows."""
        path = _stripe_model(tmp_path / "stripe.onnx", "conv1")
        ag = _stripe_stages(path, 48 * 1024)
        stage = next(s for s in ag.stages if s.op_indices == [1, 2])
        assert stage.tile_plan.tileable and stage.tile_plan.num_tiles > 1 and stage.chain_len == 0
        plan = tmp_path / "stripe.tgrs"
        plan.write_bytes(emit_binary_bytes(ag))
        _run_against_onnxruntime(path, plan)

    @pytest.mark.parametrize("middle, keeps", [
        ("conv1", True), ("conv1x3p1", True), ("conv1x1s2", False), ("conv1x3", False)])
    def test_a_conv_that_narrows_the_width_moves_the_band(self, tmp_path, middle, keeps):
        """A 1 x k Conv keeps the rows. The chain executor and the stripe
        hand the ops after it its output width, so it keeps the band only
        when its output is as wide as its input."""
        ag = load_model(_stripe_model(tmp_path / "stripe.onnx", middle))
        stage = Stage(0, [1, 2], ["x"], ["b", "c"])
        assert _ops_read_the_running_band(ag, stage) is keeps
        assert _ops_read_the_running_band(ag, stage, carries_operands=False) is keeps

    @pytest.mark.parametrize("middle", ["conv1x1s2", "conv1x3"])
    def test_the_runtime_refuses_a_chain_that_narrows_the_width(
            self, tmp_path, require_host_library, monkeypatch, middle):
        """Without the width rule the compiler chains the stage, and the
        chained plan would run with wrong output. The runtime loader refuses
        it."""
        from tigris.analysis import partition_spatial as spatial
        from tigris.runtime import RuntimeError as HostError, check_plan

        path = _stripe_model(tmp_path / "stripe.onnx", middle)
        ag = _stripe_stages(path, 48 * 1024, chain=True)
        stage = next(s for s in ag.stages if s.op_indices == [1, 2])
        assert stage.chain_len == 0 and not stage.tile_plan.tileable
        monkeypatch.setattr(spatial, "_ops_read_the_running_band", lambda *args, **kwargs: True)
        ag = _stripe_stages(path, 48 * 1024, chain=True)
        stage = next(s for s in ag.stages if s.op_indices == [1, 2])
        assert stage.chain_len >= 2
        with pytest.raises(HostError) as refused:
            check_plan(emit_binary_bytes(ag))
        assert str(refused.value) == ("the runtime loader refuses the plan: chained stage reads a "
                                      "tensor outside its band; recompile the model with this "
                                      "TiGrIS release")

    def test_a_chain_that_keeps_the_width_runs_as_the_model(self, tmp_path, require_host_library):
        """A 1x3 Conv with width pads reads a column halo but keeps the width,
        and the chain holds whole rows, so the Relu of its input stays in the
        chain and reads the right elements."""
        path = _stripe_model(tmp_path / "stripe.onnx", "conv1x3p1")
        ag = _stripe_stages(path, 48 * 1024, chain=True)
        assert next(s for s in ag.stages if s.op_indices == [1, 2]).chain_len >= 2
        plan = tmp_path / "stripe.tgrs"
        plan.write_bytes(emit_binary_bytes(ag))
        _run_against_onnxruntime(path, plan)

    @pytest.mark.parametrize("kernel, eligible", [(1, True), (3, False)])
    def test_an_hw_tile_reads_its_band(self, tmp_path, require_host_library, kernel, eligible):
        """An HW tile holds the spatial op's input with a column halo and
        hands the ops after it the output tile. The Relu reads x, so the stage
        is HW tiled only when the Conv maps columns one to one; tiled behind a
        1x3 Conv, the plan would run with wrong output."""
        path = _wide_model(tmp_path / "wide.onnx", kernel)
        ag = _stripe_stages(path, 40 * 1024)
        stage = next(s for s in ag.stages if s.op_indices == [1, 2])
        assert _stage_2d_eligible(ag, stage, [ag.ops[i] for i in stage.op_indices]) is eligible
        assert (stage.tile_plan.band_kind == TILE_BAND_KIND_HW) is eligible
        if eligible:
            plan = tmp_path / "wide.tgrs"
            plan.write_bytes(emit_binary_bytes(ag))
            _run_against_onnxruntime(path, plan)

    @pytest.mark.parametrize("variant", sorted(_PRE_SPATIAL_WINDOWS))
    def test_a_stripe_bands_its_spatial_ops_output(self, tmp_path, require_host_library, variant):
        """The stage's first output y comes before the Conv and has the
        input's rows and width. The stripe bands the rows of the Conv's
        output, so the plan runs as the model; banded by y, it would write past
        the Conv's band (narrow) or not fit its arena (short, small)."""
        path = _tile_model(tmp_path / "tile.onnx", variant)
        ag = _stripe_stages(path, 48 * 1024)
        stage = next(s for s in ag.stages if s.op_indices == [1, 2])
        assert stage.output_tensors[0] == "y"
        assert stage.tile_plan.band_kind == TILE_BAND_KIND_STRIPE and stage.tile_plan.num_tiles > 1
        assert stage.tile_plan.original_height == 32 - _PRE_SPATIAL_WINDOWS[variant][0] + 1
        plan = tmp_path / "tile.tgrs"
        plan.write_bytes(emit_binary_bytes(ag))
        _run_against_onnxruntime(path, plan)

    @pytest.mark.parametrize("variant, budget, on_band", [
        ("transpose", 64 * 1024, False), ("transpose_output", 48 * 1024, False),
        ("transpose_on_band", 48 * 1024, True)])
    def test_a_convtranspose_tile_reads_its_band(self, tmp_path, require_host_library,
                                                 variant, budget, on_band):
        """A ConvTranspose moves the HW tile's band, so the Relu of its input
        reads off the band, and an output from before it is not at the output
        tile. Tiled, those plans would run with wrong output or not fit their
        arena; a Relu of its output keeps the tile."""
        path = _tile_model(tmp_path / "tile.onnx", variant)
        ag = _stripe_stages(path, budget)
        stage = next(s for s in ag.stages if s.op_indices == [1, 2])
        assert _ops_read_the_running_band(ag, stage, carries_operands=False, columns=True) is on_band
        assert stage.tile_plan.tileable is on_band
        if not on_band:
            assert stage.tile_plan.warnings == [f"Stage {stage.stage_id} reads rows a tile does not hold"]
            return
        assert stage.tile_plan.band_kind == TILE_BAND_KIND_HW
        plan = tmp_path / "tile.tgrs"
        plan.write_bytes(emit_binary_bytes(ag))
        _run_against_onnxruntime(path, plan)

    def test_an_hw_tile_writes_its_outputs_on_its_band(self, tmp_path):
        """An HW tile writes every stage output at the output tile. The
        Sigmoid's output leaves the stage from before the 3x3 Conv, so the
        stage is not HW tiled; tiled, it would run with wrong output."""
        path = _tile_model(tmp_path / "tile.onnx", "wide")
        ag = _stripe_stages(path, 40 * 1024)
        stage = next(s for s in ag.stages if s.op_indices == [1, 2])
        assert stage.output_tensors[0] == "y"
        assert not _stage_2d_eligible(ag, stage, [ag.ops[i] for i in stage.op_indices])
        assert stage.tile_plan.band_kind != TILE_BAND_KIND_HW

    @pytest.mark.parametrize("variant, budget", [
        ("conv3", 48 * 1024), ("resize", 48 * 1024), ("transpose", 64 * 1024),
        ("transpose_output", 48 * 1024), ("wide", 40 * 1024), ("length", 48 * 1024)])
    def test_the_runtime_refuses_a_tile_off_its_band(self, tmp_path, require_host_library,
                                                     monkeypatch, variant, budget):
        """Without the band check the compiler tiles each stage, as a stripe
        (conv3, resize, and length along the length) or an HW tile. The
        runtime loader refuses that plan; run, the Resize stripe would write
        past its arena."""
        from tigris.analysis import partition_spatial as spatial
        from tigris.runtime import RuntimeError as HostError, check_plan

        model = _stripe_model if variant in ("conv3", "resize") else _tile_model
        path = model(tmp_path / "tile.onnx", variant)
        monkeypatch.setattr(spatial, "_ops_read_the_running_band", lambda *args, **kwargs: True)
        ag = _stripe_stages(path, budget)
        assert next(s for s in ag.stages if s.op_indices == [1, 2]).tile_plan.tileable
        with pytest.raises(HostError) as refused:
            check_plan(emit_binary_bytes(ag))
        assert str(refused.value) == ("the runtime loader refuses the plan: tiled stage reads or "
                                      "writes a tensor outside its band; recompile the model with "
                                      "this TiGrIS release")

    @pytest.mark.parametrize("y_shape, add, y_first, stripe, others", [
        ((1, 1, 8, 2), False, False, False, False),
        ((1, 1, 6, 4), False, False, False, False),
        ((1, 1, 8, 4), False, True, True, True),
        ((1, 1, 1, 4), False, False, False, False),
        ((1, 1, 1, 4), True, True, True, False),
    ])
    def test_a_band_reads_stage_inputs_of_its_extents(self, tmp_path, y_shape, add, y_first,
                                                      stripe, others):
        """Each executor hands an op the rows and width of its band input:
        the first stage input, for the height stripe the first that is not
        one row high. A Relu of a narrower, shorter or one-row y is off the
        band; run as a stripe, the narrower one would write past the fast
        arena. The stripe reads a one-row operand of a binary op as a
        broadcast."""
        ag = load_model(_extents_model(tmp_path / "extents.onnx", y_shape, add))
        stage = Stage(0, [0, 1], ["y", "x"] if y_first else ["x", "y"], ["a", "b"])
        assert _ops_read_the_running_band(ag, stage, carries_operands=False) is stripe
        assert _ops_read_the_running_band(ag, stage, carries_operands=False, columns=True) is others
        assert _ops_read_the_running_band(ag, stage) is others

    def test_the_runtime_refuses_a_tile_of_other_extents(self, tmp_path, require_host_library,
                                                        monkeypatch):
        """The stage of the two Relus reads x and the narrower y, so it is not
        tiled. Without the extents rule the compiler tiles it, and the runtime
        loader refuses that plan."""
        from tigris.analysis import partition_spatial as spatial
        from tigris.runtime import RuntimeError as HostError, check_plan

        path = _narrow_input_model(tmp_path / "narrow_input.onnx")
        ag = _stripe_stages(path, 48 * 1024, first=0)
        stage = next(s for s in ag.stages if s.op_indices == [0, 1])
        assert [ag.ops[i].inputs for i in stage.op_indices] == [["y"], ["x"]]
        assert not stage.tile_plan.tileable
        assert stage.tile_plan.warnings == [f"Stage {stage.stage_id} reads rows a tile does not hold"]
        monkeypatch.setattr(spatial, "_ops_read_the_running_band", lambda *args, **kwargs: True)
        ag = _stripe_stages(path, 48 * 1024, first=0)
        assert next(s for s in ag.stages if s.op_indices == [0, 1]).tile_plan.tileable
        with pytest.raises(HostError) as refused:
            check_plan(emit_binary_bytes(ag))
        assert str(refused.value) == ("the runtime loader refuses the plan: tiled stage reads or "
                                      "writes a tensor outside its band; recompile the model with "
                                      "this TiGrIS release")

    @pytest.mark.parametrize("model, units, budget, chained", [
        ("strided", "0+1 2-7", 120 * 1024, [1]),
        ("unit_stride", "0+1 2-5 6-7", 100 * 1024, [1]),
        ("fire", _OFF_BAND_CHAINS[2][1], 160 * 1024, None),
        ("fire", "0+1-3 4+5", 96 * 1024, [1, 2, 3]),
    ])
    def test_the_plan_runs_as_the_model(self, tmp_path, require_host_library,
                                        model, units, budget, chained):
        """Chained, the strided branch stage would stop the run with a tiling
        error, the unit-stride one would read its branch rows one row off,
        and the fire module would join two bands that start on different
        rows. The fire module without its Concat still streams. `chained`
        names the ops of a stage the plan chains."""
        import onnxruntime as ort
        from tigris.runtime import Session

        path = _RUNNING_BAND_MODELS[model](tmp_path / "model.onnx")
        ag = lay_out(load(path), budget, units)
        if chained is not None:
            assert any(s.op_indices == chained and s.chain_len >= 2 for s in ag.stages)
        plan = tmp_path / "model.tgrs"
        plan.write_bytes(emit_binary_bytes(ag))
        x = np.random.default_rng(1).standard_normal((1, 3, 32, 32)).astype(np.float32)
        expected = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(
            None, {"input": x})[0].transpose(0, 2, 3, 1)
        with Session(plan) as session:
            actual = session.run({"input": np.ascontiguousarray(x.transpose(0, 2, 3, 1))})["output"]
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5 * np.abs(expected).max())


def _strided_stem_model(tmp_path):
    """Three stride-2 convolutions down to 16x16, then three wide layers."""
    rng = np.random.default_rng(0)
    layers = [(3, 8, 3, 2), (8, 16, 3, 2), (16, 32, 3, 2), (32, 128, 1, 1), (128, 128, 3, 1), (128, 16, 1, 1)]
    nodes, inits, previous = [], [], "input"
    for index, (cin, cout, kernel, stride) in enumerate(layers):
        inits.append(helper.make_tensor(
            f"w{index}", TensorProto.FLOAT, [cout, cin, kernel, kernel],
            rng.standard_normal((cout, cin, kernel, kernel)).astype(np.float32).ravel().tolist()))
        out = "output" if index == len(layers) - 1 else f"t{index}"
        nodes.append(helper.make_node(
            "Conv", [previous, f"w{index}"], [out], kernel_shape=[kernel, kernel],
            strides=[stride, stride], pads=[kernel // 2] * 4))
        previous = out
    return save_onnx(tmp_path, "stem", nodes,
                     [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 128, 128])],
                     [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 16, 16, 16])],
                     inits)


def test_chain_geometry_takes_the_kernel_from_the_weight(tmp_path):
    """A convolution without kernel_shape keeps its 5x5 window in the chain model."""
    rng = np.random.default_rng(0)
    w1 = helper.make_tensor("w1", TensorProto.FLOAT, [16, 8, 1, 1],
                            rng.standard_normal((16, 8, 1, 1)).astype(np.float32).ravel().tolist())
    w2 = helper.make_tensor("w2", TensorProto.FLOAT, [16, 1, 5, 5],
                            rng.standard_normal((16, 1, 5, 5)).astype(np.float32).ravel().tolist())
    path = save_onnx(tmp_path, "k5",
                     [helper.make_node("Conv", ["input", "w1"], ["a"]),
                      helper.make_node("Conv", ["a", "w2"], ["output"], group=16, strides=[2, 2],
                                       pads=[1, 1, 2, 2])],
                     [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 8, 32, 32])],
                     [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 16, 16, 16])],
                     [w1, w2])
    ag = load_model(path)
    ag.stages = [Stage(stage_id=0, op_indices=[0], input_tensors=["input"], output_tensors=["a"]),
                 Stage(stage_id=1, op_indices=[1], input_tensors=["a"], output_tensors=["output"])]

    weight_shapes = _ag_weight_shapes(ag)
    assert _get_stage_spatial_params(ag, ag.stages[1], weight_shapes) == (5, 2)
    heights = _back_propagate_tile_heights(
        [_get_stage_spatial_params(ag, s, weight_shapes) for s in ag.stages], 1)
    assert heights == [(5, 5), (5, 1)]
    # Five input rows of 8 channels, five rows of the 16-channel 1x1 output,
    # one output row of the depthwise, each 32-byte aligned.
    assert _chain_fast_bytes(ag, ag.stages, heights, weight_shapes) == (
        5 * 32 * 8 * 4 + 5 * 32 * 16 * 4 + 16 * 16 * 4)


def test_chain_bands_hold_every_row_after_a_kernel_shorter_than_its_stride(tmp_path):
    """A band of r rows feeds (r - kernel) // stride + 1 rows of a 1x1 stride-2 Conv."""
    rng = np.random.default_rng(0)
    layers = [("input", "a", 3, 1), ("a", "b", 1, 2), ("b", "c", 3, 1), ("c", "output", 3, 1)]
    nodes, inits = [], []
    for index, (source, out, kernel, stride) in enumerate(layers):
        inits.append(helper.make_tensor(
            f"w{index}", TensorProto.FLOAT, [4, 4, kernel, kernel],
            rng.standard_normal((4, 4, kernel, kernel)).astype(np.float32).ravel().tolist()))
        nodes.append(helper.make_node("Conv", [source, f"w{index}"], [out], kernel_shape=[kernel, kernel],
                                      strides=[stride, stride], pads=[kernel // 2] * 4))
    path = save_onnx(tmp_path, "strided_pointwise", nodes,
                     [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4, 32, 32])],
                     [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 16, 16])],
                     inits)
    ag = load_model(path)
    ag.stages = [Stage(stage_id=0, op_indices=[0], input_tensors=["input"], output_tensors=["a"]),
                 Stage(stage_id=1, op_indices=[1, 2, 3], input_tensors=["a"], output_tensors=["output"])]

    weight_shapes = _ag_weight_shapes(ag)
    heights = _back_propagate_tile_heights(
        [_get_stage_spatial_params(ag, s, weight_shapes) for s in ag.stages], 1)
    assert heights == [(11, 9), (9, 1)]
    # Rows per band: 11 input and 9 of "a" at width 32, then 5, 3 and 1 at width 16.
    assert _chain_fast_bytes(ag, ag.stages, heights, weight_shapes) == (
        (11 + 9) * 32 * 4 * 4 + (5 + 3 + 1) * 16 * 4 * 4)


class TestSplitChains:
    """A run too big to stream whole still streams as consecutive chains."""

    budget = 56 * 1024

    def test_the_whole_run_does_not_fit(self, tmp_path):
        planner = Planner(load(_strided_stem_model(tmp_path)), self.budget)
        whole = planner._chains(0, planner.ops[-1])[-1]
        assert len(whole) == len(planner.ops)
        assert planner.tiles(whole).largest(self.budget) == 0

    def test_the_run_streams_as_fitting_pieces(self, tmp_path):
        path = _strided_stem_model(tmp_path)
        ag, planner = plan_model(path, (self.budget,)), Planner(load(path), self.budget)
        heads = [s for s in ag.stages if s.chain_len >= 2 and s.chain_id == s.stage_id]
        assert len(heads) >= 2
        covered = []
        for head in heads:
            piece = list(range(head.stage_id, head.stage_id + head.chain_len))
            assert all(ag.stages[i].chain_id == head.stage_id for i in piece)
            spans = tuple((ag.stages[i].op_indices[0], ag.stages[i].op_indices[-1]) for i in piece)
            assert head.chain_tile_h == planner.tiles(spans).largest(self.budget) > 0
            covered += piece
        assert covered == sorted(set(covered))

    def test_the_stem_intermediates_stay_in_fast_memory(self, tmp_path):
        ag = plan_model(_strided_stem_model(tmp_path), (self.budget,))
        first = ag.stages[0]
        assert first.chain_len >= 2
        streamed = [ag.stages[i].output_tensors[0] for i in range(first.chain_len - 1)]
        assert "t0" in streamed


def test_a_layer_with_large_weights_runs_less_often_when_its_weights_cost_time(tmp_path, monkeypatch):
    """The 3x3 layer from 128 to 128 channels holds 576 KiB, 4.5 times its output."""
    def runs_of_the_wide_layer():
        ag = plan_model(_strided_stem_model(tmp_path), (64 * 1024,))
        stage = next(s for s in ag.stages if 4 in s.op_indices)
        if stage.chain_len < 2:
            return stage.tile_plan.num_tiles
        last = ag.stages[stage.chain_id + stage.chain_len - 1].output_tensors[0]
        return -(-ag.tensors[last].shape[2] // ag.stages[stage.chain_id].chain_tile_h)

    with_cost = runs_of_the_wide_layer()
    monkeypatch.setattr("tigris.analysis.planner._WEIGHT", 0)
    assert with_cost < runs_of_the_wide_layer()


def test_padded_chain_fits_two_rows_without_unused_output_rows(tmp_path):
    shape = [1, 4, 64, 64]
    weights = np.full((4, 4, 3, 3), 0.01, dtype=np.float32)
    nodes, initializers = [], []
    source = "input"
    for index in range(4):
        name = f"w{index}"
        output = "output" if index == 3 else f"t{index}"
        initializers.append(helper.make_tensor(
            name, TensorProto.FLOAT, weights.shape, weights.ravel().tolist()))
        nodes.append(helper.make_node(
            "Conv", [source, name], [output], kernel_shape=[3, 3], pads=[1] * 4))
        source = output
    path = save_onnx(tmp_path, "padded_chain", nodes,
                     [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
                     [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)],
                     initializers, filename="chain.onnx")
    planner = Planner(load(path), 32768)
    chain = next(stages for stages in planner.chains(0) if stages[-1][1] == 3)
    assert len(chain) == 4 and planner.tiles(chain).largest(32768) == 2


# Chain detection tests


class TestDetectChains:
    def test_linear_chain_detected(self, three_conv_chain_path):
        """Three consecutive Conv+Relu stages should form a single chain."""
        ag = plan_model(three_conv_chain_path, (32000,))

        # Should have multiple stages (tight budget forces partitioning)
        assert len(ag.stages) >= 2

        # Find stages with chain_len > 0
        chained = [s for s in ag.stages if s.chain_len >= 2]
        assert len(chained) >= 2, f"Expected chain stages, got: {[(s.stage_id, s.chain_id, s.chain_len) for s in ag.stages]}"

        # All chained stages should share the same chain_id
        chain_ids = set(s.chain_id for s in chained)
        assert len(chain_ids) == 1

    def test_fanout_breaks_chain(self, chain_with_fanout_path):
        """A reader outside the chain keeps the chain from reaching it.

        The Add takes the Relu's output as well as the convolution's, and a
        chain only streams what it also consumes. Here the convolution between
        the two changes the rows, so the Add cannot join and read the carried
        tensor; the chain has to stop before the Relu's output leaves it.
        """
        ag = plan_model(chain_with_fanout_path, (32000,))

        readers: dict[str, set[int]] = {}
        for index, stage in enumerate(ag.stages):
            for name in stage.input_tensors:
                readers.setdefault(name, set()).add(index)

        for s in ag.stages:
            if s.chain_len < 2:
                continue
            inside = set(range(s.chain_id, s.chain_id + s.chain_len))
            for index in sorted(inside)[:-1]:
                for name in ag.stages[index].output_tensors:
                    assert readers.get(name, set()) <= inside, (
                        f"{name} is streamed but read outside the chain")

# Tile height solver tests


class TestChainTileSolver:
    @pytest.mark.parametrize("params, out_h, expected", [
        # Pointwise: tile heights are identical throughout.
        ([(1, 1), (1, 1), (1, 1)], 4, [(4, 4), (4, 4), (4, 4)]),
        # Conv3x3(s=1): each stage adds 2 rows of halo.
        ([(3, 1), (3, 1)], 4, [(8, 6), (6, 4)]),
        # Conv3x3(s=2): out_h rows need stride*out_h + kernel-stride input rows.
        ([(3, 2)], 3, [(7, 3)]),
        # Pool2x2(s=2) uses the same spatial range algebra as convolution.
        ([(2, 2)], 3, [(6, 3)]),
    ], ids=["pointwise", "conv3x3-stride1", "conv3x3-stride2", "pool2x2-stride2"])
    def test_back_propagate(self, params, out_h, expected):
        assert list(_back_propagate_tile_heights(params, out_h)) == expected


# Plan format round-trip


class TestChainPlanFormat:
    def test_chain_fields_roundtrip(self, three_conv_chain_path):
        """Chain fields survive binary write -> read, and chaining leaves the
        ops and tensors of the loose-budget pipeline unchanged."""
        ag = plan_model(three_conv_chain_path, (32000,))
        assert any(s.chain_len >= 2 for s in ag.stages)

        plan = read_binary_plan(emit_binary_bytes(ag))
        for i, stage in enumerate(plan["stages"]):
            ir_stage = ag.stages[i]
            assert stage["chain_id"] == (ir_stage.chain_id & 0xFFFF)
            assert stage["chain_len"] == (ir_stage.chain_len & 0xFFFF)
            assert stage["chain_tile_h"] == (ir_stage.chain_tile_h & 0xFFFF)

        # A chain head sits at stage index == chain_id.
        heads = [(i, s) for i, s in enumerate(plan["stages"])
                 if s["chain_len"] >= 2 and s["chain_id"] == i]
        assert len(heads) >= 1, "Expected at least one chain head in read-back plan"
        for idx, head in heads:
            assert head["chain_tile_h"] > 0, "Chain head should have tile_h > 0"
            chain_id = head["chain_id"]
            chain_len = head["chain_len"]
            for i in range(chain_id, chain_id + chain_len):
                s = plan["stages"][i]
                assert s["chain_id"] == chain_id
                assert s["chain_len"] == chain_len

        ag_loose = plan_model(three_conv_chain_path, (10 * 1024 * 1024,))
        assert len(ag.ops) == len(ag_loose.ops)
        for a, b in zip(ag.ops, ag_loose.ops):
            assert a.op_type == b.op_type
            assert a.inputs == b.inputs
            assert a.outputs == b.outputs
        assert set(ag.tensors.keys()) == set(ag_loose.tensors.keys())

    def test_standalone_stages_have_no_chain(self, three_conv_chain_path):
        """Stages not in a chain should have chain_id=0xFFFF, chain_len=0."""
        ag = plan_model(three_conv_chain_path, (10 * 1024 * 1024,))

        data = emit_binary_bytes(ag)
        plan = read_binary_plan(data)

        assert not any(s.line_buffered for s in ag.stages)
        for stage in plan["stages"]:
            assert stage["chain_id"] == 0xFFFF
            assert stage["chain_len"] == 0
            assert stage["flags"] == 0

    def test_chain_clears_individual_tile_plans(self, three_conv_chain_path):
        """Stages in a chain should not have individual tile plans."""
        ag = plan_model(three_conv_chain_path, (32000,))

        chained = [s for s in ag.stages if s.chain_len >= 2]
        for s in chained:
            assert s.tile_plan is None, f"Chain stage {s.stage_id} should not have individual tile_plan"


# Chain execution E2E tests


class TestChainExecution:
    def test_chain_tile_h_fits_budget(self, three_conv_chain_path):
        """Solved chain_tile_h should produce tile buffers within budget."""
        ag = plan_model(three_conv_chain_path, (32000,))

        for s in ag.stages:
            if s.chain_len >= 2 and s.chain_id == s.stage_id:
                # This is a chain head - verify the tile buffer fits
                chain_indices = list(range(s.chain_id, s.chain_id + s.chain_len))
                chain_stages = [ag.stages[i] for i in chain_indices]
                assert s.chain_tile_h > 0
                weight_shapes = _ag_weight_shapes(ag)
                chain_params = [_get_stage_spatial_params(ag, cs, weight_shapes)
                                for cs in chain_stages]
                heights = _back_propagate_tile_heights(chain_params, s.chain_tile_h)
                needed = _chain_fast_bytes(ag, chain_stages, heights, weight_shapes)
                assert needed <= ag.mem_budget, (
                    f"Chain tile buffer {needed} exceeds budget {ag.mem_budget}"
                )


def _mbconv(tmp_path):
    """Expand 160 -> 960 channels, a 5x5 depthwise, project back, on 14x14."""
    rng = np.random.default_rng(0)

    def weight(name, shape):
        return helper.make_tensor(name, TensorProto.FLOAT, shape,
                                  rng.standard_normal(int(np.prod(shape))).astype(np.float32).tolist())

    nodes = [helper.make_node("Conv", ["input", "we"], ["t0"], kernel_shape=[1, 1]),
             helper.make_node("Relu", ["t0"], ["t1"]),
             helper.make_node("Conv", ["t1", "wd"], ["t2"], kernel_shape=[5, 5], pads=[2] * 4, group=960),
             helper.make_node("Relu", ["t2"], ["t3"]),
             helper.make_node("Conv", ["t3", "wp"], ["output"], kernel_shape=[1, 1])]
    io = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 160, 14, 14]) for n in ("input", "output")]
    return save_onnx(tmp_path, "mbconv", nodes, io[:1], io[1:],
                     [weight("we", [960, 160, 1, 1]), weight("wd", [960, 1, 5, 5]),
                      weight("wp", [160, 960, 1, 1])], opset=17, ir_version=8)


def test_a_run_too_wide_to_chain_is_recorded(tmp_path):
    """At 256K no two of the three stages fit as a chain: the two 960-channel
    tensors between them go through slow memory, and a chain of two needs
    323.75 KiB."""
    path = _mbconv(tmp_path)
    ag = plan_model(str(path), (256 * 1024,))
    assert all(s.chain_id == 0xFFFF for s in ag.stages)
    assert [(r.stages, r.slow_bytes, r.smallest_chain_bytes) for r in ag.unchained] == [
        ([0, 1, 2], 2 * 960 * 14 * 14 * 4, 331520)]
    assert plan_model(str(path), (368 * 1024,)).unchained == []


def test_analyze_reports_each_graphs_unchained_runs(tmp_path):
    import json

    import click
    from click.testing import CliRunner

    from tigris.cli import cli
    from tigris.cli.analyze import unchained_row

    path = str(_mbconv(tmp_path))
    report = json.loads(CliRunner().invoke(cli, ["analyze", path, "-m", "256K+8M", "--json"]).output)
    assert report["unchained"] == [{"subgraph": 0, "stages": [0, 1, 2], "slow_bytes": 1505280,
                                    "smallest_chain_bytes": 331520}]
    runs = plan_model(path, (256 * 1024,)).unchained
    assert [click.unstyle(cell) for cell in unchained_row(runs, 0, False)] == [
        "unchained", "1.44 MiB",
        "between 3 stages in 1 run, through slow memory: a chain of two needs 323.75 KiB"]
    # A compressed plan's chain also holds decompressed weights, which the figure leaves out.
    assert [click.unstyle(cell) for cell in unchained_row(runs, 2, True)] == [
        "unchained in subgraph 2", "1.44 MiB", "between 3 stages in 1 run, through slow memory"]


def _uneven_model(tmp_path, nodes, inputs, outputs, weights):
    rng = np.random.default_rng(11)
    inputs, outputs = ([helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
                        for name, shape in values] for values in (inputs, outputs))
    return save_onnx(tmp_path, "uneven", nodes, inputs, outputs,
                     [numpy_helper.from_array(rng.standard_normal(shape).astype(np.float32), name)
                      for name, shape in weights])


def test_a_chain_member_reads_inputs_of_one_height(tmp_path, require_host_library):
    """The second operand joins behind a window that cuts rows, so it is shorter than the first
    input and no tile loads the same rows of both."""
    from tigris.runtime import Session

    path = _uneven_model(tmp_path, [
        helper.make_node("Conv", ["x", "w1"], ["a"], kernel_shape=[3, 3]),
        helper.make_node("Add", ["a", "x_short"], ["b"]),
        helper.make_node("Conv", ["b", "w2"], ["y"], kernel_shape=[3, 3])],
        [("x", [1, 1, 19, 13]), ("x_short", [1, 9, 17, 11])], [("y", [1, 2, 15, 9])],
        [("w1", (9, 1, 3, 3)), ("w2", (2, 9, 3, 3))])
    ran = 0
    for fast in range(1024, 12289, 1024):
        graph = plan_model(path, (str(fast), "1M"))
        for stage in graph.stages:
            if stage.chain_len >= 2:
                assert len({graph.tensors[name].shape[2] for name in stage.input_tensors}) == 1
        if not plan_gate(graph).passes:
            continue
        plan = tmp_path / "model.tgrs"
        plan.write_bytes(emit_binary_bytes(graph))
        with Session(plan) as session:
            session.run({item["name"]: np.ones(item["shape"], np.float32) for item in session.inputs})
        ran += 1
    assert ran


def test_a_chain_covers_the_rows_of_its_last_operator(tmp_path, require_host_library):
    """The last stage also stores the output ahead of an unpadded window, which has more rows."""
    from tigris.runtime import Session

    path = _uneven_model(tmp_path, [
        helper.make_node("Relu", ["x"], ["a"]),
        helper.make_node("Conv", ["a", "w1"], ["b"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Conv", ["b", "w2"], ["y"], kernel_shape=[3, 3])],
        [("x", [1, 3, 39, 7])], [("b", [1, 8, 39, 7]), ("y", [1, 9, 37, 5])],
        [("w1", (8, 3, 3, 3)), ("w2", (9, 8, 3, 3))])
    outputs = set()
    for fast, units in ((1 << 20, "0-2"), (8192, "0+1-2"), (10240, "0+1-2"), (12288, "0+1-2")):
        graph = lay_out(load(path), fast, units)
        assert plan_gate(graph).passes
        assert graph.stages[0].chain_len == (2 if "+" in units else 0)
        plan = tmp_path / "model.tgrs"
        plan.write_bytes(emit_binary_bytes(graph))
        with Session(plan) as session:
            x = np.random.default_rng(3).standard_normal((1, 39, 7, 3)).astype(np.float32)
            outputs.add(b"".join(value.tobytes() for value in session.run({"x": x}).values()))
    assert len(outputs) == 1


def _leaky_chain(tmp_path, residual=False, kept=False):
    """Conv, LeakyRelu, Conv, one operator a stage; `residual` reads the first Conv
    again, `kept` makes it a model output."""
    nodes = [helper.make_node("Conv", ["input", "w0"], ["a"], pads=[1] * 4),
             helper.make_node("LeakyRelu", ["a"], ["b"], alpha=0.1),
             helper.make_node("Add", ["a", "b"], ["c"]) if residual else
             helper.make_node("Conv", ["b", "w1"], ["c"], pads=[1] * 4)]
    weights = [helper.make_tensor(name, TensorProto.FLOAT, [4, 4, 3, 3], np.ones(144, np.float32))
               for name in ("w0", "w1")]
    shape = [1, 4, 32, 32]
    path = save_onnx(tmp_path, "leaky", nodes,
                     [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
                     [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
                      for name in (("c", "a") if kept else ("c",))], weights[:1 if residual else 2])
    ag = load_model(path)
    ag.stages = [Stage(stage_id=0, op_indices=[0], input_tensors=["input"], output_tensors=["a"]),
                 Stage(stage_id=1, op_indices=[1, 2], input_tensors=["a"],
                       output_tensors=["c", "a"] if kept else ["c"])]
    return ag


@pytest.mark.parametrize("options, bands", [({}, 1), ({"residual": True}, 2), ({"kept": True}, 2)])
def test_a_leaky_relu_shares_the_band_only_it_reads(tmp_path, options, bands):
    ag = _leaky_chain(tmp_path, **options)
    weight_shapes = _ag_weight_shapes(ag)
    heights = _back_propagate_tile_heights(
        [_get_stage_spatial_params(ag, s, weight_shapes) for s in ag.stages], 1)
    row = 32 * 4 * 4
    middle = heights[1][0]
    assert _chain_fast_bytes(ag, ag.stages, heights, weight_shapes) == (
        heights[0][0] + bands * middle + 1) * row


@pytest.mark.parametrize("strided", [False, True])
def test_no_tile_height_costs_less_than_the_bound_a_chain_is_judged_by(tmp_path, strided):
    """The planner works out a chain's cost only where the bound can still win."""
    planner = Planner(load(_branch_model(tmp_path / "branch.onnx", strided=strided)), 120 * 1024)
    chains = [stages for first in planner.ops for stages in planner.chains(first)]
    assert chains
    for stages in chains:
        height = planner.tiles(stages).output_height
        for rows in range(1, height + 1):
            again = max(planner.call[stages[-1][-1]], _CALL)
            bound = planner.chain_cost(stages, height) + (-(-height // rows) - 1) * again
            assert planner.chain_cost(stages, rows) >= bound
