"""Slow-tier (PSRAM) budget must model concurrent residency, not just the
coarse per-stage input+output max. A tensor that crosses several stage
boundaries (a long-lived skip) stays resident in slow memory for every
step in between, and can coexist with a middle stage's own boundary
tensors in a way no single stage's own input+output sum captures.
"""

import json

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from pathlib import Path

from test_overwrite_inputs import _convs, _skip
from tigris.analysis.plan_graph import graph_from_plan, slow_arena_required
from tigris.analysis.validation import io_in_fast, row_band_aliases, slow_pool_usage
from tigris.emitters.binary.reader import read_binary_plan
from tigris.emitters.binary.writer import emit_binary_bytes
from tigris import SCHEMA_VERSION_TILE_AXIS, TILE_AXIS_HEIGHT_OR_LENGTH
from tigris.graph.ir import (
    AnalyzedGraph,
    MemoryBudget,
    OpNode,
    Stage,
    StatePort,
    TensorInfo,
    TilePlan,
)
from tigris.pipeline import plan_model

from conftest import save_onnx


def _aligned(size: int) -> int:
    """The size the runtime's slow allocator takes for a tensor."""
    return (size + 31) & ~31


def build_long_lived_skip_graph() -> AnalyzedGraph:
    """Four single-op stages. "skip" is born at stage 0's output and only
    consumed by stage 3, so it stays slow-resident through stage 1 and
    stage 2. Each stage has exactly one op, so op step index == stage
    op_indices == lifetime step index.

    Tensor sizes (bytes; INT8 dtype so num_elements == size_bytes):
      input=64, skip=1000 (the long-lived skip), mid1=2000, mid2=64,
      output=64.

    Old coarse per-stage peak (that stage's own input_tensors +
    output_tensors sizes, summed independently per stage):
      stage0: input(64) + skip(1000)             = 1064
      stage1: input(64) + mid1(2000)              = 2064
      stage2: mid1(2000) + mid2(64)                = 2064
      stage3: (mid2(64) + skip(1000)) + output(64) = 1128
      old coarse peak = max(...) = 2064

    Concurrent peak (closed-closed birth_step <= t <= death_step, matching
    _StageCost / stage.peak_bytes in planner.py;
    lifetimes: input birth=-1 death=1, skip birth=0 death=3, mid1 birth=1
    death=2, mid2 birth=2 death=3, output birth=3 death=4):
      t=0 (stage0): input(64) alive; skip born this step, already live
                    -> 64 + 1000 = 1064
      t=1 (stage1): input(64, dies here) + skip(1000, alive)
                    + mid1(2000, born this step, already live)
                    -> 64 + 1000 + 2000 = 3064
      t=2 (stage2): skip(1000, still alive) + mid1(2000, dies here)
                    + mid2(64, born this step, already live)
                    -> 1000 + 2000 + 64 = 3064
      t=3 (stage3): skip(1000, dies here) + mid2(64, dies here)
                    + output(64, born this step, already live)
                    -> 1000 + 64 + 64 = 1128
      concurrent peak = max(1064, 3064, 3064, 1128) = 3064

    3064 > 2064: at stage 1's own op step, "skip" (produced by stage 0,
    not yet consumed by stage 3) is concurrently resident alongside both
    of stage 1's own boundary tensors ("input" and "mid1"), and the
    coarse per-stage method never sums a boundary tensor from one stage
    against a different stage's own boundary tensors.
    """
    op0 = OpNode(name="tap", op_type="Conv", inputs=["input"], outputs=["skip"], step=0)
    op1 = OpNode(name="branch", op_type="Conv", inputs=["input"], outputs=["mid1"], step=1)
    op2 = OpNode(name="mid_conv", op_type="Conv", inputs=["mid1"], outputs=["mid2"], step=2)
    op3 = OpNode(name="merge", op_type="Add", inputs=["mid2", "skip"], outputs=["output"], step=3)

    stage0 = Stage(
        stage_id=0, op_indices=[0],
        input_tensors=["input"], output_tensors=["skip"],
        peak_bytes=100_000,
    )
    stage1 = Stage(
        stage_id=1, op_indices=[1],
        input_tensors=["input"], output_tensors=["mid1"],
        peak_bytes=100_000,
    )
    stage2 = Stage(
        stage_id=2, op_indices=[2],
        input_tensors=["mid1"], output_tensors=["mid2"],
        peak_bytes=100_000,
    )
    stage3 = Stage(
        stage_id=3, op_indices=[3],
        input_tensors=["mid2", "skip"], output_tensors=["output"],
        peak_bytes=100_000,
    )

    return AnalyzedGraph(
        ops=[op0, op1, op2, op3],
        stages=[stage0, stage1, stage2, stage3],
        model_inputs=["input"],
        model_outputs=["output"],
        tensors={
            "input": TensorInfo("input", (1, 64), TensorProto.INT8),
            "skip": TensorInfo("skip", (1, 1000), TensorProto.INT8),
            "mid1": TensorInfo("mid1", (1, 2000), TensorProto.INT8),
            "mid2": TensorInfo("mid2", (1, 64), TensorProto.INT8),
            "output": TensorInfo("output", (1, 64), TensorProto.INT8),
        },
        budget=MemoryBudget(fast=64),
    )


def test_slow_pool_counts_long_lived_skip_concurrently():
    # skip, mid1 and a 64-byte stage tensor are resident together; each is
    # counted at the 32-byte-aligned size the runtime allocates.
    expected_concurrent_peak = _aligned(1000) + _aligned(2000) + _aligned(64)  # 3104
    old_coarse_peak = _aligned(2000) + _aligned(64)
    assert expected_concurrent_peak > old_coarse_peak

    ag = build_long_lived_skip_graph()
    ag.budget = MemoryBudget(fast=ag.budget.fast, slow=expected_concurrent_peak)
    usage = slow_pool_usage(ag)
    assert usage.slow_peak_bytes == expected_concurrent_peak
    assert usage.overflow_stage_ids == ()

    ag.budget = MemoryBudget(fast=ag.budget.fast, slow=expected_concurrent_peak - 1)
    usage_tight = slow_pool_usage(ag)
    assert usage_tight.overflow_stage_ids != ()


def build_multi_op_tiled_stage_graph() -> AnalyzedGraph:
    """One tiled stage of two ops: Conv(in)->c, Sigmoid(c)->out. Both ``in``
    and ``out`` are stage-boundary tensors (equal size); ``c`` is intra-stage
    (produced and consumed inside the stage), so it is not slow-resident.

    The stage is tiled: peak_bytes 100_000 exceeds the fast pool (64). PSRAM is
    freed at STAGE granularity, but under the OLD per-op-step sampling ``in``
    dies at the Conv step (step 0) and ``out`` is born only at the Sigmoid step
    (step 1), so no single sampled step counts both and the stage reports
    max(in, out). Interval-overlap over the stage op-step interval [0, 1]
    counts both, reporting in + out.

    Sizes (INT8, so num_elements == size_bytes): in=1000, out=1000.
    """
    conv = OpNode(name="conv", op_type="Conv", inputs=["in"], outputs=["c"], step=0)
    sig = OpNode(name="sig", op_type="Sigmoid", inputs=["c"], outputs=["out"], step=1)
    stage = Stage(
        stage_id=0, op_indices=[0, 1],
        input_tensors=["in"], output_tensors=["out"],
        peak_bytes=100_000,
        # The stage really is tiled, so the intermediate never needs a slow
        # buffer of its own: it lives a tile at a time in the fast pool.
        tile_plan=TilePlan(
            tileable=True, axis=TILE_AXIS_HEIGHT_OR_LENGTH,
            tile_height=1, num_tiles=1000, original_height=1000,
        ),
    )
    return AnalyzedGraph(
        ops=[conv, sig],
        stages=[stage],
        model_inputs=["in"],
        model_outputs=["out"],
        tensors={
            "in": TensorInfo("in", (1, 1000), TensorProto.INT8),
            "c": TensorInfo("c", (1, 1000), TensorProto.INT8),
            "out": TensorInfo("out", (1, 1000), TensorProto.INT8),
        },
        budget=MemoryBudget(fast=64),
    )


def test_slow_pool_counts_multi_op_stage_boundaries_concurrently():
    in_bytes = _aligned(1000)
    out_bytes = _aligned(1000)
    concurrent = in_bytes + out_bytes           # 2048, interval-overlap
    per_op_step = max(in_bytes, out_bytes)       # 1024, the old under-count
    assert concurrent > per_op_step

    ag = build_multi_op_tiled_stage_graph()
    ag.budget = MemoryBudget(fast=ag.budget.fast, slow=concurrent)
    usage = slow_pool_usage(ag)
    assert usage.slow_peak_bytes == concurrent
    assert usage.overflow_stage_ids == ()

    # A slow budget just below in+out must be rejected. The old per-op-step
    # model reports only max(in, out) and would have wrongly accepted it,
    # letting a plan that overflows PSRAM through the fail-closed check.
    ag.budget = MemoryBudget(fast=ag.budget.fast, slow=concurrent - 1)
    assert slow_pool_usage(ag).overflow_stage_ids != ()

    # Just above in+out fits.
    ag.budget = MemoryBudget(fast=ag.budget.fast, slow=concurrent + 1)
    assert slow_pool_usage(ag).overflow_stage_ids == ()


def _attention_model(path):
    """Scores, a Softmax over them, and a second product that reads the result.

    The scores die the moment the Softmax has read them, and both tensors
    present the same rows, which is what lets one buffer carry the pair.
    """
    heads, tokens, width = 4, 64, 16
    shape = [1, heads, tokens, width]
    save_onnx(path.parent, "attention",
              [helper.make_node("Transpose", ["input"], ["keys"], perm=[0, 1, 3, 2]),
               helper.make_node("MatMul", ["input", "keys"], ["scores"]),
               helper.make_node("Softmax", ["scores"], ["probs"], axis=-1),
               helper.make_node("MatMul", ["probs", "input"], ["output"])],
              [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
              [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)], ir_version=8,
              check=True, filename=path.name)
    return np.zeros(shape, dtype=np.float32)


def test_a_banded_stage_shares_one_buffer_with_its_input(tmp_path):
    path = tmp_path / "attention.onnx"
    _attention_model(path)
    ag = plan_model(str(path), ("32K", "2M"))

    aliases = row_band_aliases(ag, ag.budget.fast + ag.budget.fast_reserve)
    assert aliases == {"probs": "scores"}
    # 64x64 float scores are 16 KiB per head over four heads: 64 KiB shared,
    # 128 KiB apart, beside the 32 KiB the queries occupy either way.
    assert slow_pool_usage(ag).slow_peak_bytes == 98304


def _value(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def _banded_softmax_graph(prefix, keep_scores):
    """x @ w1 gives 512x128 float scores that a row-banded Softmax reads last;
    its result feeds a second product added to a second input."""
    rng = np.random.default_rng(7)
    weights = [numpy_helper.from_array((rng.standard_normal(shape) * 0.1).astype(np.float32),
                                       prefix + name)
               for name, shape in (("w1", (16, 128)), ("w2", (128, 64)))]
    nodes = [helper.make_node("MatMul", [prefix + "x", prefix + "w1"], [prefix + "h"]),
             helper.make_node("Softmax", [prefix + "h"], [prefix + "p"], axis=-1),
             helper.make_node("MatMul", [prefix + "p", prefix + "w2"], [prefix + "y"]),
             helper.make_node("Add", [prefix + "y", prefix + "u"], [prefix + "z"])]
    outputs = [_value(prefix + "z", [512, 64])]
    if keep_scores:
        outputs.append(_value(prefix + "h", [512, 128]))
    return helper.make_graph(nodes, prefix + "graph",
                             [_value(prefix + "x", [512, 16]), _value(prefix + "u", [512, 64])],
                             outputs, weights)


def _banded_softmax_model(path, kept):
    """The scores are freed after the Softmax ("none"), or kept as a model
    output, as the next value of a variable, or as an output of the If
    branches that compute all of it."""
    if kept == "branch":
        constants = [numpy_helper.from_array(np.asarray([2], np.int64), "axes"),
                     numpy_helper.from_array(np.asarray([1, 1, 4], np.int64), "rows"),
                     numpy_helper.from_array(np.asarray(0.0, np.float32), "zero")]
        nodes = [helper.make_node("Reshape", ["c", "rows"], ["row"]),
                 helper.make_node("ReduceSum", ["row", "axes"], ["sum"], keepdims=0),
                 helper.make_node("Greater", ["sum", "zero"], ["positive"]),
                 helper.make_node("If", ["positive", "x", "u"], ["z", "h"], domain="tigris",
                                  then_branch=_banded_softmax_graph("then_", True),
                                  else_branch=_banded_softmax_graph("else_", True))]
        graph = helper.make_graph(
            nodes, "if", [_value("x", [512, 16]), _value("u", [512, 64]), _value("c", [1, 4])],
            [_value("z", [512, 64])], constants, value_info=[_value("h", [512, 128])])
        model = helper.make_model(graph, opset_imports=[
            helper.make_opsetid("", 17), helper.make_opsetid("tigris", 1)])
        model.ir_version = 9
    else:
        graph = _banded_softmax_graph("", kept != "none")
        if kept == "state":
            graph.input.append(_value("s", [512, 128]))
            graph.initializer.append(
                numpy_helper.from_array(np.zeros((512, 128), np.float32), "s_initial"))
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 8
        if kept == "state":
            helper.set_model_props(model, {"tigris.state": json.dumps(
                [{"input": "s", "output": "h", "initial": "s_initial"}])})
    onnx.save(model, str(path))


@pytest.mark.parametrize("kept, aliases, figure", [
    ("none", [{"p": "h"}], 524288),
    ("output", [{}], 786432),
    ("state", [{}], 786432),
    ("branch", [{}, {}, {}], None),
])
def test_a_banded_stage_never_writes_over_an_output(tmp_path, require_host_library,
                                                    kept, aliases, figure):
    """The runtime keeps a model, state or subgraph output until the run or
    the subgraph ends, so a row band never writes its result over one. Kept,
    the scores and the Softmax result take two buffers, and the plan runs in
    the slow memory the compiler states: 768 KiB, against 512 KiB when the
    scores are freed and share one buffer with the result."""
    from tigris.runtime import Session

    path = tmp_path / "model.onnx"
    _banded_softmax_model(path, kept)
    ag = plan_model(str(path), ("32K", "8M"))
    fast_total = ag.budget.fast + ag.budget.fast_reserve
    assert [row_band_aliases(graph, fast_total) for graph in (ag, *ag.subgraphs)] == aliases
    required = slow_pool_usage(ag).slow_peak_bytes
    plan = tmp_path / "model.tgrs"
    plan.write_bytes(emit_binary_bytes(ag))
    with Session(plan, slow_capacity=required) as session:
        rng = np.random.default_rng(0)
        session.run({item["name"]: np.abs(rng.standard_normal(item["shape"])).astype(np.float32)
                     for item in session.inputs})
        peak = session.memory["slow_peak_bytes"]
    if figure is None:
        # A control-flow stage is sized with its subgraph's peak beside its own tensors, an upper bound.
        assert peak <= required
    else:
        assert peak == required == figure


def _softmax_model(path, shape):
    save_onnx(path.parent, "softmax", [helper.make_node("Softmax", ["input"], ["output"], axis=-1)],
              [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
              [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)], ir_version=8,
              filename=path.name)


def test_slow_requirement_counts_allocation_alignment(tmp_path):
    """Boundary tensors of 24, 24 and 8 bytes take 32 bytes each in the
    runtime's pool. The unread input keeps the plan's inputs in slow memory."""
    from click.testing import CliRunner
    from tigris.cli import cli

    path = tmp_path / "softmax.onnx"
    _softmax_with_unread_input(path, state=False)
    ag = plan_model(str(path), ("16K", "96"))
    assert slow_pool_usage(ag).slow_peak_bytes == 96

    short = CliRunner().invoke(cli, ["compile", str(path), "-m", "16K", "-m", "80",
                                     "-o", str(tmp_path / "short.tgrs")])
    assert short.exit_code != 0
    assert not (tmp_path / "short.tgrs").exists()
    exact = CliRunner().invoke(cli, ["compile", str(path), "-m", "16K", "-m", "96",
                                     "-o", str(tmp_path / "exact.tgrs")])
    assert exact.exit_code == 0, exact.output


def test_slow_requirement_is_reported_without_a_slow_budget(tmp_path):
    """An unconstrained slow pool still has a requirement; it is not zero."""
    path = tmp_path / "softmax.onnx"
    _softmax_with_unread_input(path, state=False)
    ag = plan_model(str(path), ("16K",))
    usage = slow_pool_usage(ag)
    assert usage.slow_peak_bytes == 96
    assert usage.fits


def test_a_one_stage_plan_that_fits_needs_no_slow_memory(tmp_path):
    """The same softmax with every input read runs as one stage that keeps its
    input and output in the fast pool, and the plan says so on its own."""
    path = tmp_path / "softmax.onnx"
    _softmax_model(path, [1, 2, 3])
    ag = plan_model(str(path), ("16K", "64"))
    assert io_in_fast(ag)
    assert slow_pool_usage(ag).slow_peak_bytes == 0
    plan = read_binary_plan(emit_binary_bytes(ag))
    assert io_in_fast(graph_from_plan(plan))
    assert slow_arena_required(plan) == 0


def _one_stage_graph() -> AnalyzedGraph:
    """x -> Relu -> y -> Relu -> z in one stage, 64 bytes each."""
    ops = [OpNode(name="a", op_type="Relu", inputs=["x"], outputs=["y"], step=0, stage=0),
           OpNode(name="b", op_type="Relu", inputs=["y"], outputs=["z"], step=1, stage=0)]
    return AnalyzedGraph(
        ops=ops,
        stages=[Stage(stage_id=0, op_indices=[0, 1], input_tensors=["x"],
                      output_tensors=["z"], peak_bytes=128)],
        model_inputs=["x"], model_outputs=["z"],
        tensors={name: TensorInfo(name, (1, 64), TensorProto.INT8) for name in "xyz"},
        budget=MemoryBudget(fast=128))


def test_io_in_fast_rule():
    """One stage with no tile plan, chain, control flow or state, reading every
    model input and writing every model output; the runtime's rule."""
    assert io_in_fast(_one_stage_graph())

    ag = _one_stage_graph()
    ag.stages = [Stage(0, [0], ["x"], ["y"], 128), Stage(1, [1], ["y"], ["z"], 128)]
    assert not io_in_fast(ag)

    ag = _one_stage_graph()
    ag.stages[0].tile_plan = TilePlan(tileable=False)
    assert not io_in_fast(ag)

    ag = _one_stage_graph()
    ag.stages[0].chain_id, ag.stages[0].chain_len = 0, 2
    assert not io_in_fast(ag)

    ag = _one_stage_graph()
    ag.ops[1].op_type = "If"
    assert not io_in_fast(ag)

    ag = _one_stage_graph()
    ag.state_ports = [StatePort(input=0, output=0, initial=np.zeros(64, np.int8))]
    assert not io_in_fast(ag)

    ag = _one_stage_graph()
    ag.tensors["w"] = TensorInfo("w", (1, 64), TensorProto.INT8)
    ag.model_inputs.append("w")
    assert not io_in_fast(ag)

    ag = _one_stage_graph()
    ag.model_outputs.append("y")
    assert not io_in_fast(ag)

    ag = _one_stage_graph()
    ag.schema_version = SCHEMA_VERSION_TILE_AXIS - 1
    assert not io_in_fast(ag)

    ag = _one_stage_graph()
    ag.model_inputs = []
    ag.stages[0].input_tensors = []
    assert io_in_fast(ag)


def test_a_one_stage_output_that_overflows_counts_in_slow():
    """In a fast pool smaller than the stage, the output the runtime places
    in slow memory is all the slow memory the plan needs."""
    ag = _one_stage_graph()
    ag.ops = [OpNode(name="a", op_type="Relu", inputs=["x"], outputs=["z"], step=0, stage=0)]
    ag.stages[0].op_indices = [0]
    ag.budget = MemoryBudget(fast=64)
    assert io_in_fast(ag)
    assert slow_pool_usage(ag).slow_peak_bytes == 64


def test_a_plan_before_schema_5_keeps_its_slow_requirement():
    """The runtime copies model inputs and outputs of a plan older than schema
    5 through slow memory, so its one stage does not keep them in fast."""
    plan = read_binary_plan((Path(__file__).parent / "schema_compat"
                             / "schema-v4-transpose.tgrs").read_bytes())
    graph = graph_from_plan(plan)
    assert len(graph.stages) == 1 and graph.schema_version < SCHEMA_VERSION_TILE_AXIS
    assert not io_in_fast(graph)
    assert slow_arena_required(plan) > 0


def test_a_plan_with_state_keeps_its_slow_requirement():
    """A variable is a model input to the analysis of the plan too, so a
    stateful one-stage plan keeps its inputs and outputs in slow memory."""
    plan = read_binary_plan((Path(__file__).parent / "schema_compat"
                             / "schema-v10-state.tgrs").read_bytes())
    graph = graph_from_plan(plan)
    assert len(graph.stages) == 1 and graph.state_ports
    assert not io_in_fast(graph)
    assert slow_arena_required(plan) > 0


def _softmax_with_unread_input(path, state: bool):
    """Softmax over [1, 2, 3] beside a [1, 2] input no operator reads, as a
    model input or as a variable without a next value."""
    unread = helper.make_tensor_value_info("unread", TensorProto.FLOAT, [1, 2])
    graph = helper.make_graph(
        [helper.make_node("Softmax", ["input"], ["output"], axis=-1)], "softmax",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 2, 3]), unread],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2, 3])],
        [numpy_helper.from_array(np.zeros((1, 2), np.float32), "unread_initial")]
        if state else [])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    if state:
        helper.set_model_props(model, {"tigris.state": json.dumps(
            [{"input": "unread", "output": None, "initial": "unread_initial"}])})
    model.ir_version = 8
    onnx.save(model, path)


@pytest.mark.parametrize("state", [False, True])
def test_an_input_no_operator_reads_still_takes_slow_memory(tmp_path, state):
    """The caller places every model input, and the runtime every variable,
    in slow memory before the first stage: 32 aligned bytes beside the two
    32-byte boundary tensors."""
    path = tmp_path / "softmax.onnx"
    _softmax_with_unread_input(path, state)
    ag = plan_model(str(path), ("16K", "8M"))
    assert slow_pool_usage(ag).slow_peak_bytes == 96


def test_a_branch_input_its_graph_does_not_read_is_counted_once(tmp_path):
    """Each branch of an If reads one of its two inputs. The host runtime
    measures 192 bytes for this plan on either branch."""
    def value(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 4])

    def branch(name, used):
        return helper.make_graph([helper.make_node("Relu", [f"{name}_{used}"], [f"{name}_y"])],
                                 name, [value(f"{name}_x"), value(f"{name}_w")],
                                 [value(f"{name}_y")])

    constants = [numpy_helper.from_array(np.asarray([2], np.int64), "axes"),
                 numpy_helper.from_array(np.asarray([1, 1, 4], np.int64), "rows"),
                 numpy_helper.from_array(np.asarray(0.0, np.float32), "zero")]
    nodes = [helper.make_node("Reshape", ["x", "rows"], ["row"]),
             helper.make_node("ReduceSum", ["row", "axes"], ["sum"], keepdims=0),
             helper.make_node("Greater", ["sum", "zero"], ["positive"]),
             helper.make_node("If", ["positive", "x", "w"], ["y"], domain="tigris",
                              then_branch=branch("then", "x"), else_branch=branch("else", "w"))]
    model = helper.make_model(
        helper.make_graph(nodes, "if", [value("x"), value("w")], [value("y")], constants,
                          value_info=[value("y")]),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("tigris", 1)])
    model.ir_version = 9
    path = tmp_path / "if.onnx"
    onnx.save(model, path)
    ag = plan_model(str(path), ("4K", "8M"))
    assert slow_pool_usage(ag).slow_peak_bytes == 192


def test_the_plan_states_the_slow_memory_of_each_stage(tmp_path):
    """A stage's figure is what the tensors in slow memory hold while it runs, and a
    chain's stages share one."""
    chained = unchained = 0
    for model, budgets in ((_convs(tmp_path), ("8K", "8M")), (_convs(tmp_path), ("8K", "20K")),
                           (_skip(tmp_path), ("8K", "8M"))):
        ag = plan_model(model, budgets)
        usage = slow_pool_usage(ag)
        stages = read_binary_plan(emit_binary_bytes(ag))["stages"]
        assert max(usage.stage_bytes) == usage.slow_peak_bytes
        assert [stage["slow_units"] for stage in stages] == [-(-n // 64) for n in usage.stage_bytes]
        for stage, held in zip(ag.stages, usage.stage_bytes):
            if stage.chain_len >= 2:
                assert held == usage.stage_bytes[stage.chain_id]
                chained += 1
            else:
                unchained += held < usage.slow_peak_bytes
    assert chained and unchained


def test_a_plan_with_control_flow_states_no_slow_figures(tmp_path):
    """A subgraph's stages run beside the tensors of whatever graph runs it."""
    branch = [helper.make_graph([helper.make_node(op, ["x"], [f"{op}_y"])], op, [],
                                [_value(f"{op}_y", [1, 4])]) for op in ("Relu", "Sigmoid")]
    node = helper.make_node("If", ["c"], ["y"], then_branch=branch[0], else_branch=branch[1])
    graph = helper.make_graph([node], "branch", [
        helper.make_tensor_value_info("c", TensorProto.BOOL, [1]), _value("x", [1, 4])],
        [_value("y", [1, 4])])
    path = tmp_path / "branch.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)
    stages = read_binary_plan(emit_binary_bytes(plan_model(path, ("4K", "8M"))))["stages"]
    assert len(stages) == 3 and not any(stage["slow_units"] for stage in stages)
