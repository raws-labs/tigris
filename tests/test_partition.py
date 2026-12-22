"""Tests for tigris.analysis.planner: the stages and units a budget gives."""

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from tigris.graph.ir import AnalyzedGraph, Layout, OpNode, TensorInfo, TensorLifetime
from tigris.analysis.lifetime import compute_lifetimes
from tigris.analysis.planner import Planner
from tigris.analysis.validation import row_band_aliases, slow_pool_usage
from tigris.pipeline import _solve_compressed, load, plan, plan_model

from conftest import save_onnx
from scripts.contract_cases.common import lay_out
from scripts.contract_cases.tiling import _row_band_alias_case

VWW = Path(__file__).parent / "fixtures" / "tflite" / "vww_96_int8.tflite"


def _linear_graph(num_ops, *, tensor_size=32):
    """A line of Softmax operators over one row, which nothing tiles."""
    ops = []
    lifetimes = {
        "input": TensorLifetime("input", -1, 0, tensor_size),
    }
    for step in range(num_ops):
        input_name = "input" if step == 0 else f"t{step - 1}"
        output_name = "output" if step == num_ops - 1 else f"t{step}"
        ops.append(
            OpNode(
                name=f"softmax{step}",
                op_type="Softmax",
                inputs=[input_name],
                outputs=[output_name],
                step=step,
            )
        )
        death_step = num_ops if step == num_ops - 1 else step + 1
        lifetimes[output_name] = TensorLifetime(
            output_name, step, death_step, tensor_size
        )
    tensors = {name: TensorInfo(name=name, shape=(tensor_size,), dtype=3) for name in lifetimes}
    return AnalyzedGraph(ops=ops, tensors=tensors, lifetimes=lifetimes,
                         model_inputs=["input"], model_outputs=["output"])


def test_single_stage_large_budget(linear_3op_path):
    ag = plan_model(linear_3op_path, ("1M",))  # everything fits

    assert len(ag.stages) == 1
    assert ag.stages[0].peak_bytes <= 1024 * 1024
    assert ag.stages[0].op_indices == list(range(len(ag.ops)))
    assert all(op.stage == 0 for op in ag.ops)


def test_multiple_stages_tight_budget(diamond_path):
    # Both inputs of the Add are live beside its output, so 512 bytes take more than one stage.
    assert len(plan_model(diamond_path, (512,)).stages) >= 2


def test_stage_inputs_outputs(large_activations_path):
    # A budget of one 4096-byte tensor fits no Relu whole, so each gets a stage of its own.
    ag = plan_model(large_activations_path, (4096,), chains=False)

    names = ["input", "t0", "t1", "t2", "t3", "output"]
    assert [(s.input_tensors, s.output_tensors) for s in ag.stages] == [
        ([names[i]], [names[i + 1]]) for i in range(5)
    ]
    assert all(len(s.warnings) == 1 for s in ag.stages)


def test_a_long_line_of_operators_is_planned_at_both_ends():
    """Large graphs stay practical when everything fits one stage and when nothing fits."""
    ag = plan(_linear_graph(400), (64,))
    assert len(ag.stages) == 1 and ag.stages[0].peak_bytes == 64

    ag = plan(_linear_graph(2000), (32,))
    assert len(ag.stages) == 2000
    assert all(stage.peak_bytes == 64 and len(stage.warnings) == 1 for stage in ag.stages)


def test_reshape_alias_is_materialized_at_stage_boundary():
    ag = AnalyzedGraph(
        ops=[OpNode(name="reshape", op_type="Reshape", inputs=["x"], outputs=["r"], step=0),
             OpNode(name="relu", op_type="Relu", inputs=["r"], outputs=["y"], step=1)],
        tensors={name: TensorInfo(name=name, shape=shape, dtype=1, layout=Layout.LINEAR)
                 for name, shape in (("x", (1, 4, 8)), ("r", (8, 1, 4)), ("y", (8, 1, 4)))},
        model_inputs=["x"], model_outputs=["y"],
    )
    compute_lifetimes(ag)
    assert ag.lifetimes["r"].size_bytes == 0
    lay_out(ag, 256, "0 1")
    assert [s.peak_bytes for s in ag.stages] == [128, 256]
    lay_out(ag, 256, "0-1")
    assert len(ag.stages) == 1 and ag.stages[0].peak_bytes == 256


def test_a_larger_budget_never_fits_less():
    """Every larger fast budget still fits, costs no more slow memory at the least, and
    the slow memory the planner counts is what the plan needs."""
    ag = load(VWW)
    fitted, least = False, None
    for budget in range(8 * 1024, 72 * 1024, 4 * 1024):
        planner = Planner(ag, budget, slow=1)
        solution = planner.solve(budget)
        assert not (fitted and solution.value[0])
        if solution.value[0]:
            continue
        planner.apply(solution, budget)
        assert solution.slow_peak == slow_pool_usage(ag).slow_peak_bytes
        assert least is None or solution.slow_peak <= least
        fitted, least = True, solution.slow_peak
    assert fitted


def test_the_slow_memory_counted_is_what_the_plan_needs():
    """Over every operator fixture, control flow and tiles written over their input included."""
    for model in sorted((VWW.parent / "ops").glob("*.tflite")):
        ag = load(model)
        for budget in (256, 1024):
            plan(ag, (budget, 1))
            planner = Planner(ag, budget, slow=1)
            solution = planner.solve(budget)
            if not solution.value[0]:
                assert solution.slow_peak == slow_pool_usage(ag).slow_peak_bytes, (model.stem, budget)


def test_an_output_written_over_its_input_takes_no_slow_memory(tmp_path):
    onnx.save(_row_band_alias_case().compile_model, tmp_path / "alias.onnx")
    ag = load(tmp_path / "alias.onnx")
    fast, slow = 32 * 1024, 96 * 1024
    planner = Planner(ag, fast, slow=slow)
    solution = planner.solve(fast)
    planner.apply(solution, fast)
    assert row_band_aliases(ag, fast) == {"probs": "scores"}
    assert solution.slow_peak == slow_pool_usage(ag).slow_peak_bytes == slow


def test_a_chain_leaves_out_rows_a_stride_skips(tmp_path):
    """The second Conv reads every fourth row, so a chain that computes no other row is less
    work than one stage, though the stage fits."""
    nodes = [helper.make_node("Conv", ["input", "a"], ["mid"], kernel_shape=[3, 3], pads=[1] * 4),
             helper.make_node("Conv", ["mid", "b"], ["output"], kernel_shape=[1, 1], strides=[4, 4])]
    weights = [numpy_helper.from_array(np.zeros((16, 16, k, k), np.float32), name)
               for name, k in (("a", 3), ("b", 1))]
    path = save_onnx(tmp_path, "skip", nodes,
                     [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 16, 32, 32])],
                     [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 16, 8, 8])], weights)
    ag = plan_model(path, ("4M",))
    assert [stage.op_indices for stage in ag.stages] == [[0], [1]]
    assert (ag.stages[0].chain_len, ag.stages[0].chain_tile_h) == (2, 1)


def test_a_chain_of_more_operators_than_stages_merges_two(tmp_path):
    """Seventeen Convs whose only small tensors are the first and the last: just one chain
    over all of them meets the slow budget, and a default runtime build takes 16 stages."""
    channels = [1, *[8] * 16, 1]
    names = ["input", *(f"t{i}" for i in range(16)), "output"]
    nodes = [helper.make_node("Conv", [names[i], f"w{i}"], [names[i + 1]], kernel_shape=[3, 3], pads=[1] * 4)
             for i in range(17)]
    weights = [numpy_helper.from_array(np.zeros((channels[i + 1], channels[i], 3, 3), np.float32), f"w{i}")
               for i in range(17)]
    path = save_onnx(tmp_path, "line", nodes,
                     [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 512, 32])],
                     [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 512, 32])], weights)
    ag = plan_model(path, ("320K", "128K"))
    assert [stage.chain_len for stage in ag.stages] == [16] * 16
    assert slow_pool_usage(ag).fits


def test_the_slow_budget_chooses_the_plan():
    """The fastest plan needs more slow memory than the least one; a budget at the least is met."""
    fast = 32 * 1024
    unbounded = slow_pool_usage(plan_model(VWW, (fast,))).slow_peak_bytes
    least = Planner(load(VWW), fast, slow=1).solve(fast).slow_peak
    assert least < unbounded
    assert slow_pool_usage(plan_model(VWW, (fast, least))).fits
    assert not slow_pool_usage(plan_model(VWW, (fast, least - 1))).fits


def test_an_operator_that_fits_in_no_form_is_counted():
    planner = Planner(plan(_linear_graph(3), (64,)), 64)
    assert planner.solve(64).value[0] == 0
    assert planner.solve(32).value[0] == 3


@pytest.mark.parametrize("budget", [3 * 1024, 5 * 1024, 32 * 1024])
def test_the_weight_reserve_is_the_best_of_every_size(conv_relu_chain_path, budget):
    planner = Planner(load(conv_relu_chain_path), budget)
    best, reserve = _solve_compressed(planner, budget)
    sizes = {size for size in planner.reserves() if size < budget}
    assert reserve in sizes
    assert best.value == min(planner.solve(budget - size, size).value for size in sizes)


def test_a_stage_stays_within_the_default_build_limits():
    """Forty tensors of one operator each are read again by a line of Adds, so a stage cut
    between the two would load more tensors than a default runtime build takes."""
    ops, tensors, last = [], ["input"], "input"
    for i in range(40):
        ops.append(OpNode(f"r{i}", "Relu", [last], [f"t{i}"], step=i))
        last = f"t{i}"
        tensors.append(last)
    for i in range(40):
        ops.append(OpNode(f"a{i}", "Add", [last, f"t{i}"], [f"s{i}"], step=40 + i))
        last = f"s{i}"
        tensors.append(last)
    ag = AnalyzedGraph(ops=ops, tensors={name: TensorInfo(name, (1, 1, 1, 32), 3) for name in tensors},
                       model_inputs=["input"], model_outputs=[last])
    plan(compute_lifetimes(ag), (32 * 24,))
    assert len(ag.stages) > 1
    assert all(len(s.input_tensors) <= 16 and len(s.output_tensors) <= 16 for s in ag.stages)
