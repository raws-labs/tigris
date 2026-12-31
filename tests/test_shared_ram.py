"""One -m size: the RAM both arenas share, and the split the compiler picks."""

import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from onnx import TensorProto, helper

from tigris.analysis.memory import TENSOR_ALIGN
from tigris.analysis.planner import _WORK, Planner
from tigris.cli import cli
from tigris.inspection import inspect_file
from tigris.pipeline import Plans, load, plan
from tigris.utils import fmt_bytes

from conftest import save_onnx

_TFLITE = Path(__file__).parent / "fixtures" / "tflite"
_VWW = _TFLITE / "vww_96_int8.tflite"


def _run(*args):
    return CliRunner().invoke(cli, [str(arg) for arg in args], env={"NO_COLOR": "1"})


def _report(*args):
    return json.loads(_run("analyze", *args, "--json").output)


def _arenas(path):
    needs = inspect_file(path)["requirements"]
    return needs["fast_arena_bytes"], needs["slow_arena_bytes"]


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("options", [[], ["-c", "lz4"], ["--allow-input-overwrite"]],
                         ids=["plain", "lz4", "overwrite"])
@pytest.mark.parametrize("model", [_VWW, _TFLITE / "ops" / "float_while.tflite"], ids=["vww", "while"])
def test_both_arenas_fit_the_size_and_the_outputs_are_the_untiled_ones(tmp_path, model, options):
    from tigris.runtime import Session

    def run(path):
        with Session(path) as session:
            rng = np.random.default_rng(0)
            return list(session.run({
                item["name"]: rng.integers(0, 2 if item["dtype"] == "bool" else 100, item["shape"]).astype(item["dtype"])
                for item in session.inputs}).values())

    whole = tmp_path / "whole.tgrs"
    assert _run("compile", model, "-m", "1M", "-o", whole).exit_code == 0
    peak = sum(_arenas(whole))
    smallest = _report(model)["smallest_fit"]["budget_bytes"]
    # A stage's decompressed weights lie beside its activations, up to 65 KiB of them here.
    sizes = (112 * 1024, 128 * 1024, 512 * 1024) if "lz4" in options else (smallest, (smallest + peak) // 2)
    expected = run(whole)
    for size in sizes:
        path = tmp_path / f"{size}.tgrs"
        result = _run("compile", model, "-m", size, *options, "-o", path)
        assert result.exit_code == 0, result.output
        assert sum(_arenas(path)) <= size
        for got, want in zip(run(path), expected, strict=True):
            np.testing.assert_array_equal(got, want)


def test_a_size_below_the_smallest_plan_is_refused_without_weights(tmp_path):
    nodes = [helper.make_node("AveragePool", ["x"], ["p"], kernel_shape=[3, 3]),
             helper.make_node("Sigmoid", ["p"], ["y"])]
    path = save_onnx(tmp_path, "weightless", nodes,
                     [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 32, 32])],
                     [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 30, 30])])
    for options in ((), ("--compress", "lz4")):
        result = _run("compile", path, "-m", "4K", *options, "-o", tmp_path / "plan.tgrs")
        assert result.exit_code == 1 and "does not fit 4.00 KiB" in result.output


def test_the_smallest_plan_found_compiles_and_a_smaller_size_names_it(conv_relu_chain_path, tmp_path):
    path = tmp_path / "plan.tgrs"
    report = _report(conv_relu_chain_path)
    found = report["smallest_fit"]
    size = found["budget_bytes"]
    assert found["below_bytes"] is None and found["slow_budget_bytes"] is None
    assert size < plan(load(str(conv_relu_chain_path))).peak_memory_bytes
    assert _run("compile", conv_relu_chain_path, "-m", size, "-o", path).exit_code == 0
    assert sum(_arenas(path)) <= size
    path.unlink()
    result = _run("compile", conv_relu_chain_path, "-m", "4K", "-o", path)
    assert result.exit_code == 1 and not path.exists()
    assert (f"does not fit 4.00 KiB: the smallest plan found needs {fmt_bytes(size)}\n"
            "  if the board also has a slower memory, give both sizes, e.g. -m 4K+8M\n") in result.output
    assert _run("compile", conv_relu_chain_path, "-m", "4K+8M", "-o", path).exit_code == 0


def test_the_report_states_the_shared_ram_and_the_rows_add_up(conv_relu_chain_path):
    size = _report(conv_relu_chain_path)["smallest_fit"]["budget_bytes"]
    report = _report(conv_relu_chain_path, "-m", size)
    fast, slow = report["fast"]["scheduled_peak_bytes"], report["slow"]["peak_bytes"]
    assert slow > 0
    assert report["shared"] == {"budget_bytes": size, "peak_bytes": fast + slow, "fits": True}
    output = _run("analyze", conv_relu_chain_path, "-m", size).output
    rows = [" ".join(line.split()) for line in output.splitlines()]
    assert f"fits {fmt_bytes(size)}, {len(report['stages'])} stages" in output
    assert (f"this plan {fmt_bytes(fast + slow)} {fmt_bytes(size - fast - slow)} headroom, "
            "without the runtime's own data") in rows
    assert f"fast arena {fmt_bytes(fast)}" in rows and f"slow arena {fmt_bytes(slow)}" in rows
    assert "fast + slow" not in output and "slow memory" not in output
    assert _report(conv_relu_chain_path, "-m", "16K+8M")["shared"] is None
    whole = _run("analyze", conv_relu_chain_path, "-m", "64K").output
    assert "fits 64.00 KiB, 1 stage\n" in whole and "slow arena" not in whole


def test_a_flash_budget_can_ask_for_more_ram(conv_relu_chain_path, tmp_path):
    """The smallest plan is larger in flash than one with fewer stages."""
    def written(size, *options):
        path = tmp_path / "plan.tgrs"
        path.unlink(missing_ok=True)
        _run("compile", conv_relu_chain_path, "-m", size, *options, "-o", path)
        return path.stat().st_size if path.exists() else 0

    size = _report(conv_relu_chain_path)["smallest_fit"]["budget_bytes"]
    flash = written(size) - 1
    assert 0 < written("64K") <= flash
    larger = _report(conv_relu_chain_path, "-f", flash)["smallest_fit"]["budget_bytes"]
    assert larger > size
    assert written(larger, "-f", flash) and not written(size, "-f", flash)


@pytest.mark.parametrize("model, share, overwrite", [
    (_VWW, 0.88, False), (_VWW, 0.88, True), (_VWW, 1.0, True),
    # One chain fits without slow memory here, and another split recomputes less.
    (_TFLITE / "kws_ref_model.tflite", 0.8, True),
])
def test_the_chosen_split_costs_at_most_a_percent_more_than_the_best(model, share, overwrite):
    """The cost is what a plan adds to the model's own work: recomputed rows and traffic."""
    ram = Plans(load(str(model), overwrite_inputs=overwrite))
    total = int(ram.peak * share) // TENSOR_ALIGN * TENSOR_ALIGN
    solved = [ram._fitting(fast, total - fast, None) for fast in range(256, total + 1, 256)]
    best = min(solution.value for solution, _ in filter(None, solved))
    graph = ram.shared(total)
    chosen, _ = ram._fitting(graph.budget.fast, graph.budget.slow, None)
    assert chosen.value[:2] == (0, 0)
    own = sum(ram.planner.row_work(i) * ram.ag.tensors[op.outputs[0]].shape[2]
              for i, op in enumerate(ram.ag.ops) if ram.planner.spatial[i])
    assert chosen.value[2] - best[2] <= 0.01 * _WORK * own


@pytest.mark.parametrize("model", [_VWW, _TFLITE / "ops" / "float_while.tflite"], ids=["vww", "while"])
def test_a_planner_given_another_slow_budget_plans_as_a_new_one(model):
    """Including the subgraphs a loop runs, whose slow budget is what the loop leaves."""
    peak = plan(load(str(model))).peak_memory_bytes
    kept = Planner(load(str(model)), peak, 1, chains=True)
    for slow in (peak, peak // 2, 64, 1, peak):
        kept.limit_slow(slow)
        fresh = Planner(load(str(model)), peak, slow, chains=True)
        for fast in (peak, peak // 2, peak // 4):
            assert kept.solve(fast) == fresh.solve(fast)


def test_lz4_is_reported_only_where_a_split_fits():
    plans = Plans(load(str(_VWW)), 64 * 1024)
    assert plans.shared(64 * 1024, compress="lz4", fallback=False) is None
    for size, reported in (("64K", False), ("128K", True)):
        assert (_report(_VWW, "-m", size)["flash"]["estimates"]["lz4_plan_bytes"] is not None) == reported
