"""Stages that write their output over inputs nothing reads again."""

import itertools
from dataclasses import replace

import numpy as np
import pytest
from click.testing import CliRunner
from onnx import TensorProto, helper, numpy_helper

from conftest import save_onnx
from tigris.analysis.plan_graph import graph_from_plan
from tigris.analysis.planner import _BYTE, Planner
from tigris.analysis.validation import (
    operator_overwrites, overwrite_lead, plan_gate, slow_pool_usage, untiled_stage_spill, whole_stage_overwrite,
)
from tigris.cli import cli
from tigris.emitters.binary.reader import read_binary_plan
from tigris.emitters.binary.writer import emit_binary_bytes
from tigris.pipeline import plan_model


def _value(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def _weight(name, shape):
    rng = np.random.default_rng(len(name) + sum(shape))
    return numpy_helper.from_array((rng.standard_normal(shape) * 0.3).astype(np.float32), name)


def _conv(x, w, y, kernel=3, stride=1):
    return helper.make_node("Conv", [x, w], [y], kernel_shape=[kernel, kernel],
                            strides=[stride, stride], pads=[kernel // 2] * 4)


def _convs(tmp_path):
    """Three convolutions; the first halves the rows and writes more bytes per row than it reads."""
    return save_onnx(tmp_path, "convs", [_conv("x", "w1", "a", 5, 2), _conv("a", "w2", "b"),
                                         _conv("b", "w3", "y")],
                     [_value("x", [1, 2, 32, 32])], [_value("y", [1, 4, 16, 16])],
                     [_weight("w1", (12, 2, 5, 5)), _weight("w2", (12, 12, 3, 3)),
                      _weight("w3", (4, 12, 3, 3))])


def _skip(tmp_path):
    """The input is read again by the last operator, so only later tensors are written over."""
    return save_onnx(tmp_path, "skip", [_conv("x", "w1", "a"), _conv("a", "w2", "b"),
                                        helper.make_node("Add", ["b", "x"], ["y"])],
                     [_value("x", [1, 4, 32, 32])], [_value("y", [1, 4, 32, 32])],
                     [_weight("w1", (8, 4, 3, 3)), _weight("w2", (4, 8, 3, 3))])


def _two_inputs(tmp_path):
    return save_onnx(tmp_path, "two", [_conv("x", "w1", "a"),
                                       helper.make_node("Concat", ["a", "u"], ["c"], axis=1),
                                       _conv("c", "w2", "y")],
                     [_value("x", [1, 4, 32, 32]), _value("u", [1, 2, 32, 32])],
                     [_value("y", [1, 6, 32, 32]), _value("a", [1, 4, 32, 32])],
                     [_weight("w1", (4, 4, 3, 3)), _weight("w2", (6, 6, 3, 3))])


def test_the_lead_is_the_smallest_that_keeps_unread_rows():
    """Against every band height: each band reads its input rows before it writes."""
    for row_in, row_out, rows, stride, pad in itertools.product(
            (1, 3, 8), (1, 4, 9), (1, 2, 7), (1, 2, 3), (0, 1, 2, 5)):
        lead = overwrite_lead(row_in, row_out, rows, stride, pad)
        needed = max(row * row_out - max(0, row * stride - pad) * row_in for row in range(rows))
        assert lead == max(0, needed), (row_in, row_out, rows, stride, pad)


@pytest.mark.parametrize("build", [_convs, _skip, _two_inputs])
def test_outputs_match_the_plan_that_keeps_its_inputs(tmp_path, require_host_library, build):
    from tigris.runtime import Session

    path = build(tmp_path)
    saved = 0
    for fast in ("2K", "4K", "8K", "16K", "24K", "64K"):
        graphs = [plan_model(path, (fast, "8M"), overwrite_inputs=overwrite)
                  for overwrite in (False, True)]
        if not all(plan_gate(graph).passes for graph in graphs):
            continue
        slow, outputs = [], []
        for graph in graphs:
            slow.append(slow_pool_usage(graph).slow_peak_bytes)
            plan = tmp_path / "model.tgrs"
            plan.write_bytes(emit_binary_bytes(graph))
            with Session(plan, slow_capacity=slow[-1]) as session:
                rng = np.random.default_rng(5)
                feeds = {item["name"]: rng.standard_normal(item["shape"]).astype(np.float32)
                         for item in session.inputs}
                # Every run places its inputs again.
                runs = [[value.tobytes() for value in session.run(feeds).values()] for _ in range(2)]
                assert runs[0] == runs[1]
                assert session.memory["slow_peak_bytes"] <= slow[-1]
            outputs.append(runs[0])
        assert outputs[0] == outputs[1]
        assert slow[1] <= slow[0]
        saved += slow[1] < slow[0]
    assert saved


def test_a_split_with_an_unread_output_fits_the_stated_slow_memory(tmp_path, require_host_library):
    """The input and the read output fit in fast memory together, and the runtime still runs
    the Split in bands, which keep the input until the output is complete."""
    from tigris.runtime import Session

    path = save_onnx(tmp_path, "split", [
        helper.make_node("Split", ["x", "sizes"], ["unread", "part"], axis=2),
        _conv("part", "w", "y")],
        [_value("x", [1, 3, 64, 64])], [_value("y", [1, 3, 14, 64])],
        [numpy_helper.from_array(np.array([50, 14], np.int64), "sizes"), _weight("w", (3, 3, 3, 3))])
    graph = plan_model(path, ("64K", "8M"), overwrite_inputs=True)
    assert graph.stages[0].tile_plan.tileable
    slow = slow_pool_usage(graph).slow_peak_bytes
    assert slow == sum(graph.tensors[name].size_bytes for name in ("x", "part"))
    plan = tmp_path / "split.tgrs"
    plan.write_bytes(emit_binary_bytes(graph))
    with Session(plan, slow_capacity=slow) as session:
        session.run({"x": np.zeros(session.inputs[0]["shape"], np.float32)})
        assert session.memory["slow_peak_bytes"] == slow


def test_a_plan_with_a_subgraph_keeps_its_inputs(tmp_path):
    """A subgraph can run more than once, so its plan takes the same slow memory either way."""
    branch = [helper.make_graph([helper.make_node(kind, ["x"], [name])], name, [],
                                [_value(name, [1, 4, 32, 32])])
              for kind, name in (("Relu", "then"), ("Neg", "else"))]
    path = save_onnx(tmp_path, "if", [
        helper.make_node("Greater", ["c", "zero"], ["positive"]),
        helper.make_node("If", ["positive"], ["a"], then_branch=branch[0], else_branch=branch[1]),
        _conv("a", "w", "y")],
        [_value("x", [1, 4, 32, 32]), _value("c", [1])], [_value("y", [1, 4, 32, 32])],
        [_weight("w", (4, 4, 3, 3)), numpy_helper.from_array(np.zeros(1, np.float32), "zero")])
    kept, flagged = (plan_model(path, ("8K", "8M"), overwrite_inputs=overwrite)
                     for overwrite in (False, True))
    assert flagged.subgraphs
    assert slow_pool_usage(kept).slow_peak_bytes == slow_pool_usage(flagged).slow_peak_bytes


def test_the_bytes_an_operator_saves(tmp_path):
    """x and b have rows of 512 bytes, a of 1024. An output trails its input by the rows it is
    ahead at the worst band, plus the one row a band writes."""
    graph = plan_model(_skip(tmp_path), ("64K",), overwrite_inputs=True)
    x, a, b = (graph.tensors[name].size_bytes for name in "xab")
    # At the last row, 31 rows of a are written and x is read from row 30.
    assert operator_overwrites(graph, 0) == {"x": x + a - (31 * 1024 - 30 * 512 + 1024 + x)}
    # At row 1, one row of b is written and a is still read from row 0.
    assert operator_overwrites(graph, 1) == {"a": a + b - (512 + 512 + a)}
    assert operator_overwrites(graph, 2) == {"b": b - 512, "x": x - 512}
    graph.overwrite_inputs = False
    assert not any(operator_overwrites(graph, index) for index in range(3))


def _random_reshapes(tmp_path, seed):
    """Convolutions, sums and reshapes that move no byte, in random order."""
    rng = np.random.default_rng(seed)
    shapes = {"x": [1, 1, 32, 32], "u": [32, 32]}
    nodes, weights = [], [numpy_helper.from_array(np.asarray(shape, np.int64), "s" + "x".join(map(str, shape)))
                          for shape in ([1, 1, 32, 32], [32, 32], [16, 64])]
    for step in range(12):
        source, name = str(rng.choice(list(shapes)[-5:])), f"t{step}"
        shape = shapes[source]
        partners = [other for other in shapes if shapes[other] == shape and other != source]
        kind = rng.choice(["Reshape", "Add", "Conv"])
        if kind == "Conv" and len(shape) == 4:
            channels = int(rng.choice([1, 1, 3]))
            nodes.append(_conv(source, f"w{step}", name))
            weights.append(_weight(f"w{step}", (channels, shape[1], 3, 3)))
            shapes[name] = [1, channels, 32, 32]
        elif kind == "Add" and partners:
            nodes.append(helper.make_node("Add", [source, str(rng.choice(partners))], [name]))
            shapes[name] = shape
        elif np.prod(shape) == 1024:
            target = [[1, 1, 32, 32], [32, 32], [16, 64]][rng.integers(3)]
            nodes.append(helper.make_node("Reshape", [source, "s" + "x".join(map(str, target))], [name]))
            shapes[name] = target
        else:
            nodes.append(helper.make_node("Relu", [source], [name]))
            shapes[name] = shape
    read = {name for node in nodes for name in node.input}
    return save_onnx(tmp_path, f"reshapes{seed}", nodes,
                     [_value(name, shapes[name]) for name in "xu" if name in read],
                     [_value(node.output[0], shapes[node.output[0]]) for node in nodes
                      if node.output[0] not in read], weights)


def test_the_planner_counts_the_slow_memory_of_whole_stages(tmp_path):
    """It sums sizes as a stage grows; stage by stage gives the same bytes."""
    spills = 0
    for seed in range(60):
        graph = plan_model(_random_reshapes(tmp_path, seed), overwrite_inputs=bool(seed % 3))
        planner = Planner(graph, 1 << 20, 1 << 23)
        for first in planner.ops:
            for held, unit in planner.whole(first):
                last = unit.end
                stage = replace(planner.stage(first, last), peak_bytes=held)
                in_place = first == 0 and last == planner.ops[-1] and planner._runs_in_place()
                slow = spilled = untiled_stage_spill(graph, stage, held, outputs_in_fast=in_place)
                if not in_place:
                    slow += planner.held(first, last) - whole_stage_overwrite(
                        graph, stage, planner.death, spilled)
                assert unit.slow_bytes == slow, (seed, first, last, held)
                spills += spilled > 0
    assert spills


@pytest.mark.parametrize("build", [_convs, _skip, _two_inputs])
def test_a_stage_that_runs_whole_needs_less_fast_memory(tmp_path, require_host_library, build):
    from tigris.runtime import Session

    path = build(tmp_path)
    least, outputs = [], []
    for overwrite in (False, True):
        for fast in range(4096, 131073, 256):
            graph = plan_model(path, (str(fast), "64"), overwrite_inputs=overwrite)
            if plan_gate(graph).passes:
                break
        assert len(graph.stages) == 1
        least.append(fast)
        plan = tmp_path / "model.tgrs"
        plan.write_bytes(emit_binary_bytes(graph))
        with Session(plan) as session:
            rng = np.random.default_rng(5)
            feeds = {item["name"]: rng.standard_normal(item["shape"]).astype(np.float32)
                     for item in session.inputs}
            outputs.append([value.tobytes() for value in session.run(feeds).values()])
            assert session.memory["fast_peak_bytes"] <= graph.stages[0].peak_bytes <= fast
    assert least[1] < least[0]
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("build", [_convs, _skip, _two_inputs])
def test_bands_take_the_rows_that_fit_and_cost_their_calls(tmp_path, require_host_library, build):
    """Free fast memory makes the bands of a stage wider. The plan counts as many kernel calls, each
    with its weights, as the runtime makes, and the stage's peak is what those bands need."""
    from tigris.runtime import Session

    path, calls = build(tmp_path), []
    for fast in range(4096, 65537, 1024):
        graph = plan_model(path, (str(fast), "1M"), overwrite_inputs=True, chains=False)
        planner = Planner(graph, 1 << 20, 1 << 20, chains=False)
        unit = next((unit for peak, unit in planner.whole(0) if unit.banded and peak <= fast
                     and unit.end == planner.ops[-1]), None)
        if unit is None or len(graph.stages) > 1:
            continue
        bands = {step: planner._bands(step, held, saved, fast) for step, held, saved in unit.banded}
        moved = sum(planner.size[planner._overwritten(step, saved)]
                    for step, held, saved in unit.banded if held > fast)
        assert planner._banded(unit, fast)[0].cost == unit.cost + moved * _BYTE + sum(
            (count - 1) * planner.call[step] for step, (count, _) in bands.items())
        plan = tmp_path / "model.tgrs"
        plan.write_bytes(emit_binary_bytes(graph))
        with Session(plan) as session:
            _, events, _ = session.trace({item["name"]: np.zeros(item["shape"], np.float32)
                                          for item in session.inputs})
        run = [sum(event["kind"] == "op" and event["op"] == step for event in events)
               for step in planner.ops]
        if fast < max(held for _, held, _ in unit.banded):
            assert run == [bands.get(step, (1,))[0] for step in planner.ops], fast
            calls.append(sum(run))
    assert calls[0] > calls[-1]


def test_compile_and_analyze_take_the_option(tmp_path):
    path, plan = _convs(tmp_path), tmp_path / "model.tgrs"
    runner = CliRunner()
    for option, expected in (([], False), (["--allow-input-overwrite"], True)):
        result = runner.invoke(cli, ["compile", str(path), "-m", "8K+1M", "-o", str(plan), *option])
        assert result.exit_code == 0, result.output
        assert read_binary_plan(plan.read_bytes())["overwrite_inputs"] is expected
    result = runner.invoke(cli, ["analyze", str(path), "-m", "8K+1M", "--allow-input-overwrite"])
    assert result.exit_code == 0, result.output


def test_a_plan_read_back_keeps_the_concat_axis(tmp_path):
    """A Concat of attention heads joins rows inside the heads; the plan names that axis."""
    path = save_onnx(tmp_path, "heads", [helper.make_node("MatMul", ["x", "k"], ["a"]),
                                         helper.make_node("Concat", ["u", "a"], ["c"], axis=2),
                                         helper.make_node("MatMul", ["c", "k"], ["y"])],
                     [_value("x", [1, 3, 32, 16]), _value("u", [1, 3, 1, 16]), _value("k", [1, 3, 16, 16])],
                     [_value("y", [1, 3, 33, 16])], [])
    graph = plan_model(path, ("64K",), overwrite_inputs=True)
    back = graph_from_plan(read_binary_plan(emit_binary_bytes(graph)))
    concat = next(op for op in back.ops if op.op_type == "Concat")
    assert concat.attrs["kernel_shape"][0] == 2
    assert slow_pool_usage(back) == slow_pool_usage(graph)
