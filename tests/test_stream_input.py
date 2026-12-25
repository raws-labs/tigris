"""Plans whose model input the application supplies row by row during the run."""

import numpy as np
import pytest
from click.testing import CliRunner
from onnx import helper

from conftest import save_onnx
from test_overwrite_inputs import _conv, _convs, _skip, _two_inputs, _value, _weight
from tigris.analysis.memory import align_up
from tigris.analysis.validation import plan_gate, slow_pool_usage
from tigris.cli import cli
from tigris.emitters.binary.defs import FLAG_STREAM_INPUT, HEADER_STRUCT
from tigris.emitters.binary.reader import read_binary_plan
from tigris.emitters.binary.writer import emit_binary_bytes
from tigris.pipeline import plan_model


def _lone(tmp_path):
    """One convolution: a stripe, where no chain can form."""
    return save_onnx(tmp_path, "lone", [_conv("x", "w1", "y")], [_value("x", [1, 2, 32, 32])],
                     [_value("y", [1, 4, 32, 32])], [_weight("w1", (4, 2, 3, 3))])


def _strided(tmp_path):
    """A window narrower than its stride: the run never asks for the rows between two."""
    return save_onnx(tmp_path, "strided", [_conv("x", "w1", "a", 1, 3), _conv("a", "w2", "y")],
                     [_value("x", [1, 2, 48, 16])], [_value("y", [1, 4, 16, 6])],
                     [_weight("w1", (4, 2, 1, 1)), _weight("w2", (4, 4, 3, 3))])


@pytest.mark.parametrize("build", [_convs, _lone, _strided])
@pytest.mark.parametrize("overwrite", [False, True])
def test_outputs_match_the_plan_that_holds_its_input(tmp_path, require_host_library, build, overwrite):
    from tigris.runtime import Session

    path = build(tmp_path)
    streamed = 0
    for fast in ("2K", "4K", "8K", "64K"):
        graphs = [plan_model(path, (fast, "8M"), overwrite_inputs=overwrite, stream_input=stream)
                  for stream in (False, True)]
        if not all(plan_gate(graph).passes for graph in graphs):
            continue
        outputs = []
        for graph in graphs:
            slow = slow_pool_usage(graph).slow_peak_bytes
            plan = tmp_path / "model.tgrs"
            plan.write_bytes(emit_binary_bytes(graph))
            with Session(plan, slow_capacity=slow) as session:
                item = session.inputs[0]
                feeds = {item["name"]: np.random.default_rng(5).standard_normal(item["shape"], np.float32)}
                traced, events, _ = session.trace(feeds)
                again = session.run(feeds)
                assert [v.tobytes() for v in traced.values()] == [v.tobytes() for v in again.values()]
                assert session.memory["slow_peak_bytes"] <= slow
            outputs.append([value.tobytes() for value in traced.values()])
            rows = [(event["row0"], event["row1"]) for event in events if event["kind"] == "input"]
            assert bool(rows) == graph.stream_input
            assert all(before[1] <= after[0] for before, after in zip(rows, rows[1:]))
            if build is _strided and rows:
                assert rows[-1][1] == 46    # the last window, of one row
        assert outputs[0] == outputs[1]
        streamed += 1
    assert streamed


def test_the_input_takes_no_slow_memory(tmp_path):
    """The one convolution writes y beside x; streamed, only y is left."""
    held, streamed = (plan_model(_lone(tmp_path), ("2K", "8M"), stream_input=stream)
                      for stream in (False, True))
    x, y = (align_up(held.tensors[name].size_bytes) for name in "xy")
    assert slow_pool_usage(held).slow_peak_bytes == x + y
    assert slow_pool_usage(streamed).slow_peak_bytes == y


@pytest.mark.parametrize("build, reason", [
    (_two_inputs, "only a model with one input can stream it, this one has 2"),
    (_skip, "input 'x' cannot be streamed: it is read again after the first stage"),
    (lambda path: save_onnx(path, "resize", [helper.make_node("Softmax", ["x"], ["y"], axis=2)],
                            [_value("x", [1, 32, 32])], [_value("y", [1, 32, 32])], []), "cannot be streamed"),
])
def test_an_input_that_cannot_be_streamed_is_refused(tmp_path, require_host_library, build, reason):
    from tigris.runtime import RuntimeError, Session

    path, out = build(tmp_path), tmp_path / "out.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(path), "-m", "8K", "-m", "8M", "--stream-input",
                                      "-o", str(out)])
    assert result.exit_code == 1 and reason in result.output
    assert not out.exists()
    # The runtime refuses a plan that claims it.
    plan = emit_binary_bytes(plan_model(path, ("8K", "8M")))
    *fields, flags = HEADER_STRUCT.unpack_from(plan)
    out.write_bytes(HEADER_STRUCT.pack(*fields, flags | FLAG_STREAM_INPUT) + plan[HEADER_STRUCT.size:])
    with pytest.raises(RuntimeError, match="outside its band"):
        Session(out)


def test_the_command_line_records_the_choice(tmp_path):
    out = tmp_path / "out.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(_convs(tmp_path)), "-m", "4K", "-m", "8M",
                                      "--stream-input", "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert read_binary_plan(out.read_bytes())["stream_input"]
