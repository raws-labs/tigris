"""Regression tests for ONNX spatial attributes omitted at their default or at their limits."""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from click.testing import CliRunner
from onnx import TensorProto, helper, numpy_helper

from tigris.cli import cli
from tigris.emitters.binary.reader import read_binary_plan
from tigris.emitters.binary.writer import emit_binary_bytes
from tigris.pipeline import plan_model
from tigris.runtime import Session

from conftest import save_onnx


def test_onnx_default_conv_stride_and_dilation_emit_as_one(tmp_path):
    model_input = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [1, 1, 5, 5]
    )
    model_output = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, [1, 1, 4, 4]
    )
    weights = numpy_helper.from_array(
        np.ones((1, 1, 2, 2), dtype=np.float32), "weights"
    )
    path = save_onnx(tmp_path, "default_spatial_attrs",
                     [helper.make_node("Conv", ["input", "weights"], ["output"])], [model_input],
                     [model_output], [weights], ir_version=8)

    plan = read_binary_plan(emit_binary_bytes(plan_model(path, (4096,))))

    assert plan["ops"][0]["spatial"]["stride_h"] == 1
    assert plan["ops"][0]["spatial"]["stride_w"] == 1
    assert plan["ops"][0]["spatial"]["dilation_h"] == 1
    assert plan["ops"][0]["spatial"]["dilation_w"] == 1
    assert plan["ops"][0]["spatial"]["kernel_h"] == 2
    assert plan["ops"][0]["spatial"]["kernel_w"] == 2


def _compile_and_compare(tmp_path, shape, kernel, budgets, **attrs):
    """Compile a biased float convolution; where a plan came out, run it
    against ONNX Runtime. Returns the command's result."""
    rng = np.random.default_rng(43)
    constants = [numpy_helper.from_array(rng.normal(0, 0.1, kernel).astype(np.float32), "w"),
                 numpy_helper.from_array(rng.normal(0, 1, kernel[0]).astype(np.float32), "b")]
    model = onnx.shape_inference.infer_shapes(helper.make_model(helper.make_graph(
        [helper.make_node("Conv", ["x", "w", "b"], ["y"], name="conv", **attrs)], "conv",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)], constants),
        opset_imports=[helper.make_opsetid("", 13)], ir_version=8))
    source, plan = tmp_path / "conv.onnx", tmp_path / "conv.tgrs"
    onnx.save(model, source)
    options = [part for budget in budgets for part in ("-m", budget)]
    result = CliRunner().invoke(cli, ["compile", str(source), *options, "-o", str(plan)])
    if result.exit_code == 0:
        x = rng.uniform(-1, 1, shape).astype(np.float32)
        (expected,) = ort.InferenceSession(
            model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})
        with Session(plan) as session:
            actual = session.run({"x": np.moveaxis(x, 1, -1).copy()})["y"]
        np.testing.assert_allclose(np.moveaxis(actual, -1, 1), expected, rtol=1e-5, atol=1e-5)
    return result


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("shape,kernel,pads", [
    ((1, 2, 600), (3, 2, 20), [0, 20]), ((1, 2, 600), (3, 2, 20), [60, 60]),
    ((1, 2, 40, 12), (3, 2, 3, 3), [0, 0, 9, 0]), ((1, 2, 12, 40), (3, 2, 3, 3), [0, 9, 0, 9]),
], ids=["length", "both_ends", "height", "width"])
@pytest.mark.parametrize("fast", ["900", "1200", "2400", "64K"])
def test_a_plan_with_more_padding_than_kernel_runs(tmp_path, shape, kernel, pads, fast):
    # Bands of output rows that read padding alone have no input row to load.
    result = _compile_and_compare(tmp_path, shape, kernel, [fast, "256K"], pads=pads)
    assert result.exit_code == 0 or "does not fit" in result.output


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("shape,kernel,fast,attrs", [
    ((1, 1, 640), (4, 1, 256), "5K", dict(strides=[128])),
    ((1, 2, 700), (3, 2, 600), "6K", dict(pads=[199, 199])),
    ((1, 3, 900), (3, 1, 300), "6K", dict(group=3, strides=[64], dilations=[2], pads=[10, 0])),
    ((1, 2, 6, 400), (3, 2, 3, 257), "12K", dict(pads=[1, 128, 1, 128], strides=[1, 2])),
], ids=["spectrogram", "three_parts", "depthwise_dilated", "width"])
def test_a_float_kernel_past_its_plan_field_runs_in_parts(tmp_path, shape, kernel, fast, attrs):
    for budgets in (["256K"], [fast, "256K"]):
        result = _compile_and_compare(tmp_path, shape, kernel, budgets, **attrs)
        assert result.exit_code == 0, result.output
