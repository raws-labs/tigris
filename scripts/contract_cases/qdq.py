"""Cases for quantized (QDQ) graphs."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .common import ContractCase, _model, _qdq, _qdq_operator_model, _qparams, _scalars, _vi


def _qdq_bilinear_upsample_case() -> ContractCase:
    """Int8 bilinear upsampling in bands, with different input and output scales.

    The four samples are mixed in the real domain and requantized, so an
    output scale that differed from the input's and went unapplied would be
    off by far more than rounding.
    """
    channels, side = 4, 8
    rng = np.random.default_rng(23)
    data = rng.uniform(-2.0, 2.0, size=(1, channels, side, side)).astype(np.float32)
    initializers = _scalars(inp=(0.02, 3), out=(0.013, -5)) + [
        numpy_helper.from_array(np.array([], dtype=np.float32), "roi"),
        numpy_helper.from_array(np.array([1, 1, 2, 2], dtype=np.float32), "scales"),
    ]
    nodes = [
        *_qdq("input", "inp_s", "inp_z", "x"),
        helper.make_node("Resize", ["x", "roi", "scales"], ["raw"], mode="linear"),
        *_qdq("raw", "out_s", "out_z", "output"),
    ]
    model = _model(
        "int8_bilinear_upsample", nodes,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, channels, side, side])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, channels, 2 * side, 2 * side])],
        initializers,
    )
    return ContractCase("int8_bilinear_upsample", model, copy.deepcopy(model), {"input": data},
                        ("ResizeLinear",), mem_budget="512", expect_tiled=True)


def _quantized_batchnorm_case() -> ContractCase:
    """A quantized Conv followed by an unfolded float BatchNormalization.

    The BN sits between the Conv and the output quantization with a mixed-sign
    gamma, so the fold has to move it into the int8 weights, their per-channel
    scales and the int32 bias instead of dropping it.
    """
    rng = np.random.default_rng(31)
    channels = 4
    weight = (rng.normal(size=(channels, 3, 3, 3)) * 0.3).astype(np.float32)
    bias = np.round(rng.normal(size=channels) * 400).astype(np.int32)
    initializers = [
        numpy_helper.from_array(weight, "weight"),
        numpy_helper.from_array(bias, "bias_q"),
        numpy_helper.from_array(np.array(0.02 * 0.01, dtype=np.float32), "b_s"),
        numpy_helper.from_array(np.array(0, dtype=np.int32), "b_z"),
        numpy_helper.from_array(np.array([1.5, -0.75, 0.5, -2.0], dtype=np.float32), "gamma"),
        numpy_helper.from_array(np.array([0.1, -0.2, 0.3, 0.0], dtype=np.float32), "beta"),
        numpy_helper.from_array(np.array([0.05, -0.1, 0.0, 0.2], dtype=np.float32), "mean"),
        numpy_helper.from_array(np.array([0.5, 1.0, 2.0, 0.25], dtype=np.float32), "var"),
    ] + _scalars(inp=(0.02, 0), w=(0.01, 0), out=(0.04, 3))
    nodes = [
        *_qdq("input", "inp_s", "inp_z", "x"),
        *_qdq("weight", "w_s", "w_z", "wdq"),
        helper.make_node("DequantizeLinear", ["bias_q", "b_s", "b_z"], ["bdq"]),
        helper.make_node("Conv", ["x", "wdq", "bdq"], ["raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("BatchNormalization", ["raw", "gamma", "beta", "mean", "var"], ["normed"]),
        *_qdq("normed", "out_s", "out_z", "output"),
    ]
    model = _model(
        "int8_conv_batchnorm", nodes,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, channels, 8, 8])],
        initializers,
    )
    data = rng.uniform(-1.0, 1.0, size=(1, 3, 8, 8)).astype(np.float32)
    return ContractCase("int8_conv_batchnorm", model, copy.deepcopy(model), {"input": data}, ("Conv",))


def _quantized_boundary_case() -> ContractCase:
    """A model that takes and returns uint8, the way a camera pipeline does.

    The input is dequantized straight off the graph input and the output is
    the QuantizeLinear itself, with no float anywhere at the boundary. Both
    fold onto int8 tensors whose declared interface stays uint8.
    """
    rng = np.random.default_rng(24)
    weight = (rng.normal(size=(4, 3, 3, 3)) * 0.3).astype(np.float32)
    initializers = [
        numpy_helper.from_array(weight, "weight"),
        numpy_helper.from_array(np.array(1.0 / 255.0, dtype=np.float32), "img_s"),
        numpy_helper.from_array(np.array(0, dtype=np.uint8), "img_z"),
        numpy_helper.from_array(np.array(0.02, dtype=np.float32), "out_s"),
        numpy_helper.from_array(np.array(100, dtype=np.uint8), "out_z"),
    ] + _scalars(w=(0.01, 0))
    nodes = [
        helper.make_node("DequantizeLinear", ["image", "img_s", "img_z"], ["x"]),
        *_qdq("weight", "w_s", "w_z", "wdq"),
        helper.make_node("Conv", ["x", "wdq"], ["raw"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("QuantizeLinear", ["raw", "out_s", "out_z"], ["mask"]),
    ]
    model = _model(
        "uint8_boundary", nodes,
        [helper.make_tensor_value_info("image", TensorProto.UINT8, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("mask", TensorProto.UINT8, [1, 4, 8, 8])],
        initializers,
    )
    data = rng.integers(0, 256, size=(1, 3, 8, 8)).astype(np.uint8)
    return ContractCase("uint8_boundary", model, copy.deepcopy(model), {"image": data}, ("Conv",))


def _int8_interface_case() -> ContractCase:
    """A float-declared QDQ Conv and Relu compiled with the int8 interface.

    The reference is the same graph without the input QuantizeLinear and the
    output DequantizeLinear, so it takes and returns the int8 tensors the plan
    exposes. Input and weight scales multiply to the output scale and the
    weights are whole steps, so requantization rounds nothing and the int8
    values match bit for bit.
    """
    rng = np.random.default_rng(26)
    weight = rng.integers(-1, 2, size=(4, 3, 3, 3)).astype(np.float32) * 0.25
    initializers = [numpy_helper.from_array(weight, "weight")] + _scalars(
        inp=(0.25, 3), w=(0.25, 0), out=(0.0625, -7))
    body = [
        *_qdq("weight", "w_s", "w_z", "wdq"),
        helper.make_node("Conv", ["x", "wdq"], ["conv"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["conv"], ["raw"]),
    ]

    def build(dtype: int, nodes: list[onnx.NodeProto]) -> onnx.ModelProto:
        return _model(f"int8_interface_{'int8' if dtype == TensorProto.INT8 else 'float'}", nodes,
                      [_vi("input", [1, 3, 8, 8], dtype)], [_vi("output", [1, 4, 8, 8], dtype)],
                      initializers)

    compile_model = build(TensorProto.FLOAT, [
        *_qdq("input", "inp_s", "inp_z", "x", "input_q"), *body,
        *_qdq("raw", "out_s", "out_z", "output", "output_q")])
    reference_model = build(TensorProto.INT8, [
        helper.make_node("DequantizeLinear", ["input", "inp_s", "inp_z"], ["x"]), *body,
        helper.make_node("QuantizeLinear", ["raw", "out_s", "out_z"], ["output"])])
    data = rng.integers(-40, 40, size=(1, 3, 8, 8)).astype(np.int8)
    data[0, 0, 0, :2] = (-128, 127)
    return ContractCase("int8_interface_conv_relu", compile_model, reference_model, {"input": data},
                        ("Conv",), int8_io=True, exact=True, reference_unoptimized=True)


def _qdq_conv1d_case() -> ContractCase:
    """An int8 Conv1D, whose kernel requantizes its int32 accumulator.

    The scales are chosen so the effective scale (0.03125) and the raw output
    scale (0.5) differ by a factor of sixteen: an output requantized with the
    wrong one of the two is off by tens of quantization steps, not by rounding.
    """
    shape = [1, 1, 8]
    initializers = [
        numpy_helper.from_array(np.array(0.25, dtype=np.float32), "in_scale"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "in_zero_point"),
        numpy_helper.from_array(np.array(0.5, dtype=np.float32), "out_scale"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "out_zero_point"),
        numpy_helper.from_array(
            np.full((1, 1, 3), 0.5, dtype=np.float32), "weight"),
        numpy_helper.from_array(
            np.array(0.0625, dtype=np.float32), "weight_scale"),
        numpy_helper.from_array(
            np.array(0, dtype=np.int8), "weight_zero_point"),
    ]
    nodes = [
        helper.make_node(
            "QuantizeLinear", ["input", "in_scale", "in_zero_point"], ["iq"]),
        helper.make_node(
            "DequantizeLinear", ["iq", "in_scale", "in_zero_point"], ["idq"]),
        helper.make_node(
            "QuantizeLinear",
            ["weight", "weight_scale", "weight_zero_point"], ["wq"]),
        helper.make_node(
            "DequantizeLinear",
            ["wq", "weight_scale", "weight_zero_point"], ["wdq"]),
        helper.make_node(
            "Conv", ["idq", "wdq"], ["raw"], kernel_shape=[3], pads=[1, 1]),
        helper.make_node(
            "QuantizeLinear", ["raw", "out_scale", "out_zero_point"], ["oq"]),
        helper.make_node(
            "DequantizeLinear",
            ["oq", "out_scale", "out_zero_point"], ["output"]),
    ]
    compile_model = _model(
        "qdq_conv1d",
        nodes,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)],
        initializers,
    )
    return ContractCase(
        "int8_conv1d",
        compile_model,
        compile_model,
        {"input": np.array(
            [[[-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5]]],
            dtype=np.float32)},
        ("Conv1D",),
    )


def _qdq_subtract_case() -> ContractCase:
    """A QDQ Sub of two quantized activations.

    Both operands arrive from DequantizeLinear, so the difference is taken in
    the integer domain and requantized the way TFLite does it. The reference
    evaluates the same graph, so a sign or scale error in the shared Add/Sub
    path shows up here rather than in the float case.
    """
    shape = [1, 1, 4, 4]
    model_input = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, shape)
    model_output = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, shape)
    initializers = [
        numpy_helper.from_array(np.array([0.25], dtype=np.float32), "io_scale"),
        numpy_helper.from_array(np.array([0], dtype=np.int8), "io_zero_point"),
        numpy_helper.from_array(np.array([0.25], dtype=np.float32), "out_scale"),
        numpy_helper.from_array(np.array([-8], dtype=np.int8), "out_zero_point"),
        numpy_helper.from_array(np.array([[[[0.5]]]], dtype=np.float32), "weight"),
        numpy_helper.from_array(
            np.array([0.25], dtype=np.float32), "weight_scale"),
        numpy_helper.from_array(
            np.array([0], dtype=np.int8), "weight_zero_point"),
    ]
    nodes = [
        helper.make_node(
            "QuantizeLinear", ["input", "io_scale", "io_zero_point"], ["input_q"]),
        helper.make_node(
            "DequantizeLinear", ["input_q", "io_scale", "io_zero_point"],
            ["input_dq"]),
        helper.make_node(
            "QuantizeLinear", ["weight", "weight_scale", "weight_zero_point"],
            ["weight_q"]),
        helper.make_node(
            "DequantizeLinear", ["weight_q", "weight_scale", "weight_zero_point"],
            ["weight_dq"]),
        helper.make_node("Conv", ["input_dq", "weight_dq"], ["branch"]),
        helper.make_node(
            "QuantizeLinear", ["branch", "io_scale", "io_zero_point"],
            ["branch_q"]),
        helper.make_node(
            "DequantizeLinear", ["branch_q", "io_scale", "io_zero_point"],
            ["branch_dq"]),
        helper.make_node("Sub", ["input_dq", "branch_dq"], ["difference"]),
        helper.make_node(
            "QuantizeLinear", ["difference", "out_scale", "out_zero_point"],
            ["output_q"]),
        helper.make_node(
            "DequantizeLinear", ["output_q", "out_scale", "out_zero_point"],
            ["output"]),
    ]
    compile_model = _model(
        "qdq_subtract", nodes, [model_input], [model_output], initializers)
    input_data = np.linspace(
        -2.0, 1.75, 16, dtype=np.float32).reshape(shape)
    return ContractCase(
        "int8_subtract",
        compile_model,
        compile_model,
        {"input": input_data},
        ("Conv", "Sub"),
    )


def _qdq_rescale_passthrough_case(*, op_type: str) -> ContractCase:
    """A value-preserving int8 operator whose output rescales.

    Relu, Relu6, Reshape and nearest Resize all carry a value through
    unchanged, so each has to requantize when its output encoding differs
    from its input's.
    One case each, with an output scale and zero point deliberately unlike the
    input's, which is what a quantizer that assigns per-tensor scales
    independently produces.
    """
    c, s = 4, 8
    in_scale, out_scale = 0.05, 0.08
    initializers = [
        numpy_helper.from_array(np.array(in_scale, dtype=np.float32), "in_s"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "in_z"),
        numpy_helper.from_array(np.array(out_scale, dtype=np.float32), "out_s"),
        numpy_helper.from_array(np.array(-3, dtype=np.int8), "out_z"),
    ]
    out_shape = [1, c, s, s]
    if op_type == "Relu":
        body = [helper.make_node("Relu", ["idq"], ["raw"])]
    elif op_type == "Relu6":
        initializers += [
            numpy_helper.from_array(np.array(0.0, dtype=np.float32), "lo"),
            numpy_helper.from_array(np.array(6.0, dtype=np.float32), "hi"),
        ]
        body = [helper.make_node("Clip", ["idq", "lo", "hi"], ["raw"])]
    elif op_type == "Reshape":
        initializers.append(numpy_helper.from_array(
            np.array([1, c, s * s], dtype=np.int64), "newshape"))
        body = [helper.make_node("Reshape", ["idq", "newshape"], ["raw"])]
        out_shape = [1, c, s * s]
    else:
        initializers.append(numpy_helper.from_array(
            np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), "scales"))
        body = [helper.make_node(
            "Resize", ["idq", "", "scales"], ["raw"], mode="nearest",
            coordinate_transformation_mode="asymmetric", nearest_mode="floor")]
        out_shape = [1, c, 2 * s, 2 * s]
    nodes = [
        helper.make_node("QuantizeLinear", ["input", "in_s", "in_z"], ["iq"]),
        helper.make_node("DequantizeLinear", ["iq", "in_s", "in_z"], ["idq"]),
    ] + body + [
        helper.make_node("QuantizeLinear", ["raw", "out_s", "out_z"], ["oq"]),
        helper.make_node(
            "DequantizeLinear", ["oq", "out_s", "out_z"], ["output"]),
    ]
    compile_model = _model(
        f"qdq_rescale_{op_type.lower()}",
        nodes,
        [helper.make_tensor_value_info(
            "input", TensorProto.FLOAT, [1, c, s, s])],
        [helper.make_tensor_value_info(
            "output", TensorProto.FLOAT, out_shape)],
        initializers,
    )
    rng = np.random.default_rng(5)
    data = (rng.integers(-100, 100, size=(1, c, s, s)).astype(np.float32)
            * in_scale)
    return ContractCase(
        f"int8_rescale_{op_type.lower()}",
        compile_model,
        compile_model,
        {"input": data},
        (op_type,),
    )


def _qdq_max_pool_rescale_case() -> ContractCase:
    """An int8 MaxPool whose output declares a different quantization.

    A maximum preserves the value, not its encoding. Written in the input's
    encoding, a pool whose quantizer assigned a different output scale comes
    back wrong by tens of steps with no error.
    """
    c, s = 4, 9
    in_scale, out_scale = 0.05, 0.08
    initializers = [
        numpy_helper.from_array(np.array(in_scale, dtype=np.float32), "in_s"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "in_z"),
        numpy_helper.from_array(np.array(out_scale, dtype=np.float32), "out_s"),
        numpy_helper.from_array(np.array(-3, dtype=np.int8), "out_z"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["input", "in_s", "in_z"], ["iq"]),
        helper.make_node("DequantizeLinear", ["iq", "in_s", "in_z"], ["idq"]),
        helper.make_node(
            "MaxPool", ["idq"], ["raw"], kernel_shape=[3, 3], strides=[1, 1],
            pads=[1, 1, 1, 1]),
        helper.make_node("QuantizeLinear", ["raw", "out_s", "out_z"], ["oq"]),
        helper.make_node(
            "DequantizeLinear", ["oq", "out_s", "out_z"], ["output"]),
    ]
    compile_model = _model(
        "qdq_max_pool_rescale",
        nodes,
        [helper.make_tensor_value_info(
            "input", TensorProto.FLOAT, [1, c, s, s])],
        [helper.make_tensor_value_info(
            "output", TensorProto.FLOAT, [1, c, s, s])],
        initializers,
    )
    rng = np.random.default_rng(5)
    data = (rng.integers(-100, 100, size=(1, c, s, s)).astype(np.float32)
            * in_scale)
    return ContractCase(
        "int8_max_pool_rescale",
        compile_model,
        compile_model,
        {"input": data},
        ("MaxPool",),
    )


def _qdq_erf_case() -> ContractCase:
    """The int8 sibling of _erf_case, through a lookup table."""
    shape = [1, 3, 8]
    initializers = [
        numpy_helper.from_array(np.array(0.03, dtype=np.float32), "in_scale"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "in_zero_point"),
        numpy_helper.from_array(np.array(0.01, dtype=np.float32), "out_scale"),
        numpy_helper.from_array(np.array(-5, dtype=np.int8), "out_zero_point"),
    ]
    nodes = [
        helper.make_node(
            "QuantizeLinear", ["input", "in_scale", "in_zero_point"], ["iq"]),
        helper.make_node(
            "DequantizeLinear", ["iq", "in_scale", "in_zero_point"], ["idq"]),
        helper.make_node("Erf", ["idq"], ["raw"]),
        helper.make_node(
            "QuantizeLinear", ["raw", "out_scale", "out_zero_point"], ["oq"]),
        helper.make_node(
            "DequantizeLinear",
            ["oq", "out_scale", "out_zero_point"], ["output"]),
    ]
    compile_model = _model(
        "qdq_erf",
        nodes,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)],
        initializers,
    )
    data = np.linspace(
        -2.0, 2.0, int(np.prod(shape)), dtype=np.float32
    ).reshape(shape)
    return ContractCase(
        "int8_erf", compile_model, compile_model, {"input": data}, ("Erf",))


def _qdq_gelu_case(approximate: str, shape: list[int], *, two_dimensional=False) -> ContractCase:
    case = _qdq_erf_case()
    model = copy.deepcopy(case.compile_model)
    model.opset_import[0].version = 20
    for value in (*model.graph.input, *model.graph.output):
        value.type.tensor_type.shape.ClearField("dim")
        for extent in shape:
            value.type.tensor_type.shape.dim.add().dim_value = extent
    for node in model.graph.node:
        if node.op_type == "Erf":
            node.op_type = "Gelu"
            node.attribute.append(helper.make_attribute("approximate", approximate))
    onnx.checker.check_model(model)
    data = np.linspace(-2.0, 2.0, int(np.prod(shape)), dtype=np.float32).reshape(shape)
    return ContractCase(
        f"int8_gelu_{approximate}_{len(shape)}d_{int(two_dimensional)}", model, model,
        {"input": data}, ("Gelu",), mem_budget="128", slow_budget="32K", expect_tiled=True,
        expect_2d=two_dimensional, exact_untiled=True)


def _qdq_hard_sigmoid_case(name: str, alpha: float | None, beta: float | None,
                           inp: tuple[float, int], out: tuple[float, int]) -> ContractCase:
    """DequantizeLinear, HardSigmoid and QuantizeLinear in bands, byte for byte
    as ONNX Runtime evaluates them: the input spans every int8 code twice."""
    shape = [1, 8, 8, 8]
    attrs = {key: value for key, value in (("alpha", alpha), ("beta", beta)) if value is not None}
    nodes = [
        *_qdq("input", "inp_s", "inp_z", "x"),
        helper.make_node("HardSigmoid", ["x"], ["raw"], **attrs),
        *_qdq("raw", "out_s", "out_z", "output"),
    ]
    model = _model(
        f"int8_hard_sigmoid_{name}", nodes,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)],
        _scalars(inp=inp, out=out),
    )
    codes = np.tile(np.arange(-128, 128, dtype=np.float32), 2) - np.float32(inp[1])
    data = (codes * np.float32(inp[0])).astype(np.float32).reshape(shape)
    return ContractCase(
        f"int8_hard_sigmoid_{name}", model, model, {"input": data}, ("HardSigmoid",),
        mem_budget="128", slow_budget="32K", expect_tiled=True, exact_untiled=True,
        reference_unoptimized=True, exact=True)


def _qdq_conv_hard_sigmoid_case(*, clamped: bool) -> ContractCase:
    """A Conv whose result only its HardSigmoid's encoding states, as PT2E
    writes the pair. The HardSigmoid's alpha and beta fold into the Conv; an
    output encoding past [0, 1] keeps a clamp, one within it leaves int8
    saturation to clamp."""
    channels, side = 8, 12
    rng = np.random.default_rng(29)
    weight = (rng.normal(size=(channels, channels, 3, 3)) * 0.3).astype(np.float32)
    data = rng.uniform(-1.0, 1.0, size=(1, channels, side, side)).astype(np.float32)
    out = (0.008, -28) if clamped else (1.0 / 255.0, -128)
    nodes = [
        *_qdq("input", "inp_s", "inp_z", "x"),
        *_qdq("weight", "w_s", "w_z", "wdq"),
        helper.make_node("Conv", ["x", "wdq"], ["conv"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("HardSigmoid", ["conv"], ["raw"], alpha=1.0 / 6.0, beta=0.5),
        *_qdq("raw", "out_s", "out_z", "output"),
    ]
    label = f"int8_conv_hard_sigmoid_{'clamped' if clamped else 'saturated'}"
    model = _model(
        label, nodes,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, channels, side, side])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, channels, side, side])],
        [numpy_helper.from_array(weight, "weight"), *_scalars(inp=(0.008, 0), w=(0.01, 0), out=out)],
    )
    return ContractCase(label, model, copy.deepcopy(model), {"input": data},
                        ("Conv", "HardSigmoid") if clamped else ("Conv",),
                        mem_budget="512", units=("0+1",) if clamped else (), expect_tiled=True, reference_unoptimized=True,
                        # The kept clamp streams with the Conv as a line-buffered chain.
                        expect_chain=clamped, expect_line_buffered=clamped)


def _qdq_layer_norm_case() -> ContractCase:
    """The int8 sibling of _layer_norm_case.

    A normalization divides by a per-row standard deviation that no fixed
    multiplier stands in for, so the kernel takes its statistics in float from
    the dequantized row and requantizes only the result.
    """
    shape = [1, 12, 16]
    initializers = [
        numpy_helper.from_array(np.array(0.05, dtype=np.float32), "in_scale"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "in_zero_point"),
        numpy_helper.from_array(np.array(0.03, dtype=np.float32), "out_scale"),
        numpy_helper.from_array(np.array(2, dtype=np.int8), "out_zero_point"),
        numpy_helper.from_array(
            np.linspace(0.75, 1.25, shape[-1], dtype=np.float32), "gamma"),
        numpy_helper.from_array(
            np.linspace(-0.2, 0.2, shape[-1], dtype=np.float32), "beta"),
    ]
    nodes = [
        helper.make_node(
            "QuantizeLinear", ["input", "in_scale", "in_zero_point"], ["iq"]),
        helper.make_node(
            "DequantizeLinear", ["iq", "in_scale", "in_zero_point"], ["idq"]),
        helper.make_node(
            "LayerNormalization", ["idq", "gamma", "beta"], ["raw"],
            axis=-1, epsilon=1e-5),
        helper.make_node(
            "QuantizeLinear", ["raw", "out_scale", "out_zero_point"], ["oq"]),
        helper.make_node(
            "DequantizeLinear",
            ["oq", "out_scale", "out_zero_point"], ["output"]),
    ]
    compile_model = _model(
        "qdq_layer_norm",
        nodes,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)],
        initializers,
        opset=17,
    )
    row = np.linspace(-3.0, 3.0, shape[-1], dtype=np.float32)
    gains = (1.0 + 0.1 * np.arange(shape[1], dtype=np.float32))[:, None]
    data = (row[None, None, :] * gains[None, :, :]).astype(np.float32)
    return ContractCase(
        "int8_layer_norm",
        compile_model,
        compile_model,
        {"input": data},
        ("Transpose", "LayerNormalization", "Transpose"),
    )


def _qdq_case(operator: str) -> ContractCase:
    """Build a QDQ Conv, ConvTranspose, or AveragePool model with an int8 ORT reference."""
    weight, attrs = None, {}
    if operator == "Conv":
        output_side, weight = 4, [[[[0.5]]]]
    elif operator == "ConvTranspose":
        # Weight [C_in, C_out, kH, kW] in multiples of its scale; 2 * (4 - 1) + 2 = 8 per axis.
        output_side, weight = 8, [[[[0.5, -0.25], [0.25, 0.75]]]]
        attrs = dict(kernel_shape=[2, 2], strides=[2, 2], pads=[0, 0, 0, 0], group=1)
    else:
        output_side, attrs = 2, dict(kernel_shape=[2, 2], strides=[2, 2])
    model = _qdq_operator_model(
        f"qdq_{operator.lower()}", operator, [1, 1, 4, 4], [1, 1, output_side, output_side],
        (0.25, 0), (0.25, 0), None if weight is None else np.array(weight, dtype=np.float32),
        (0.25, 0), **attrs,
    )
    return ContractCase(
        f"int8_{operator.lower()}", model, model,
        {"input": np.linspace(-1.0, 2.75, 16, dtype=np.float32).reshape(1, 1, 4, 4)},
        (operator,),
    )


def _qdq_add_relu_case() -> ContractCase:
    """A QDQ residual Add whose Relu sits between the Add and its QuantizeLinear.

    This is how an ONNX quantizer writes a ResNet residual block: both Add
    operands arrive from DequantizeLinear, the sum stays on an unquantized edge,
    and the only QuantizeLinear comes after the Relu. The activation therefore
    belongs to the Add's output requantization, and the compiler has to fuse it
    to give the sum a dtype at all. The output zero point is non-zero so the
    fused lower bound is the zero point rather than the natural int8 floor, and
    the input reaches negative sums so the clamp is observable.
    """
    initializers = [
        *_qparams("io_scale", "io_zero_point", [0.25], [0]),
        *_qparams("out_scale", "out_zero_point", [0.25], [-8]),
        numpy_helper.from_array(np.array([[[[0.5]]]], dtype=np.float32), "weight"),
        *_qparams("weight_scale", "weight_zero_point", [0.25], [0]),
    ]
    nodes = [
        *_qdq("input", "io_scale", "io_zero_point", "input_dq", "input_q"),
        *_qdq("weight", "weight_scale", "weight_zero_point", "weight_dq", "weight_q"),
        helper.make_node("Conv", ["input_dq", "weight_dq"], ["branch"]),
        *_qdq("branch", "io_scale", "io_zero_point", "branch_dq", "branch_q"),
        helper.make_node("Add", ["input_dq", "branch_dq"], ["sum"]),
        helper.make_node("Relu", ["sum"], ["activated"]),
        *_qdq("activated", "out_scale", "out_zero_point", "output"),
    ]
    model = _model("qdq_add_relu", nodes, [_vi("input", [1, 1, 4, 4])],
                   [_vi("output", [1, 1, 4, 4])], initializers)
    return ContractCase(
        "int8_add_relu", model, model,
        {"input": np.linspace(-2.0, 1.75, 16, dtype=np.float32).reshape(1, 1, 4, 4)},
        ("Conv", "Add"),
    )


def _qdq_float_section_case(kind: str, terminal: bool, *, tiled: bool = False) -> ContractCase:
    T = TensorProto
    def q(name, s, zp=0, dt=np.int8):
        return [numpy_helper.from_array(np.array(s, np.float32), name + "_s"),
                numpy_helper.from_array(np.array(zp, dt), name + "_z")]
    def qdq(x, name):
        return [helper.make_node("QuantizeLinear", [x, name + "_s", name + "_z"], [x + "_q"]),
                helper.make_node("DequantizeLinear", [x + "_q", name + "_s", name + "_z"], [x + "_dq"])]
    def build(kind, terminal):
        rng = np.random.default_rng(0)
        inits = q("io", 0.25) + q("w", 0.05) + q("o2", 0.25)
        if kind == "gemm":
            X = helper.make_tensor_value_info("input", T.FLOAT, [1, 16])
            w = rng.integers(-60, 60, (8, 16)).astype(np.int8)
            prod = [helper.make_node("Gemm", ["input_dq", "w_dq"], ["p"], transB=1)]
            bias = rng.normal(0, 1, 8).astype(np.float32)
            oshape = [1, 8]
        else:
            X = helper.make_tensor_value_info("input", T.FLOAT, [1, 4, 8, 8])
            w = rng.integers(-60, 60, (8, 4, 3, 3)).astype(np.int8)
            prod = [helper.make_node("Conv", ["input_dq", "w_dq"], ["p"], pads=[1, 1, 1, 1])]
            bias = rng.normal(0, 1, (1, 8, 1, 1)).astype(np.float32)
            oshape = [1, 8, 8, 8]
        inits += [numpy_helper.from_array(w, "wq"), numpy_helper.from_array(bias, "b")]
        nodes = qdq("input", "io") + [helper.make_node("DequantizeLinear", ["wq", "w_s", "w_z"], ["w_dq"])] + prod + qdq("p", "io")
        nodes.append(helper.make_node("Add", ["p_dq", "b"], ["a" if not terminal else "output"]))
        if not terminal:
            nodes += [helper.make_node("QuantizeLinear", ["a", "o2_s", "o2_z"], ["a_q"]),
                      helper.make_node("DequantizeLinear", ["a_q", "o2_s", "o2_z"], ["a_dq"]),
                      helper.make_node("Relu", ["a_dq"], ["r"]),
                      helper.make_node("QuantizeLinear", ["r", "o2_s", "o2_z"], ["r_q"]),
                      helper.make_node("DequantizeLinear", ["r_q", "o2_s", "o2_z"], ["output"])]
        Y = helper.make_tensor_value_info("output", T.FLOAT, oshape)
        m = helper.make_model(helper.make_graph(nodes, "g", [X], [Y], inits), opset_imports=[helper.make_opsetid("", 17)])
        m.ir_version = 8
        onnx.checker.check_model(m)
        return m

    model = build(kind, terminal)
    shape = [1, 16] if kind == "gemm" else [1, 4, 8, 8]
    values = np.random.default_rng(8041).normal(size=shape).astype(np.float32)
    operators = ("Gemm" if kind == "gemm" else "Conv", "Dequantize", "Add")
    if not terminal:
        operators += ("Quantize", "Relu")
    return ContractCase(
        f"qdq_{kind}_{'terminal' if terminal else 'inner'}_float_section{'_tiled' if tiled else ''}",
        model, model, {"input": values}, operators,
        mem_budget="512" if tiled else "128K", slow_budget="8M",
        units=("0+1 2" if terminal else "0+1 2 3+4",) if tiled else (),
        expect_tiled=tiled, expect_chain=tiled, expect_line_buffered=tiled, reference_unoptimized=True,
    )


def _qdq_gemm_bias_add_case() -> ContractCase:
    """A float Add executes after the product rounds and clips."""
    initializers = [
        *_qparams("io_scale", "io_zero_point", [0.25], [0]),
        numpy_helper.from_array(np.array(
            [[0.5, -0.25, 0.75, 0.25], [-0.5, 0.25, 0.5, -0.75]], dtype=np.float32), "weight"),
        # 0.25 * 0.25 = 0.0625 is the bias scale; both values are multiples.
        numpy_helper.from_array(np.array([0.5, -0.25], dtype=np.float32), "bias"),
    ]
    nodes = [
        *_qdq("input", "io_scale", "io_zero_point", "input_dq", "input_q"),
        *_qdq("weight", "io_scale", "io_zero_point", "weight_dq", "weight_q"),
        helper.make_node("Gemm", ["input_dq", "weight_dq"], ["product"], transB=1),
        *_qdq("product", "io_scale", "io_zero_point", "product_dq", "product_q"),
        helper.make_node("Add", ["product_dq", "bias"], ["output"]),
    ]
    compile_model = _model("qdq_gemm_bias_add", nodes, [_vi("input", [1, 4])],
                           [_vi("output", [1, 2])], initializers)
    reference_model = copy.deepcopy(compile_model)
    reference_model.graph.node.append(
        helper.make_node("QuantizeLinear", ["output", "io_scale", "io_zero_point"], ["output_q"]))
    onnx.checker.check_model(reference_model)
    return ContractCase(
        "int8_gemm_bias_add", compile_model, reference_model,
        {"input": np.array([[1.0, -2.0, 0.5, 3.0]], dtype=np.float32)},
        ("Gemm", "Dequantize", "Add"),
    )


def _qdq_matmul_case() -> ContractCase:
    """A quantized rank-2 MatMul, the shape an int8 classifier head takes."""
    initializers = [
        *_qparams("io_scale", "io_zp", [0.25], [0]),
        *_qparams("w_scale", "w_zp", [0.5], [0]),
        numpy_helper.from_array(np.array(
            [[0.5, 1.0, 1.5], [2.0, -0.5, 1.0], [-1.0, 0.5, 2.0], [1.5, -2.0, 0.5]],
            dtype=np.float32), "weight"),
    ]
    nodes = [
        *_qdq("input", "io_scale", "io_zp", "in_dq", "in_q"),
        *_qdq("weight", "w_scale", "w_zp", "w_dq", "w_q"),
        helper.make_node("MatMul", ["in_dq", "w_dq"], ["product"]),
        *_qdq("product", "io_scale", "io_zp", "output"),
    ]
    model = _model("qdq_matmul", nodes, [_vi("input", [1, 4])], [_vi("output", [1, 3])],
                   initializers)
    return ContractCase(
        "int8_matmul", model, model,
        {"input": np.array([[0.5, -1.0, 2.0, -0.25]], dtype=np.float32)},
        ("Gemm",),
    )


def _quint8_activation_case() -> ContractCase:
    """A QDQ Conv whose activations are quantized as uint8.

    That is what the ONNX Runtime quantizer emits by default: uint8
    activations with int8 weights. uint8 value v and int8 value v - 128 denote
    the same real number under zero points that differ by the same 128, so the
    compiler restates the activation in the signed domain the kernels work in.
    The final QuantizeLinear stays int8 so the plan and the reference compare
    on the same footing; every interior activation exercises the shift.
    """
    initializers = [
        *_qparams("u8_scale", "u8_zp", [0.25], [128], np.uint8),
        *_qparams("s8_scale", "s8_zp", [0.25], [0]),
        numpy_helper.from_array(np.array([[[[0.5]]]], dtype=np.float32), "weight"),
        *_qparams("w_scale", "w_zp", [0.25], [0]),
    ]
    nodes = [
        *_qdq("input", "u8_scale", "u8_zp", "in_dq", "in_q"),
        *_qdq("weight", "w_scale", "w_zp", "w_dq", "w_q"),
        helper.make_node("Conv", ["in_dq", "w_dq"], ["conv"]),
        # An interior uint8 activation between the two operators.
        *_qdq("conv", "u8_scale", "u8_zp", "conv_dq", "conv_q"),
        helper.make_node("Relu", ["conv_dq"], ["activated"]),
        *_qdq("activated", "s8_scale", "s8_zp", "output"),
    ]
    model = _model("quint8_activation", nodes, [_vi("input", [1, 1, 4, 4])],
                   [_vi("output", [1, 1, 4, 4])], initializers)
    return ContractCase(
        "quint8_activation", model, model,
        {"input": np.linspace(-1.0, 2.75, 16, dtype=np.float32).reshape(1, 1, 4, 4)},
        ("Conv", "Relu"),
    )


def _qdq_convtranspose_per_channel_case() -> ContractCase:
    """Per-channel int8 QDQ ConvTranspose with multiple output channels.

    ONNX ConvTranspose weight is [C_in, C_out, kH, kW], so per-output-channel
    weight quantization uses axis=1 with a length-C_out scale vector, NOT
    axis=0 as for Conv (whose weight is [C_out, C_in, kH, kW]). This case uses
    C_in=2, C_out=3 with a distinct per-channel weight scale so a wrong
    output-channel axis anywhere in the int8 requant path (the effective-scale
    indexing) would diverge from the ORT reference beyond one LSB. Matched to
    one LSB like the other int8 cases.
    """
    c_in, c_out = 2, 3
    input_shape = [1, c_in, 4, 4]
    rng = np.random.default_rng(31)
    weight = rng.normal(0.0, 0.2, size=(c_in, c_out, 2, 2)).astype(np.float32)
    # The weight scales differ per output channel, so a swapped axis mismatches every channel.
    model = _qdq_operator_model(
        "qdq_convtranspose_per_channel", "ConvTranspose", input_shape, [1, c_out, 8, 8],
        ([0.25], [0]), ([0.05], [0]), weight, ([0.02, 0.03, 0.015], [0] * c_out), weight_axis=1,
        kernel_shape=[2, 2], strides=[2, 2], pads=[0, 0, 0, 0], group=1,
    )
    return ContractCase(
        "int8_convtranspose_per_channel", model, model,
        {"input": rng.uniform(-1.0, 1.0, size=input_shape).astype(np.float32)},
        ("ConvTranspose",),
    )


def _tie_values(scale: float) -> np.ndarray:
    """Exact ties (k + 0.5) * scale of both signs, from inside the int8 range to
    beyond its clamp, with the float32 values just below and just above each."""
    ties = (np.arange(-140, 140, dtype=np.float32) + np.float32(0.5)) * np.float32(scale)
    return np.concatenate([ties, np.nextafter(ties, np.float32(-np.inf)),
                           np.nextafter(ties, np.float32(np.inf))]).astype(np.float32)


def _qdq_input_ties_case() -> ContractCase:
    """A float32 model input quantized at exact ties and their neighbors.

    The Transpose between two equal encodings moves every level unchanged, so
    the int8 output is the input's quantization itself, compared byte for byte
    with ONNX Runtime's QuantizeLinear, which rounds ties to even. The scale is
    a power of two, so a division and a multiplication by its reciprocal agree.
    """
    scale, zero_point = 2.0 ** -4, -3
    values = _tie_values(scale)
    scaled = values / np.float32(scale)
    split = np.rint(scaled) != np.trunc(scaled + np.copysign(np.float32(0.5), scaled))
    assert np.count_nonzero(split & (values < 0)) > 0 and np.count_nonzero(split & (values > 0)) > 0
    count = values.size // 2
    shape = [2, count]
    nodes = [
        *_qdq("input", "s", "z", "x"),
        helper.make_node("Transpose", ["x"], ["raw"], perm=[1, 0]),
        helper.make_node("QuantizeLinear", ["raw", "s", "z"], ["output"]),
    ]
    model = _model("qdq_input_ties", nodes, [_vi("input", shape)],
                   [_vi("output", [count, 2], TensorProto.INT8)],
                   _qparams("s", "z", scale, zero_point))
    return ContractCase("int8_input_ties", model, copy.deepcopy(model),
                        {"input": values.reshape(shape)}, ("Transpose",),
                        mem_budget="64K", exact=True, reference_unoptimized=True)


def _qdq_quantize_ties_case() -> ContractCase:
    """A float32 result quantized inside the graph at exact ties.

    A non-uniform float constant keeps the Add in float32 between a
    Dequantize and a Quantize. Inputs on the 2^-5 grid plus odd multiples of
    2^-5 sum exactly, so the Quantize at 2^-4 meets ties of both signs and
    values beyond the clamp; its int8 output is compared byte for byte with
    ONNX Runtime.
    """
    count = 280
    levels = np.arange(-count // 2, count // 2, dtype=np.float32)
    values = (levels * np.float32(2.0 ** -5)).reshape(1, count)
    odd = (2 * np.random.default_rng(57).integers(-160, 160, count) + 1).astype(np.float32)
    constant = (odd * np.float32(2.0 ** -5)).reshape(1, count)
    nodes = [
        *_qdq("input", "in_s", "in_z", "x"),
        helper.make_node("Add", ["x", "constant"], ["sum"]),
        helper.make_node("QuantizeLinear", ["sum", "out_s", "out_z"], ["output"]),
    ]
    initializers = [*_qparams("in_s", "in_z", 2.0 ** -5, 0), *_qparams("out_s", "out_z", 2.0 ** -4, 5),
                    numpy_helper.from_array(constant, "constant")]
    model = _model("qdq_quantize_ties", nodes, [_vi("input", [1, count])],
                   [_vi("output", [1, count], TensorProto.INT8)], initializers)
    return ContractCase("int8_quantize_ties", model, copy.deepcopy(model), {"input": values},
                        ("Dequantize", "Add", "Quantize"),
                        mem_budget="64K", exact=True, reference_unoptimized=True)


def _qdq_conv_relu6_ceiling_case() -> ContractCase:
    """A QDQ Conv and Clip(0, 6) at output scale 0.48, which the Conv absorbs.

    6 / 0.48 is 12.5 in float32, and ONNX Runtime's QuantizeLinear rounds it
    to even, so every output at or above 6 is code 12. Input and weight scales
    multiply to the output scale and the weights are whole steps, so each
    accumulator is its output code and only the ceiling clamps it.
    """
    rng = np.random.default_rng(48)
    steps = rng.integers(-1, 2, size=(4, 3, 1, 1))
    initializers = [
        numpy_helper.from_array(steps.astype(np.float32) * np.float32(2.0), "weight"),
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), "low"),
        numpy_helper.from_array(np.array(6.0, dtype=np.float32), "high"),
    ] + _scalars(inp=(0.24, 0), w=(2.0, 0), out=(0.48, 0))
    body = [
        *_qdq("weight", "w_s", "w_z", "wdq"),
        helper.make_node("Conv", ["x", "wdq"], ["conv"], kernel_shape=[1, 1]),
        helper.make_node("Clip", ["conv", "low", "high"], ["raw"]),
    ]

    def build(dtype: int, nodes: list[onnx.NodeProto]) -> onnx.ModelProto:
        return _model(f"qdq_conv_relu6_ceiling_{'int8' if dtype == TensorProto.INT8 else 'float'}",
                      nodes, [_vi("input", [1, 3, 8, 8], dtype)], [_vi("output", [1, 4, 8, 8], dtype)],
                      initializers)

    compile_model = build(TensorProto.FLOAT, [
        *_qdq("input", "inp_s", "inp_z", "x", "input_q"), *body,
        *_qdq("raw", "out_s", "out_z", "output", "output_q")])
    reference_model = build(TensorProto.INT8, [
        helper.make_node("DequantizeLinear", ["input", "inp_s", "inp_z"], ["x"]), *body,
        helper.make_node("QuantizeLinear", ["raw", "out_s", "out_z"], ["output"])])
    data = rng.integers(-40, 40, size=(1, 3, 8, 8)).astype(np.int8)
    codes = np.einsum("oc,nchw->nohw", steps[:, :, 0, 0], data.astype(np.int64))
    assert np.count_nonzero(codes == 12) and np.count_nonzero(codes > 12)
    return ContractCase("int8_conv_relu6_ceiling", compile_model, reference_model, {"input": data},
                        ("Conv",), int8_io=True, exact=True, reference_unoptimized=True)


def _tflite_relu6_ceiling_case() -> ContractCase:
    """An int8 FULLY_CONNECTED with a fused RELU6 at output scale 0.8, compared
    byte for byte with the outputs TFLite recorded for one of its samples.

    6 / 0.8 is exactly 7.5 in float32, which TFLite rounds away from zero, so
    the ceiling is code 8.
    """
    from tigris.frontends import tflite

    path = Path(__file__).resolve().parents[2] / "tests/fixtures/tflite/ops/fully_connected_relu6.tflite"
    model = tflite.to_onnx(path.read_bytes(), path.stem)
    samples = np.load(path.with_suffix(".npz"))
    expected = samples["output_0"][0]
    assert np.count_nonzero(expected == 8)
    return ContractCase("tflite_fully_connected_relu6", model, model,
                        {model.graph.input[0].name: samples["input_0"][0]}, ("Gemm",),
                        exact=True, recorded_outputs=(expected,))


def _qdq_relu6_ceiling_ties_case() -> ContractCase:
    """A standalone int8 Clip(0, 6) whose ceiling is a tie.

    The Clip reads the dequantized model input, so nothing precedes it to fuse
    into. At scale 0.48, 6.0 is 12.5 steps, which ONNX Runtime's QuantizeLinear
    rounds to 12, so every input at or above the ceiling becomes 12; the int8
    output is compared byte for byte.
    """
    scale = 0.48
    codes = np.array([-128, -5, 0, 2, 11, 12, 13, 14, 20, 83, 127], dtype=np.float32)
    values = (codes * np.float32(scale)).reshape(1, codes.size)
    nodes = [
        *_qdq("input", "s", "z", "x"),
        helper.make_node("Clip", ["x", "lo", "hi"], ["clipped"]),
        helper.make_node("QuantizeLinear", ["clipped", "s", "z"], ["output"]),
    ]
    initializers = [*_qparams("s", "z", scale, 0),
                    numpy_helper.from_array(np.array(0.0, dtype=np.float32), "lo"),
                    numpy_helper.from_array(np.array(6.0, dtype=np.float32), "hi")]
    model = _model("qdq_relu6_ceiling_ties", nodes, [_vi("input", [1, codes.size])],
                   [_vi("output", [1, codes.size], TensorProto.INT8)], initializers)
    return ContractCase("int8_relu6_ceiling_ties", model, copy.deepcopy(model), {"input": values},
                        ("Relu6",), mem_budget="64K", exact=True, reference_unoptimized=True)



def _qdq_row_band_matmul_case() -> ContractCase:
    """Int8 projections the solver has to band along their rows.

    The vendor FullyConnected kernels take their row count from the output
    tensor rather than from the band, so a band handed to them would read and
    write the whole matrix through a band-sized buffer.
    """
    rows, width, hidden = 256, 32, 64
    rng = np.random.default_rng(43)
    initializers = [
        numpy_helper.from_array(rng.integers(-8, 9, (width, hidden)).astype(np.float32) * 0.0625, "w1"),
        numpy_helper.from_array(rng.integers(-8, 9, (hidden, width)).astype(np.float32) * 0.0625, "w2"),
    ] + _scalars(x=(0.03125, 3), w=(0.0625, 0), h=(0.125, -5), y=(0.25, 7))
    nodes = [
        *_qdq("input", "x_s", "x_z", "x"),
        *_qdq("w1", "w_s", "w_z", "w1_dq"),
        *_qdq("w2", "w_s", "w_z", "w2_dq"),
        helper.make_node("MatMul", ["x", "w1_dq"], ["hidden"]),
        helper.make_node("Relu", ["hidden"], ["act"]),
        *_qdq("act", "h_s", "h_z", "act_dq"),
        helper.make_node("MatMul", ["act_dq", "w2_dq"], ["raw"]),
        *_qdq("raw", "y_s", "y_z", "output"),
    ]
    model = _model("int8_row_band_matmul", nodes, [_vi("input", [rows, width])],
                   [_vi("output", [rows, width])], initializers)
    data = rng.uniform(-3.0, 3.0, (rows, width)).astype(np.float32)
    return ContractCase("int8_row_band_matmul", model, copy.deepcopy(model), {"input": data},
                        ("Gemm", "Gemm"), mem_budget="4K", expect_tiled=True)


def _qdq_banded_pool_case(operator: str) -> ContractCase:
    """An int8 pool in height bands whose windows straddle band edges and the padding."""
    channels, side = 8, 32
    stride = 1 if operator == "MaxPool" else 2
    out_side = (side + 2 - 3) // stride + 1
    rng = np.random.default_rng(47)
    model = _qdq_operator_model(
        f"int8_banded_{operator.lower()}", operator, [1, channels, side, side],
        [1, channels, out_side, out_side], (0.05, -3), (0.05, -3),
        kernel_shape=[3, 3], strides=[stride, stride], pads=[1, 1, 1, 1])
    data = rng.integers(-120, 120, (1, channels, side, side)).astype(np.float32) * 0.05
    return ContractCase(f"int8_banded_{operator.lower()}", model, copy.deepcopy(model),
                        {"input": data}, (operator,), mem_budget="4K", expect_tiled=True)


def _qdq_banded_dilated_conv_case() -> ContractCase:
    """An int8 dilated Conv in height bands with per-channel weights.

    A dilation of two widens each band's input window to five rows for a
    three-row kernel, so a band that took the undilated window reads rows it
    does not hold.
    """
    in_channels, out_channels, side = 4, 8, 32
    rng = np.random.default_rng(53)
    weight = rng.integers(-16, 17, (out_channels, in_channels, 3, 3)).astype(np.float32)
    scales = [0.015625 * (1 + index % 3) for index in range(out_channels)]
    weight *= np.array(scales, dtype=np.float32).reshape(-1, 1, 1, 1)
    model = _qdq_operator_model(
        "int8_banded_dilated_conv", "Conv", [1, in_channels, side, side],
        [1, out_channels, side, side], (0.05, 2), (0.1, -4), weight,
        (scales, [0] * out_channels), weight_axis=0,
        kernel_shape=[3, 3], dilations=[2, 2], pads=[2, 2, 2, 2])
    data = rng.uniform(-6.0, 6.0, (1, in_channels, side, side)).astype(np.float32)
    return ContractCase("int8_banded_dilated_conv", model, copy.deepcopy(model), {"input": data},
                        ("Conv",), mem_budget="4K", expect_tiled=True)


def _qdq_banded_binary_case(operator: str) -> ContractCase:
    """An int8 binary operator in height bands. Mul puts each operand and the
    output on its own scale; Max and Min require one quantization throughout."""
    shape = [1, 4, 32, 32]
    rng = np.random.default_rng(59)
    nodes = [
        *_qdq("left", "a_s", "a_z", "a"),
        *_qdq("right", "b_s", "b_z", "b"),
        helper.make_node(operator, ["a", "b"], ["raw"]),
        *_qdq("raw", "y_s", "y_z", "output"),
    ]
    scales = (dict(a=(0.03125, -9), b=(0.046875, 11), y=(0.25, -6)) if operator == "Mul"
              else dict(a=(0.046875, 5), b=(0.046875, 5), y=(0.046875, 5)))
    model = _model(f"int8_banded_{operator.lower()}", nodes,
                   [_vi("left", shape), _vi("right", shape)], [_vi("output", shape)],
                   _scalars(**scales))
    return ContractCase(
        f"int8_banded_{operator.lower()}", model, copy.deepcopy(model),
        {"left": rng.uniform(-4.0, 4.0, shape).astype(np.float32),
         "right": rng.uniform(-6.0, 6.0, shape).astype(np.float32)},
        (operator,), mem_budget="4K", expect_tiled=True)
