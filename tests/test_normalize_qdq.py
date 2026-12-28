"""Tests for QDQ folding in the normalize pass."""

import numpy as np
import onnx
import pytest
from click.testing import CliRunner
from onnx import TensorProto, helper, numpy_helper

from tigris.cli import cli
from tigris.loaders import load_model
from tigris.loaders.onnx.loader import load_model as load_raw
from tigris.loaders.onnx.normalize import normalize
from tigris.loaders.onnx.normalize.quantization import _fold_qdq
from tigris.graph.ir import QuantParam
from tigris.analysis.lifetime import compute_lifetimes
from tigris.analysis.memory import compute_memory_timeline
from tigris.analysis.validation import plan_gate
from tigris.emitters.binary.writer import emit_binary_bytes
from tigris.emitters.binary.reader import read_binary_plan
from tigris.emitters.binary.defs import FLAG_QUANTIZE_TIES_EVEN, NO_QUANT_PARAM
from tigris.pipeline import plan_model

from conftest import save_onnx


def test_qdq_fold_removes_ql_dql_ops(qdq_conv_path):
    """All QuantizeLinear and DequantizeLinear ops should be removed."""
    ag = load_raw(qdq_conv_path)
    qdq_types = {"QuantizeLinear", "DequantizeLinear"}
    assert any(op.op_type in qdq_types for op in ag.ops), "fixture should have Q/DQ ops"

    ag = _fold_qdq(ag)
    remaining = [op.op_type for op in ag.ops]
    assert not any(t in qdq_types for t in remaining), f"Q/DQ ops remain: {remaining}"


def test_qdq_fold_quantizes_the_conv(qdq_conv_path):
    """Folding leaves one int8 Conv+Relu with weight, input and output quant params."""
    ag = load_model(qdq_conv_path)

    # Relu is absorbed as fused activation
    op_types = [op.op_type for op in ag.ops]
    assert "Conv" in op_types
    assert len(ag.ops) == 1
    assert ag.ops[0].attrs.get("fused_activation") == "Relu"
    assert ag.is_quantized is True

    conv_op = next(op for op in ag.ops if op.op_type == "Conv")
    w_name = conv_op.inputs[1]
    assert w_name in ag.weight_data
    assert ag.weight_data[w_name].dtype == np.int8

    w_info = ag.tensors[w_name]
    assert w_info.quant is not None
    assert isinstance(w_info.quant, QuantParam)
    assert w_info.quant.scale.shape[0] == 2  # per-channel, 2 output channels

    input_info = ag.tensors[ag.model_inputs[0]]
    assert input_info.quant is not None
    assert input_info.quant.scale.size == 1  # per-tensor
    np.testing.assert_allclose(input_info.quant.scale, [0.05])

    # The Conv output inherits the fused Relu output's quant param
    conv_info = ag.tensors[conv_op.outputs[0]]
    assert conv_info.quant is not None
    np.testing.assert_allclose(conv_info.quant.scale, [0.1])

    for name in ["inp_scale", "inp_zp", "w_scale", "w_zp", "out_scale", "out_zp"]:
        assert name not in ag.weight_data, f"{name} still in weight_data"


# Binary round-trip tests


def test_qdq_binary_roundtrip(qdq_conv_path):
    """The quantized plan carries valid quant params and keeps the ONNX output name."""
    ag = plan_model(qdq_conv_path)
    assert ag.model_outputs == ["output"]
    assert ag.tensors["output"].quant is not None

    plan = read_binary_plan(emit_binary_bytes(ag))

    assert plan["model_name"] == "qdq_conv"
    assert plan["num_ops"] == 1  # Conv with fused Relu
    assert len(plan["quant_params"]) > 0

    tensors_with_qp = [t for t in plan["tensors"] if t["quant_param_idx"] != NO_QUANT_PARAM]
    assert len(tensors_with_qp) > 0
    for t in tensors_with_qp:
        assert t["quant_param_idx"] < len(plan["quant_params"])

    # The weight has per-channel quant (2 output channels)
    per_channel = [qp for qp in plan["quant_params"] if qp["num_channels"] > 1]
    assert len(per_channel) > 0
    qp = per_channel[0]
    assert qp["num_channels"] == 2
    assert len(qp["multipliers"]) == 2
    assert len(qp["shifts"]) == 2
    assert all(m > 0 for m in qp["multipliers"])

    names = [plan["tensors"][index]["name"] for index in plan["model_outputs"]]
    assert names == ["output"]


def test_float_model_no_quant_params(linear_3op_path):
    """A float model is left unquantized and emits no quant params."""
    ag = load_raw(linear_3op_path)
    orig_ops = len(ag.ops)
    ag = normalize(ag)
    assert ag.is_quantized is False
    assert len(ag.ops) == orig_ops

    ag = compute_lifetimes(ag)
    ag = compute_memory_timeline(ag)
    plan = read_binary_plan(emit_binary_bytes(ag))

    assert len(plan["quant_params"]) == 0
    for t in plan["tensors"]:
        assert t["quant_param_idx"] == NO_QUANT_PARAM


def _qdq_gemm_bias_model(tmp_path, shared_scale: bool):
    """A quantized Gemm whose bias arrives as an unfused float Add."""
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])
    scale_names = ("io_scale", "io_zp") if shared_scale else ("w_scale", "w_zp")
    initializers = [
        numpy_helper.from_array(np.array([0.25], dtype=np.float32), "io_scale"),
        numpy_helper.from_array(np.array([0], dtype=np.int8), "io_zp"),
        numpy_helper.from_array(
            np.array([[0.5, -0.25, 0.75, 0.25], [-0.5, 0.25, 0.5, -0.75]],
                     dtype=np.float32),
            "weight",
        ),
        numpy_helper.from_array(np.array([0.5, -0.25], dtype=np.float32), "bias"),
    ]
    if not shared_scale:
        initializers.extend([
            numpy_helper.from_array(np.array([0.25], dtype=np.float32), "w_scale"),
            numpy_helper.from_array(np.array([0], dtype=np.int8), "w_zp"),
        ])
    nodes = [
        helper.make_node("QuantizeLinear", ["input", "io_scale", "io_zp"], ["in_q"]),
        helper.make_node("DequantizeLinear", ["in_q", "io_scale", "io_zp"], ["in_dq"]),
        helper.make_node("QuantizeLinear", ["weight", *scale_names], ["w_q"]),
        helper.make_node("DequantizeLinear", ["w_q", *scale_names], ["w_dq"]),
        helper.make_node("Gemm", ["in_dq", "w_dq"], ["product"], transB=1),
        helper.make_node(
            "QuantizeLinear", ["product", "io_scale", "io_zp"], ["product_q"]
        ),
        helper.make_node(
            "DequantizeLinear", ["product_q", "io_scale", "io_zp"], ["product_dq"]
        ),
        helper.make_node("Add", ["product_dq", "bias"], ["output"]),
    ]
    return save_onnx(
        tmp_path, "qdq_gemm_bias", nodes, [X], [Y], initializers,
        opset=17, ir_version=8, filename=f"qdq_gemm_bias_{int(shared_scale)}.onnx",
    )


def test_constant_add_after_dequantize_stays_float(tmp_path):
    ag = load_model(_qdq_gemm_bias_model(tmp_path, shared_scale=False))
    assert [op.op_type for op in ag.ops] == ["Gemm", "Dequantize", "Add"]
    assert len(ag.ops[0].inputs) == 2
    assert ag.tensors[ag.ops[0].outputs[0]].dtype == 3
    assert ag.weight_data["bias"].dtype == np.float32
    assert ag.tensors["output"].dtype == 1
    assert ag.tensors["output"].quant is None
    assert ag.model_output_dtypes == [1]


@pytest.mark.parametrize("kind", ["Add", "Mul", "Sub", "Div"])
@pytest.mark.parametrize("ending", ["quantized", "terminal", "float_only", "nonuniform"])
def test_constant_section_boundary_respects_integer_lowering(tmp_path, kind, ending):
    path = _qdq_gemm_bias_model(tmp_path, shared_scale=False)
    model = onnx.load(path)
    constant = np.array([0.5, 0.75] if ending == "nonuniform" else [0.5, 0.5], np.float32)
    next(t for t in model.graph.initializer if t.name == "bias").CopyFrom(
        numpy_helper.from_array(constant, "bias"))
    model.graph.node[-1].op_type = kind
    if ending != "terminal":
        model.graph.node[-1].output[0] = "adjusted"
        source = "adjusted"
        if ending == "float_only":
            model.graph.node.extend([helper.make_node("Exp", [source], ["expanded"])])
            source = "expanded"
        model.graph.node.extend([
            helper.make_node("QuantizeLinear", [source, "io_scale", "io_zp"], ["encoded"]),
            helper.make_node("DequantizeLinear", ["encoded", "io_scale", "io_zp"], ["output"]),
        ])
    onnx.save(model, path)
    ag = load_model(path)
    binary = next(op for op in ag.ops if op.op_type == ("Add" if kind in {"Add", "Sub"} else "Mul"))
    expected_dtype = 3 if ending == "quantized" else 1
    assert ag.tensors[binary.outputs[0]].dtype == expected_dtype
    assert ag.weight_data[binary.inputs[1]].dtype == (np.int8 if ending == "quantized" else np.float32)
    assert any(op.op_type == "Dequantize" for op in ag.ops) == (ending != "quantized")


def test_uniform_constant_shared_by_float_and_int8_adds(tmp_path):
    from tigris.runtime import Session

    path = _qdq_gemm_bias_model(tmp_path, shared_scale=False)
    model = onnx.load(path)
    next(t for t in model.graph.initializer if t.name == "bias").CopyFrom(
        numpy_helper.from_array(np.full(2, 0.5, np.float32), "bias"))
    model.graph.node.extend([
        helper.make_node("Add", ["product_dq", "bias"], ["adjusted"]),
        helper.make_node("QuantizeLinear", ["adjusted", "io_scale", "io_zp"], ["encoded"]),
        helper.make_node("DequantizeLinear", ["encoded", "io_scale", "io_zp"], ["quantized"]),
    ])
    model.graph.output.extend([helper.make_tensor_value_info("quantized", TensorProto.FLOAT, [1, 2])])
    onnx.save(model, path)
    ag = load_model(path)
    adds = {ag.tensors[op.outputs[0]].dtype: op for op in ag.ops if op.op_type == "Add"}
    assert set(adds) == {1, 3}
    assert ag.weight_data[adds[1].inputs[1]].dtype == np.float32
    assert ag.weight_data[adds[3].inputs[1]].dtype == np.int8
    ag = plan_model(str(path), ("1K",))
    binary = tmp_path / "shared.tgrs"
    binary.write_bytes(emit_binary_bytes(ag))
    with Session(binary) as session:
        actual = session.run({"input": np.full((1, 4), 31.75, np.float32)})
    assert actual["output"][0, 0] == np.float32(32.25)
    assert actual["quantized"][0, 0] == np.float32(31.75)


def test_bias_after_quantization_preserves_product_clipping(tmp_path):
    import onnxruntime as ort

    from tigris.runtime import Session

    path = _qdq_gemm_bias_model(tmp_path, shared_scale=False)
    binary = tmp_path / "bias.tgrs"
    values = np.full((1, 4), 31.75, dtype=np.float32)
    expected = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(
        None, {"input": values}
    )[0]
    for compress, xip in ((None, False), ("lz4", False), (None, True)):
        ag = plan_model(str(path), ("16K",), compress=compress)
        binary.write_bytes(emit_binary_bytes(ag, compress=compress, xip=xip))
        with Session(binary) as session:
            actual = session.run({"input": values})["output"]
        np.testing.assert_array_equal(actual, expected)


def test_shared_scale_initializer_still_folds_activations(tmp_path):
    ag = load_model(_qdq_gemm_bias_model(tmp_path, shared_scale=True))
    assert [op.op_type for op in ag.ops] == ["Gemm", "Dequantize", "Add"]
    assert ag.tensors["input"].dtype == 3
    assert ag.tensors["output"].dtype == 1


def test_float_constant_add_becomes_the_gemm_bias(tmp_path):
    """A float bias Add folds into the float Gemm bias slot."""
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])
    initializers = [
        numpy_helper.from_array(
            np.array([[0.5, -0.25, 0.75, 0.25], [-0.5, 0.25, 0.5, -0.75]],
                     dtype=np.float32),
            "weight",
        ),
        numpy_helper.from_array(np.array([0.5, -0.25], dtype=np.float32), "bias"),
    ]
    nodes = [
        helper.make_node("Gemm", ["input", "weight"], ["product"], transB=1),
        helper.make_node("Add", ["product", "bias"], ["output"]),
    ]
    path = save_onnx(
        tmp_path, "float_gemm_bias", nodes, [X], [Y], initializers, opset=17, ir_version=8
    )

    ag = load_model(path)

    assert [op.op_type for op in ag.ops] == ["Gemm"]
    gemm = ag.ops[0]
    assert len(gemm.inputs) == 3
    assert np.allclose(ag.weight_data[gemm.inputs[2]], [0.5, -0.25])
    assert gemm.outputs == ["output"]
    assert ag.tensors["output"].dtype == 1


# MatMul relabeling


def _matmul_model(tmp_path, op_type, weight_constant=True, **attrs):
    """A rank-2 product against a [4, 3] weight."""
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3])
    values = np.arange(12, dtype=np.float32).reshape(4, 3)
    inputs = [X]
    initializers = []
    if weight_constant:
        initializers.append(numpy_helper.from_array(values, "weight"))
    else:
        inputs.append(
            helper.make_tensor_value_info("weight", TensorProto.FLOAT, [4, 3])
        )
    node = helper.make_node(op_type, ["input", "weight"], ["output"], **attrs)
    path = save_onnx(
        tmp_path, "product", [node], inputs, [Y], initializers,
        opset=17, ir_version=8, filename=f"{op_type}_{int(weight_constant)}.onnx",
    )
    return path, values


def test_matmul_becomes_a_transposed_gemm(tmp_path):
    """The kernels index the weight as [OC, IC]; ONNX MatMul states [IC, OC]."""
    path, values = _matmul_model(tmp_path, "MatMul")

    ag = load_model(path)

    assert [op.op_type for op in ag.ops] == ["Gemm"]
    gemm = ag.ops[0]
    assert gemm.attrs["transB"] == 1
    assert np.array_equal(ag.weight_data["weight"], values.T)
    assert ag.tensors["weight"].shape == (3, 4)


def test_gemm_without_transb_is_transposed(tmp_path):
    """A Gemm left at the default transB states the weight the same way."""
    path, values = _matmul_model(tmp_path, "Gemm")

    ag = load_model(path)

    assert [op.op_type for op in ag.ops] == ["Gemm"]
    assert ag.ops[0].attrs["transB"] == 1
    assert np.array_equal(ag.weight_data["weight"], values.T)


def test_gemm_with_transb_is_left_alone(tmp_path):
    """A Gemm that already states [OC, IC] must not be transposed again."""
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3])
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    node = helper.make_node("Gemm", ["input", "weight"], ["output"], transB=1)
    path = save_onnx(
        tmp_path, "gemm_t", [node], [X], [Y], [numpy_helper.from_array(values, "weight")],
        opset=17, ir_version=8,
    )

    ag = load_model(path)

    assert np.array_equal(ag.weight_data["weight"], values)


def test_matmul_with_a_dynamic_operand_is_left_alone(tmp_path):
    """Without a constant matrix there is nothing to transpose ahead of time."""
    path, _ = _matmul_model(tmp_path, "MatMul", weight_constant=False)

    ag = load_model(path)

    assert [op.op_type for op in ag.ops] == ["MatMul"]


def test_matmul_weight_shared_with_another_op_gets_a_transposed_copy(tmp_path):
    """Transposing in place would misstate the weight for the other reader."""
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [3, 3])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [3, 3])
    values = np.arange(9, dtype=np.float32).reshape(3, 3)
    nodes = [
        helper.make_node("MatMul", ["input", "weight"], ["product"]),
        helper.make_node("Add", ["product", "weight"], ["output"]),
    ]
    path = save_onnx(
        tmp_path, "shared", nodes, [X], [Y], [numpy_helper.from_array(values, "weight")],
        opset=17, ir_version=8,
    )

    ag = load_model(path)

    product = next(op for op in ag.ops if op.outputs == ["product"])
    add = next(op for op in ag.ops if op.op_type == "Add")
    assert product.op_type == "Gemm" and product.inputs[1] != "weight"
    assert np.array_equal(ag.weight_data[product.inputs[1]], values.T)
    assert "weight" in add.inputs and np.array_equal(ag.weight_data["weight"], values)


def test_quantized_matmul_weight_keeps_its_channel_axis(tmp_path):
    """A per-channel weight's channel axis moves with the transpose."""
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3])
    initializers = [
        numpy_helper.from_array(np.array([0.25], dtype=np.float32), "io_scale"),
        numpy_helper.from_array(np.array([0], dtype=np.int8), "io_zp"),
        numpy_helper.from_array(
            np.array([0.5, 0.25, 0.125], dtype=np.float32), "w_scale"
        ),
        numpy_helper.from_array(np.zeros(3, dtype=np.int8), "w_zp"),
        numpy_helper.from_array(
            np.arange(12, dtype=np.float32).reshape(4, 3), "weight"
        ),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["input", "io_scale", "io_zp"], ["in_q"]),
        helper.make_node(
            "DequantizeLinear", ["in_q", "io_scale", "io_zp"], ["in_dq"]
        ),
        helper.make_node(
            "QuantizeLinear", ["weight", "w_scale", "w_zp"], ["w_q"], axis=1
        ),
        helper.make_node(
            "DequantizeLinear", ["w_q", "w_scale", "w_zp"], ["w_dq"], axis=1
        ),
        helper.make_node("MatMul", ["in_dq", "w_dq"], ["product"]),
        helper.make_node(
            "QuantizeLinear", ["product", "io_scale", "io_zp"], ["out_q"]
        ),
        helper.make_node(
            "DequantizeLinear", ["out_q", "io_scale", "io_zp"], ["output"]
        ),
    ]
    path = save_onnx(
        tmp_path, "qdq_matmul", nodes, [X], [Y], initializers, opset=17, ir_version=8
    )

    ag = load_model(path)

    assert [op.op_type for op in ag.ops] == ["Gemm"]
    quant = ag.tensors["weight"].quant
    assert quant.axis == 0
    assert quant.scale.tolist() == [0.5, 0.25, 0.125]


_TIES = np.array([0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 3.0, -3.25], np.float32) * np.float32(0.25)


def _rounding_model(path, rounding=None, in_branch=False):
    """A QDQ Gemm whose weight holds exact ties at its scale, and a Pad whose
    fill is one, stating ``rounding`` in the model metadata when given. The
    weight has zero point 0, as the int8 products require. With ``in_branch``
    they sit in the then branch of an If whose else branch requantizes the input."""
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4])
    out = "then_y" if in_branch else "output"
    initializers = [
        numpy_helper.from_array(np.array([0.25], np.float32), "s"),
        numpy_helper.from_array(np.array([-3], np.int8), "z"),
        numpy_helper.from_array(np.array([0], np.int8), "wz"),
        numpy_helper.from_array(_TIES.reshape(2, 4), "weight"),
        numpy_helper.from_array(np.array([0, 1, 0, 1], np.int64), "pads"),
        numpy_helper.from_array(np.array(2.5 * 0.25, np.float32), "fill"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["input", "s", "z"], ["in_q"]),
        helper.make_node("DequantizeLinear", ["in_q", "s", "z"], ["in_dq"]),
        helper.make_node("QuantizeLinear", ["weight", "s", "wz"], ["w_q"]),
        helper.make_node("DequantizeLinear", ["w_q", "s", "wz"], ["w_dq"]),
        helper.make_node("Gemm", ["in_dq", "w_dq"], ["product"], transB=1),
        helper.make_node("QuantizeLinear", ["product", "s", "z"], ["product_q"]),
        helper.make_node("DequantizeLinear", ["product_q", "s", "z"], ["product_dq"]),
        helper.make_node("Pad", ["product_dq", "pads", "fill"], ["padded"]),
        helper.make_node("QuantizeLinear", ["padded", "s", "z"], ["out_q"]),
        helper.make_node("DequantizeLinear", ["out_q", "s", "z"], [out]),
    ]
    inputs = [X]
    if in_branch:
        then = helper.make_graph(nodes, "then", [], [helper.make_tensor_value_info(out, TensorProto.FLOAT, [1, 4])],
                                 initializers[2:])
        other = helper.make_graph(
            [helper.make_node("QuantizeLinear", ["input", "s", "z"], ["else_q"]),
             helper.make_node("DequantizeLinear", ["else_q", "s", "z"], ["else_y"])], "else", [],
            [helper.make_tensor_value_info("else_y", TensorProto.FLOAT, [1, 4])])
        nodes = [helper.make_node("If", ["cond"], ["output"], then_branch=then, else_branch=other)]
        inputs.append(helper.make_tensor_value_info("cond", TensorProto.BOOL, [1]))
        initializers = initializers[:2]
    model = helper.make_model(helper.make_graph(nodes, "rounding", inputs, [Y], initializers),
                              opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    if rounding is not None:
        helper.set_model_props(model, {"tigris.quantize_rounding": rounding})
    onnx.save(model, path)
    return path


@pytest.mark.parametrize("in_branch", [False, True], ids=["main_graph", "if_branch"])
@pytest.mark.parametrize("rounding", [None, "half_to_even", "half_away_from_zero"])
def test_constant_quantization_follows_the_stated_rounding(tmp_path, rounding, in_branch):
    """A folded QuantizeLinear of a weight and a quantized Pad fill round
    ties as the model's source does, in the main graph and in a subgraph:
    ONNX Runtime's ties to even unless the model states TFLite's ties away
    from zero. The plan's header records it."""
    import onnxruntime as ort

    path = _rounding_model(tmp_path / "rounding.onnx", rounding, in_branch)
    ag = plan_model(str(path))
    even = rounding != "half_away_from_zero"
    assert ag.quantize_ties_even == even
    graph = ag.subgraphs[ag.ops[0].attrs["then_branch"]] if in_branch else ag
    assert graph.quantize_ties_even == even
    gemm = next(op for op in graph.ops if op.op_type == "Gemm")
    pad = next(op for op in graph.ops if op.op_type == "Pad")
    weight, fill = graph.weight_data[gemm.inputs[1]], graph.weight_data[pad.inputs[1]]

    probe = helper.make_model(helper.make_graph(
        [helper.make_node("QuantizeLinear", ["x", "s", "wz"], ["wq"]),
         helper.make_node("QuantizeLinear", ["fill", "s", "z"], ["fq"])], "probe",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [8]),
         helper.make_tensor_value_info("fill", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("wq", TensorProto.INT8, [8]),
         helper.make_tensor_value_info("fq", TensorProto.INT8, [1])],
        [numpy_helper.from_array(np.array(0.25, np.float32), "s"),
         numpy_helper.from_array(np.array(0, np.int8), "wz"),
         numpy_helper.from_array(np.array(-3, np.int8), "z")]),
        opset_imports=[helper.make_opsetid("", 17)])
    probe.ir_version = 8
    onnx_levels = np.concatenate(ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"]
                                                      ).run(None, {"x": _TIES, "fill": np.float32([2.5 * 0.25])}))
    away = np.array([1, 2, 3, -1, -2, -3, 3, -3, 0], np.int8)
    assert np.array_equal(onnx_levels, [0, 2, 2, 0, -2, -2, 3, -3, -1])
    assert np.array_equal(np.append(weight.reshape(-1), fill), onnx_levels if even else away)

    flags = read_binary_plan(emit_binary_bytes(ag))["flags"]
    assert bool(flags & FLAG_QUANTIZE_TIES_EVEN) == even


def test_unknown_rounding_metadata_is_refused(tmp_path):
    path = _rounding_model(tmp_path / "rounding.onnx", "nearest")
    with pytest.raises(ValueError, match="tigris.quantize_rounding is 'nearest'"):
        load_model(path)


@pytest.mark.parametrize("ties_even", [True, False])
def test_constant_quantization_of_nan_and_infinity_matches_onnx_runtime(ties_even):
    import onnxruntime as ort

    from tigris.frontends.qdq import quantize_int8

    values = np.array([np.nan, np.inf, -np.inf, 1e30, -1e30], np.float32)
    probe = helper.make_model(helper.make_graph(
        [helper.make_node("QuantizeLinear", ["x", "s", "z"], ["q"])], "probe",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [5])],
        [helper.make_tensor_value_info("q", TensorProto.INT8, [5])],
        [numpy_helper.from_array(np.array(0.1, np.float32), "s"),
         numpy_helper.from_array(np.array(3, np.int8), "z")]),
        opset_imports=[helper.make_opsetid("", 17)])
    probe.ir_version = 8
    onnx_levels = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"]
                                       ).run(None, {"x": values})[0]
    assert onnx_levels.tolist() == [-128, 127, -128, 127, -128]
    with np.errstate(invalid="raise"):
        assert np.array_equal(quantize_int8(values, 0.1, 3, ties_even), onnx_levels)


# Weights quantized in the model

_FLOAT_WEIGHT = np.array([[0.35, -0.25, 0.45, 0.15], [-0.6, 0.3, 0.1, -0.2]], np.float32)


def _weight_pair_model(tmp_path, ql, dql, weight=None, second=None):
    """A QDQ Gemm whose float weight passes a QuantizeLinear and a
    DequantizeLinear with parameters ``ql`` and ``dql``, each (scale, zero
    point or None, axis or None). With ``weight``, that integer initializer
    feeds the DequantizeLinear instead. With ``second``, a (ql, dql) pair, a
    second Gemm reads the weight through a DequantizeLinear of its own, after a
    QuantizeLinear of its own when that ql is not None, and the products add."""
    initializers = [numpy_helper.from_array(np.array(0.05, np.float32), "in_s"),
                    numpy_helper.from_array(np.array(0, np.int8), "zp"),
                    numpy_helper.from_array(np.array(0.025, np.float32), "out_s")]
    nodes = [helper.make_node("QuantizeLinear", ["input", "in_s", "zp"], ["in_q"]),
             helper.make_node("DequantizeLinear", ["in_q", "in_s", "zp"], ["in_dq"])]

    def pair_node(op_type, source, target, prefix, params):
        scale, zero, axis = params
        initializers.append(numpy_helper.from_array(np.asarray(scale, np.float32), f"{prefix}_s"))
        inputs = [source, f"{prefix}_s"]
        if zero is not None:
            initializers.append(numpy_helper.from_array(np.asarray(zero), f"{prefix}_zp"))
            inputs.append(f"{prefix}_zp")
        nodes.append(helper.make_node(op_type, inputs, [target], **({} if axis is None else {"axis": axis})))

    if weight is None:
        initializers.append(numpy_helper.from_array(_FLOAT_WEIGHT, "weight"))
        pair_node("QuantizeLinear", "weight", "w_q", "ql", ql)
    else:
        initializers.append(numpy_helper.from_array(weight, "w_q"))
    pair_node("DequantizeLinear", "w_q", "w_dq", "dql", dql)
    nodes += [helper.make_node("Gemm", ["in_dq", "w_dq"], ["product"], transB=1),
              helper.make_node("QuantizeLinear", ["product", "out_s", "zp"], ["out_q"]),
              helper.make_node("DequantizeLinear", ["out_q", "out_s", "zp"],
                               ["output" if second is None else "product_dq"])]
    if second is not None:
        if second[0] is not None:
            pair_node("QuantizeLinear", "weight", "w_q2", "ql2", second[0])
        pair_node("DequantizeLinear", "w_q" if second[0] is None else "w_q2", "w_dq2", "dql2", second[1])
        nodes += [helper.make_node("Gemm", ["in_dq", "w_dq2"], ["product2"], transB=1),
                  helper.make_node("QuantizeLinear", ["product2", "out_s", "zp"], ["out2_q"]),
                  helper.make_node("DequantizeLinear", ["out2_q", "out_s", "zp"], ["product2_dq"]),
                  helper.make_node("Add", ["product_dq", "product2_dq"], ["sum"]),
                  helper.make_node("QuantizeLinear", ["sum", "out_s", "zp"], ["sum_q"]),
                  helper.make_node("DequantizeLinear", ["sum_q", "out_s", "zp"], ["output"])]
    return save_onnx(tmp_path, "weight_pair", nodes, [_float("input", [1, 4])], [_float("output", [1, 2])],
                     initializers, opset=13, ir_version=8)


def _onnx_runtime(model, outputs, feeds):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(model.SerializeToString(), options,
                                providers=["CPUExecutionProvider"]).run(outputs, feeds)


_WEIGHT_PAIRS = {
    "int8": ((0.1, np.int8(0), None), (0.2, np.int8(0), None)),
    "uint8": ((0.1, np.uint8(128), None), (0.2, np.uint8(128), None)),
    "per_channel_encoding": (([0.1, 0.05], np.zeros(2, np.int8), 0), (0.2, np.int8(0), None)),
    "per_channel_decoding": ((0.1, np.int8(0), None), ([0.1, 0.05], np.zeros(2, np.int8), 0)),
    "encoding_on_the_last_axis": (([0.1, 0.05, 0.2, 0.025], np.zeros(4, np.int8), -1),
                                  (0.1, np.int8(0), None)),
}


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("pair", _WEIGHT_PAIRS)
def test_weight_pair_with_differing_parameters_matches_onnx_runtime(tmp_path, pair):
    """The QuantizeLinear's parameters encode the float weight and the
    DequantizeLinear's decode the codes, as ONNX Runtime evaluates the pair."""
    from tigris.runtime import Session

    path = _weight_pair_model(tmp_path, *_WEIGHT_PAIRS[pair])
    values = np.array([[1.0, 0.5, 1.0, 0.25]], np.float32)
    expected = _onnx_runtime(onnx.load(path), ["output"], {"input": values})[0]
    ag = plan_model(str(path), ("16K",))
    binary = tmp_path / "weight_pair.tgrs"
    binary.write_bytes(emit_binary_bytes(ag))
    with Session(binary) as session:
        actual = session.run({"input": values})["output"]
    np.testing.assert_array_equal(actual, expected)


_UINT8_WEIGHT = np.array([[200, 10, 128, 60], [0, 255, 37, 99]], np.uint8)


@pytest.mark.parametrize("readers", [1, 2])
@pytest.mark.parametrize("encoded", ["quantize", "initializer"])
def test_omitted_zero_point_of_a_uint8_weight_is_uint8_zero(tmp_path, encoded, readers):
    """A DequantizeLinear without a zero point decodes a uint8 weight about
    uint8 zero, so the stored codes decode to what ONNX Runtime dequantizes,
    for every DequantizeLinear that reads the weight."""
    weight = None if encoded == "quantize" else _UINT8_WEIGHT
    pair = ((0.01, None, None), (0.02, None, None))
    path = _weight_pair_model(tmp_path, *pair, weight, second=(None, pair[1]) if readers == 2 else None)
    model = onnx.load(path)
    model.graph.output.append(_float("w_dq", [2, 4]))
    expected = _onnx_runtime(model, ["w_dq"], {"input": np.zeros((1, 4), np.float32)})[0]

    ag = load_model(path)
    gemms = [op for op in ag.ops if op.op_type == "Gemm"]
    assert len(gemms) == readers
    for gemm in gemms:
        codes, quant = ag.weight_data[gemm.inputs[1]], ag.tensors[gemm.inputs[1]].quant
        assert codes.dtype == np.int8 and quant.zero_point.tolist() == [-128]
        decoded = (codes.astype(np.int32) - quant.zero_point.astype(np.int32)).astype(np.float32) * quant.scale
        np.testing.assert_array_equal(decoded, expected)


_INT8_PAIR = (0.01, np.int8(0), None)
_UINT8_DECODING = (0.002, np.uint8(128), None)
_SHARED_WEIGHTS = {
    "initializer": (_UINT8_WEIGHT, _UINT8_DECODING, (None, _UINT8_DECODING)),
    "initializer_decoded_twice": (_UINT8_WEIGHT, _UINT8_DECODING, (None, (0.004, np.uint8(128), None))),
    "one_quantize": (None, _INT8_PAIR, (None, _INT8_PAIR)),
    "two_quantizes": (None, _INT8_PAIR, (_INT8_PAIR, _INT8_PAIR)),
    "two_differing_quantizes": (None, _INT8_PAIR, ((0.02, np.int8(0), None), (0.02, np.int8(0), None))),
}


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("shared", _SHARED_WEIGHTS)
def test_weight_read_by_two_dequantizers_matches_onnx_runtime(tmp_path, shared):
    """Each DequantizeLinear of one weight reads codes encoded once from the
    weight as the model states it, as ONNX Runtime evaluates them."""
    from tigris.runtime import Session

    weight, pair, second = _SHARED_WEIGHTS[shared]
    path = _weight_pair_model(tmp_path, pair, pair, weight, second)
    values = np.array([[1.0, 0.5, 1.0, 0.3]], np.float32)
    expected = _onnx_runtime(onnx.load(path), ["output"], {"input": values})[0]
    binary = tmp_path / "shared_weight.tgrs"
    binary.write_bytes(emit_binary_bytes(plan_model(str(path), ("16K",))))
    with Session(binary) as session:
        actual = session.run({"input": values})["output"]
    np.testing.assert_array_equal(actual, expected)


def _uint8_input_model(tmp_path, readers, second_scale="s"):
    """A uint8 model input that ``readers`` DequantizeLinears without a zero
    point read, the second at ``second_scale``, each into a QDQ Relu; two add."""
    nodes = [helper.make_node("DequantizeLinear", ["input", "s"], ["x"]),
             helper.make_node("Relu", ["x"], ["r"])]
    if readers == 1:
        nodes += _qdq("r", "r", "output")
    else:
        nodes += _qdq("r", "r", "r_dq") + [
            helper.make_node("DequantizeLinear", ["input", second_scale], ["x2"]),
            helper.make_node("Relu", ["x2"], ["r2"])] + _qdq("r2", "r2", "r2_dq") + [
            helper.make_node("Add", ["r_dq", "r2_dq"], ["sum"])] + _qdq("sum", "sum", "output")
    initializers = _QDQ_SCALE + [numpy_helper.from_array(np.array(0.1, np.float32), "s2")]
    return save_onnx(tmp_path, "uint8_input", nodes,
                     [helper.make_tensor_value_info("input", TensorProto.UINT8, [1, 4])],
                     [_float("output", [1, 4])], initializers, opset=13, ir_version=8)


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("readers", [1, 2])
def test_uint8_model_input_without_a_zero_point_matches_onnx_runtime(tmp_path, readers):
    from tigris.runtime import Session

    path = _uint8_input_model(tmp_path, readers)
    values = np.array([[0, 100, 128, 200]], np.uint8)
    expected = _onnx_runtime(onnx.load(path), ["output"], {"input": values})[0]
    binary = tmp_path / "uint8_input.tgrs"
    binary.write_bytes(emit_binary_bytes(plan_model(str(path), ("16K",))))
    with Session(binary) as session:
        actual = session.run({"input": values})["output"]
    np.testing.assert_array_equal(actual, expected)


def test_model_input_dequantized_with_differing_parameters_is_refused(tmp_path):
    """The int8 input the kernels read carries one encoding."""
    with pytest.raises(ValueError, match="'input' is dequantized with differing parameters"):
        load_model(_uint8_input_model(tmp_path, 2, second_scale="s2"))


def test_int8_product_with_a_nonzero_weight_zero_point_is_refused(tmp_path):
    """The int8 product kernels take the weight codes as values about zero."""
    from tigris.analysis.validation import validate_operator_support

    params = (0.1, np.uint8(130), None)
    result = validate_operator_support(load_model(_weight_pair_model(tmp_path, params, params)))
    assert not result.supported
    assert "an int8 Gemm needs weight zero point 0" in result.describe()


# uint8 activations


def _quint8_model(tmp_path, weight_unsigned=False, act_zp=np.uint8(114)):
    """A 1x1 Conv whose activations take the dtype of act_zp, uint8 by default as ORT emits."""
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 4, 4])
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 4, 4])
    weight_values = (
        np.array([[[[200]]]], dtype=np.uint8)
        if weight_unsigned
        else np.array([[[[72]]]], dtype=np.int8)
    )
    initializers = [
        numpy_helper.from_array(np.array(0.25, dtype=np.float32), "act_scale"),
        numpy_helper.from_array(np.array(act_zp), "act_zp"),
        numpy_helper.from_array(np.array(0.5, dtype=np.float32), "w_scale"),
        numpy_helper.from_array(weight_values, "weight_q"),
        numpy_helper.from_array(
            np.array(128 if weight_unsigned else 0,
                     dtype=np.uint8 if weight_unsigned else np.int8),
            "w_zp",
        ),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["input", "act_scale", "act_zp"], ["in_q"]),
        helper.make_node(
            "DequantizeLinear", ["in_q", "act_scale", "act_zp"], ["in_dq"]
        ),
        helper.make_node(
            "DequantizeLinear", ["weight_q", "w_scale", "w_zp"], ["w_dq"]
        ),
        helper.make_node("Conv", ["in_dq", "w_dq"], ["conv"]),
        helper.make_node(
            "QuantizeLinear", ["conv", "act_scale", "act_zp"], ["out_q"]
        ),
        helper.make_node(
            "DequantizeLinear", ["out_q", "act_scale", "act_zp"], ["output"]
        ),
    ]
    return save_onnx(
        tmp_path, "quint8", nodes, [X], [Y], initializers,
        opset=17, ir_version=8, filename=f"quint8_{int(weight_unsigned)}.onnx",
    )


def test_unsigned_activation_moves_to_the_signed_domain(tmp_path):
    """uint8 v and int8 v - 128 denote the same real value under shifted zero points."""
    ag = load_model(_quint8_model(tmp_path))

    activation = ag.tensors["input"]
    assert activation.dtype == 3  # INT8, as the plan executes
    assert int(activation.quant.zero_point[0]) == 114 - 128
    assert float(activation.quant.scale[0]) == 0.25
    # The caller hands over what the model declares, whatever the plan stores.
    assert ag.model_input_dtypes == [1]


def test_unsigned_weight_data_moves_with_its_zero_point(tmp_path):
    """A stored uint8 weight is restated, not reinterpreted."""
    ag = load_model(_quint8_model(tmp_path, weight_unsigned=True))

    weight = ag.weight_data["weight_q"]
    assert weight.dtype == np.int8
    assert weight.ravel().tolist() == [200 - 128]
    info = ag.tensors["weight_q"]
    assert info.dtype == 3
    assert int(info.quant.zero_point[0]) == 128 - 128


def test_signed_activations_are_untouched(tmp_path):
    """An int8 graph keeps the zero points the model states."""
    ag = load_model(_quint8_model(tmp_path, act_zp=np.int8(-14)))

    assert int(ag.tensors["input"].quant.zero_point[0]) == -14
    assert ag.weight_data["weight_q"].ravel().tolist() == [72]


def _int_weight_conv(path, weight_type):
    """Q/DQ input, a constant integer weight dequantized per channel, Conv, Q/DQ output."""
    weights = np.array([-8, -3, 0, 2, 7, 1, -1, 5, -6] * 2, dtype=np.int8).reshape(2, 1, 3, 3)
    initializers = [
        helper.make_tensor("w", weight_type, weights.shape, weights.flatten().tolist()),
        numpy_helper.from_array(np.array([0.02, 0.03], dtype=np.float32), "w_scale"),
        helper.make_tensor("w_zp", weight_type, [2], [0, 0]),
        numpy_helper.from_array(np.array(0.05, dtype=np.float32), "x_scale"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "x_zp"),
        numpy_helper.from_array(np.array(0.1, dtype=np.float32), "y_scale"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "y_zp"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["input", "x_scale", "x_zp"], ["x_q"]),
        helper.make_node("DequantizeLinear", ["x_q", "x_scale", "x_zp"], ["x_dq"]),
        helper.make_node("DequantizeLinear", ["w", "w_scale", "w_zp"], ["w_dq"], axis=0),
        helper.make_node("Conv", ["x_dq", "w_dq"], ["conv"], name="conv"),
        helper.make_node("QuantizeLinear", ["conv", "y_scale", "y_zp"], ["y_q"]),
        helper.make_node("DequantizeLinear", ["y_q", "y_scale", "y_zp"], ["output"]),
    ]
    return save_onnx(path.parent, "int_weight_conv", nodes,
                     [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 4, 4])],
                     [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2, 2, 2])],
                     initializers, opset=21, ir_version=10, filename=path.name)


def test_int4_weights_compile_as_the_same_int8_values(tmp_path):
    """4-bit weights hold int8 values exactly; the plan is the int8 model's."""
    plans = []
    for weight_type in (TensorProto.INT4, TensorProto.INT8):

        (tmp_path / str(weight_type)).mkdir()
        graph = plan_model(str(_int_weight_conv(tmp_path / str(weight_type) / "conv.onnx", weight_type)), ("64K",))
        assert graph.weight_data["w"].dtype == np.int8
        plans.append(emit_binary_bytes(graph))
    assert plans[0] == plans[1]


def test_a_second_encoding_of_an_activation_is_a_requantization(tmp_path):
    """Relu's output is quantized for its own readers and again, at another
    scale, for a second one: it keeps its encoding and a Quantize makes the other."""
    s = lambda name, v: numpy_helper.from_array(np.array(v, dtype=np.float32), name)  # noqa: E731
    z = lambda name: numpy_helper.from_array(np.array(0, dtype=np.int8), name)  # noqa: E731
    nodes = [
        helper.make_node("QuantizeLinear", ["input", "xs", "xz"], ["xq"]),
        helper.make_node("DequantizeLinear", ["xq", "xs", "xz"], ["xd"]),
        helper.make_node("Relu", ["xd"], ["r"]),
        helper.make_node("QuantizeLinear", ["r", "as", "az"], ["rq"]),
        helper.make_node("DequantizeLinear", ["rq", "as", "az"], ["rd"]),
        helper.make_node("Neg", ["rd"], ["n"]),
        helper.make_node("QuantizeLinear", ["n", "as", "az"], ["nq"]),
        helper.make_node("DequantizeLinear", ["nq", "as", "az"], ["first"]),
        helper.make_node("QuantizeLinear", ["rd", "bs", "bz"], ["second_q"]),
        helper.make_node("DequantizeLinear", ["second_q", "bs", "bz"], ["second"]),
    ]
    path = save_onnx(tmp_path, "two_encodings", nodes,
                     [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 8])],
                     [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 8]) for n in ("first", "second")],
                     [s("xs", 0.05), z("xz"), s("as", 0.02), z("az"), s("bs", 0.07), z("bz")],
                     ir_version=8, filename="two.onnx")
    ag = _fold_qdq(load_raw(path))
    relu = next(op for op in ag.ops if op.op_type == "Relu")
    assert float(ag.tensors[relu.outputs[0]].quant.scale[0]) == np.float32(0.02)
    requantize = [op for op in ag.ops if op.op_type == "Quantize"
                  and ag.tensors[op.inputs[0]].dtype == 3]
    assert len(requantize) == 1 and requantize[0].inputs == relu.outputs
    assert float(ag.tensors[requantize[0].outputs[0]].quant.scale[0]) == np.float32(0.07)


def test_dequantize_float_section_keeps_int8_model_input(tmp_path):
    from tigris.runtime import Session

    source = _qdq_gemm_bias_model(tmp_path, shared_scale=False)
    model = onnx.load(source)
    kept = [node for node in model.graph.node if node.op_type == "Add"]
    kept.insert(0, helper.make_node("DequantizeLinear", ["input", "io_scale", "io_zp"], ["product_dq"]))
    del model.graph.node[:]
    model.graph.node.extend(kept)
    model.graph.input[0].type.tensor_type.elem_type = TensorProto.INT8
    for dim in model.graph.input[0].type.tensor_type.shape.dim:
        dim.dim_value = 1
    model.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 2
    onnx.save(model, source)
    ag = plan_model(str(source), ("1K",))
    assert ag.is_quantized
    assert [op.op_type for op in ag.ops] == ["Dequantize", "Add"]
    binary = tmp_path / "section.tgrs"
    binary.write_bytes(emit_binary_bytes(ag))
    values = np.array([[127, -128]], dtype=np.int8)
    with Session(binary) as session:
        actual = session.run({"input": values})["output"]
    np.testing.assert_array_equal(actual, [[32.25, -32.25]])


def test_float_only_kernel_between_quantized_tensors(tmp_path):
    from tigris.runtime import Session

    path = _qdq_gemm_bias_model(tmp_path, shared_scale=False)
    model = onnx.load(path)
    model.graph.node[-1].op_type = "Exp"
    del model.graph.node[-1].input[1:]
    model.graph.node[-1].output[0] = "expanded"
    model.graph.node.extend([
        helper.make_node("QuantizeLinear", ["expanded", "io_scale", "io_zp"], ["encoded"]),
        helper.make_node("DequantizeLinear", ["encoded", "io_scale", "io_zp"], ["output"]),
    ])
    onnx.save(model, path)
    ag = plan_model(str(path), ("1K",))
    assert [op.op_type for op in ag.ops] == ["Gemm", "Dequantize", "Exp", "Quantize"]
    binary = tmp_path / "exp.tgrs"
    binary.write_bytes(emit_binary_bytes(ag))
    with Session(binary) as session:
        actual = session.run({"input": np.zeros((1, 4), dtype=np.float32)})["output"]
    np.testing.assert_array_equal(actual, [[1.0, 1.0]])


def _qdq_float_bias_model(tmp_path, op_type):
    """An int8 QDQ Conv or Gemm whose bias is a plain float32 initializer, as
    PyTorch's PT2E quantizers export it."""
    rng = np.random.default_rng(7)
    if op_type == "Conv":
        x_shape, out_shape, w = [1, 3, 6, 6], [1, 4, 6, 6], rng.normal(0, 0.3, (4, 3, 3, 3))
        attrs = {"pads": [1, 1, 1, 1]}
    else:
        x_shape, out_shape, w = [1, 6], [1, 4], rng.normal(0, 0.3, (4, 6))
        attrs = {"transB": 1}
    w = w.astype(np.float32)
    w_scale = (np.abs(w.reshape(4, -1)).max(axis=1) / 127).astype(np.float32)
    w_q = np.clip(np.round(w / w_scale.reshape([4] + [1] * (w.ndim - 1))), -127, 127).astype(np.int8)
    initializers = [
        numpy_helper.from_array(np.array(0.02, np.float32), "in_scale"),
        numpy_helper.from_array(np.array(0, np.int8), "zp"),
        numpy_helper.from_array(w_q, "w_q"),
        numpy_helper.from_array(w_scale, "w_scale"),
        numpy_helper.from_array(np.zeros(4, np.int8), "w_zp"),
        numpy_helper.from_array(rng.normal(0, 0.5, 4).astype(np.float32), "bias"),
        numpy_helper.from_array(np.array(0.05, np.float32), "out_scale"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["input", "in_scale", "zp"], ["in_q"]),
        helper.make_node("DequantizeLinear", ["in_q", "in_scale", "zp"], ["in_dq"]),
        helper.make_node("DequantizeLinear", ["w_q", "w_scale", "w_zp"], ["w_dq"], axis=0),
        helper.make_node(op_type, ["in_dq", "w_dq", "bias"], ["product"], **attrs),
        helper.make_node("QuantizeLinear", ["product", "out_scale", "zp"], ["out_q"]),
        helper.make_node("DequantizeLinear", ["out_q", "out_scale", "zp"], ["output"]),
    ]
    return save_onnx(
        tmp_path, f"qdq_{op_type.lower()}_float_bias", nodes,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, x_shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, out_shape)],
        initializers, opset=13, ir_version=8,
    )


@pytest.mark.parametrize("op_type", ["Conv", "Gemm"])
def test_float_bias_of_an_int8_product_becomes_int32(tmp_path, op_type):
    """The int8 kernels add an int32 bias at the accumulator scale, so a float
    bias is quantized to it, rounding as the TFLite converter does."""
    path = _qdq_float_bias_model(tmp_path, op_type)
    raw = onnx.load(path)
    bias = numpy_helper.to_array(next(t for t in raw.graph.initializer if t.name == "bias"))
    w_scale = numpy_helper.to_array(next(t for t in raw.graph.initializer if t.name == "w_scale"))
    ag = load_model(path)
    product = next(op for op in ag.ops if op.op_type == op_type)
    stored = ag.weight_data[product.inputs[2]]
    assert stored.dtype == np.int32
    scale = np.float64(0.02) * w_scale.astype(np.float64)
    np.testing.assert_array_equal(stored.reshape(-1), np.round(bias / scale).astype(np.int32))
    quant = ag.tensors[product.inputs[2]].quant
    np.testing.assert_allclose(quant.scale, scale.astype(np.float32))
    assert ag.tensors[product.inputs[2]].dtype == 6


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("op_type", ["Conv", "Gemm"])
def test_float_bias_of_an_int8_product_matches_onnx_runtime(tmp_path, op_type):
    import onnxruntime as ort

    from tigris.runtime import Session

    path = _qdq_float_bias_model(tmp_path, op_type)
    rng = np.random.default_rng(3)
    shape = [1, 3, 6, 6] if op_type == "Conv" else [1, 6]
    values = rng.uniform(-1, 1, shape).astype(np.float32)
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    expected = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"]).run(
        None, {"input": values})[0]
    ag = plan_model(str(path), ("16K",))
    from tigris.analysis.findings import compute_findings

    assert compute_findings(ag).float_operators == {}
    binary = tmp_path / "float_bias.tgrs"
    binary.write_bytes(emit_binary_bytes(ag))
    stored = np.transpose(values, (0, 2, 3, 1)) if op_type == "Conv" else values
    with Session(binary) as session:
        actual = session.run({"input": np.ascontiguousarray(stored)})["output"]
    if op_type == "Conv":
        actual = np.transpose(actual, (0, 3, 1, 2))
    assert np.abs(np.round((actual - expected) / 0.05)).max() <= 1


def test_int8_product_with_a_non_int32_bias_is_refused(tmp_path):
    from tigris.analysis.validation import validate_operator_support

    ag = load_model(_qdq_float_bias_model(tmp_path, "Conv"))
    conv = next(op for op in ag.ops if op.op_type == "Conv")
    ag.weight_data[conv.inputs[2]] = ag.weight_data[conv.inputs[2]].astype(np.float32)
    ag.tensors[conv.inputs[2]].dtype = 1
    result = validate_operator_support(ag)
    assert not result.supported
    assert "bias" in result.describe()


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("op_type", ["Conv", "Gemm"])
@pytest.mark.parametrize("bias", [True, False])
def test_product_with_a_float_weight_between_quantized_tensors_runs_in_float(
        tmp_path, op_type, bias):
    """A weight with no DequantizeLinear states no scale, as in a convolution a
    PT2E quantizer left out: the product runs in float between a Dequantize
    and a Quantize, as ONNX Runtime evaluates it."""
    from tigris.runtime import Session

    path = _qdq_float_bias_model(tmp_path, op_type)
    model = onnx.load(path)
    weights = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    scale = weights["w_scale"].reshape([4] + [1] * (weights["w_q"].ndim - 1))
    model.graph.initializer.append(numpy_helper.from_array(
        (weights["w_q"].astype(np.float32) * scale).astype(np.float32), "w_float"))
    product = next(node for node in model.graph.node if node.op_type == op_type)
    product.input[1] = "w_float"
    if not bias:
        del product.input[2]
    kept = [node for node in model.graph.node if node.output[0] != "w_dq"]
    del model.graph.node[:]
    model.graph.node.extend(kept)
    onnx.save(model, path)

    ag = plan_model(str(path), ("16K",))
    assert [op.op_type for op in ag.ops] == ["Dequantize", op_type, "Quantize"]
    assert ag.weight_data[ag.ops[1].inputs[1]].dtype == np.float32
    from tigris.analysis.findings import compute_findings

    assert compute_findings(ag).float_operators == {op_type: 1}
    shape = [1, 3, 6, 6] if op_type == "Conv" else [1, 6]
    values = np.random.default_rng(3).uniform(-1, 1, shape).astype(np.float32)
    (expected,) = _onnx_runtime(model, ["output"], {"input": values})
    binary = tmp_path / "float_weight.tgrs"
    binary.write_bytes(emit_binary_bytes(ag))
    stored = np.transpose(values, (0, 2, 3, 1)) if op_type == "Conv" else values
    with Session(binary) as session:
        actual = session.run({"input": np.ascontiguousarray(stored)})["output"]
    if op_type == "Conv":
        actual = np.transpose(actual, (0, 3, 1, 2))
    np.testing.assert_array_equal(actual, expected)


def _qdq_linear_transposed_weight(tmp_path):
    """PyTorch's nn.Linear in QDQ form: the weight is dequantized as [out, in]
    and transposed before the Gemm."""
    rng = np.random.default_rng(1)
    w = rng.normal(0, 0.3, (4, 6)).astype(np.float32)
    w_scale = (np.abs(w).max(axis=1) / 127).astype(np.float32)
    w_q = np.clip(np.round(w / w_scale[:, None]), -127, 127).astype(np.int8)
    b_scale = np.float32(0.02) * w_scale
    initializers = [
        numpy_helper.from_array(np.array(0.02, np.float32), "in_scale"),
        numpy_helper.from_array(np.array(0, np.int8), "zp"),
        numpy_helper.from_array(w_q, "w_q"),
        numpy_helper.from_array(w_scale, "w_scale"),
        numpy_helper.from_array(np.zeros(4, np.int8), "w_zp"),
        numpy_helper.from_array(np.round(rng.normal(0, 0.5, 4) / b_scale).astype(np.int32), "b_q"),
        numpy_helper.from_array(b_scale, "b_scale"),
        numpy_helper.from_array(np.zeros(4, np.int32), "b_zp"),
        numpy_helper.from_array(np.array(0.05, np.float32), "out_scale"),
    ]
    nodes = [
        helper.make_node("QuantizeLinear", ["input", "in_scale", "zp"], ["in_q"]),
        helper.make_node("DequantizeLinear", ["in_q", "in_scale", "zp"], ["in_dq"]),
        helper.make_node("DequantizeLinear", ["w_q", "w_scale", "w_zp"], ["w_dq"], axis=0),
        helper.make_node("Transpose", ["w_dq"], ["w_t"], perm=[1, 0]),
        helper.make_node("DequantizeLinear", ["b_q", "b_scale", "b_zp"], ["b_dq"], axis=0),
        helper.make_node("Gemm", ["in_dq", "w_t", "b_dq"], ["product"]),
        helper.make_node("QuantizeLinear", ["product", "out_scale", "zp"], ["out_q"]),
        helper.make_node("DequantizeLinear", ["out_q", "out_scale", "zp"], ["output"]),
    ]
    return save_onnx(
        tmp_path, "qdq_linear", nodes,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 6])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4])],
        initializers, opset=13, ir_version=8,
    )


def test_transposed_quantized_weight_folds_into_the_weight(tmp_path):
    ag = load_model(_qdq_linear_transposed_weight(tmp_path))
    assert [op.op_type for op in ag.ops] == ["Gemm"]
    gemm = ag.ops[0]
    weights = ag.weight_data[gemm.inputs[1]]
    # Gemm weights are canonical [out, in], quantized per output channel.
    assert weights.dtype == np.int8 and weights.shape == (4, 6)
    assert ag.tensors[gemm.inputs[1]].quant.scale.size == 4


@pytest.mark.usefixtures("require_host_library")
def test_transposed_quantized_weight_matches_onnx_runtime(tmp_path):
    import onnxruntime as ort

    from tigris.runtime import Session

    path = _qdq_linear_transposed_weight(tmp_path)
    values = np.random.default_rng(5).uniform(-1, 1, (1, 6)).astype(np.float32)
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    expected = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"]).run(
        None, {"input": values})[0]
    ag = plan_model(str(path), ("16K",))
    binary = tmp_path / "linear.tgrs"
    binary.write_bytes(emit_binary_bytes(ag))
    with Session(binary) as session:
        actual = session.run({"input": values})["output"]
    assert np.abs(np.round((actual - expected) / 0.05)).max() <= 1


def _qdq(name, source, target):
    """QuantizeLinear and DequantizeLinear from ``source`` to ``target`` at scale 0.05."""
    return [helper.make_node("QuantizeLinear", [source, "s", "zp"], [f"{target}_q"], name=f"{name}_q"),
            helper.make_node("DequantizeLinear", [f"{target}_q", "s", "zp"], [target], name=f"{name}_dq")]


_QDQ_SCALE = [numpy_helper.from_array(np.array(0.05, np.float32), "s"),
              numpy_helper.from_array(np.array(0, np.int8), "zp")]


def _float(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def test_an_input_only_removed_operators_read_stays_int8(tmp_path):
    """z feeds only a Sigmoid nothing reads; the Sigmoid goes and z keeps the
    quantization its QuantizeLinear states, so the interface is unchanged."""
    nodes = (_qdq("x", "x", "xd") + [helper.make_node("Relu", ["xd"], ["r"], name="relu")]
             + _qdq("r", "r", "y") + _qdq("z", "z", "zd")
             + [helper.make_node("Sigmoid", ["zd"], ["g"], name="sigmoid")] + _qdq("g", "g", "unread"))
    ag = load_model(save_onnx(tmp_path, "unused_input", nodes,
                              [_float(name, [1, 8, 16, 16]) for name in "xz"], [_float("y", [1, 8, 16, 16])],
                              _QDQ_SCALE))

    assert [op.op_type for op in ag.ops] == ["Relu"]
    assert ag.model_inputs == ["x", "z"]
    assert [(ag.tensors[name].dtype, ag.tensors[name].quant.scale) for name in ag.model_inputs] == [
        (TensorProto.INT8, pytest.approx([0.05]))] * 2


@pytest.mark.parametrize("paired", [True, False])
def test_a_split_output_nothing_reads_is_int8(tmp_path, paired):
    """The Split stays for the half the model returns. The half nothing reads is int8 at
    the scale its QuantizeLinear states or, without one, at the input's."""
    nodes = (_qdq("x", "x", "xd")
             + [helper.make_node("Split", ["xd", "halves"], ["top", "bottom"], axis=2, name="split")]
             + _qdq("top", "top", "td") + [helper.make_node("Relu", ["td"], ["r"], name="relu")]
             + _qdq("r", "r", "y") + (_qdq("bottom", "bottom", "unread") if paired else []))
    halves = numpy_helper.from_array(np.array([8, 8], np.int64), "halves")
    path = save_onnx(tmp_path, "split_half", nodes, [_float("x", [1, 8, 16, 16])],
                     [_float("y", [1, 8, 8, 16])], _QDQ_SCALE + [halves])
    ag = load_model(path)

    assert [op.op_type for op in ag.ops] == ["Split", "Relu"]
    bottom = ag.tensors[ag.ops[0].outputs[1]]
    assert (bottom.dtype, bottom.quant.scale) == (TensorProto.INT8, pytest.approx([0.05]))
    assert plan_gate(plan_model(path, ("16K",))).passes


@pytest.mark.usefixtures("require_host_library")
def test_a_pair_nothing_reads_keeps_the_operator_that_defines_its_scale(tmp_path):
    """The pair on r takes its scale from an Identity. The Identity stays with
    the pair, so the fold finds the scale, every read has a definer, and the
    model compiles."""
    nodes = (_qdq("x", "x", "xd") + [helper.make_node("Relu", ["xd"], ["r"], name="relu")]
             + _qdq("r", "r", "y")
             + [helper.make_node("Identity", ["s"], ["s1"], name="shared_scale"),
                helper.make_node("QuantizeLinear", ["r", "s1", "zp"], ["rq"], name="unread_q"),
                helper.make_node("DequantizeLinear", ["rq", "s1", "zp"], ["unread"], name="unread_dq")])
    path = save_onnx(tmp_path, "shared_scale", nodes, [_float("x", [1, 8, 64, 64])],
                     [_float("y", [1, 8, 64, 64])], _QDQ_SCALE)
    ag = load_model(path)

    assert [op.op_type for op in ag.ops] == ["Relu"]
    defined = set(ag.model_inputs) | ag.weight_data.keys() | {name for op in ag.ops for name in op.outputs}
    assert {name for op in ag.ops for name in op.inputs if name} <= defined
    result = CliRunner().invoke(cli, ["compile", str(path), "-m", "16K", "-o", str(tmp_path / "plan.tgrs")])
    assert result.exit_code == 0, result.output


def test_a_qoperator_graph_is_refused_before_the_fold(tmp_path):
    """The fold would remove the QuantizeLinear a QLinearMatMul reads, so the
    graph is refused first, naming the operator."""
    nodes = [helper.make_node("Relu", ["x"], ["r"], name="relu"),
             helper.make_node("QuantizeLinear", ["r", "s", "zp"], ["rq"], name="quantize"),
             helper.make_node("QLinearMatMul", ["rq", "s", "zp", "w", "s", "zp", "s", "zp"], ["yq"],
                              name="product"),
             helper.make_node("DequantizeLinear", ["yq", "s", "zp"], ["y"], name="dequantize")]
    weight = numpy_helper.from_array(np.ones((8, 8), np.int8), "w")
    path = save_onnx(tmp_path, "qoperator", nodes, [_float("x", [4, 8])], [_float("y", [4, 8])],
                     _QDQ_SCALE + [weight])

    with pytest.raises(ValueError, match=r"^ONNX QOperator format \(QLinearMatMul\); "):
        load_model(path)


def _qdq_graph(tmp_path, dtype, stated="zero point", block_size=0, constant=False):
    """x -> QuantizeLinear -> DequantizeLinear -> y at opset 21, or with
    ``constant`` a DequantizeLinear of a stored constant added to x."""
    scale = np.full((2, 4), 0.01, np.float32) if block_size else np.float32(0.01)
    attrs = {"axis": 0, "block_size": block_size} if block_size else {}
    initializers = [numpy_helper.from_array(np.asarray(scale), "s")]
    operands = ["s"]
    if stated == "zero point":
        initializers.append(helper.make_tensor("z", dtype, np.shape(scale), [0] * np.size(scale)))
        operands.append("z")
    if constant:
        initializers.append(helper.make_tensor("c", dtype, [4, 4], [0, 1, 2, 3] * 4))
        nodes = [helper.make_node("DequantizeLinear", ["c", *operands], ["d"], name="dequantize", **attrs),
                 helper.make_node("Add", ["x", "d"], ["y"], name="add")]
    else:
        output = {} if stated == "zero point" else {"output_dtype": dtype}
        nodes = [helper.make_node("QuantizeLinear", ["x", *operands], ["q"], name="quantize", **attrs, **output),
                 helper.make_node("DequantizeLinear", ["q", *operands], ["d"], name="dequantize", **attrs),
                 helper.make_node("Relu", ["d"], ["y"], name="relu")]
    return save_onnx(tmp_path, "qdq", nodes, [_float("x", [4, 4])], [_float("y", [4, 4])],
                     initializers, opset=21)


@pytest.mark.parametrize("stated", ["zero point", "output_dtype"])
@pytest.mark.parametrize("dtype", ["INT16", "UINT16", "INT4", "UINT4"])
def test_activation_codes_other_than_8_bit_are_refused(tmp_path, dtype, stated):
    """The fold clamps to int8, so any other code range would change the values."""
    path = _qdq_graph(tmp_path, getattr(TensorProto, dtype), stated)
    with pytest.raises(ValueError, match=f"^operator quantize has {dtype.lower()} codes; "):
        load_model(path)


@pytest.mark.parametrize("dtype", ["INT8", "UINT8"])
def test_8_bit_activation_codes_are_read(tmp_path, dtype):
    assert load_model(_qdq_graph(tmp_path, getattr(TensorProto, dtype))).is_quantized


@pytest.mark.parametrize("dtype, refused", [("INT16", True), ("UINT16", True), ("INT4", False), ("INT8", False)])
def test_constant_codes_wider_than_int8_are_refused(tmp_path, dtype, refused):
    path = _qdq_graph(tmp_path, getattr(TensorProto, dtype), constant=True)
    if refused:
        with pytest.raises(ValueError, match=f"^operator dequantize has {dtype.lower()} codes; "):
            load_model(path)
    else:
        load_model(path)


@pytest.mark.parametrize("constant, operator", [(False, "quantize"), (True, "dequantize")])
def test_blocked_scales_are_refused(tmp_path, constant, operator):
    path = _qdq_graph(tmp_path, TensorProto.INT8, block_size=2, constant=constant)
    with pytest.raises(ValueError, match=f"^operator {operator} has block_size 2; "):
        load_model(path)
