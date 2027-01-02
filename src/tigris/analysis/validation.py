"""Fail-closed validation of compiler deployment plans."""

from dataclasses import dataclass, replace
import math

import numpy as np

from tigris import SCHEMA_VERSION_TILE_AXIS, TILE_AXIS_HEIGHT_OR_LENGTH
from tigris.analysis.memory import TENSOR_ALIGN, align_up
from tigris.analysis.lifetime import compute_lifetimes, last_reads, pure_reinterpretations
from tigris.analysis.partition_spatial import (
    _ag_weight_shapes,
    _back_propagate_tile_heights,
    _chain_fast_bytes,
    _get_stage_spatial_params,
    _row_view,
    _stage_is_row_tiled,
    _independent_band,
    solve_tile_plan,
    TileCategory,
    _window,
    op_category,
)
from tigris.emitters.binary.defs import TILE_BAND_KIND_LEADING, TILE_BAND_KIND_RESHAPE, TILE_BAND_KIND_STRIPE
from tigris.analysis.broadcast import (COMPARISONS, DENSE, LOGICAL_BINARY, MAX_RANK, PERIODIC, is_constant,
                                       stored_operands, too_deep)
from tigris.capabilities import effective_operators
from tigris.operator_contract import (
    MOVEMENT_OPERATORS, OPERATOR_CONTRACT, operand_count_reasons, takes_table_operand)
from tigris.graph.ir import state_tensor_names, weight_output_axis
from tigris.graph.subgraphs import CONTROL_FLOW
from tigris.dtypes import check_dtype_signatures
from tigris.utils import fmt_bytes
from tigris.graph.ir import (
    AnalyzedGraph,
    Layout,
    OpNode,
    QuantParam,
    Stage,
    serialized_axis_map,
)


# ONNX TensorProto data types.
_FLOAT32 = 1
_INT8 = 3
_INT32 = 6
_BOOL = 9
_TOO_DEEP = f"broadcasting inside an operand needs an output of rank at most {MAX_RANK}"


def _per_tensor(quant: QuantParam | None) -> bool:
    """Whether a quantization states one scale and one zero point."""
    return quant is not None and quant.scale.size == 1 and quant.zero_point.size == 1


def _same_quant(a: QuantParam, b: QuantParam) -> bool:
    """Whether two quantizations share their first scale and zero point."""
    return float(a.scale[0]) == float(b.scale[0]) and int(a.zero_point[0]) == int(b.zero_point[0])


def _stage_of(ag: AnalyzedGraph, op: OpNode) -> Stage | None:
    return next((stage for stage in ag.stages if stage.stage_id == op.stage), None)


class _Issues:
    """A validation result: supported when it found no issue."""

    _SEPARATOR = "; "

    @property
    def supported(self) -> bool:
        return not self.issues

    def describe(self) -> str:
        return self._SEPARATOR.join(map(str, self.issues))


@dataclass(frozen=True)
class ExecutionDTypeValidation(_Issues):
    """Result of validating the runtime's graph-wide dispatcher dtype."""

    dtype: str | None
    issues: tuple[str, ...]


@dataclass(frozen=True)
class ModelOutputValidation(_Issues):
    """Result of checking that the plan computes every declared output."""

    issues: tuple[str, ...]


def validate_model_outputs(ag: AnalyzedGraph) -> ModelOutputValidation:
    """Validate that an operator computes each declared output.

    A declared output folded into a constant has no tensor in the plan, so a
    plan written anyway would return fewer outputs than the model declares.
    """
    written = {name for op in ag.ops for name in op.outputs}
    return ModelOutputValidation(issues=tuple(
        f"output '{name}' is not computed by any operator"
        for name in dict.fromkeys(ag.model_outputs)
        if name not in written and name not in ag.model_inputs))


def validate_execution_dtype(ag: AnalyzedGraph) -> ExecutionDTypeValidation:
    """Validate operator slots and explicit float sections in an int8 plan."""
    by_dtype, signature_issues = check_dtype_signatures(
        [(name, tensor.dtype, tensor.is_constant, tensor.quant is not None)
         for name, tensor in ag.tensors.items()],
        [(op.op_type, op.inputs, op.outputs) for op in ag.ops],
        ag.model_inputs, ag.model_outputs, state_tensor_names(ag))
    if signature_issues:
        return ExecutionDTypeValidation(dtype=None, issues=signature_issues)

    if not by_dtype:
        return ExecutionDTypeValidation(dtype="float32", issues=())

    labels = {_FLOAT32: "float32", _INT8: "int8"}
    unsupported = sorted(dtype for dtype in by_dtype if dtype not in labels)
    if unsupported:
        details = ", ".join(
            f"ONNX dtype {dtype} ({', '.join(sorted(by_dtype[dtype]))})"
            for dtype in unsupported
        )
        return ExecutionDTypeValidation(
            dtype=None,
            issues=(f"unsupported activation tensor dtype(s): {details}",),
        )

    if len(by_dtype) != 1:
        # Float32 a model input, Dequantize, If or While starts is a section
        # and is not listed here; what remains is float32 an int8 plan cannot reach.
        return ExecutionDTypeValidation(
            dtype=None,
            issues=(
                "float32 activations in an int8 plan must start at a model input or follow "
                f"a Dequantize, If or While: {', '.join(sorted(by_dtype[_FLOAT32]))}",
            ),
        )

    tensor_dtype = next(iter(by_dtype))
    expected_dtype = _INT8 if ag.is_quantized else _FLOAT32
    if tensor_dtype != expected_dtype:
        actual = labels[tensor_dtype]
        expected = labels[expected_dtype]
        return ExecutionDTypeValidation(
            dtype=None,
            issues=(
                f"graph quantization metadata selects {expected}, but all "
                f"activation tensors are {actual}",
            ),
        )

    return ExecutionDTypeValidation(dtype=labels[tensor_dtype], issues=())


@dataclass(frozen=True)
class UnsupportedOperatorIssue:
    """A normalized operator that cannot be represented by the plan schema."""

    op_name: str
    op_type: str
    reason: str = ""

    def describe(self) -> str:
        if self.reason:
            return f"{self.op_name} ({self.op_type}: {self.reason})"
        return f"{self.op_name} ({self.op_type})"

    __str__ = describe


@dataclass(frozen=True)
class OperatorSupportValidation(_Issues):
    """Result of validating normalized operators against the plan schema."""

    _SEPARATOR = ", "

    issues: tuple[UnsupportedOperatorIssue, ...]


# The rank of the input and output each windowed operator's kernels index.
_SPATIAL_RANK = {"Conv": 4, "DepthwiseConv": 4, "ConvTranspose": 4, "MaxPool": 4,
                 "AveragePool": 4, "L2Pool": 4, "Conv1D": 3}


def validate_operator_support(ag: AnalyzedGraph) -> OperatorSupportValidation:
    """Return operators or attributes not representable by the plan/runtime."""
    issues: list[UnsupportedOperatorIssue] = []
    for op in ag.ops:
        contract = OPERATOR_CONTRACT.get(op.op_type)
        if contract is None:
            # A recurrent layer the lowering cannot restate keeps its ONNX form and says why.
            issues.append(UnsupportedOperatorIssue(op_name=op.name, op_type=op.op_type,
                                                   reason=op.attrs.get("recurrent_error", "")))
            continue

        if not contract.backends and not contract.executor:
            issues.append(
                UnsupportedOperatorIssue(
                    op_name=op.name,
                    op_type=op.op_type,
                    reason=f"{op.op_type} has no kernel in the runtime",
                )
            )
            continue

        if op.op_type == "GlobalAveragePool" and op.inputs:
            source = ag.tensors.get(op.inputs[0])
            if (source is not None and source.dtype == _INT8 and len(source.shape) == 4
                    and math.prod(source.shape[2:]) > ((1 << 31) - 1) // 255):
                issues.append(UnsupportedOperatorIssue(op_name=op.name, op_type=op.op_type))
                continue

        reasons = operand_count_reasons(
            op.op_type,
            sum(n in ag.tensors and not ag.tensors[n].is_constant for n in op.inputs),
            sum(n in ag.tensors and not ag.tensors[n].is_constant for n in op.outputs),
            takes_table_operand(op))
        # An int8 activation's plan record states one scale and zero point; it
        # may also carry its producer's per-channel requantization, which
        # readers ignore, so a per-axis encoding could not be told apart.
        for name in (*op.inputs, *op.outputs):
            info = ag.tensors.get(name)
            if (info is not None and info.dtype == _INT8 and info.quant is not None
                    and not info.is_constant and name not in ag.weight_data
                    and not _per_tensor(info.quant)):
                reasons.append(f"int8 activation {name!r} is not quantized per tensor")
        reasons.extend(_bool_and_sum_reasons(ag, op))
        quantized_op = any(ag.tensors[n].dtype == _INT8 for n in (*op.inputs, *op.outputs)
                           if n in ag.tensors and not ag.tensors[n].is_constant)
        # The int8 products add an int32 bias to the accumulator; another
        # dtype would be read as int32 bytes.
        if (quantized_op and op.op_type in {"Conv", "DepthwiseConv", "Conv1D", "ConvTranspose", "Gemm"}
                and len(op.inputs) >= 3 and op.inputs[2] in ag.weight_data
                and ag.weight_data[op.inputs[2]].dtype != np.int32):
            reasons.append(f"an int8 {op.op_type} needs an int32 bias")
        # The int8 product kernels read the weight codes as values about zero.
        weight = ag.tensors.get(op.inputs[1]) if len(op.inputs) >= 2 else None
        if (quantized_op and op.op_type in {"Conv", "DepthwiseConv", "Conv1D", "ConvTranspose", "Gemm"}
                and weight is not None and weight.quant is not None
                and np.any(np.asarray(weight.quant.zero_point) != 0)):
            reasons.append(f"an int8 {op.op_type} needs weight zero point 0")
        # The requantization after the accumulator takes one scale per output
        # channel; scales along another axis would apply to the wrong values.
        if (quantized_op and op.op_type in {"Conv", "DepthwiseConv", "Conv1D", "ConvTranspose", "Gemm"}
                and weight is not None and weight.quant is not None
                and np.asarray(weight.quant.scale).size > 1 and weight.shape
                and weight.quant.axis % len(weight.shape) != weight_output_axis(op, len(weight.shape))):
            reasons.append(f"an int8 {op.op_type} needs its weight quantized per output channel")
        backend = "s8_ref" if quantized_op else "reference"
        if op.op_type not in effective_operators(backend):
            dtype = "int8" if quantized_op else "float32"
            reasons.append(f"{op.op_type} has no {dtype} kernel in the runtime")
        elementwise_unary = {
            "Abs", "Rsqrt", "Neg", "Exp", "Log", "Sqrt", "Square",
            "Floor", "Ceil", "Round", "Sin", "Cos",
            "LeakyRelu", "Elu", "LogSoftmax", "L2Normalization", "Gelu", "HardSigmoid",
        }
        elementwise_binary = {"Div", "SquaredDifference", "Max", "Min", "FloorDiv", "FloorMod", "PRelu"}
        constant_operand = (
            op.op_type in elementwise_binary
            and len(op.inputs) == 2
            and sum(is_constant(ag, name) for name in op.inputs) == 1
        )
        if constant_operand:
            reasons.extend(_constant_operand_reasons(ag, op))
        elif op.op_type in elementwise_unary | elementwise_binary:
            count = 2 if op.op_type in elementwise_binary else 1
            tensors = [ag.tensors.get(name) for name in op.inputs + op.outputs]
            if (len(op.inputs) != count or len(op.outputs) != 1
                    or any(t is None or t.is_constant for t in tensors)):
                reasons.append(
                    f"{op.op_type} takes one operand that is not a constant and gives one output"
                    if count == 1 else
                    f"{op.op_type} takes two operands that are not constants and gives one output")
            elif (count == 1 and tensors[0].shape != tensors[1].shape) or (
                    count == 2 and any(how is None for *_, how in stored_operands(ag, op) or [(None,)])):
                reasons.append("each operand must broadcast to the output, a tensor "
                               "operand at the output's rank")
            elif count == 2 and too_deep(stored_operands(ag, op)):
                reasons.append(_TOO_DEEP)
            elif quantized_op:
                if not all(_per_tensor(t.quant) for t in tensors):
                    reasons.append("elementwise int8 requires per-tensor quantization")
                elif op.op_type in {"Max", "Min"} and any(
                        not _same_quant(t.quant, tensors[0].quant) for t in tensors[1:]):
                    reasons.append("Max/Min requires identical input and output quantization")
        if op.op_type == "PRelu":
            if (len(op.inputs) != 2 or not constant_operand
                    or is_constant(ag, op.inputs[0])):
                reasons.append("PRelu requires a tensor followed by a constant alpha")
            elif (len(op.outputs) != 1 or op.outputs[0] not in ag.tensors
                  or len(ag.tensors[op.inputs[0]].shape) not in range(1, 5)
                  or ag.tensors[op.inputs[0]].shape != ag.tensors[op.outputs[0]].shape):
                reasons.append("PRelu requires equal input/output shapes of rank 1 to 4")
        if op.op_type == "Elu" and float(op.attrs.get("alpha", 1.0)) != 1.0:
            reasons.append("Elu requires alpha=1")
        if op.op_type == "LeakyRelu" and not math.isfinite(float(op.attrs.get("alpha", 0.01))):
            reasons.append("LeakyRelu requires a finite alpha")
        if op.op_type == "L2Normalization":
            epsilon = float(op.attrs.get("epsilon", 1e-6))
            if not math.isfinite(epsilon) or epsilon < 0:
                reasons.append("L2Normalization requires a finite nonnegative epsilon")
            if op.inputs and len(ag.tensors[op.inputs[0]].shape) > 4:
                reasons.append("L2Normalization requires rank at most 4")
        if quantized_op and op.op_type in {"LogSoftmax", "L2Normalization"}:
            output = ag.tensors.get(op.outputs[0]) if op.outputs else None
            scale, zero = ((1 / 16, 127) if op.op_type == "LogSoftmax" else (1 / 128, 0))
            if (output is None or not _per_tensor(output.quant)
                    or float(output.quant.scale[0]) != scale or int(output.quant.zero_point[0]) != zero):
                reasons.append(f"{op.op_type} requires output scale {scale} and zero point {zero}")
        if op.op_type in {"ReduceMean", "ReduceMax", "ReduceMin", "ReduceSum", "CumSum", "ArgMax", "ArgMin",
                          "ReduceAll"}:
            source = ag.tensors.get(op.inputs[0]) if op.inputs else None
            output = ag.tensors.get(op.outputs[0]) if op.outputs else None
            axes = op.attrs.get("axes", [])
            # An index reads its axis at any rank; the reductions run on rank 3.
            ranks = range(1, 7) if op.op_type in {"ArgMax", "ArgMin"} else range(3, 4)
            rank = len(source.shape) if source is not None else 0
            if (len(op.inputs) != 1 or len(op.outputs) != 1 or source is None or output is None
                    or source.is_constant or output.is_constant or rank not in ranks
                    or len(axes) != 1 or int(axes[0]) not in range(rank)):
                reasons.append(f"{op.op_type} needs one input of rank 1 to 6 and one constant axis"
                               if op.op_type in {"ArgMax", "ArgMin"} else
                               f"{op.op_type} needs one rank-3 input and one constant axis")
            else:
                axis = int(axes[0])
                shape = list(source.shape)
                if op.op_type != "CumSum":
                    if int(op.attrs.get("keepdims", 1)):
                        shape[axis] = 1
                    else:
                        shape.pop(axis)
                if tuple(shape) != output.shape:
                    reasons.append("output shape does not match the reduction axis")
                if quantized_op and op.op_type not in {"ArgMax", "ArgMin", "ReduceAll"}:
                    quants = [source.quant, output.quant]
                    if not all(_per_tensor(q) for q in quants):
                        reasons.append("int8 reductions require per-tensor quantization")
                    elif op.op_type in {"ReduceMax", "ReduceMin"} and not _same_quant(*quants):
                        reasons.append("ReduceMax/ReduceMin requires identical input and output quantization")
                    elif op.op_type == "CumSum":
                        if int(quants[0].zero_point[0]) != 0 and not op.attrs.get("tflite_seeded"):
                            reasons.append("int8 CumSum requires input zero point 0 to preserve ONNX prefix sums")
                        if float(quants[0].scale[0]) / float(quants[1].scale[0]) >= 2**19:
                            reasons.append("int8 CumSum output multiplier must be smaller than one")
            if op.op_type == "CumSum" and any(int(op.attrs.get(key, 0)) not in {0, 1}
                                             for key in ("exclusive", "reverse")):
                reasons.append("CumSum exclusive and reverse must be 0 or 1")
        if op.op_type in MOVEMENT_OPERATORS:
            if "movement" not in op.attrs:
                reasons.append("requires normalized indices or bounds")
        if op.op_type in {"ArgMax", "ArgMin"}:
            if (len(op.outputs) != 1 or output is None or output.dtype != _INT32 or output.quant is not None):
                reasons.append("index tensor must be unquantized int32")
            if int(op.attrs.get("select_last_index", 0)) != 0:
                reasons.append("select_last_index=1 is unsupported")
            if int(op.attrs.get("keepdims", 1)) not in {0, 1}:
                reasons.append("keepdims must be 0 or 1")
            if source is not None and any(not 0 < d <= 2**31 - 1 for d in source.shape):
                reasons.append("axis extent cannot be indexed by int32")
        auto_pad = op.attrs.get("auto_pad", "NOTSET")
        if op.op_type in {
            "Conv",
            "Conv1D",
            "DepthwiseConv",
            "ConvTranspose",
            "MaxPool",
            "AveragePool",
            "L2Pool",
        } and auto_pad not in ("", "NOTSET"):
            reasons.append(f"auto_pad={auto_pad!r} requires explicit pads")

        spatial_rank = _SPATIAL_RANK.get(op.op_type)
        if spatial_rank is not None and any(
                n not in ag.tensors or len(ag.tensors[n].shape) != spatial_rank
                for n in (*op.inputs[:1], *op.outputs[:1])):
            reasons.append(f"{op.op_type} needs rank-{spatial_rank} input and output")

        if op.op_type == "MatMul" and len(op.inputs) == 2 and all(n in ag.tensors for n in op.inputs):
            left, right = (ag.tensors[n].shape for n in op.inputs)
            if len(left) != len(right) or left[:-2] != right[:-2]:
                reasons.append("both operands need the same batch axes, and "
                               f"{'x'.join(map(str, left))} by {'x'.join(map(str, right))} broadcasts them")

        if op.op_type in {"Conv", "Conv1D"}:
            # Depthwise grouping was relabeled already; any other grouping
            # has no kernel.
            group = int(op.attrs.get("group", 1))
            if group != 1:
                reasons.append(
                    f"group={group} is not implemented (group=1, or one filter per "
                    "input channel as a depthwise convolution)")

        if op.op_type == "ConvTranspose":
            group = int(op.attrs.get("group", 1))
            if group != 1:
                reasons.append(f"group={group} is not implemented (group=1 only)")
            dilations = [int(value) for value in op.attrs.get("dilations", [1, 1])]
            if any(value != 1 for value in dilations):
                reasons.append("ConvTranspose dilation is not implemented")

        if op.op_type in {"MaxPool", "AveragePool", "L2Pool"}:
            if int(op.attrs.get("ceil_mode", 0)) != 0:
                reasons.append("ceil_mode=1 is not encoded")
            dilations = [int(value) for value in op.attrs.get("dilations", [1, 1])]
            if any(value != 1 for value in dilations):
                reasons.append("pooling dilation is not implemented")

        # Without padding every window lies inside the input, so counting the
        # padded positions changes nothing: PyTorch states the flag by default.
        if (
            op.op_type in {"AveragePool", "L2Pool"}
            and int(op.attrs.get("count_include_pad", 0)) != 0
            and any(int(pad) != 0 for pad in op.attrs.get("pads", []))
        ):
            reasons.append("count_include_pad=1 with padding is not encoded")

        if op.op_type == "MaxPool":
            if int(op.attrs.get("storage_order", 0)) != 0:
                reasons.append("storage_order=1 is not encoded")
            if len(op.outputs) != 1:
                reasons.append("MaxPool indices output is not implemented")

        if op.op_type in ("Softmax", "LogSoftmax", "L2Normalization", "LayerNormalization"):
            input_tensor = (
                ag.tensors.get(op.inputs[0]) if op.inputs else None
            )
            if input_tensor is None or not input_tensor.shape:
                reasons.append(f"{op.op_type} needs one input with a known shape that is not a scalar")
            else:
                rank = len(input_tensor.shape)
                axis = int(op.attrs.get("axis", -1))
                normalized_axis = axis + rank if axis < 0 else axis
                # The kernel reduces along the final stored dimension. Spatial
                # storage puts the channel axis there, the model's own order
                # puts the last ONNX axis there, so which axis is reducible is
                # a property of the tensor rather than of its rank.
                if rank in {3, 4} and input_tensor.layout is Layout.SPATIAL:
                    runtime_final_axis = 1
                else:
                    runtime_final_axis = rank - 1
                if normalized_axis != runtime_final_axis:
                    reasons.append(
                        f"{op.op_type} axis must map to the runtime's final "
                        f"dimension (axis {runtime_final_axis} for rank {rank} "
                        f"in {input_tensor.layout.value} layout)"
                    )

        if op.op_type == "LayerNormalization":
            # Scale is a weight and bias an optional one; both are indexed by
            # position along the normalized axis, so neither may be an
            # activation the plan would have to route.
            if not 2 <= len(op.inputs) <= 3:
                reasons.append(
                    "LayerNormalization needs a constant scale and an optional constant bias"
                )
            elif any(name not in ag.weight_data for name in op.inputs[1:]):
                reasons.append("scale and bias must be constants")
            if len(op.outputs) != 1:
                reasons.append(
                    "the mean and inverse-deviation outputs are not implemented"
                )
            if int(op.attrs.get("stash_type", 1)) != 1:
                reasons.append("stash_type other than float32 is not encoded")

        if op.op_type == "Gemm":
            if int(op.attrs.get("transA", 0)) != 0:
                reasons.append(
                    "transA transposes an activation, which the plan has no "
                    "field for and no constant can absorb")
            for name in ("alpha", "beta"):
                if float(op.attrs.get(name, 1.0)) != 1.0:
                    reasons.append(
                        f"{name} is not 1 and could not be folded into a "
                        "constant, and the plan has no field for it")

        if op.op_type == "Pad":
            amounts = op.attrs.get("pad_amounts")
            source = ag.tensors.get(op.inputs[0]) if op.inputs else None
            result = ag.tensors.get(op.outputs[0]) if op.outputs else None
            if op.attrs.get("mode", "constant") != "constant":
                reasons.append("only constant padding is executable")
            elif amounts is None or source is None or result is None or \
                    len(amounts) != 2 * len(source.shape) or min(amounts) < 0:
                reasons.append("Pad requires constant, non-negative widths and fill")
            elif source.quant is not None and (
                    result.quant is None or not _same_quant(result.quant, source.quant)):
                reasons.append("int8 Pad keeps its quantization")

        if op.op_type == "Concat":
            tensors = [ag.tensors.get(name) for name in op.inputs]
            result = ag.tensors.get(op.outputs[0]) if op.outputs else None
            normalized_axis = op.attrs.get("kernel_shape", [])
            rank = len(result.shape) if result is not None else 0
            if not tensors or result is None or any(
                tensor is None or len(tensor.shape) != rank for tensor in tensors
            ):
                reasons.append("Concat operands are not runtime tensors")
            elif rank not in (3, 4):
                reasons.append("runtime concatenates rank-3 and rank-4 only")
            elif normalized_axis not in [[axis] for axis in range(1, rank)]:
                reasons.append("runtime does not concatenate on the batch axis")
            elif normalized_axis != [rank - 1] and any(
                name in ag.weight_data for name in op.inputs
            ):
                reasons.append(
                    "a constant Concat part is only expressible along the "
                    "last stored axis"
                )
            elif any(
                name in ag.weight_data
                for name in op.inputs[1:]
            ):
                reasons.append(
                    "a constant Concat operand is only expressible as the "
                    "leading part"
                )

        if op.op_type == "Split":
            source = ag.tensors.get(op.inputs[0])
            parts = [ag.tensors.get(name) for name in op.outputs]
            axis = int(op.attrs.get("axis", 0))
            if source is None or any(part is None for part in parts):
                reasons.append("Split operands are not runtime tensors")
            else:
                rank = len(source.shape)
                axis = axis % rank if rank else 0
                if rank == 0 or any(
                    len(part.shape) != rank
                    or any(p != s for i, (p, s) in enumerate(zip(part.shape, source.shape))
                           if i != axis)
                    for part in parts
                ):
                    reasons.append(
                        "every Split part keeps the shape it was cut from"
                    )

        if op.op_type in {"Resize", "ResizeLinear"}:
            linear = op.op_type == "ResizeLinear"
            coordinate = op.attrs.get("coordinate_transformation_mode", "half_pixel")
            nearest = op.attrs.get("nearest_mode", "round_prefer_floor")
            mode = op.attrs.get("mode", "nearest")
            if linear:
                if coordinate not in {"half_pixel", "asymmetric", "align_corners"}:
                    reasons.append("bilinear Resize requires half_pixel, asymmetric or align_corners coordinates")
            elif mode != "nearest":
                reasons.append(f"Resize mode={mode} is not encoded")
            elif (coordinate, nearest) not in {
                ("asymmetric", "floor"), ("align_corners", "round_prefer_ceil"),
                ("tf_half_pixel_for_nn", "floor"), ("half_pixel", "round_prefer_ceil"),
            }:
                reasons.append("Resize nearest_mode and coordinate_transformation_mode must state a TFLite sampling convention")
            if "axes" in op.attrs:
                reasons.append("Resize axes is not encoded")
            if op.attrs.get("antialias", 0) or op.attrs.get("exclude_outside", 0):
                reasons.append("Resize antialias and exclude_outside are not encoded")
            if op.attrs.get("keep_aspect_ratio_policy", "stretch") != "stretch":
                reasons.append("Resize requires keep_aspect_ratio_policy=stretch")
            if op.attrs.get("resize_error"):
                reasons.append(op.attrs["resize_error"])
            input_tensor = ag.tensors.get(op.inputs[0]) if len(op.inputs) == 1 else None
            output_tensor = ag.tensors.get(op.outputs[0]) if len(op.outputs) == 1 else None
            if (input_tensor is None or output_tensor is None or
                    len(input_tensor.shape) != 4 or len(output_tensor.shape) != 4):
                reasons.append("runtime supports rank-4 Resize only")
            else:
                in_n, in_c, in_h, in_w = input_tensor.shape
                out_n, out_c, out_h, out_w = output_tensor.shape
                if (min(in_h, in_w, out_h, out_w) <= 0 or
                        in_n != out_n or in_c != out_c):
                    reasons.append("Resize requires unchanged N/C and positive H/W extents")
                else:
                    explicit = op.attrs.get("resize_scales")
                    iq, oq = input_tensor.quant, output_tensor.quant
                    integer = (linear and input_tensor.dtype == _INT8 and iq is not None and
                               oq is not None and np.array_equal(iq.scale, oq.scale) and
                               np.array_equal(iq.zero_point, oq.zero_point))
                    for axis, (extent, target) in enumerate(((in_h, out_h), (in_w, out_w))):
                        if explicit and math.floor(float(np.float32(extent) * np.float32(explicit[axis]))) != target:
                            reasons.append("Resize scales disagree with output H/W extents")
                        if integer:
                            ni, no = (extent - 1, target - 1) if coordinate == "align_corners" and target > 1 else (extent, target)
                            scale_10 = (math.floor(1024.0 / explicit[axis] + 0.5)
                                        if explicit and coordinate != "align_corners" else (1024 * ni + no // 2) // no)
                            last = (target - 1) * scale_10 + (scale_10 // 2 if coordinate == "half_pixel" else 0)
                            pos = last - (512 if coordinate == "half_pixel" else 0)
                            if (1024 * extent + target // 2 > 2147483647 or last > 2147483647 or
                                    pos > 2147482624 or max(0, pos // 1024) >= extent):
                                reasons.append("int8 bilinear Resize exceeds the defined TFLite reference coordinate range")

        if op.op_type in {"Add", "Sub", "Mul"}:
            dynamic_inputs = [
                ag.tensors[name]
                for name in op.inputs
                if name in ag.tensors and not ag.tensors[name].is_constant
            ]
            constant_names = [name for name in op.inputs if is_constant(ag, name)]
            output = ag.tensors.get(op.outputs[0]) if len(op.outputs) == 1 else None

            if len(dynamic_inputs) not in {1, 2} or (
                len(dynamic_inputs) + len(constant_names) != 2
            ):
                reasons.append(f"{op.op_type} takes exactly two operands")
            elif len(op.outputs) != 1 or output is None:
                reasons.append(f"{op.op_type} needs one output with a known shape")
            else:
                operands = stored_operands(ag, op)
                per_channel = operands is not None and len(dynamic_inputs) == 2 and \
                    operands[1][3] == PERIODIC and \
                    all(dim == 1 for dim in operands[1][2][:-1])
                # A tensor operand has the output's rank; a constant may be
                # written shorter.
                if operands is None or any(how is None for *_, how in operands):
                    reasons.append(
                        "each operand must broadcast to the output, a tensor "
                        "operand at the output's rank"
                    )
                elif too_deep(operands):
                    reasons.append(_TOO_DEEP)
                elif per_channel:
                    stage = _stage_of(ag, op)
                    # One row high, a per-channel operand is loaded whole
                    # for every band of a rank-4 height stripe. No other tile
                    # executor has that rule.
                    tiled = stage is not None and stage.tile_plan is not None \
                        and stage.tile_plan.tileable
                    if stage is not None and (
                        stage.chain_id != 0xFFFF
                        or (tiled and (
                            stage.tile_plan.tile_width != 0
                            or stage.tile_plan.axis != TILE_AXIS_HEIGHT_OR_LENGTH
                            or len(dynamic_inputs[0].shape) != 4))
                    ):
                        reasons.append(
                            "a per-channel operand is banded only by a "
                            "rank-4 height stripe"
                        )

                if constant_names:
                    reasons.extend(_constant_operand_reasons(ag, op))

        if reasons:
            issues.append(
                UnsupportedOperatorIssue(
                    op_name=op.name,
                    op_type=op.op_type,
                    reason=", ".join(reasons),
                )
            )

    return OperatorSupportValidation(issues=tuple(issues))


@dataclass(frozen=True)
class MemoryPlanIssue:
    """A stage or chain that cannot execute within the fast-memory budget."""

    stage_id: int
    required_bytes: int
    budget: int
    reason: str
    # 0 for a unit of the validated graph, else the position (from 1) of its subgraph that holds it.
    subgraph: int = 0

    def describe(self) -> str:
        return (
            f"stage {self.stage_id} needs {fmt_bytes(self.required_bytes)} of fast memory, "
            f"the budget is {fmt_bytes(self.budget)} ({self.reason})"
        )


@dataclass(frozen=True)
class MemoryPlanValidation:
    """Result of validating every runtime execution unit in a plan."""

    scheduled_peak_bytes: int
    issues: tuple[MemoryPlanIssue, ...]

    @property
    def feasible(self) -> bool:
        return not self.issues


def validate_memory_plan(ag: AnalyzedGraph) -> MemoryPlanValidation:
    """Validate that every stage or chain fits the fast-memory budget.

    A zero budget means no deployment constraint was requested.  Structural
    analysis and binary-format tests may use that mode; the deployment CLI
    separately requires a positive budget before emitting a plan.
    """
    budget = ag.mem_budget
    if budget <= 0:
        return MemoryPlanValidation(scheduled_peak_bytes=0, issues=())

    issues: list[MemoryPlanIssue] = []
    scheduled_peak = 0

    for stage, required, reason, invalid in _execution_units(ag):
        scheduled_peak = max(scheduled_peak, required)
        if invalid or required > budget:
            issues.append(
                MemoryPlanIssue(
                    stage_id=stage.stage_id,
                    required_bytes=required,
                    budget=budget,
                    reason=reason,
                )
            )

    if not ag.stages:
        issues.append(
            MemoryPlanIssue(
                stage_id=0,
                required_bytes=ag.peak_memory_bytes,
                budget=budget,
                reason="no executable stages were produced",
            )
        )

    # The subgraphs control flow runs use the same fast arena in turn.
    for position, sub in enumerate(ag.subgraphs, start=1):
        nested = validate_memory_plan(sub)
        scheduled_peak = max(scheduled_peak, nested.scheduled_peak_bytes)
        issues.extend(replace(issue, reason=f"{issue.reason} (subgraph {position})",
                              subgraph=position)
                      for issue in nested.issues)

    return MemoryPlanValidation(
        scheduled_peak_bytes=scheduled_peak,
        issues=tuple(issues),
    )


def scheduled_fast_peak(ag: AnalyzedGraph) -> int:
    """Fast-pool bytes the largest stage or chain holds at once, in the graph
    or a subgraph its control flow runs: the figure `validate_memory_plan`
    checks against the budget, without the decompressed-weight reserve. It
    does not depend on the budget."""
    peak = max((required for _, required, _, _ in _execution_units(ag)), default=0)
    return max([peak, *(scheduled_fast_peak(sub) for sub in ag.subgraphs)])


def _execution_units(ag: AnalyzedGraph):
    """Yield ``(stage, required_bytes, reason, invalid)`` per execution unit;
    non-head chain members execute as part of their head's unit."""
    for stage in ag.stages:
        if stage.chain_id != 0xFFFF and stage.chain_id != stage.stage_id:
            continue
        yield (stage, *_execution_unit_requirement(ag, stage))


def _execution_unit_requirement(
    ag: AnalyzedGraph, stage: Stage
) -> tuple[int, str, bool]:
    """Return ``(required_bytes, reason, invalid)`` for an execution unit."""
    # A control-flow operator copies its operands and results in slow memory
    # and holds nothing in the fast arena; its subgraphs are validated apart.
    if any(ag.ops[i].op_type in CONTROL_FLOW for i in stage.op_indices):
        return 0, "control flow", False
    if stage.chain_id != 0xFFFF:
        chain_stages = sorted(
            (candidate for candidate in ag.stages if candidate.chain_id == stage.chain_id),
            key=lambda candidate: candidate.stage_id,
        )
        if (
            stage.chain_id != stage.stage_id
            or stage.chain_tile_h <= 0
            or len(chain_stages) != stage.chain_len
        ):
            return stage.peak_bytes, "internal error: invalid chain metadata", True

        weight_shapes = _ag_weight_shapes(ag)
        params = [_get_stage_spatial_params(ag, candidate, weight_shapes)
                  for candidate in chain_stages]
        heights = _back_propagate_tile_heights(params, stage.chain_tile_h)
        required = _chain_fast_bytes(ag, chain_stages, heights, weight_shapes)
        return required, f"smallest tile of a chain of {len(chain_stages)} stages", False

    tile_plan = stage.tile_plan
    if tile_plan is not None:
        if not tile_plan.tileable:
            if tile_plan.min_tile_bytes > 0 and not tile_plan.untileable_ops:
                return tile_plan.min_tile_bytes, "smallest tile", False
            names = ", ".join(name for name, _ in tile_plan.untileable_ops)
            reason = f"runs untiled: {names}" if names else "runs untiled"
            return stage.peak_bytes, reason, True
        if tile_plan.tiled_peak_bytes <= 0:
            return stage.peak_bytes, "internal error: the tile solver produced no working set", True
        if tile_plan.min_2d_tile_infeasible:
            return tile_plan.min_tile_bytes, "smallest 2D tile", False
        return tile_plan.tiled_peak_bytes, "smallest tile", False

    return stage.peak_bytes, "runs untiled", False


@dataclass(frozen=True)
class SlowMemoryUsage:
    slow_peak_bytes: int
    slow_budget: int
    overflow_stage_ids: tuple[int, ...]
    stage_bytes: tuple[int, ...] = ()   # in use while each stage runs; a chain's in each of its stages

    @property
    def fits(self) -> bool:
        return not self.overflow_stage_ids


def _constant_operand_reasons(ag: AnalyzedGraph, op: OpNode) -> list[str]:
    """Why a binary operator's constant operand is not expressible.

    The plan holds the constant as the operator's weight, aligned to the
    output's rank in its layout, and names its side, its quantization for
    int8, and its shape where the length alone does not say it. Dense constants
    need an independent band with a global origin to run tiled.
    """
    constants = [name for name in op.inputs if is_constant(ag, name)]
    dynamic = [ag.tensors.get(name) for name in op.inputs if not is_constant(ag, name)]
    if len(constants) != 1 or len(dynamic) != 1 or dynamic[0] is None:
        return [f"{op.op_type} takes one operand that is not a constant and at most one constant"]
    name = constants[0]
    output = ag.tensors.get(op.outputs[0]) if len(op.outputs) == 1 else None
    constant = ag.weight_data.get(name)
    if output is None:
        return [f"{op.op_type} needs one output with a known shape"]
    if constant is None:
        return [f"constant operand {name!r} has no data"]
    reasons = []
    if dynamic[0].dtype == _INT32:
        if str(constant.dtype) != "int32":
            reasons.append(f"constant operand {name!r} is not int32 like its operator")
    elif dynamic[0].dtype == _INT8:
        quant = ag.tensors[name].quant if name in ag.tensors else None
        if str(constant.dtype) != "int8" or quant is None or quant.scale.size != 1:
            reasons.append(f"constant operand {name!r} is not per-tensor int8")
        elif op.op_type in {"Max", "Min"} and any(
                info.quant is None or not _same_quant(info.quant, quant) for info in (dynamic[0], output)):
            reasons.append("Max/Min requires identical input and output quantization")
    elif str(constant.dtype) != "float32":
        reasons.append(f"constant operand {name!r} is not float data")
    operands = stored_operands(ag, op)
    how = next((entry[3] for entry in operands or () if entry[0] == name), None)
    if how is None:
        reasons.append(f"constant operand {name!r} does not broadcast to the output")
    elif how == DENSE and constant.size != 1:
        stage = _stage_of(ag, op)
        if stage is not None and (
                stage.chain_id != 0xFFFF
                or (stage.tile_plan is not None and stage.tile_plan.tileable)):
            if (len(stage.op_indices) != 1 or stage.chain_id != 0xFFFF
                    or stage.tile_plan.band_kind != TILE_BAND_KIND_LEADING):
                reasons.append(f"constant operand {name!r} cannot be offset for tiled execution")
    return reasons


def runs_whole(ag: AnalyzedGraph, stage: Stage, fast_total: int) -> bool:
    """Whether the runtime executes this stage in one pass rather than in tiles.

    A stage reaches the tiled path only when it carries a usable tile plan and
    its own boundary tensors do not fit together in the fast memory it may
    use: the pool, or the plan's tiled peak when that is smaller. A Reshape and
    a band along a leading axis take it whatever fits. Mirrors route_stage in
    the runtime.
    """
    if stage.chain_len >= 2:
        return False
    plan = stage.tile_plan
    if plan is None or not plan.tileable:
        return True
    if plan.band_kind in (TILE_BAND_KIND_RESHAPE, TILE_BAND_KIND_LEADING):
        return False
    names = dict.fromkeys([*stage.input_tensors, *stage.output_tensors])
    total_io = sum(align_up(ag.tensors[n].size_bytes) for n in names if n in ag.tensors)
    return total_io <= min(plan.tiled_peak_bytes or fast_total, fast_total)


def io_in_fast(ag: AnalyzedGraph) -> bool:
    """Whether the graph reads its model inputs in place and keeps its outputs
    in the fast pool.

    That is one stage with no tile plan, no chain, no control flow and no
    state, which reads every model input and writes every model output. The
    caller then places the inputs in the fast pool, the stage reads them there
    and leaves its outputs there, so the run needs slow memory only for what
    the stage cannot fit in the fast pool. Mirrors
    tigris_plan_io_in_fast in the runtime, which also requires schema 5 or
    later.
    """
    if ag.schema_version < SCHEMA_VERSION_TILE_AXIS:
        return False
    if len(ag.stages) != 1 or ag.state_ports:
        return False
    stage = ag.stages[0]
    if stage.tile_plan is not None or stage.chain_len >= 2:
        return False
    if any(op.op_type in CONTROL_FLOW for op in ag.ops):
        return False
    return (set(ag.model_inputs) <= set(stage.input_tensors)
            and set(ag.model_outputs) <= set(stage.output_tensors))


def untiled_stage_spill(
    ag: AnalyzedGraph, stage: Stage, fast_total: int, *, outputs_in_fast: bool = False,
    overwrites: list[dict[str, int]] | None = None
) -> int:
    """Bytes a stage run in one pass pushes into slow memory on its own.

    The executor allocates each operator's output in the fast pool, compacts
    when that fails, writes over an input that ends there where the plan allows
    it, and falls back to slow when it still does not fit. What
    lands in slow stays there for the rest of the stage: nothing compacts the
    slow pool until the stage is over. So a stage whose working set exceeds
    the fast pool leaves a trail of intermediates in slow that no boundary
    tensor accounts for, and a budget check that counts only boundary tensors
    reads far too low.

    This walks the stage the way the executor does, holding live bytes rather
    than a bump pointer because compaction is what makes those equivalent.
    With ``outputs_in_fast`` the stage outputs are not otherwise counted in
    slow memory, so one that lands there counts too. ``overwrites`` holds
    operator_overwrites of every operator, for callers that ask often.
    """
    alias = pure_reinterpretations(ag)

    def sized(name: str) -> int:
        info = ag.tensors.get(name)
        if info is None:
            return 0
        return align_up(info.size_bytes)

    ops = [ag.ops[i] for i in stage.op_indices]
    outputs = set(stage.output_tensors)
    last_use: dict[str, int] = {}
    for position, op in enumerate(ops):
        for name in op.inputs:
            if name in ag.tensors and not ag.tensors[name].is_constant:
                last_use[name] = position
    # An output nothing in the stage reads dies where it is written.
    for position, op in enumerate(ops):
        for name in op.outputs:
            if name in ag.tensors and name not in last_use:
                last_use[name] = position
    # A reshape that moves no byte shares its source's buffer, so the group
    # dies at its last read, and survives the stage with any member that does.
    group_last: dict[str, int] = {}
    for name, position in last_use.items():
        group = alias.get(name, name)
        group_last[group] = max(group_last.get(group, position), position)
    kept = {alias.get(name, name) for name in outputs}

    # The runtime keeps a stage within its serialized working set even when
    # the arena is larger.
    peak = stage.peak_bytes
    if stage.tile_plan is not None and stage.tile_plan.tileable:
        peak = stage.tile_plan.tiled_peak_bytes
    capacity = peak if 0 < peak < fast_total else fast_total

    live: dict[str, int] = {}
    for name in dict.fromkeys(stage.input_tensors):
        live[name] = sized(name)
    placed = set(live)
    spilled = 0

    for position, op in enumerate(ops):
        for name in op.outputs:
            if name in placed or name not in ag.tensors:
                continue
            if alias.get(name) is not None:
                placed.add(name)
                continue
            size = sized(name)
            over = sum(live.values()) + size - capacity
            if over > 0:
                index = stage.op_indices[position]
                savings = operator_overwrites(ag, index) if overwrites is None else overwrites[index]
                over -= max((saved for source, saved in savings.items()
                             if group_last[group := alias.get(source, source)] == position
                             and group in live and group not in kept), default=0)
            if over <= 0:
                live[name] = size
            elif outputs_in_fast or name not in outputs:
                # A stage output that lands in slow is already counted as a
                # tensor crossing the boundary; only the intermediates the
                # stage leaves behind are extra.
                spilled += size
            placed.add(name)
        for name in [*op.inputs, *op.outputs]:
            group = alias.get(name, name)
            if group_last.get(group) == position and group not in kept:
                live.pop(group, None)
    return spilled


def written_in_place(ag: AnalyzedGraph, stage: Stage, fast_total: int) -> tuple[str, str] | None:
    """The (output, input) of a stage the runtime writes over its own input.

    A row-banded stage gathers a band out of its input before any op runs and
    scatters the result back to the same rows, so one buffer can carry both
    tensors. The runtime does that whenever the two agree on size and on row
    view, nothing after the stage reads the input, and the input is not a
    model input, whose buffer belongs to the caller, unless the plan lets
    stages overwrite those. Nor is it an output: the
    runtime keeps a model, state or subgraph output until the run or the
    subgraph ends, so nothing is written over it. To the analysis a state
    output is a model output, and so is a control-flow body's output in the
    body's own graph. Mirrored here so the slow pool is not sized for a pair
    that never coexists.

    The rule is deliberately the narrower of the two: every condition the
    runtime tests is tested here, plus the same total-I/O threshold that sends
    a stage down the banded path at all. Claiming an alias the runtime does
    not make would under-size the pool.
    """
    plan = stage.tile_plan
    if (len(stage.input_tensors) != 1 or len(stage.output_tensors) != 1
            or plan is None or not plan.tileable or plan.axis != TILE_AXIS_HEIGHT_OR_LENGTH
            or plan.band_kind == TILE_BAND_KIND_LEADING):
        return None
    src, dst = stage.input_tensors[0], stage.output_tensors[0]
    if src in ag.model_outputs or (src in ag.model_inputs and not ag.overwrite_inputs):
        return None
    in_info, out_info = ag.tensors.get(src), ag.tensors.get(dst)
    if (in_info is None or out_info is None or in_info.size_bytes != out_info.size_bytes
            or _row_view(in_info) != _row_view(out_info)):
        return None
    if not _stage_is_row_tiled(ag, stage, [ag.ops[i] for i in stage.op_indices]):
        return None
    # Chain members carry no tile plan, so only runs_whole's total-I/O rule decides.
    if runs_whole(ag, stage, fast_total):
        return None
    if any(src in op.inputs for op in ag.ops[stage.op_indices[-1] + 1:]):
        return None
    return dst, src


def overwrite_lead(row_in: int, row_out: int, rows: int, stride: int, pad: int) -> int:
    """Bytes an input starts above the output written over it, so that no band
    writes input rows a later band reads.

    Once output rows [0, r) are written, the next band reads from input row
    max(0, r * stride - pad). The lead is the largest excess of the bytes
    written over the bytes no longer needed, linear on both sides of
    r = pad / stride. Mirrors overwrite_lead in the runtime.
    """
    knee = pad // stride
    return max(0, *(r * row_out - max(0, r * stride - pad) * row_in
                    for r in (min(at, rows - 1) for at in (knee, knee + 1, rows - 1))))


def first_unit(ag: AnalyzedGraph) -> list[Stage]:
    """The stages that run first, as one unit: a chain, or a single stage."""
    return ag.stages[:max(1, ag.stages[0].chain_len)] if ag.stages else []


def unstreamed(ag: AnalyzedGraph, group: list[Stage], last_read: dict[str, int],
               fast_total: int) -> str | None:
    """Why the application cannot supply the model input row by row while
    `group`, the first unit, reads it; None when it can. The runtime's
    loader checks the same in streamed_input_valid."""
    if len(ag.model_inputs) != 1:
        return f"only a model with one input can stream it, this one has {len(ag.model_inputs)}"
    if any(op.op_type in CONTROL_FLOW for op in ag.ops):
        return "a model with subgraphs cannot stream its input"
    name = ag.model_inputs[0]
    first = group[0] if group else None
    if first is None or first.op_indices[0] != 0 or first.input_tensors != [name]:
        return f"input {name!r} cannot be streamed: the first operators do not read it alone"
    if name in ag.model_outputs or last_read[name] > first.op_indices[-1]:
        return f"input {name!r} cannot be streamed: it is read again after the first stage"
    if (_serialized_rows(ag.tensors[name]) or 0) < 2 or len(group) == 1 and (
            runs_whole(ag, first, fast_total) or first.tile_plan.band_kind != TILE_BAND_KIND_STRIPE):
        return f"input {name!r} cannot be streamed: the first stage does not read it in bands of rows"
    return None


def streamed_input(ag: AnalyzedGraph, group: list[Stage], last_read: dict[str, int],
                   fast_total: int) -> str | None:
    """The model input that the application supplies row by row while `group`
    reads it; None when the graph streams none or the group cannot take it so."""
    if not ag.stream_input or unstreamed(ag, group, last_read, fast_total):
        return None
    return ag.model_inputs[0]


def overwritten_bytes(ag: AnalyzedGraph, group: list[Stage], last_read: dict[str, int]) -> int:
    """Slow bytes a unit that runs in bands of rows saves by writing the output of
    its last operator over the largest input that ends with its first stage.
    Mirrors place_band_outputs in the runtime."""
    first, last = group[0], group[-1]
    if not ag.overwrite_inputs:
        return 0
    if len(group) == 1 and first.tile_plan.band_kind != TILE_BAND_KIND_STRIPE:
        return 0
    name = ag.ops[last.op_indices[-1]].outputs[0]
    out = ag.tensors[name]
    rows_out = _serialized_rows(out)
    if name not in last.output_tensors or rows_out is None:
        return 0
    stride, pad, weight_shapes = 1, 0, _ag_weight_shapes(ag)
    for op in (ag.ops[i] for stage in group for i in stage.op_indices):
        category = op_category(op)
        if category is TileCategory.UPSAMPLE:
            return 0
        if category in (TileCategory.CONV, TileCategory.POOL):
            pad += int((op.attrs.get("pads") or (0,))[0]) * stride
            stride *= _window(op, 0, weight_shapes)[1]
    # An input one row high is broadcast over the bands, which need it whole.
    rows_in = max(_serialized_rows(ag.tensors[name]) or 0 for name in first.input_tensors)
    size_in = max((ag.tensors[name].size_bytes for name in first.input_tensors
                   if last_read[name] <= first.op_indices[-1]
                   and _serialized_rows(ag.tensors[name]) == rows_in), default=0)
    if not size_in:
        return 0
    lead = align_up(overwrite_lead(size_in // rows_in, out.size_bytes // rows_out, rows_out, stride, pad))
    size_out = align_up(out.size_bytes)
    return max(0, align_up(size_in) + size_out - max(size_out, lead + align_up(size_in)))


def overwrite_leads(ag: AnalyzedGraph, index: int) -> dict[str, int]:
    """The overwrite_lead of each input an operator of a stage that runs whole
    could write its output over, if the input ends with it."""
    op = ag.ops[index]
    names = [name for name in op.inputs if name in ag.tensors and not ag.tensors[name].is_constant]
    if (not ag.overwrite_inputs or not names or len(op.outputs) != 1
            or any(len(ag.tensors[name].shape) != 4 for name in (*names, *op.outputs))
            or op_category(op) not in (TileCategory.CONV, TileCategory.POOL, TileCategory.POINTWISE)
            or _independent_band(ag, op, row_tiled=False)):
        return {}
    out = ag.tensors[op.outputs[0]]
    rows_out = _serialized_rows(out)
    plan = solve_tile_plan(ag, Stage(0, [index], names, list(op.outputs)), 1 << 30)
    if rows_out is None or plan is None or not plan.tileable or plan.band_kind != TILE_BAND_KIND_STRIPE:
        return {}
    stride, pad = 1, 0
    if op_category(op) in (TileCategory.CONV, TileCategory.POOL):
        stride = _window(op, 0, _ag_weight_shapes(ag))[1]
        pad = int((op.attrs.get("pads") or (0,))[0])
    rows_in = max(_serialized_rows(ag.tensors[name]) or 0 for name in names)
    return {name: overwrite_lead(ag.tensors[name].size_bytes // rows_in, out.size_bytes // rows_out,
                                 rows_out, stride, pad)
            for name in names
            if _serialized_rows(ag.tensors[name]) == rows_in and name not in ag.model_outputs}


def operator_overwrites(ag: AnalyzedGraph, index: int) -> dict[str, int]:
    """Fast bytes an operator saves by writing its output over each input that
    could end with it. The runtime then runs it in bands of rows, one row at
    the least, so the input starts one more output row above the output.
    Mirrors place_op_over_input in the runtime."""
    saved = {}
    for name, lead in overwrite_leads(ag, index).items():
        size, out = (align_up(ag.tensors[n].size_bytes) for n in (name, ag.ops[index].outputs[0]))
        if (less := size + out - overwriting_bytes(ag, index, name, lead, 1)) > 0:
            saved[name] = less
    return saved


def overwriting_bytes(ag: AnalyzedGraph, index: int, name: str, lead: int, rows: int) -> int:
    """Fast bytes of an operator's output and the input `name` it writes over in bands of `rows`."""
    out = ag.tensors[ag.ops[index].outputs[0]]
    return max(align_up(out.size_bytes), align_up(lead + rows * (out.size_bytes // _serialized_rows(out)))
               + align_up(ag.tensors[name].size_bytes))


def overwriting_bands(ag: AnalyzedGraph, index: int, name: str, lead: int, free: int) -> tuple[int, int]:
    """How often an operator that writes over the input `name` runs with `free` fast bytes beside
    its inputs, and the rows of a band that are enough for it. Mirrors place_op_over_input."""
    out = ag.tensors[ag.ops[index].outputs[0]]
    rows = _serialized_rows(out)
    fit = (free // TENSOR_ALIGN * TENSOR_ALIGN - lead) // (out.size_bytes // rows)
    bands = -(-rows // min(max(fit, 1), rows))
    return bands, -(-rows // bands)


def _serialized_rows(info) -> int | None:
    """Rows along the serialized axis 1 of a batch-1 tensor of rank 3 or more, else None."""
    if len(info.shape) not in (3, 4) or info.shape[0] != 1:
        return None
    return int(info.shape[serialized_axis_map(len(info.shape), info.layout).index(1)]) or None


def whole_stage_overwrite(ag: AnalyzedGraph, stage: Stage, last_read: dict[str, int], spilled: int) -> int:
    """Slow bytes a stage that runs whole saves by giving the slow memory of the
    inputs nothing reads again to its outputs and to the `spilled` bytes of its
    operators. It loads those inputs before it writes anything."""
    if not ag.overwrite_inputs:
        return 0
    ended = sum(align_up(ag.tensors[name].size_bytes) for name in stage.input_tensors
                if last_read[name] <= stage.op_indices[-1])
    stored = sum(align_up(ag.tensors[name].size_bytes) for name in stage.output_tensors)
    return min(ended, stored + spilled)


def row_band_aliases(ag: AnalyzedGraph, fast_total: int) -> dict[str, str]:
    """Stage outputs the runtime writes over their own input, output -> input."""
    return dict(filter(None, (written_in_place(ag, stage, fast_total) for stage in ag.stages)))


def slow_pool_usage(ag: AnalyzedGraph, *, body: bool = False) -> SlowMemoryUsage:
    """Slow/PSRAM residency. Empty overflow_stage_ids == fits.

    Every stage spills its outputs to slow memory and loads its inputs back
    from there, tiled or not, so residency is measured over every stage rather
    than only the ones that need tiling.

    The slow-resident set is every tensor that crosses a stage boundary (a
    stage's input or output tensor) and every control-flow result, except
    what a chain streams between its stages and a streamed model input. Unless
    `body` is set, every other model input is resident from the start until at least the end of the first
    group. When the model I/O stays in fast memory (io_in_fast), only the
    single stage's spill reaches slow memory. PSRAM is freed per execution
    group (a stage, or a chain, which runs as a unit), not at per-op
    granularity, so residency is measured per group over its whole op-step
    INTERVAL, never sampled at individual op steps.

    For a group G, let its op-step interval be [first, last] = [min, max] of
    the op indices of its stages. A boundary tensor is slow-resident during G
    iff the steps from its birth to its last read overlap that interval. The
    group's residency is the sum of those tensors' sizes, plus the spill of a
    stage that runs whole and the peak of any subgraph it runs; the peak is the
    max over groups, and a group overflows when its sum exceeds slow_budget.

    Interval overlap counts a stage's own inputs AND outputs concurrently
    (both always overlap G) as well as a long-lived skip that spans G (its
    interval still overlaps). A per-op-step sample under-counts a MULTI-OP
    stage whose input dies at an early op step and whose output is born at a
    later op step to max(input, output): no single sampled step sees both,
    even though both occupy slow memory for the whole stage. Interval overlap
    upper-bounds true concurrent residency, the conservative choice for a
    fail-closed budget check.
    """
    slow_budget = ag.budget.slow
    if not ag.stages:
        return SlowMemoryUsage(0, slow_budget, ())
    fast_total = ag.budget.fast + ag.budget.fast_reserve
    if not body and io_in_fast(ag):
        # Model I/O stays in fast; only what the stage cannot fit reaches slow memory.
        peak = untiled_stage_spill(ag, ag.stages[0], fast_total, outputs_in_fast=True)
        return SlowMemoryUsage(peak, slow_budget,
                               (0,) if slow_budget > 0 and peak > slow_budget else (), (peak,))
    ag = compute_lifetimes(ag)
    last_read = last_reads(ag)
    aligned = align_up

    # Stages execute one group at a time: a chain runs as a unit, everything
    # else on its own. Slow residency is held for the whole group, so a chain
    # is measured over its whole op interval rather than stage by stage.
    groups: list[list[Stage]] = []
    index = 0
    while index < len(ag.stages):
        stage = ag.stages[index]
        span = stage.chain_len if (
            stage.chain_len >= 2 and stage.chain_id == stage.stage_id
        ) else 1
        groups.append(ag.stages[index:index + span])
        index += span

    # A chain streams every tensor it produces short of its last stage, so
    # those never reach slow memory at all.
    streamed: set[str] = set()
    for group in groups:
        for stage in group[:-1]:
            streamed.update(stage.output_tensors)

    # Slow-resident set: every tensor that crosses a stage boundary.
    slow_names: set[str] = set()
    for s in ag.stages:
        slow_names.update(s.input_tensors)
        slow_names.update(s.output_tensors)
        # Control flow writes every result in slow memory, read later or not.
        for i in s.op_indices:
            if ag.ops[i].op_type in CONTROL_FLOW:
                slow_names.update(ag.ops[i].outputs)
    slow_names -= streamed
    supplied = None if body else streamed_input(ag, groups[0], last_read, fast_total)
    slow_names.discard(supplied)

    # A stage that writes its output over its own input holds one buffer, not
    # two, so the pair counts once over the union of their lifetimes.
    aliases = row_band_aliases(ag, fast_total)
    buffers: list[tuple[int, int, int]] = []  # birth, death, size
    merged: set[str] = set()
    for dst, src in aliases.items():
        if dst not in ag.lifetimes or src not in ag.lifetimes:
            continue
        a, b = ag.lifetimes[src], ag.lifetimes[dst]
        buffers.append((
            min(a.birth_step, b.birth_step),
            max(last_read[src], last_read[dst]),
            aligned(ag.tensors[dst].size_bytes),
        ))
        merged.add(dst)
        merged.add(src)
    # A reshape's two tensors share a buffer in the fast pool only: each one that
    # crosses a stage boundary has a slow buffer until its own last read.
    for n in slow_names:
        if n in ag.lifetimes and n not in merged:
            buffers.append((ag.lifetimes[n].birth_step, last_read[n], aligned(ag.tensors[n].size_bytes)))
    # The caller places every model input and the runtime every variable in
    # slow memory before the first stage, read or not. One no stage reads is
    # released after the first group of stages. A control-flow body's inputs
    # are counted by the operator that runs it.
    first_end = max((i for s in groups[0] for i in s.op_indices), default=-1)
    for n in () if body else ag.model_inputs:
        if n in slow_names or n == supplied or n not in ag.lifetimes:
            continue
        lt = ag.lifetimes[n]
        buffers.append((lt.birth_step, max(lt.death_step, first_end), aligned(lt.size_bytes)))

    def interval_bytes(first: int, last: int) -> int:
        return sum(
            size
            for birth, death, size in buffers
            if birth <= last and death >= first
        )

    peak = 0
    overflow: list[int] = []
    stage_bytes: list[int] = []
    for group in groups:
        steps = [i for s in group for i in s.op_indices]
        if not steps:
            stage_bytes += [0] * len(group)
            continue
        group_peak = interval_bytes(min(steps), max(steps))
        control = any(ag.ops[i].op_type in CONTROL_FLOW for i in steps)
        if len(group) == 1 and not control and runs_whole(ag, group[0], fast_total):
            spilled = untiled_stage_spill(ag, group[0], fast_total)
            group_peak += spilled - whole_stage_overwrite(ag, group[0], last_read, spilled)
        elif not control and (supplied is None or group is not groups[0]):
            group_peak -= overwritten_bytes(ag, group, last_read)
        # A control-flow stage holds its own tensors while the subgraph it
        # runs holds its peak beside them.
        group_peak += max((slow_pool_usage(ag.subgraphs[index], body=True).slow_peak_bytes
                           for op in (ag.ops[i] for i in steps) if op.op_type in CONTROL_FLOW
                           for index in (op.attrs[key] for key in CONTROL_FLOW[op.op_type])),
                          default=0)
        peak = max(peak, group_peak)
        stage_bytes += [group_peak] * len(group)
        # Without a slow budget the requirement is still reported, but there
        # is no capacity to overflow.
        if slow_budget > 0 and group_peak > slow_budget:
            overflow.append(group[0].stage_id)
    return SlowMemoryUsage(peak, slow_budget, tuple(overflow), tuple(stage_bytes))


@dataclass(frozen=True)
class BudgetValidation:
    fast: MemoryPlanValidation
    slow: SlowMemoryUsage
    total_bytes: int            # both arenas, a decompression buffer included
    shared_budget: int = 0      # the one RAM that holds both; 0 when each has its own

    @property
    def shared_fits(self) -> bool:
        return not self.shared_budget or self.total_bytes <= self.shared_budget

    @property
    def feasible(self) -> bool:
        return self.fast.feasible and self.slow.fits and self.shared_fits


def validate_budget(ag: AnalyzedGraph) -> BudgetValidation:
    fast, slow = validate_memory_plan(ag), slow_pool_usage(ag)
    total = fast.scheduled_peak_bytes + ag.budget.fast_reserve + slow.slow_peak_bytes
    return BudgetValidation(fast, slow, total, ag.budget.shared)


@dataclass(frozen=True)
class PlanGate:
    """The checks that decide whether compile writes a plan for a graph."""

    outputs: ModelOutputValidation
    dtype: ExecutionDTypeValidation
    operators: OperatorSupportValidation
    budget: BudgetValidation

    @property
    def usable(self) -> bool:
        """Every output computed, every dtype and operator supported."""
        return self.outputs.supported and self.dtype.supported and self.operators.supported

    @property
    def passes(self) -> bool:
        """Usable, and every unit fits the fast budget and the slow budget."""
        return self.usable and self.budget.feasible


def plan_gate(ag: AnalyzedGraph) -> PlanGate:
    return PlanGate(
        outputs=validate_model_outputs(ag),
        dtype=validate_execution_dtype(ag),
        operators=validate_operator_support(ag),
        budget=validate_budget(ag),
    )


def _bool_and_sum_reasons(ag: AnalyzedGraph, op: OpNode) -> list[str]:
    if op.op_type not in COMPARISONS | LOGICAL_BINARY | {"Not", "Where", "Cast", "Sum"}:
        return []
    kind = op.op_type
    count = 3 if kind == "Where" else 2 if kind in COMPARISONS | LOGICAL_BINARY else 1
    if len(op.outputs) != 1 or (len(op.inputs) != count if kind != "Sum" else not op.inputs):
        return ["invalid operand count"]
    tensors = [ag.tensors.get(n) for n in op.inputs + op.outputs]
    if any(t is None for t in tensors):
        return ["missing operand metadata"]
    inputs, output = tensors[:-1], tensors[-1]
    data_dtype = next((t.dtype for t in inputs + [output] if t.dtype in {_FLOAT32, _INT8}),
                      _INT8 if ag.is_quantized else _FLOAT32)
    # Comparisons of int32 give bool; a CAST of int32 gives float32.
    integer = kind in COMPARISONS | {"Cast"} and inputs[0].dtype == _INT32
    expected = ([_INT32] * len(inputs) if integer
                else [_BOOL, data_dtype, data_dtype] if kind == "Where"
                else [_BOOL] * len(inputs) if kind in LOGICAL_BINARY | {"Not", "Cast"}
                else [data_dtype] * len(inputs))
    out_type = (_BOOL if kind in COMPARISONS | LOGICAL_BINARY | {"Not"} else _FLOAT32 if integer
                else data_dtype)
    if [t.dtype for t in inputs] != expected or output.dtype != out_type:
        return ["operand dtypes do not match the operator signature"]
    if kind == "Cast" and int(op.attrs.get("to", output.dtype)) not in {_FLOAT32, _INT8}:
        return ["Cast only supports bool to float32 or int8"]
    constants = [t for t in inputs if t.is_constant]
    if kind in {"Sum", "Cast", "Not"}:
        if constants or any(t.shape != output.shape for t in inputs):
            return [f"{kind} needs inputs and an output of one shape, none of them constant"]
    else:
        operands = stored_operands(ag, op)
        if len(output.shape) > 8:
            return ["broadcast operands require rank at most 8"]
        if len(constants) > 1:
            return ["runtime supports at most one constant operand"]
        if operands is None or any(how is None for *_, how in operands):
            return ["each operand must broadcast to the output"]
        if too_deep(operands):
            return [_TOO_DEEP]
    for t in tensors:
        if t.dtype == _BOOL and t.quant is not None:
            return ["bool tensors cannot carry quantization"]
        if t.dtype == _INT8 and (not _per_tensor(t.quant)
                                or not 0 < float(t.quant.scale[0]) < float("inf")
                                or not -128 <= int(t.quant.zero_point[0]) <= 127):
            return ["int8 operands require valid per-tensor quantization"]
    if data_dtype != _INT8:
        return []
    if kind in COMPARISONS and not integer and any(not 0 < float(t.quant.scale[0]) < 1 for t in inputs):
        return ["int8 comparison input scales must be strictly between 0 and 1"]
    data = inputs[1:] + [output] if kind == "Where" else inputs if kind == "Sum" else []
    if data and any(not _same_quant(t.quant, data[0].quant) for t in data):
        return [f"{kind} requires identical quantization"]
    if kind == "Sum":
        zero = int(inputs[0].quant.zero_point[0])
        # Left shift 20 and the exact input multiplier 0.5 give 2^19 per code.
        lower = (-zero + len(inputs) * (-128 - zero)) * (1 << 19)
        upper = (-zero + len(inputs) * (127 - zero)) * (1 << 19)
        if lower < -(1 << 31) or upper > (1 << 31) - 1:
            return ["int8 Sum partial sums can overflow the int32 reference accumulator"]
        multiplier = 2 * float(inputs[0].quant.scale[0]) / ((1 << 20) * float(output.quant.scale[0]))
        if not 0 < multiplier < 1:
            return ["int8 Sum output multiplier must be strictly between 0 and 1"]
    return []
