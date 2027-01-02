"""Operators restated as operators the runtime has kernels for."""

import math
from dataclasses import replace

import numpy as np

from tigris.graph.ir import AnalyzedGraph, Layout, OpNode, QuantParam, TensorInfo
from tigris.loaders.onnx.normalize.attributes import _reduction_axes
from tigris.loaders.onnx.normalize.common import _forget_unread, _fresh_name, _own_constant, _Uses

# A plan states a kernel extent in one byte.
_LONGEST_KERNEL = 255


def _lower_legacy_softmax(ag: AnalyzedGraph) -> AnalyzedGraph:
    """Restate a Softmax from before opset 13 in the later operator's terms.

    Up to opset 12, Softmax flattens every axis from ``axis`` onward into one
    row and normalizes that row, with ``axis`` defaulting to 1. From opset 13
    it normalizes the single axis ``axis``, defaulting to -1. The two agree
    when ``axis`` is the last one; otherwise the old operator becomes a Reshape
    to [outer, inner], a Softmax over the inner axis and a Reshape back.
    """
    if ag.opset == 0 or ag.opset >= 13:
        return ag
    rewritten: list[OpNode] = []
    for op in ag.ops:
        if op.op_type not in {"Softmax", "LogSoftmax"}:
            rewritten.append(op)
            continue
        info = ag.tensors.get(op.inputs[0])
        out_info = ag.tensors.get(op.outputs[0])
        if info is None or out_info is None or not info.shape:
            raise ValueError(
                f"Softmax '{op.name}' before opset 13 needs a known input shape")
        rank = len(info.shape)
        axis = int(op.attrs.get("axis", 1))
        axis = axis + rank if axis < 0 else axis
        if not 0 <= axis < rank:
            raise ValueError(f"Softmax '{op.name}' has axis {axis} outside rank {rank}")
        if axis == rank - 1:
            op.attrs = {**op.attrs, "axis": -1}
            rewritten.append(op)
            continue
        outer = int(np.prod(info.shape[:axis], dtype=np.int64))
        inner = int(np.prod(info.shape[axis:], dtype=np.int64))
        flat_in = _fresh_name(ag, f"{op.name}_rows_in")
        ag.tensors[flat_in] = TensorInfo(
            name=flat_in, shape=(outer, inner), dtype=info.dtype,
            quant=info.quant, layout=Layout.LINEAR)
        flat_out = _fresh_name(ag, f"{op.name}_rows_out")
        ag.tensors[flat_out] = TensorInfo(
            name=flat_out, shape=(outer, inner), dtype=out_info.dtype,
            quant=out_info.quant, layout=Layout.LINEAR)
        rewritten.append(OpNode(
            name=f"{op.name}_rows", op_type="Reshape",
            inputs=[op.inputs[0]], outputs=[flat_in]))
        rewritten.append(OpNode(
            name=op.name, op_type=op.op_type,
            inputs=[flat_in], outputs=[flat_out], attrs={"axis": -1}))
        rewritten.append(OpNode(
            name=f"{op.name}_shape", op_type="Reshape",
            inputs=[flat_out], outputs=[op.outputs[0]]))
    ag.ops = rewritten
    return ag


def _fold_float_square(ag: AnalyzedGraph) -> AnalyzedGraph:
    """Keep quantized multiplication distinct from the float-only square kernel."""
    for op in ag.ops:
        if op.op_type == "Mul" and len(op.inputs) == 2 and op.inputs[0] == op.inputs[1]:
            tensor = ag.tensors.get(op.inputs[0])
            if tensor is not None and tensor.dtype == 1:
                op.op_type, op.inputs = "Square", op.inputs[:1]
    return ag


def _standalone_bn_as_affine(ag: AnalyzedGraph) -> AnalyzedGraph:
    """Run a BatchNormalization no convolution absorbed as Mul then Add, or in
    int8 as a 1x1 depthwise convolution.

    Inference-time batch normalization is y = x * a + c per channel, with
    a = gamma / sqrt(var + eps) and c = beta - mean * a; pre-activation networks
    place it after an Add, where no weight can take it. In int8 each channel has
    one weight, whose scale makes it the largest code.
    """
    rewritten: list[OpNode] = []
    for op in ag.ops:
        source = ag.tensors.get(op.inputs[0]) if op.inputs else None
        params = [ag.weight_data.get(n) for n in op.inputs[1:5]]
        if (op.op_type != "BatchNormalization" or len(op.inputs) < 5 or source is None
                or any(v is None for v in params) or len(source.shape) < 2
                or source.quant is None and ag.is_quantized
                or source.quant is not None and len(source.shape) not in (3, 4)):
            rewritten.append(op)
            continue
        gamma, beta, mean, var = (np.asarray(v, dtype=np.float32).reshape(-1) for v in params)
        eps = np.float32(op.attrs.get("epsilon", 1e-5))
        scale = (gamma / np.sqrt(var + eps)).astype(np.float32)
        shift = (beta - mean * scale).astype(np.float32)
        spatial = [1] * (len(source.shape) - 2)

        def constant(label: str, value: np.ndarray, quant: QuantParam | None = None) -> str:
            name = _fresh_name(ag, f"{op.name or op.outputs[0]}_{label}")
            ag.weight_data[name] = value
            ag.tensors[name] = TensorInfo(name=name, shape=value.shape, dtype=1 if quant is None else 3,
                                          is_constant=True, quant=quant)
            return name

        if source.quant is not None:
            # No finer than the shift, an int32 at input scale times weight scale, has room for.
            step = np.maximum(np.abs(scale) / 127, np.abs(shift) / (source.quant.scale[0] * 2.0 ** 30))
            step = np.where(step > 0, step, 1).astype(np.float32)
            codes = np.rint(scale / step).astype(np.int8).reshape(-1, 1, *spatial)
            weight = constant("scale", codes, QuantParam(step, np.zeros(step.size, np.int32), axis=0))
            rewritten.append(OpNode(
                name=op.name, op_type="Conv", inputs=[op.inputs[0], weight, constant("shift", shift)],
                outputs=list(op.outputs[:1]), attrs={"group": scale.size, "kernel_shape": spatial}))
            continue
        broadcast = (scale.size, *spatial)
        scaled = _fresh_name(ag, f"{op.outputs[0]}_scaled")
        ag.tensors[scaled] = replace(ag.tensors[op.outputs[0]], name=scaled)
        rewritten.append(OpNode(name=f"{op.name}_scale", op_type="Mul", outputs=[scaled],
                                inputs=[op.inputs[0], constant("scale", scale.reshape(broadcast))]))
        rewritten.append(OpNode(name=op.name, op_type="Add", outputs=list(op.outputs[:1]),
                                inputs=[scaled, constant("shift", shift.reshape(broadcast))]))
    ag.ops = rewritten
    return ag


def _fold_gemm_scalars(ag: AnalyzedGraph) -> AnalyzedGraph:
    """Fold Gemm's alpha and beta into the constants they scale.

    The plan has no field for either, and the fully-connected kernel computes
    Y = X * W^T + B, so a Gemm carrying them would return a silently wrong
    answer if they were left in place. Scaling a constant weight by alpha and a
    constant bias by beta is exact and leaves nothing for the plan to express.
    transA transposes an activation, which no constant can absorb; validation
    refuses it.
    """
    reads = _Uses(ag).reads
    for op in ag.ops:
        if op.op_type != "Gemm" or len(op.inputs) < 2:
            continue

        alpha = float(op.attrs.get("alpha", 1.0))
        if alpha != 1.0:
            weight = ag.weight_data.get(op.inputs[1])
            if weight is not None and weight.dtype == np.float32:
                scaled = _own_constant(ag, op, 1, reads)
                ag.weight_data[scaled] = np.ascontiguousarray(weight * np.float32(alpha))
                op.attrs["alpha"] = 1.0

        beta = float(op.attrs.get("beta", 1.0))
        if beta != 1.0:
            if len(op.inputs) < 3:
                # beta scales C; with no C there is no term for it to scale.
                op.attrs["beta"] = 1.0
            else:
                bias = ag.weight_data.get(op.inputs[2])
                if bias is not None and bias.dtype == np.float32:
                    scaled = _own_constant(ag, op, 2, reads)
                    ag.weight_data[scaled] = np.ascontiguousarray(bias * np.float32(beta))
                    op.attrs["beta"] = 1.0
    return ag


def _relabel_matmul_to_gemm(ag: AnalyzedGraph, transposed: dict[str, str]) -> AnalyzedGraph:
    """Put a constant-weight matrix product in the layout the kernels read.

    The fully-connected kernels index the weight as ``W[oc * IC + ic]``, which
    is ONNX ``Gemm`` with ``transB=1``. An ONNX ``MatMul`` states the same
    product with the weight the other way round, and so does a ``Gemm`` that
    leaves ``transB`` at its default, so both need the constant transposed
    before they mean what the kernels compute.

    A product whose second operand is not a constant matrix is left alone: the
    runtime has no kernel for it and rejects the plan rather than guessing.
    ``transposed`` is the record ``_transpose_product_weights`` keeps.
    """
    products: dict[str, list[OpNode]] = {}
    for op in ag.ops:
        if op.op_type == "MatMul":
            pass
        elif op.op_type == "Gemm" and int(op.attrs.get("transB", 0)) != 1:
            pass
        else:
            continue
        if op.attrs.get("transA"):
            continue
        if float(op.attrs.get("alpha", 1.0)) != 1.0:
            continue
        if float(op.attrs.get("beta", 1.0)) != 1.0:
            continue
        if len(op.inputs) < 2:
            continue

        weight = ag.weight_data.get(op.inputs[1])
        if weight is None or weight.ndim != 2:
            continue
        data_info = ag.tensors.get(op.inputs[0])
        if data_info is None or len(data_info.shape) != 2:
            continue
        products.setdefault(op.inputs[1], []).append(op)

    _transpose_product_weights(ag, products, transposed)
    for op in (op for readers in products.values() for op in readers):
        op.op_type = "Gemm"
        op.attrs["transB"] = 1
    return ag


def _transpose_product_weights(
    ag: AnalyzedGraph, products: dict[str, list[OpNode]], transposed: dict[str, str],
) -> None:
    """Transpose each constant matrix for the products that read it as their weight.

    ``products`` maps a constant to the products that need it transposed. When
    they are all its readers it is transposed in place, once; otherwise they
    read one transposed copy and every other reader keeps the original.
    ``transposed`` maps a constant to the copy an earlier call made of it, so
    products relabeled before layouts and products lowered after them read
    one copy, as long as it still holds the transpose.
    """
    reads = _Uses(ag).reads
    for name, readers in products.items():
        copy = transposed.get(name)
        if copy is not None and _holds_transpose(ag, copy, name):
            for op in readers:
                op.inputs[1] = copy
            continue
        target = name
        if reads[name] != len(readers):
            target = _fresh_name(ag, name)
            transposed[name] = target
            for op in readers:
                op.inputs[1] = target
        ag.weight_data[target] = np.ascontiguousarray(ag.weight_data[name].T)
        info = ag.tensors.get(name)
        if info is not None:
            ag.tensors[target] = _transposed_info(info, target)


def _transposed_info(info: TensorInfo, name: str) -> TensorInfo:
    """``info`` for the transpose of its matrix, under ``name``."""
    quant = info.quant
    if quant is not None and quant.axis in (0, 1):
        quant = QuantParam(scale=quant.scale, zero_point=quant.zero_point, axis=1 - quant.axis)
    return replace(info, name=name, shape=tuple(reversed(info.shape)), quant=quant)


def _holds_transpose(ag: AnalyzedGraph, copy: str, name: str) -> bool:
    """Whether constant ``copy`` reads as the transpose of constant ``name``."""
    if copy not in ag.weight_data or name not in ag.weight_data:
        return False
    value, held = ag.weight_data[name].T, ag.weight_data[copy]
    if (held.dtype, held.shape) != (value.dtype, value.shape) or (
            held.tobytes() != value.tobytes()):
        return False
    info, copy_info = ag.tensors.get(name), ag.tensors.get(copy)
    if info is None or copy_info is None:
        return info is copy_info
    expected = _transposed_info(info, copy).quant
    if copy_info.dtype != info.dtype or (expected is None) != (copy_info.quant is None):
        return False
    return expected is None or (expected.axis == copy_info.quant.axis
                                and expected.same_scale_and_zero_point(copy_info.quant))


def _fold_sub_constant_to_add(ag: AnalyzedGraph) -> AnalyzedGraph:
    """Rewrite a constant subtrahend as an added negation.

    Sub does not commute and the plan records only that an operand is constant,
    not which side it was on, so the runtime takes two tensor operands. A
    constant on the right has an exact commutative equivalent, x + (-c), which
    the Add path already carries, including folding it into a producer's bias.
    A constant on the left has no such equivalent and is left for validation to
    reject. The negation is a constant of its own, as a reciprocal is below.
    """
    negations: dict[str, str] = {}
    for op in ag.ops:
        if op.op_type != "Sub" or len(op.inputs) != 2:
            continue
        subtrahend = op.inputs[1]
        if subtrahend not in ag.weight_data or op.inputs[0] in ag.weight_data:
            continue
        constant = ag.weight_data[subtrahend]
        if constant.dtype != np.float32:
            continue
        name = negations.get(subtrahend)
        if name is None:
            name = negations[subtrahend] = _fresh_name(ag, f"{subtrahend}_negated")
            ag.weight_data[name] = np.ascontiguousarray(-constant)
            ag.tensors[name] = replace(ag.tensors[subtrahend], name=name)
        op.inputs[1] = name
        op.op_type = "Add"
    return ag


def _fold_div_constant_to_mul(ag: AnalyzedGraph) -> AnalyzedGraph:
    """Rewrite a constant divisor as a multiplication by its reciprocal.

    Div requires two dynamic operands; a constant divisor uses the Mul
    constant path: a GELU exports as ``Erf(x / sqrt(2))`` and an attention
    scale as a division by the head width. A divisor on the left has no such
    equivalent, and a zero in one would turn an infinity the model states into
    a finite number, so both are left for validation to reject.

    The reciprocal is taken in double precision and stored back as float32,
    which is the nearest representable inverse rather than the one a float32
    division would produce. The two differ by at most a half ulp of the
    reciprocal, well inside the tolerance the contract gate holds float to.

    It goes into a tensor of its own rather than over the divisor. One
    constant commonly feeds several divisions, since an exporter writes the
    same sqrt(2) into every GELU and a deduplicating pass then hands them all
    one initializer; inverting that in place would invert it once per reader.
    The same constant may also be read as something other than a divisor,
    which a rewrite in place would corrupt outright.
    """
    reciprocals: dict[str, str] = {}
    for op in ag.ops:
        if op.op_type != "Div" or len(op.inputs) != 2:
            continue
        divisor = op.inputs[1]
        if divisor not in ag.weight_data or op.inputs[0] in ag.weight_data:
            continue
        name = reciprocals.get(divisor)
        if name is None:
            constant = ag.weight_data[divisor]
            if constant.dtype != np.float32 or constant.size == 0:
                continue
            if not np.all(np.isfinite(constant)) or np.any(constant == 0.0):
                continue
            reciprocal = (1.0 / constant.astype(np.float64)).astype(np.float32)
            if not np.all(np.isfinite(reciprocal)):
                continue
            name = _fresh_name(ag, f"{divisor}_reciprocal")
            ag.weight_data[name] = np.ascontiguousarray(reciprocal)
            ag.tensors[name] = replace(ag.tensors[divisor], name=name)
            reciprocals[divisor] = name
        op.inputs[1] = name
        op.op_type = "Mul"
    return ag


def _relabel_depthwise(ag: AnalyzedGraph) -> AnalyzedGraph:
    """Relabel Conv ops with group == C_in as DepthwiseConv.

    Each group reads one input channel and may write several output channels,
    the channel multiplier, so the output channel count is a multiple of group.
    """
    for op in ag.ops:
        if op.op_type != "Conv":
            continue
        group = op.attrs.get("group", 1)
        if group <= 1:
            continue
        # For depthwise: group == C_in. Check via weight shape.
        w_name = op.inputs[1] if len(op.inputs) >= 2 else None
        if w_name and w_name in ag.weight_data:
            W = ag.weight_data[w_name]
            # Standard Conv weight: [OC, IC/G, KH, KW]
            # Depthwise: IC/G == 1 and OC a multiple of group
            if W.ndim >= 2 and W.shape[1] == 1 and W.shape[0] % group == 0:
                op.op_type = "DepthwiseConv"
        else:
            # No weight data: check tensor info
            if w_name and w_name in ag.tensors:
                w_info = ag.tensors[w_name]
                if (
                    len(w_info.shape) >= 2
                    and w_info.shape[1] == 1
                    and w_info.shape[0] % group == 0
                ):
                    op.op_type = "DepthwiseConv"

    return ag


def _split_grouped_convs(ag: AnalyzedGraph) -> AnalyzedGraph:
    """Run a grouped convolution as one convolution per group.

    A Conv with 1 < group that is not depthwise reads, per group, its own run of
    input channels and writes its own run of output channels: a Split of the
    input along the channel axis, a Conv of group 1 on each part with that
    part's filters, bias and per-channel quantization, and a Concat of the
    results. Each output channel sums the same products as before.
    """
    rewritten: list[OpNode] = []
    for op in ag.ops:
        if op.op_type != "Conv" or len(op.inputs) < 2 or not op.outputs:
            rewritten.append(op)
            continue
        group = int(op.attrs.get("group", 1))
        weight = ag.weight_data.get(op.inputs[1])
        source = ag.tensors.get(op.inputs[0])
        result = ag.tensors.get(op.outputs[0])
        if (group <= 1 or weight is None or source is None or result is None
                or len(source.shape) < 3 or source.shape[1] % group or weight.shape[0] % group):
            rewritten.append(op)
            continue
        inputs_per, outputs_per = source.shape[1] // group, weight.shape[0] // group
        w_info = ag.tensors[op.inputs[1]]
        bias = ag.weight_data.get(op.inputs[2]) if len(op.inputs) > 2 and op.inputs[2] else None
        parts_in, parts_out = [], []
        for g in range(group):
            part = _fresh_name(ag, f"{op.inputs[0]}_group{g}")
            ag.tensors[part] = replace(source, name=part, shape=(source.shape[0], inputs_per, *source.shape[2:]))
            parts_in.append(part)
            out = _fresh_name(ag, f"{op.outputs[0]}_group{g}")
            ag.tensors[out] = replace(result, name=out, shape=(result.shape[0], outputs_per, *result.shape[2:]))
            parts_out.append(out)
        rewritten.append(OpNode(name=f"{op.name}_groups", op_type="Split", inputs=[op.inputs[0]],
                                outputs=parts_in, attrs={"axis": 1}))
        attrs = {**op.attrs, "group": 1}
        for g in range(group):
            rows = slice(g * outputs_per, (g + 1) * outputs_per)
            w_name = _fresh_name(ag, f"{op.inputs[1]}_group{g}")
            ag.weight_data[w_name] = np.ascontiguousarray(weight[rows])
            quant = w_info.quant
            if quant is not None and np.asarray(quant.scale).size > 1:
                quant = QuantParam(scale=np.asarray(quant.scale)[rows], zero_point=np.asarray(quant.zero_point)[rows],
                                   axis=quant.axis)
            ag.tensors[w_name] = replace(w_info, name=w_name, shape=ag.weight_data[w_name].shape, quant=quant)
            inputs = [parts_in[g], w_name]
            if bias is not None:
                b_info = ag.tensors[op.inputs[2]]
                b_name = _fresh_name(ag, f"{op.inputs[2]}_group{g}")
                ag.weight_data[b_name] = np.ascontiguousarray(bias[rows])
                b_quant = b_info.quant
                if b_quant is not None and np.asarray(b_quant.scale).size > 1:
                    b_quant = QuantParam(scale=np.asarray(b_quant.scale)[rows],
                                         zero_point=np.asarray(b_quant.zero_point)[rows], axis=b_quant.axis)
                ag.tensors[b_name] = replace(b_info, name=b_name, shape=ag.weight_data[b_name].shape, quant=b_quant)
                inputs.append(b_name)
            rewritten.append(OpNode(name=f"{op.name}_group{g}", op_type="Conv", inputs=inputs,
                                    outputs=[parts_out[g]], attrs=dict(attrs)))
        rewritten.append(OpNode(name=op.name, op_type="Concat", inputs=parts_out,
                                outputs=[op.outputs[0]], attrs={"axis": 1}))
    ag.ops = rewritten
    return ag


def _split_long_kernels(ag: AnalyzedGraph) -> AnalyzedGraph:
    """Run a float convolution with a kernel longer than a plan can hold as the
    sum of convolutions with a part of the kernel each.

    A plan states a kernel extent in one byte. A part that starts ``start`` taps
    into the kernel reads the input shifted by that many taps: with less padding
    ahead of it, or a Slice of the input once no padding is left. Audio front
    ends write a Fourier transform as such a convolution.
    """
    rewritten: list[OpNode] = []
    for op in ag.ops:
        parts = _kernel_parts(ag, op) if op.op_type in {"Conv", "DepthwiseConv"} else []
        if not parts:
            rewritten.append(op)
            continue
        axis = parts[0][0]
        source, weight, result = ag.tensors[op.inputs[0]], ag.weight_data[op.inputs[1]], ag.tensors[op.outputs[0]]
        dims = weight.ndim - 2
        total = ""
        for k, (_, taps, pads) in enumerate(parts):
            data = op.inputs[0]
            rows = (max(0, -pads[0]), source.shape[axis] - max(0, -pads[1]))
            if rows != (0, source.shape[axis]):
                data = _fresh_name(ag, f"{op.inputs[0]}_part{k}")
                shape = (*source.shape[:axis], rows[1] - rows[0], *source.shape[axis + 1:])
                ag.tensors[data] = replace(source, name=data, shape=shape)
                limits = [_fresh_name(ag, f"{data}_{role}") for role in ("start", "end", "axis")]
                for name, value in zip(limits, (*rows, axis)):
                    ag.weight_data[name] = np.asarray([value], np.int64)
                    ag.tensors[name] = TensorInfo(name=name, shape=(1,), dtype=7, is_constant=True)
                rewritten.append(OpNode(name=f"{op.name}_slice{k}", op_type="Slice",
                                        inputs=[op.inputs[0], *limits], outputs=[data]))
            kernel = _fresh_name(ag, f"{op.inputs[1]}_part{k}")
            values = np.ascontiguousarray(np.take(weight, taps, axis=axis))
            ag.weight_data[kernel] = values
            ag.tensors[kernel] = replace(ag.tensors[op.inputs[1]], name=kernel, shape=values.shape)
            out = _fresh_name(ag, f"{op.outputs[0]}_part{k}")
            ag.tensors[out] = replace(result, name=out)
            all_pads = list(op.attrs.get("pads") or [0] * 2 * dims)
            all_pads[axis - 2], all_pads[dims + axis - 2] = (max(0, p) for p in pads)
            # The first part alone adds the bias.
            rewritten.append(OpNode(
                name=f"{op.name}_part{k}", op_type=op.op_type,
                inputs=[data, kernel, *(op.inputs[2:] if k == 0 else [])], outputs=[out],
                attrs={**op.attrs, "pads": all_pads, "kernel_shape": list(values.shape[2:])}))
            if k:
                last = k == len(parts) - 1
                following = op.outputs[0] if last else _fresh_name(ag, f"{op.outputs[0]}_sum{k}")
                ag.tensors[following] = replace(result, name=following)
                rewritten.append(OpNode(name=op.name if last else f"{op.name}_sum{k}", op_type="Add",
                                        inputs=[total, out], outputs=[following]))
                out = following
            total = out
    ag.ops = rewritten
    return ag


def _kernel_parts(ag: AnalyzedGraph, op: OpNode) -> list[tuple[int, range, tuple[int, int]]]:
    """The (axis, taps, padding) of each part of a float convolution whose
    kernel is too long, where negative padding cuts the input; none otherwise."""
    weight = ag.weight_data.get(op.inputs[1]) if len(op.inputs) > 1 else None
    source, result = (ag.tensors.get(names[0]) if names else None for names in (op.inputs, op.outputs))
    if (weight is None or weight.dtype != np.float32 or source is None or source.dtype != 1
            or result is None or len(source.shape) != weight.ndim):
        return []
    dims = weight.ndim - 2
    axis = next((a for a in range(2, weight.ndim) if weight.shape[a] > _LONGEST_KERNEL), 0)
    if not axis:
        return []
    taps, length = weight.shape[axis], source.shape[axis]
    pad = (op.attrs.get("pads") or [0] * 2 * dims)[axis - 2]
    stride = (op.attrs.get("strides") or [1] * dims)[axis - 2]
    dilation = (op.attrs.get("dilations") or [1] * dims)[axis - 2]
    count = -(-taps // _LONGEST_KERNEL)
    parts = []
    for k in range(count):
        part = range(taps * k // count, taps * (k + 1) // count)
        before = pad - part.start * dilation
        # What the last output row reads beyond the input, padded or not.
        after = stride * (result.shape[axis] - 1) + dilation * (len(part) - 1) + 1 - length - before
        if min(before, 0) + min(after, 0) + length <= 0:
            return []
        parts.append((axis, part, (before, after)))
    return parts


# 1D operators without a kernel of their own; Conv1D has one, without groups.
_RUN_AS_2D = frozenset({"DepthwiseConv", "ConvTranspose", "MaxPool", "AveragePool",
                        "GlobalAveragePool", "GlobalMaxPool", "Resize"})


def _relabel_conv1d(ag: AnalyzedGraph) -> AnalyzedGraph:
    """Relabel a 1D Conv as Conv1D, and run the other 1D convolutions, pools and
    resizes as 2D.

    A convolution is 1D by its kernel_shape or, when the export leaves that
    out, by its weight's rank. An operator of ``_RUN_AS_2D`` runs over a width
    of one: [N, C, L] and [N, C, L, 1] are the same bytes in channels-last
    storage, row for row, and two Reshapes carry the tensor across. Operators
    in a row, and a Relu or Clip behind one, pass the 2D tensor on directly.

    Must run after BN fold (which only matches Conv->BN, not Conv1D->BN)
    and after depthwise relabeling (which already changed group==C_in convs).
    """
    rewritten: list[OpNode] = []
    wide: dict[str, str] = {}
    for op in ag.ops:
        rewritten.append(op)
        if op.op_type == "Conv":
            weight = ag.weight_data.get(op.inputs[1]) if len(op.inputs) > 1 else None
            kernel = op.attrs.get("kernel_shape")
            if len(kernel) == 1 if kernel is not None else weight is not None and weight.ndim == 3:
                op.op_type = "Conv1D"
            continue
        follows = op.op_type in ("Relu", "Clip") and op.inputs[0] in wide
        if not (follows or op.op_type in _RUN_AS_2D and op.inputs) or len(op.outputs) != 1:
            continue
        source, result = ag.tensors[op.inputs[0]], ag.tensors[op.outputs[0]]
        if len(source.shape) != 3 or len(result.shape) != 3:
            continue
        if "Conv" in op.op_type:
            weight = ag.weight_data.get(op.inputs[1]) if len(op.inputs) > 1 else None
            if weight is None:
                continue
            flat = _fresh_name(ag, f"{op.inputs[1]}_2d")
            ag.weight_data[flat] = weight.reshape(*weight.shape, 1)
            ag.tensors[flat] = replace(ag.tensors[op.inputs[1]], name=flat, shape=ag.weight_data[flat].shape)
            op.inputs = [op.inputs[0], flat, *op.inputs[2:]]
            op.attrs = {**op.attrs, "kernel_shape": [int(weight.shape[2])]}
        if op.op_type == "Resize":
            # Scales and sizes, whichever the model states, hold one value per axis.
            for position in range(1, len(op.inputs)):
                stated = ag.weight_data.get(op.inputs[position])
                if stated is not None and stated.size == 3:
                    name = _fresh_name(ag, f"{op.inputs[position]}_2d")
                    ag.weight_data[name] = np.append(stated, stated.dtype.type(1))
                    ag.tensors[name] = replace(ag.tensors[op.inputs[position]], name=name, shape=(4,))
                    op.inputs[position] = name
        carried = source.name in wide
        for info in (source, result):
            if info.name not in wide:
                wide[info.name] = _fresh_name(ag, f"{info.name}_2d")
                ag.tensors[wide[info.name]] = replace(info, name=wide[info.name], shape=(*info.shape, 1))
        for key, unit in (("kernel_shape", 1), ("strides", 1), ("dilations", 1), ("output_padding", 0),
                          ("output_shape", 1)):
            if key in op.attrs:
                op.attrs[key] = [*op.attrs[key], unit]
        if "pads" in op.attrs:
            before, after = op.attrs["pads"]
            op.attrs["pads"] = [before, 0, after, 0]
        if not carried:
            rewritten.insert(-1, OpNode(name=f"{op.name}_to_2d", op_type="Reshape",
                                        inputs=[source.name], outputs=[wide[source.name]]))
        rewritten.append(OpNode(name=f"{op.name}_to_1d", op_type="Reshape",
                                inputs=[wide[result.name]], outputs=[result.name]))
        op.inputs, op.outputs = [wide[source.name], *op.inputs[1:]], [wide[result.name]]
    ag.ops = rewritten
    return ag


def _clip_to_relu6(ag: AnalyzedGraph) -> AnalyzedGraph:
    """Replace a Clip that states an activation the runtime already has.

    Clip(0, 6) is Relu6. Clip(0, unbounded) is Relu, which exporters emit in
    place of a Relu often enough to be worth recognizing: an absent upper bound,
    an infinite one, or one at the float maximum all mean the same thing.
    Anything else keeps its bounds and has no kernel to run on.
    """
    for op in ag.ops:
        if op.op_type != "Clip":
            continue

        min_val = None
        max_val = None

        # Clip can have min/max as attributes (opset < 11) or inputs (opset >= 11)
        if "min" in op.attrs:
            min_val = op.attrs["min"]
        if "max" in op.attrs:
            max_val = op.attrs["max"]

        # Opset 11 and later pass min and max as inputs.
        if min_val is None and len(op.inputs) >= 2 and op.inputs[1] in ag.weight_data:
            arr = ag.weight_data[op.inputs[1]]
            if arr.size == 1:
                min_val = float(arr.flat[0])
        if max_val is None and len(op.inputs) >= 3 and op.inputs[2] in ag.weight_data:
            arr = ag.weight_data[op.inputs[2]]
            if arr.size == 1:
                max_val = float(arr.flat[0])

        if min_val is None or abs(min_val) >= 1e-6:
            continue

        unbounded_above = (
            max_val is None
            or math.isinf(max_val)
            or max_val >= np.finfo(np.float32).max
        )
        if max_val is not None and abs(max_val - 6.0) < 1e-6:
            op.op_type = "Relu6"
        elif unbounded_above:
            op.op_type = "Relu"
        else:
            continue

        # Keep only the data input, drop min/max constant inputs
        op.inputs = [op.inputs[0]]
        op.attrs = {}

    return ag


def _reduce_mean_to_gap(ag: AnalyzedGraph) -> AnalyzedGraph:
    """Replace a spatial ReduceMean or ReduceMax with its global pool.

    Handles both attribute-based axes (opset < 18) and input-based axes
    (opset >= 18).
    """
    reductions = {"ReduceMean": "GlobalAveragePool", "ReduceMax": "GlobalMaxPool"}

    ops: list[OpNode] = []
    dropped_axes: list[str] = []
    for op in ag.ops:
        ops.append(op)
        if op.op_type not in reductions:
            continue

        axes = _reduction_axes(ag, op, prefer="attribute")
        if axes is None:
            continue

        source = ag.tensors.get(op.inputs[0])
        rank = len(source.shape) if source is not None else 0
        if rank == 0:
            continue
        axes_norm = set(int(a) % rank for a in axes)

        # An operator that keeps its own type still has to carry its axes in
        # one place, because the emitter reads them from the attribute and an
        # opset-18 model states them as an input.
        op.attrs["axes"] = sorted(axes_norm)

        # Only a rank-4 mean over both spatial axes is the global pool.
        if rank != 4 or axes_norm not in ({2, 3}, {1, 2}):
            continue

        kept = int(op.attrs.get("keepdims", 1)) == 1
        if op.op_type == "ReduceMax" and (axes_norm != {2, 3} or not kept):
            continue
        # A graph that holds its maps channels-last reduces axes 1 and 2. The
        # pool reads axes 2 and 3, so a Transpose puts the channels before them.
        channels_last = axes_norm == {1, 2}
        if channels_last:
            turned = _fresh_name(ag, f"{op.inputs[0]}_channels_first")
            n, h, w, c = source.shape
            source = ag.tensors[turned] = TensorInfo(name=turned, shape=(n, c, h, w),
                                                     dtype=source.dtype, quant=source.quant)
            ops.insert(-1, OpNode(name=f"{op.name}_channels_first", op_type="Transpose",
                                  inputs=[op.inputs[0]], outputs=[turned], attrs={"perm": [0, 3, 1, 2]}))
            op.inputs[0] = turned
        op.op_type = reductions[op.op_type]
        op.attrs = {}
        if not kept or channels_last:
            # The pool gives [N, C, 1, 1]. A Flatten from axis 1 makes it the
            # [N, C] of a reduction that drops its axes, a Transpose the
            # [N, 1, 1, C] of a channels-last one that keeps them.
            result = ag.tensors[op.outputs[0]]
            pooled = _fresh_name(ag, f"{op.outputs[0]}_pooled")
            ag.tensors[pooled] = TensorInfo(name=pooled, shape=(*source.shape[:2], 1, 1),
                                            dtype=result.dtype, quant=result.quant)
            kind, attrs = ("Transpose", {"perm": [0, 2, 3, 1]}) if kept else ("Flatten", {"axis": 1})
            ops.append(OpNode(name=f"{op.name}_{kind.lower()}", op_type=kind, inputs=[pooled],
                              outputs=[op.outputs[0]], attrs=attrs))
            op.outputs = [pooled]

        # Remove axes input and clean up axes tensor
        if len(op.inputs) >= 2:
            dropped_axes.append(op.inputs[1])
            op.inputs = [op.inputs[0]]

    ag.ops = ops
    _forget_unread(ag, dropped_axes)
    return ag


def _whole_map_average_pool_to_gap(ag: AnalyzedGraph) -> AnalyzedGraph:
    """Replace an AveragePool whose one window is the whole map with its global pool.

    ``F.avg_pool2d(x, x.shape[2:])`` exports as AveragePool with the kernel set
    to the input's height and width. With no padding it averages the same
    samples by the same count as GlobalAveragePool, which the compiler streams
    through fast memory a band at a time; as a pooling window it spans the
    whole height, so no band could be smaller than the input. An int8 pool is
    marked so it keeps AveragePool rounding, which differs from a mean's.
    """
    for op in ag.ops:
        if op.op_type != "AveragePool" or len(op.inputs) != 1:
            continue
        source = ag.tensors.get(op.inputs[0])
        result = ag.tensors.get(op.outputs[0]) if op.outputs else None
        if source is None or result is None:
            continue
        if len(source.shape) != 4 or len(result.shape) != 4:
            continue
        kernel = [int(k) for k in op.attrs.get("kernel_shape", [])]
        pads = [int(p) for p in op.attrs.get("pads", [0, 0, 0, 0])]
        if kernel != [int(source.shape[2]), int(source.shape[3])]:
            continue
        if any(pads) or int(op.attrs.get("ceil_mode", 0)) != 0:
            continue
        if tuple(result.shape[2:]) != (1, 1):
            continue
        op.op_type = "GlobalAveragePool"
        # An int8 AveragePool rounds its integer mean like TFLite
        # AVERAGE_POOL_2D, a global pool like TFLite MEAN; the attribute keeps
        # the pool's own rounding after the rewrite.
        op.attrs = {"pool_rounding": "average"} if source.quant is not None else {}
    return ag
