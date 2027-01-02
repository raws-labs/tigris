"""QOperator graphs as the QDQ form normalization reads.

A QOperator node is a float operator fused with the DequantizeLinear of its
operands and the QuantizeLinear of its result, whose scales and zero points it
takes as operands. Here each becomes those three steps again.
"""

from collections.abc import Callable

import numpy as np
import onnx
from onnx import helper, numpy_helper

# Operators that move the codes of a value or pick among them, so they give
# the same codes between a DequantizeLinear and a QuantizeLinear of one scale.
_CODE_MOVING = frozenset({"Reshape", "Flatten", "Squeeze", "Unsqueeze", "Transpose", "MaxPool", "Slice",
                          "Split", "Identity"})


def qoperators_to_qdq(model: onnx.ModelProto) -> None:
    """Rewrite the QOperator nodes of the main graph in place.

    One whose scales are not constants, or in an If, Loop or Scan body, stays
    as it is.
    """
    graph = model.graph
    if not any(node.op_type in _FORMS for node in graph.node):
        return
    constants = {tensor.name: tensor for tensor in graph.initializer}
    taken = {name for node in graph.node for name in (*node.input, *node.output)} | set(constants)
    encodings: dict[str, tuple[str, str]] = {}
    nodes: list[onnx.NodeProto] = []

    def fresh(base: str) -> str:
        name, count = base, 0
        while name in taken:
            count += 1
            name = f"{base}_{count}"
        taken.add(name)
        return name

    def constant(base: str, value: np.ndarray) -> str:
        name = fresh(base)
        graph.initializer.append(numpy_helper.from_array(value, name))
        return name

    def value(name: str) -> np.ndarray:
        return numpy_helper.to_array(constants[name])

    def plain(name: str) -> str:
        """A scale or zero point of one element as the scalar the QDQ operators take."""
        given = value(name)
        return constant(name + "_scalar", given.reshape(())) if given.ndim == 1 and given.size == 1 else name

    def dequantize(name: str, scale: str, zero: str, axis: int = 0) -> str:
        made = fresh(f"{name}_dequantized")
        per_axis = {"axis": axis} if value(scale).size > 1 else {}
        nodes.append(helper.make_node(
            "DequantizeLinear", [name, plain(scale), *([plain(zero)] if zero else [])], [made], name=made, **per_axis))
        return made

    def bias(name: str, first: str, second: str) -> str:
        """An int32 bias, whose scale is the product of the operands' scales."""
        scale = constant(f"{name}_scale", np.asarray(value(first).reshape(-1) * value(second).reshape(-1), np.float32))
        constants[scale] = graph.initializer[-1]
        return dequantize(name, scale, "")

    for node in graph.node:
        form = _FORMS.get(node.op_type)
        codes = node.input[0] if node.input else ""
        if form is not None:
            kind, scales, operands = form
            taking = operands(node, dequantize, bias, value) if all(
                name in constants for name in scales(node.input) if name) else None
            if taking is not None:
                inputs, (scale, zero) = taking
                _emit(nodes, node, kind, inputs, fresh, plain(scale), plain(zero))
                encodings[node.output[0]] = (scale, zero)
                continue
        elif node.op_type in _CODE_MOVING and codes in encodings and (
                len(node.output) == 1 or node.op_type == "Split"):
            scale, zero = encodings[codes]
            _emit(nodes, node, node.op_type, [dequantize(codes, scale, zero), *node.input[1:]], fresh,
                  plain(scale), plain(zero))
            encodings.update(dict.fromkeys(node.output, encodings[codes]))
            continue
        elif (node.op_type == "QuantizeLinear" and len(node.input) == 3
              and all(name in constants for name in node.input[1:])):
            encodings[node.output[0]] = (node.input[1], node.input[2])
        nodes.append(node)
    made = [onnx.NodeProto.FromString(node.SerializeToString()) for node in nodes]
    del graph.node[:]
    graph.node.extend(made)


def _emit(nodes: list, node: onnx.NodeProto, kind: str, inputs: list[str], fresh: Callable, scale: str,
          zero: str) -> None:
    results = [fresh(f"{name}_float") for name in node.output]
    step = helper.make_node(kind, inputs, results, name=node.name)
    step.attribute.extend(a for a in node.attribute if a.name != "channels_last")
    nodes.append(step)
    nodes.extend(helper.make_node("QuantizeLinear", [result, scale, zero], [name], name=f"{name}_quantize")
                 for result, name in zip(results, node.output))


def _conv(node, dequantize, bias, value):
    x, xs, xz, w, ws, wz, ys, yz, *rest = node.input
    return [dequantize(x, xs, xz), dequantize(w, ws, wz), *(bias(b, xs, ws) for b in rest if b)], (ys, yz)


def _matmul(node, dequantize, bias, value):
    a, a_s, az, b, bs, bz, ys, yz = node.input[:8]
    return [dequantize(a, a_s, az), dequantize(b, bs, bz, axis=1)], (ys, yz)


def _gemm(node, dequantize, bias, value):
    a, a_s, az, b, bs, bz, c, ys, yz = (*node.input, *[""] * 2)[:9]
    attrs = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
    if attrs.get("alpha", 1.0) != 1.0 or not ys:
        return None
    weights = dequantize(b, bs, bz, axis=0 if attrs.get("transB", 0) else 1)
    return [dequantize(a, a_s, az), weights, *([bias(c, a_s, bs)] if c else [])], (ys, yz)


def _binary(node, dequantize, bias, value):
    a, a_s, az, b, bs, bz, ys, yz = node.input[:8]
    return [dequantize(a, a_s, az), dequantize(b, bs, bz)], (ys, yz)


def _unary(node, dequantize, bias, value):
    if any(attr.name == "channels_last" and attr.i for attr in node.attribute):
        return None
    x, xs, xz, ys, yz = node.input[:5]
    return [dequantize(x, xs, xz)], (ys, yz)


def _concat(node, dequantize, bias, value):
    ys, yz, *parts = node.input
    return [dequantize(*parts[i:i + 3]) for i in range(0, len(parts), 3)], (ys, yz)


def _paired(inputs) -> list[str]:
    return [name for k, name in enumerate(inputs[:8]) if k not in (0, 3)]


# QOperator type: (float operator, its scale and zero point operands, the operands' rewriting)
_FORMS = {
    "QLinearConv": ("Conv", _paired, _conv),
    "QLinearMatMul": ("MatMul", _paired, _matmul),
    "QGemm": ("Gemm", lambda i: [name for k, name in enumerate(i) if k not in (0, 3, 6)], _gemm),
    "QLinearAdd": ("Add", _paired, _binary),
    "QLinearMul": ("Mul", _paired, _binary),
    **{f"QLinear{kind}": (kind, lambda i: i[1:5], _unary)
       for kind in ("AveragePool", "GlobalAveragePool", "LeakyRelu", "Sigmoid", "Softmax")},
    "QLinearConcat": ("Concat", lambda i: [name for k, name in enumerate(i) if k < 2 or k % 3 != 2], _concat),
}
