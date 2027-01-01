"""Run operators that work in any axis order in the order their neighbors hold."""

from dataclasses import dataclass, replace

import numpy as np

from tigris.analysis.broadcast import BINARY_OPS, access, is_constant, padded, stored_operands
from tigris.analysis.lifetime import _same_quantization
from tigris.graph.ir import (
    AnalyzedGraph,
    Layout,
    OpNode,
    serialized_axis_map,
    serialized_shape,
    serialized_transpose_perm,
)
from tigris.loaders.onnx.normalize.attributes import _tiles_every_operand
from tigris.loaders.onnx.normalize.common import _fresh_name, _Uses
from tigris.loaders.onnx.normalize.layout import _compose_transposes
from tigris.loaders.onnx.normalize.static import _drop_dead_ops
from tigris.operator_contract import operators_with

_ELEMENTWISE = operators_with("axis_unary") - {
    "Softmax", "LogSoftmax", "L2Normalization", "LayerNormalization"}


@dataclass(frozen=True)
class _Order:
    """Another order for stored tensors: axis k takes axis ``stored[k]``."""

    stored: tuple[int, ...]
    layout: Layout

    def raw(self, layout: Layout) -> list[int]:
        """The same order as a Transpose of a tensor in ``layout`` states it."""
        rank = len(self.stored)
        before = serialized_axis_map(rank, layout)
        return [before.index(self.stored[axis]) for axis in serialized_axis_map(rank, self.layout)]


def _run_in_neighbor_order(ag: AnalyzedGraph) -> AnalyzedGraph:
    """Move Transposes off operators that work in any axis order.

    A dense layer hands its rows over in the model's order, and the activation
    or product behind it is turned there and back for the next one. Each group
    of such operators takes the order on the far side of its Transposes where
    that moves fewer bytes in all.
    """
    for _ in range(len(ag.ops)):
        for order in _offered_orders(ag):
            if _reorder(ag, order):
                ag = _drop_dead_ops(_compose_transposes(ag))
                break
        else:
            return ag
    return ag


def _offered_orders(ag: AnalyzedGraph) -> list[_Order]:
    """The orders on the far side of every Transpose, in graph order."""
    orders: dict[_Order, None] = {}
    for op in ag.ops:
        if op.op_type == "Transpose":
            orders |= dict.fromkeys((_undone(ag, op), _done(ag, op)))
    return list(orders)


def _done(ag: AnalyzedGraph, op: OpNode) -> _Order:
    source, target = ag.tensors[op.inputs[0]], ag.tensors[op.outputs[0]]
    return _Order(tuple(serialized_transpose_perm(op.attrs["perm"], source.layout, target.layout)),
                  target.layout)


def _undone(ag: AnalyzedGraph, op: OpNode) -> _Order:
    stored = _done(ag, op).stored
    return _Order(tuple(stored.index(axis) for axis in range(len(stored))),
                  ag.tensors[op.inputs[0]].layout)


def _activations(ag: AnalyzedGraph, names) -> list[str]:
    return [name for name in names if name and not is_constant(ag, name)]


def _takes(ag: AnalyzedGraph, op: OpNode, order: _Order) -> bool:
    """Whether the operator computes the same in ``order`` and still tiles."""
    rank = len(order.stored)
    if any(name not in ag.tensors or len(ag.tensors[name].shape) != rank
           for name in _activations(ag, (*op.inputs, *op.outputs))):
        return False
    if op.op_type in _ELEMENTWISE:
        return True
    if op.op_type == "StridedSlice":
        return len(op.attrs["movement"]) == 3 * rank
    if op.op_type == "MirrorPad":
        return True
    if op.op_type not in BINARY_OPS:
        return False
    operands = stored_operands(ag, op)
    if operands is None or any(how is None for *_, how in operands):
        return False
    output = ag.tensors[op.outputs[0]]
    extents = serialized_shape(output.shape, output.layout)
    turned = []
    for name, constant, stored, _ in operands:
        stored = tuple(stored[axis] for axis in order.stored)
        turned.append((name, constant, stored,
                       access(stored, tuple(extents[axis] for axis in order.stored))))
    return _tiles_every_operand(ag, turned) or not _tiles_every_operand(ag, operands)


def _groups(ag: AnalyzedGraph, order: _Order) -> list[list[int]]:
    """Connected operators that take the order, each group in graph order."""
    group: dict[int, list[int]] = {}
    made: dict[str, int] = {}
    for index, op in enumerate(ag.ops):
        if not _takes(ag, op, order):
            continue
        members = [index]
        for name in _activations(ag, op.inputs):
            joined = group.get(made.get(name, -1))
            if joined is not None and joined is not members:
                joined += members
                for member in members:
                    group[member] = joined
                members = joined
        group[index] = members
        made.update((name, index) for name in op.outputs)
    return [sorted(members) for members in {id(members): members for members in group.values()}.values()]


def _reorder(ag: AnalyzedGraph, order: _Order) -> bool:
    """Put every group that moves fewer bytes in ``order`` into it, with a
    Transpose at each edge for ``_compose_transposes`` to take out again."""
    uses = _Uses(ag)
    before: dict[int, list[OpNode]] = {}
    after: dict[int, list[OpNode]] = {}
    for members in _groups(ag, order):
        inside = set(members)
        made = {name for index in members for name in ag.ops[index].outputs}
        read = {name for index in members for name in _activations(ag, ag.ops[index].inputs)} - made
        left = {name for name in made if uses.reads[name] > sum(
            reader in inside for reader, _ in uses.readers(name))}
        if (sum(_entry_bytes(ag, uses, name, order, inside) for name in read)
                + sum(_exit_bytes(ag, uses, name, order, inside) for name in left)) >= 0:
            continue
        turned = {}
        for name in sorted(read | made):
            info = ag.tensors[name]
            raw = order.raw(info.layout)
            turned[name] = _fresh_name(ag, f"{name}_reordered")
            ag.tensors[turned[name]] = replace(
                info, name=turned[name], shape=tuple(info.shape[axis] for axis in raw), layout=order.layout)
        for name in sorted(read):
            at = next(index for index in members if name in ag.ops[index].inputs)
            before.setdefault(at, []).append(OpNode(
                name=f"{turned[name]}_in", op_type="Transpose", inputs=[name], outputs=[turned[name]],
                attrs={"perm": order.raw(ag.tensors[name].layout)}))
        for name in sorted(left):
            raw = order.raw(ag.tensors[name].layout)
            after.setdefault(uses.producers[name], []).append(OpNode(
                name=f"{turned[name]}_out", op_type="Transpose", inputs=[turned[name]], outputs=[name],
                attrs={"perm": [raw.index(axis) for axis in range(len(raw))]}))
        for index in members:
            _turn(ag, ag.ops[index], order, turned)
        for name in made - left:
            del ag.tensors[name]
    if not before and not after:
        return False
    ag.ops = [op for index, kept in enumerate(ag.ops)
              for op in (*before.get(index, ()), kept, *after.get(index, ()))]
    return True


def _entry_bytes(ag: AnalyzedGraph, uses: _Uses, name: str, order: _Order, inside: set[int]) -> int:
    """Bytes moved for an operand of the group in ``order``, less those moved now."""
    info = ag.tensors[name]
    maker = uses.producer(name)
    if maker is not None and maker.op_type == "Transpose" and _undone(ag, maker) == order \
            and _same_quantization(ag.tensors[maker.inputs[0]], info):
        readers = uses.readers(name)
        alone = len(readers) == uses.reads[name] and all(reader in inside for reader, _ in readers)
        return -info.size_bytes if alone else 0
    return 0 if _keeps_bytes(info, order) else info.size_bytes


def _exit_bytes(ag: AnalyzedGraph, uses: _Uses, name: str, order: _Order, inside: set[int]) -> int:
    """Bytes moved for a result others read, less those moved now."""
    info = ag.tensors[name]
    outside = [ag.ops[reader] for reader, _ in uses.readers(name) if reader not in inside]
    undone = [op for op in outside if op.op_type == "Transpose" and _done(ag, op) == order
              and _same_quantization(info, ag.tensors[op.outputs[0]])]
    kept = len(undone) < len(outside) or name in ag.model_outputs
    return (info.size_bytes if kept and not _keeps_bytes(info, order) else 0) - len(undone) * info.size_bytes


def _keeps_bytes(info, order: _Order) -> bool:
    """Whether the tensor's bytes are the same in both orders, which a Reshape states."""
    stored = serialized_shape(info.shape, info.layout)
    carried = [axis for axis in order.stored if stored[axis] != 1]
    return info.layout is order.layout is Layout.LINEAR and carried == sorted(carried)


def _turn(ag: AnalyzedGraph, op: OpNode, order: _Order, turned: dict[str, str]) -> None:
    """Restate one operator on the reordered tensors."""
    raw = order.raw(ag.tensors[op.outputs[0]].layout)
    for position, name in enumerate(op.inputs):
        if name in turned:
            op.inputs[position] = turned[name]
        elif name and ag.weight_data[name].size > 1:
            data = ag.weight_data[name]
            data = np.ascontiguousarray(data.reshape(padded(data.shape, len(raw))).transpose(raw))
            copy = _fresh_name(ag, f"{name}_reordered")
            ag.tensors[copy] = replace(ag.tensors[name], name=copy, shape=data.shape)
            ag.weight_data[copy] = data
            op.inputs[position] = copy
    op.outputs = [turned[name] for name in op.outputs]
    if op.op_type in ("StridedSlice", "MirrorPad"):
        movement = op.attrs["movement"]
        head, width = (0, 3) if op.op_type == "StridedSlice" else (1, 2)
        op.attrs["movement"] = movement[:head] + [
            value for axis in order.stored
            for value in movement[head + width * axis:head + width * (axis + 1)]]
