"""Tile and Expand: the upsampling they can spell out, and copies for the rest."""

import math

from tigris.analysis.lifetime import _same_quantization
from tigris.graph.ir import AnalyzedGraph, OpNode, TensorInfo
from tigris.loaders.onnx.normalize.common import _fresh_name, _Uses


_SHAPE_OPS = frozenset({"Reshape", "Flatten", "Squeeze", "Unsqueeze"})
_REPEATS = frozenset({"Tile", "Expand"})


def _repeats_to_resize(ag: AnalyzedGraph) -> AnalyzedGraph:
    """Run nearest upsampling by whole factors, written as copies, as one Resize.

    Repeating each row or column of a picture is a Reshape that opens an axis
    of one behind it, a Tile along that axis and a Reshape that closes it,
    with a Transpose where the model holds the picture channels-last. A Resize
    takes the picture as stored and runs in tiles.
    """
    uses = _Uses(ag)
    dropped: set[int] = set()
    for index, op in enumerate(ag.ops):
        if op.op_type not in _REPEATS or index in dropped:
            continue
        before = [index]
        while ((made := uses.producers.get(ag.ops[before[0]].inputs[0])) is not None
               and uses.sole_reader(ag.ops[made].outputs[0]) == before[0] and _rearranges(ag.ops[made])):
            before.insert(0, made)
        after = [index]
        while ((read := uses.sole_reader(ag.ops[after[-1]].outputs[0])) is not None
               and _rearranges(ag.ops[read])):
            after.append(read)
        steps = before[:-1] + after
        # The shortest run that ends at the last picture, so no step before it is lost.
        run = next((steps[first:last] for last in range(len(steps), len(before) - 1, -1)
                    for first in range(len(before) - 1, -1, -1)
                    if _upsamples(ag, [ag.ops[i] for i in steps[first:last]])), None)
        if run is None:
            continue
        last = ag.ops[run[-1]]
        last.op_type, last.inputs = "Resize", [ag.ops[run[0]].inputs[0]]
        last.attrs = {"mode": "nearest", "coordinate_transformation_mode": "asymmetric",
                      "nearest_mode": "floor"}
        dropped.update(run[:-1])
        for made in run[:-1]:
            del ag.tensors[ag.ops[made].outputs[0]]
    ag.ops = [op for index, op in enumerate(ag.ops) if index not in dropped]
    return ag


def _rearranges(op: OpNode) -> bool:
    return op.op_type in _SHAPE_OPS | _REPEATS | {"Transpose"} and len(op.outputs) == 1


def _upsamples(ag: AnalyzedGraph, ops: list[OpNode]) -> bool:
    """Whether ``ops`` in a row repeat each element of the spatial axes of a
    1D or 2D picture in place and change nothing else."""
    source, result = ag.tensors[ops[0].inputs[0]], ag.tensors[ops[-1].outputs[0]]
    rank = len(source.shape)
    if rank not in (3, 4) or len(result.shape) != rank or source.is_constant:
        return False
    if not all(ag.tensors[op.outputs[0]].dtype == source.dtype
               and _same_quantization(source, ag.tensors[op.outputs[0]]) for op in ops):
        return False
    # Each axis as its factors, outermost first: (axis of the source, extent),
    # or (None, count) for copies. Axes of one element have none.
    axes = [[(axis, extent)] if extent != 1 else [] for axis, extent in enumerate(source.shape)]
    for op in ops:
        shape = ag.tensors[op.outputs[0]].shape
        if op.op_type == "Transpose":
            perm = op.attrs.get("perm") or list(range(len(axes)))[::-1]
            axes = [axes[int(a)] for a in perm]
        elif op.op_type in _SHAPE_OPS:
            factors = [factor for axis in axes for factor in axis]
            axes = []
            for extent in shape:
                axes.append([])
                while math.prod(count for _, count in axes[-1]) < extent and factors:
                    axes[-1].append(factors.pop(0))
                if math.prod(count for _, count in axes[-1]) != extent:
                    return False
        else:
            counts = _copies(ag, op)
            if counts is None:
                return False
            axes = [[] for _ in range(len(counts) - len(axes))] + axes
            axes = [[(None, count), *axis] if count != 1 else axis for count, axis in zip(counts, axes)]
    for axis, factors in enumerate(axes):
        kept = [] if source.shape[axis] == 1 else [(axis, source.shape[axis])]
        if factors[:len(kept)] != kept or any(made is not None for made, _ in factors[len(kept):]):
            return False
        if axis < 2 and len(factors) != len(kept):
            return False
    return True


def _copies(ag: AnalyzedGraph, op: OpNode) -> list[int] | None:
    """How often the output holds the input along each output axis, or None."""
    source, result = ag.tensors[op.inputs[0]].shape, ag.tensors[op.outputs[0]].shape
    if len(source) > len(result):
        return None
    source = (1,) * (len(result) - len(source)) + tuple(source)
    if any(extent <= 0 or made % extent for extent, made in zip(source, result)):
        return None
    return [made // extent for extent, made in zip(source, result)]


def _copies_to_concat(ag: AnalyzedGraph) -> AnalyzedGraph:
    """Write every other Tile and Expand as a Concat of its input with itself.

    One step for each repeated axis, the innermost first: as [1, outer, run],
    the run from that axis on, its copies joined along the run.
    """
    ops: list[OpNode] = []
    for op in ag.ops:
        counts = _copies(ag, op) if op.op_type in _REPEATS and not ag.tensors[op.inputs[0]].is_constant else None
        if counts is None:
            ops.append(op)
            continue
        info = ag.tensors[op.outputs[0]]
        value = op.inputs[0]
        shape = [1] * (len(counts) - len(ag.tensors[value].shape)) + list(ag.tensors[value].shape)

        def step(kind: str, inputs: list[str], target: tuple, suffix: str, attrs=None) -> str:
            name = _fresh_name(ag, f"{op.outputs[0]}_{suffix}")
            ag.tensors[name] = TensorInfo(name=name, shape=target, dtype=info.dtype, quant=info.quant)
            ops.append(OpNode(name=f"{op.name}_{suffix}", op_type=kind, inputs=inputs, outputs=[name],
                              attrs=attrs or {}))
            return name

        for axis in reversed(range(len(counts))):
            if counts[axis] == 1:
                continue
            outer, run = math.prod(shape[:axis]), math.prod(shape[axis:])
            value = step("Reshape", [value], (1, outer, run), f"rows{axis}")
            value = step("Concat", [value] * counts[axis], (1, outer, run * counts[axis]),
                         f"copies{axis}", {"axis": 2})
            shape[axis] *= counts[axis]
        ops.append(OpNode(name=op.name, op_type="Reshape", inputs=[value], outputs=list(op.outputs), attrs={}))
    ag.ops = ops
    return ag
