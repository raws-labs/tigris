"""Tile solving: how a stage or a chain of stages runs in bands that fit a fast budget.

Determines whether a stage's operators tile, computes the receptive field (halo
overlap), and solves for the tile dimensions. A chain is a run of consecutive
stages whose intermediate tensors stay in fast memory as tiles.
"""

from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import replace
from functools import cached_property
import math
from enum import Enum

import numpy as np

from tigris.graph.subgraphs import CONTROL_FLOW
from tigris.analysis.lifetime import RESHAPE_OPS, _same_stored_bytes
from tigris.analysis.broadcast import BINARY_OPS, PERIODIC, is_constant, padded, stored_operands
from tigris import TILE_AXIS_HEIGHT_OR_LENGTH, TILE_AXIS_HW, TILE_AXIS_NONE
from tigris.emitters.binary.defs import (
    TILE_BAND_KIND_BY_INPUT,
    TILE_BAND_KIND_HW,
    TILE_BAND_KIND_LEADING,
    TILE_BAND_KIND_RESHAPE,
    TILE_BAND_KIND_ROWS,
    TILE_BAND_KIND_STRIPE,
    TILE_BAND_KIND_TRANSPOSE,
    TILE_BAND_MODE_AXIS_BASE,
    TILE_BAND_MODE_BATCH,
    TILE_BAND_MODE_LEADING,
    TILE_BAND_MODE_TIME_MAJOR_BATCH,
    TILE_BAND_MODE_TRAILING,
)
from tigris.analysis.memory import TENSOR_ALIGN, align_up
from tigris.operator_contract import operators_with
from tigris.graph.ir import (
    AnalyzedGraph,
    Layout,
    OpNode,
    Stage,
    TilePlan,
    serialized_axis_map,
    serialized_shape,
    serialized_transpose_perm,
)


# Op classification


class TileCategory(Enum):
    CONV = "conv"
    POOL = "pool"
    POINTWISE = "pointwise"
    # An operator whose output has more rows than its input. The tile loop
    # divides to find the source band instead of multiplying, so it is its
    # own category rather than a convolution with a fractional stride.
    UPSAMPLE = "upsample"
    UNTILEABLE = "untileable"


# Spatial tiling is an execution contract, not a purely mathematical
# classification, so the categories are read from the operator contract the
# runtime's loader checks: spatial operators are convolutions or pools,
# resampling ones upsample, and height-mode ones are shape-preserving and
# halo-free. Conv1D carries no spatial mode because the rank-4 executors do
# not run it; it is the rank-3 length executor's convolution. Unknown and
# unaudited ops fail closed as UNTILEABLE.
_OP_CATEGORY: dict[str, TileCategory] = {
    **dict.fromkeys(operators_with("height"), TileCategory.POINTWISE),
    **dict.fromkeys(operators_with("resample"), TileCategory.UPSAMPLE),
    **{name: TileCategory.CONV if name in {"Conv", "DepthwiseConv"} else TileCategory.POOL
       for name in operators_with("spatial")},
    "Conv1D": TileCategory.CONV,
}


# Dynamic binary ops (Add, Mul) whose second operand is an independent
# tensor. Neither the rank-3 axis-1 executor nor the rank-4 HW (2D) executor
# guarantees that operand is co-tiled with a spatial op's output: both load
# every stage input using the spatial op's own tile geometry (length stripe
# or HW halo rectangle), so a binary op combined with a spatial op can read
# the wrong region or size from its second operand. Safe only in stages with
# no spatial op. Shared between the rank-3 and rank-4 eligibility checks
# below since the hazard is the same in both.
_BINARY_OPS = operators_with("axis_binary")

# Rank-3 NLC stages have a deliberately narrower axis-1 contract than rank-4
# NHWC stages.  Unary pointwise operators preserve the current length and may
# surround one Conv1D.  Dynamic binary operators are safe only in a
# pointwise-only stage: combining them with a strided Conv1D could expose
# external operands at different length resolutions.
_RANK3_AXIS1_UNARY_OPS = operators_with("axis_unary")
_RANK3_AXIS1_OPS = _RANK3_AXIS1_UNARY_OPS | _BINARY_OPS | {"Conv1D"}

# The band-axis cost search rounds each tensor's per-band bytes to 32, the
# literal in the runtime's band-axis search. It picks the band axis, so it
# must equal that literal whatever TIGRIS_TENSOR_ALIGN is.
_BAND_COST_ALIGN = 32

# Largest tile height, tile count and original extent a solver may state. The
# tile plan record holds them in 32-bit fields; the tile count meets the
# runtime's 16-bit trace tile index, and the same cap applies to the height and
# extent. The conversion and row solvers band a product of axes, which reaches
# it at ordinary sizes: a 256x256 feature map through a layout conversion is
# 65536 rows. Such a solver declines the stage and says why.
_MAX_PLAN_EXTENT = 0xFFFF

# A stripe stage with an op that reads a tensor from before the band moved.
_OFF_BAND_WARNING = "Stage {} reads rows a tile does not hold"


def _plan_extents_fit(tile_height: int, num_tiles: int, original: int) -> bool:
    """Whether a banding stays within the solver's tile extent cap."""
    return max(tile_height, num_tiles, original) <= _MAX_PLAN_EXTENT


def _has_unequal_binary_operands(ag: AnalyzedGraph, op: OpNode) -> bool:
    """A binary op whose two dynamic operands differ in shape.

    The one such form the runtime executes is a per-channel second operand. It
    is one row high, so a rank-4 height stripe loads it whole for every band;
    the 2D, chain and row-band executors have no such rule and keep it out.
    """
    if op.op_type not in _BINARY_OPS or len(op.inputs) < 2:
        return False
    tensors = [ag.tensors[name] for name in op.inputs if name in ag.tensors
               and not ag.tensors[name].is_constant]
    return len({tuple(t.shape) for t in tensors}) > 1


def classify_op(op_type: str) -> TileCategory:
    """Classify an op type into a tile category. Unknown ops are UNTILEABLE."""
    return _OP_CATEGORY.get(op_type, TileCategory.UNTILEABLE)


def op_category(op: OpNode) -> TileCategory:
    """The tile category of one operator. A Concat is pointwise only along the
    last stored axis, the one every tile holds whole; along any other axis a
    band would cut the axis being joined. A window that fits into the padding
    of the height has no band of rows either."""
    if op.op_type == "Concat" and not op.attrs.get("concat_last_axis", True):
        return TileCategory.UNTILEABLE
    if op.attrs.get("broadcast_untileable", False):
        return TileCategory.UNTILEABLE
    category = classify_op(op.op_type)
    if category in (TileCategory.CONV, TileCategory.POOL) and _fits_into_padding(op, 0):
        return TileCategory.UNTILEABLE
    return category


def _fits_into_padding(op: OpNode, axis: int) -> bool:
    """Whether a window can cover padding alone along ``axis``, 0 the height
    and 1 the width. A tile of such output positions reads no input."""
    pads = op.attrs.get("pads") or []
    most = max(pads[axis], pads[len(pads) // 2 + axis]) if len(pads) > axis else 0
    return most > 0 and most >= _window(op, axis)[0]


# Receptive field computation


def compute_receptive_field(
    ops: list[OpNode],
    weight_shapes: dict[str, tuple[int, ...]] | None = None,
) -> tuple[int, int]:
    """Compute the height and width receptive fields for a sequence of ops.

    Walks the ops in execution order, accumulating RF and jump (the
    product of the strides so far) independently for the height and width
    axes: a kernel widens the field by its extent times the jump before it.
    Returns (rf_h, rf_w).

    For pointwise ops, RF and jump are unchanged on both axes.
    For conv/pool ops, RF grows based on effective kernel size.

    ``weight_shapes`` (constant tensor name -> shape) lets a Conv that omits
    the ONNX ``kernel_shape`` attribute recover its kernel from the weight,
    matching the emitter; without it such ops fall back to a 1x1 kernel.
    """
    return (_compose_windows(ops, 0, weight_shapes)[0],
            _compose_windows(ops, 1, weight_shapes)[0])


def _compose_windows(
    ops: list[OpNode],
    axis: int,
    weight_shapes: dict[str, tuple[int, ...]] | None,
) -> tuple[int, int]:
    """Receptive field and jump of ``ops`` composed in execution order along
    one axis (0 height or length, 1 width)."""
    field = 1
    jump = 1
    for op in ops:
        cat = op_category(op)
        if cat is TileCategory.UPSAMPLE:
            # Measured in input rows, a nearest resample reads one row per
            # output row and a bilinear one reads the pair around it. With
            # half-pixel coordinates that pair can start a row ahead of
            # out / scale, which the band has to reach as well.
            if op.op_type == "ResizeLinear":
                lead = op.attrs.get(
                    "coordinate_transformation_mode", "half_pixel"
                ) == "half_pixel"
                field += jump * (2 if lead else 1)
        elif cat in (TileCategory.CONV, TileCategory.POOL):
            kernel, stride = _window(op, axis, weight_shapes)
            field += (kernel - 1) * jump
            jump *= stride
    return field, jump


# Ops whose kernel extent the emitter infers from the weight tensor when the
# optional ONNX ``kernel_shape`` attribute is absent (emitters/binary/writer.py).
_KERNEL_INFERRABLE_OPS = {"Conv", "Conv1D", "DepthwiseConv", "ConvTranspose"}


def _infer_kernel_shape(
    op: OpNode, weight_shapes: dict[str, tuple[int, ...]] | None
) -> tuple[int, ...]:
    """kernel_shape inferred from the first constant weight operand.

    Mirrors the emitter (emitters/binary/writer.py): a Conv may omit the
    optional ONNX ``kernel_shape``, in which case the spatial extent is the
    last one or two dims of its constant weight tensor ([kH, kW] for a 2D
    weight, [kH] for a 1D-as-height weight). Returns () when nothing can be
    inferred, so callers keep their prior fallback.
    """
    if weight_shapes is None or op.op_type not in _KERNEL_INFERRABLE_OPS:
        return ()
    for input_name in op.inputs:
        shape = weight_shapes.get(input_name)
        if shape is None:
            continue
        if len(shape) >= 4:
            return (int(shape[-2]), int(shape[-1]))
        if len(shape) == 3:
            return (int(shape[-1]),)
        return ()
    return ()


def _per_axis(values, axis: int) -> int:
    """The entry of a per-axis attribute at ``axis``, 1 when it has none."""
    return int(values[axis]) if values and len(values) > axis else 1


def _window(
    op: OpNode,
    axis: int,
    weight_shapes: dict[str, tuple[int, ...]] | None = None,
) -> tuple[int, int]:
    """(effective kernel, stride) of a spatial op along one axis.

    ``axis`` indexes kernel_shape, strides and dilations: 0 is the height or
    length, 1 the width. Without ``kernel_shape`` the kernel comes from the
    constant weight shape, matching the emitter, so a recomputing chain that
    omits the attribute is not treated as a 1x1 kernel. A one-element
    ``kernel_shape`` keeps width 1.
    """
    kernel = op.attrs.get("kernel_shape") or _infer_kernel_shape(op, weight_shapes)
    dilation = _per_axis(op.attrs.get("dilations"), axis)
    return dilation * (_per_axis(kernel, axis) - 1) + 1, _per_axis(op.attrs.get("strides"), axis)


class _WeightShapes(Mapping):
    """The shape of each constant weight tensor by name, read when asked for."""

    def __init__(self, weights: Mapping[str, np.ndarray]):
        self._weights = weights

    def __getitem__(self, name: str) -> tuple[int, ...]:
        return tuple(self._weights[name].shape)

    def __iter__(self):
        return iter(self._weights)

    def __len__(self) -> int:
        return len(self._weights)


def _ag_weight_shapes(ag: AnalyzedGraph) -> Mapping[str, tuple[int, ...]]:
    """Constant weight tensor shapes keyed by name, for kernel_shape inference."""
    return _WeightShapes(ag.weight_data)


# Tile solver


def _largest_fitting(fits, high: int, none: int) -> int:
    """The largest n in 1..high for which ``fits(n)`` holds, by bisection over
    a ``fits`` that holds up to some n and fails above it; ``none`` when no
    probed n fits."""
    low, best = 1, none
    while low <= high:
        middle = (low + high) // 2
        if fits(middle):
            best, low = middle, middle + 1
        else:
            high = middle - 1
    return best


def _cotileable_skip_operands(
    ag: AnalyzedGraph, stage: Stage, op: OpNode
) -> bool:
    """Every stage-external operand of a pre-spatial Concat/Add/Mul must be a
    rank-4 tensor at the same H/W as the op output, so the executor's shared
    input-halo rectangle load co-tiles it correctly. Intra-stage operands
    (produced by an earlier op in the stage) are fine - they are not loaded.

    A CONSTANT Concat operand is never a stage input, so it escapes the
    external same-H/W check; but the 2D executor would still have to co-tile it
    against the spatial op's input-halo rectangle and offsets no constant. A
    binary operator's constant is checked with the band
    (_ops_read_the_running_band).
    """
    out = ag.tensors.get(op.outputs[0])
    if out is None or len(out.shape) != 4:
        return False
    out_hw = tuple(out.shape[2:4])
    external = set(stage.input_tensors)
    for name in op.inputs:
        info = ag.tensors.get(name)
        if info is not None and info.is_constant and op.op_type == "Concat":
            return False
        if name in external:
            if info is None or len(info.shape) != 4 or tuple(info.shape[2:4]) != out_hw:
                return False
    return True


def _has_post_spatial_binary(stage_ops: list[OpNode]) -> bool:
    """True if a Concat/Add/Mul is consumed at or after the stage's spatial op.

    Both tiled executors (the 1D-height exec_stage_tiled and the 2D
    exec_stage_tiled_2d) load every stage input at the spatial op's INPUT-halo
    rectangle. A post-spatial binary/Concat operand lives at the spatial op's
    OUTPUT resolution, so a strided spatial op would make the executor read that
    operand at stride*out_start rows -- the wrong rows, and past the operand's
    height -- on interior tiles. Both tile paths must fail closed on this shape
    and run the stage untiled. Shared by _stage_2d_eligible and _stage_tile_axis
    so the height and HW paths reject in lockstep.
    """
    spatial_idx = next(
        (i for i, o in enumerate(stage_ops)
         if op_category(o) in (TileCategory.CONV, TileCategory.POOL)),
        None,
    )
    if spatial_idx is None:
        return False
    return any(
        (op.op_type in _BINARY_OPS or op.op_type == "Concat") and i >= spatial_idx
        for i, op in enumerate(stage_ops)
    )


def _stage_2d_eligible(
    ag: AnalyzedGraph, stage: Stage, stage_ops: list[OpNode]
) -> bool:
    """A stage may attempt HW tiling only if it is a standalone rank-4 stage
    with at most one spatial op, and all of whose ops implement the HW tile
    contract. Multi-spatial-op stages are excluded: the runtime executor's
    2D contract is audited only for a single composed spatial op per stage.

    Add/Mul/Concat are admitted only when they are consumed strictly BEFORE
    the spatial op (their operands then sit at the spatial op's input
    resolution, which is exactly the halo rectangle exec_stage_tiled_2d
    loads every stage input at) and every stage-external operand is a
    same-H/W co-tileable skip (see _cotileable_skip_operands). A stage like
    [Add(input, skip), Conv] is admitted this way. Post-spatial occurrences
    (e.g. [Conv, Add(conv_out, skip)]) and different-resolution operands
    keep the fail-closed rejection: exec_stage_tiled_2d loads every stage
    input using the spatial op's own input-halo rectangle, and a post-spatial
    or different-resolution operand is not guaranteed to be co-tiled with
    that rectangle. Admitting such a stage as 2D would load the operand with
    the wrong region and size and silently produce a wrong result.

    An op after the spatial op is handed the output tile, so it may read a
    tensor from before the spatial op only when that op maps rows and columns
    one to one (_ops_read_the_running_band with ``columns``).
    """
    if _stage_io_ranks(ag, stage) != {4}:
        return False
    # A tensor in the model's own order has no image width to cut.
    if any(ag.tensors[name].layout is not Layout.SPATIAL
           for name in (*stage.input_tensors, *stage.output_tensors)):
        return False
    spatial_count = sum(
        1
        for op in stage_ops
        if op_category(op) in (TileCategory.CONV, TileCategory.POOL)
    )
    if spatial_count > 1:
        return False
    # Concat/Add/Mul are admitted only when consumed strictly BEFORE the spatial
    # op (so their operands sit at the spatial op's input resolution = the halo
    # rectangle the executor loads every stage input at) and every stage-external
    # operand is a same-resolution skip. Post-spatial operands fail closed via the
    # shared _has_post_spatial_binary check; different-resolution or constant
    # pre-spatial operands fail closed via _cotileable_skip_operands.
    if _has_post_spatial_binary(stage_ops):
        return False
    for op in stage_ops:
        if op.op_type in _BINARY_OPS or op.op_type == "Concat":
            if not _cotileable_skip_operands(ag, stage, op):
                return False
    # Not asked for a resample: solve_tile_plan bands a stage holding one by height first.
    return all(_op_supports_axis(op, TILE_AXIS_HW)
               and not _has_unequal_binary_operands(ag, op)
               and not (op_category(op) in (TileCategory.CONV, TileCategory.POOL)
                        and _fits_into_padding(op, 1))
               for op in stage_ops) and _ops_read_the_running_band(
                   ag, stage, carries_operands=False, columns=True)


def _stage_is_convtranspose_2d(stage_ops: list[OpNode]) -> bool:
    """A stage qualifies for the dedicated ConvTranspose 2D solve iff exactly
    one op is a ConvTranspose (group == 1, unit dilation) and every other op is
    an audited unary pointwise wrapper.

    ConvTranspose is deliberately kept UNTILEABLE in _OP_CATEGORY, so it never
    reaches the height (1D), HW-conv, or chain paths; this predicate gates the
    isolated 2D-output-extent branch that replaces them for it. The group and
    dilation checks are defense in depth: validate_operator_support already
    rejects group != 1 or non-unit dilation, but a not-yet-rejected op must
    never fall into the 2D solve.

    "Audited pointwise" reuses the same set _stage_2d_eligible admits: the
    POINTWISE category minus _BINARY_OPS and Concat. Those take an independent
    second operand that the shared input-halo rectangle load does not co-tile,
    so they are excluded here for the same reason. A 2D-tiled ConvTranspose stage
    is therefore the ConvTranspose plus optional unary pointwise, nothing else.
    """
    convtranspose = [op for op in stage_ops if op.op_type == "ConvTranspose"]
    if len(convtranspose) != 1:
        return False
    ct = convtranspose[0]
    if int(ct.attrs.get("group", 1)) != 1:
        return False
    dilations = ct.attrs.get("dilations")
    if _per_axis(dilations, 0) != 1 or _per_axis(dilations, 1) != 1:
        return False
    for op in stage_ops:
        if op is ct:
            continue
        if op.op_type in _BINARY_OPS or op.op_type == "Concat":
            return False
        if op_category(op) != TileCategory.POINTWISE:
            return False
    return True


def _transpose_band_groups(
    stored_perm: tuple[int, ...]
) -> tuple[int, int, int] | None:
    """Split a stored permutation into (prefix, first group, middle) sizes.

    A transpose is a plain matrix transpose when it swaps two adjacent groups
    of axes and leaves everything else in its relative order:

        [prefix][A][B][suffix] -> [prefix][B][A][suffix]

    It then transposes prod(A) by prod(B), repeated over prod(prefix), and
    carries prod(suffix) elements at each position. A layout conversion, an
    attention block's key transpose and its head permutation are all instances
    of this; the prefix and the suffix are what tell them apart, and a
    permutation with neither is a plain transpose of A and B.

    Returns the prefix length, the length of A, and the length of the middle,
    or None when the permutation is not of that shape.
    """
    rank = len(stored_perm)
    if rank < 2:
        return None
    prefix = 0
    while prefix < rank and stored_perm[prefix] == prefix:
        prefix += 1
    if prefix >= rank:
        return None  # the identity moves nothing
    suffix = 0
    while (suffix < rank - prefix
           and stored_perm[rank - 1 - suffix] == rank - 1 - suffix):
        suffix += 1
    middle = rank - prefix - suffix
    if middle < 2:
        return None
    # Inside the middle the permutation reads [B][A], so where A begins is
    # where the first index lands.
    split = stored_perm[prefix] - prefix
    if split <= 0 or split >= middle:
        return None
    for i in range(middle):
        want = (prefix + split + i if i < middle - split
                else prefix + i - (middle - split))
        if stored_perm[prefix + i] != want:
            return None
    return prefix, split, middle


def _transpose_band_extents(
    info, stored_perm: tuple[int, ...]
) -> tuple[int, int, int] | None:
    """The batch and the two extents a banded transpose swaps.

    Mirrors tigris_transpose_extents in the runtime, which reads the stored
    permutation and nothing else. The tensor's layout does not decide the
    split: the same stored shape is banded differently depending on which way
    the permutation runs, and a transpose that is not a layout conversion has
    no layout difference to read in the first place.
    """
    stored = serialized_shape(info.shape, info.layout)
    if len(stored) != len(stored_perm):
        return None
    groups = _transpose_band_groups(stored_perm)
    if groups is None:
        return None
    prefix, split, middle = groups
    batch = math.prod(stored[:prefix]) if prefix else 1
    rows = math.prod(stored[prefix:prefix + split])
    cols = math.prod(stored[prefix + split:prefix + middle])
    if batch <= 0 or rows <= 0 or cols <= 0:
        return None
    return batch, rows, cols


# Operators that keep a rank-2 matrix's rows independent: a matrix product
# against a constant reads one row to write one row, and the pointwise
# operators beside it preserve rows outright. Read from the contract's row
# mode, as tigris_row_tiling_op in the runtime does.
_ROW_TILING_OPS = operators_with("row")

# The operators that may read an operand the band does not cut. A matrix
# product reads every row of its second operand to produce one row of its
# output, so that operand is resident whole exactly as a weight is. Nothing
# else here has an operand it would make sense to leave whole: an elementwise
# pair whose rows do not match is not an elementwise pair.
_ROW_TILING_WHOLE_OPERAND_OPS = operators_with("whole_operand")


def _row_view(info) -> tuple[int, int, int] | None:
    """The (batch, rows, columns) a tensor presents to a row band, or None.

    The last two axes are the matrix and everything before them is batch,
    which is what a matrix product already means by its shape. A rank-2 tensor
    is one matrix; a rank-3 tensor is a batch of them; a rank-4 one is a batch
    of batches, which is what an attention block's head axis is. Reading them
    the same way is what lets a band of query rows mean the same thing on
    every tensor in the region, and what lets the Reshape pair around a
    lowered matrix product join the band, since it moves no data.

    Anything above rank 2 has to be in the model's own axis order: a spatial
    tensor holds its channels last, so its final two axes are not a matrix.
    """
    shape = [int(dim) for dim in info.shape]
    if len(shape) == 2:
        return 1, shape[0], shape[1]
    if len(shape) < 2 or info.layout is not Layout.LINEAR:
        return None
    batch = 1
    for dim in shape[:-2]:
        batch *= dim
    if batch <= 0:
        return None
    return batch, shape[-2], shape[-1]


def _whole_band_operands(stage_ops: list[OpNode]) -> set[str]:
    """Matrix operands and runtime indices that every band reads whole.

    A matrix product reads every row of its second operand to produce one row
    of its output. Which tensors the band cuts is a property of the role each
    plays, not of its shape: an operand whose own row count happens to equal
    the band's is still read whole, and cutting it computes a partial product.
    """
    whole: set[str] = set()
    for op in stage_ops:
        if op.op_type in {"Gather", "GatherND", "EmbeddingLookup"} and "table_shape" not in op.attrs:
            whole.update(op.inputs[1:])
        if op.op_type == "DynamicUpdateSlice" and len(op.inputs) == 3:
            whole.add(op.inputs[2])
        if op.op_type not in _ROW_TILING_WHOLE_OPERAND_OPS:
            continue
        for name in op.inputs[1:]:
            if name:
                whole.add(name)
    return whole



_ROW_REDUCTIONS = frozenset({"ReduceMean", "ReduceMax", "ReduceMin", "ReduceSum", "ReduceAll",
                             "CumSum", "ArgMax", "ArgMin"})
_ROW_MOVEMENT = frozenset({"Gather", "GatherND", "EmbeddingLookup", "StridedSlice",
                          "MirrorPad", "ReverseV2", "DynamicUpdateSlice", "Split", "Concat", "Pad", "Transpose"})
# Operators that band along any axis they leave unchanged.
_ANY_AXIS_BAND = frozenset({"StridedSlice", "MirrorPad", "ReverseV2", "Gather"})


def _height_view(info) -> tuple[int, int, int] | None:
    shape = serialized_shape(info.shape, info.layout)
    if len(shape) not in (3, 4):
        return None
    return shape[0], shape[1], math.prod(shape[2:])


def _reshape_band(ag: AnalyzedGraph, stage: Stage):
    """Stored (blocks, input rows, input width, output rows, output width, input axis)."""
    if (len(stage.op_indices) != 1 or stage.chain_len or
            len(stage.input_tensors) != 1 or len(stage.output_tensors) != 1):
        return None
    op = ag.ops[stage.op_indices[0]]
    if op.op_type not in RESHAPE_OPS or len(op.inputs) != 1 or len(op.outputs) != 1:
        return None
    if stage.input_tensors != op.inputs or stage.output_tensors != op.outputs:
        return None
    source, target = ag.tensors[op.inputs[0]], ag.tensors[op.outputs[0]]
    if source.dtype not in (1, 3) or source.dtype != target.dtype or not _same_stored_bytes(source, target):
        return None
    a, b = serialized_shape(source.shape, source.layout), serialized_shape(target.shape, target.layout)
    if not 2 <= len(a) <= 6 or not 2 <= len(b) <= 6:
        return None
    own = all(len(t.shape) == 2 or t.layout is Layout.LINEAR for t in (source, target))
    candidates = [(len(a) - 2, len(b) - 2)] if own else []
    candidates.append((1, 1))
    # The first non-unit axis has one leading block on each side. Its row
    # interval is contiguous even when the two axis positions differ.
    candidates.append((next((i for i, extent in enumerate(a) if extent != 1), 0),
                       next((i for i, extent in enumerate(b) if extent != 1), 0)))
    for ia, ib in candidates:
        blocks, other = math.prod(a[:ia]), math.prod(b[:ib])
        ri, ci, ro, co = a[ia], math.prod(a[ia + 1:]), b[ib], math.prod(b[ib + 1:])
        if min(blocks, other, ri, ci, ro, co) <= 0 or max(blocks, other, ci, co) > 0x7FFFFFFF:
            return None
        if blocks == other and ri * ci == ro * co and ri > 1:
            return blocks, ri, ci, ro, co, ia
    return None


def _reshape_tile_for_bytes(mapping, budget: int, element: int) -> TilePlan:
    blocks, rows, width, _, output_width, axis = mapping
    step = output_width // math.gcd(width, output_width)
    # One buffer holds both views of exactly the same interval of bytes.
    minimum = align_up(blocks * step * width * element)
    band = min(rows, (budget // TENSOR_ALIGN * TENSOR_ALIGN) // (blocks * width * element))
    band = band // step * step
    if band == 0 or not _plan_extents_fit(band, math.ceil(rows / max(1, band)), rows):
        return TilePlan(tileable=False, min_tile_bytes=minimum)
    return TilePlan(tileable=True, axis=TILE_AXIS_HEIGHT_OR_LENGTH,
                    tile_height=band, num_tiles=math.ceil(rows / band), original_height=rows,
                    tiled_peak_bytes=align_up(blocks * band * width * element),
                    band_axis=axis)


def _leading_view(info, trailing=False, axis=None) -> tuple[int, int, int] | None:
    shape = serialized_shape(info.shape, info.layout)
    if not 1 <= len(shape) <= 6 or min(shape) <= 0:
        return None
    if axis is None:
        axis = len(shape) - 1 if trailing else next((i for i, extent in enumerate(shape) if extent != 1), 0)
    if axis >= len(shape):
        return None
    return math.prod(shape[:axis]), shape[axis], math.prod(shape[axis + 1:])


def _batch_view(info, time_major=False):
    shape = serialized_shape(info.shape, info.layout)
    if len(shape) not in (2, 3) or min(shape) <= 0:
        return None
    axis = int(time_major and len(shape) == 3)
    return math.prod(shape[:axis]), shape[axis], math.prod(shape[axis + 1:])


def _independent_band(ag: AnalyzedGraph, op: OpNode, row_tiled: bool = True,
                      leading: int = 0) -> bool:
    """The selected stored band axis survives the operation unchanged."""
    if op.op_type in BINARY_OPS:
        if leading < 3 or len(op.outputs) != 1:
            return False
        target = ag.tensors[op.outputs[0]]
        shape = serialized_shape(target.shape, target.layout)
        # The row band or the height stripe takes an operator whose constants it can read whole.
        rows = 1 if target.layout is Layout.SPATIAL and len(shape) > 2 else len(shape) - 2
        if not op.attrs.get("broadcast_untileable", False) and _reads_constants_whole(ag, op, rows):
            return False
        axis = leading - 3
        # The binary kernels take no tile above rank 4.
        if not 2 <= len(shape) <= 4 or axis >= len(shape) or shape[axis] <= 1:
            return False
        for name in op.inputs:
            info = ag.tensors[name]
            if info.dtype == 6 or len(info.shape) > len(shape):
                return False
            if not info.is_constant and len(info.shape) != len(shape):
                return False
            # A constant is stored in the output's axis order.
            other = serialized_shape(padded(info.shape, len(shape)),
                                     target.layout if info.is_constant else info.layout)
            if any(a not in (1, b) for a, b in zip(other, shape)):
                return False
        return True
    if op.op_type in {"Svdf", "Lstm", "Gru"}:
        views = [_batch_view(ag.tensors[n], op.attrs.get("time_major", False))
                 for n in [*op.inputs, *op.outputs] if not ag.tensors[n].is_constant]
        return (leading and bool(views) and all(v is not None for v in views)
                and views[0][1] > 1 and all(v[1] == views[0][1] for v in views))
    if "table_shape" in op.attrs:
        if leading != 1 or len(op.inputs) != 2:
            return False
        index = ag.tensors[op.inputs[1]]
        target = ag.tensors[op.outputs[0]]
        if index.is_constant or (op.op_type != "GatherND" and op.attrs["movement"][:2] != [0, 0]):
            return False
        first, last = _leading_view(index), _leading_view(target)
        shape = serialized_shape(index.shape, index.layout)
        axis = next((i for i, extent in enumerate(shape) if extent != 1), 0)
        if op.op_type == "GatherND" and axis >= len(shape) - 1:
            return False
        return first is not None and last is not None and first[:2] == last[:2] and first[1] > 1
    unary = op.op_type in _ROW_TILING_OPS - {
        "Softmax", "LogSoftmax", "L2Normalization", "LayerNormalization",
        "Gemm", "MatMul", "Reshape", "Flatten",
    } and len(op.inputs) == 1
    if unary and (not leading or len(ag.tensors[op.inputs[0]].shape) != 2):
        return False
    if ((not unary and op.op_type not in _ROW_REDUCTIONS | _ROW_MOVEMENT) or
            not op.inputs or not op.outputs or (len(op.outputs) != 1 and op.op_type != "Split")):
        return False
    if op.op_type in {"Split", "Concat", "Pad"} and not leading:
        return False
    if (op.op_type == "Concat" and op.attrs.get("concat_last_axis", True)
            and ag.tensors[op.inputs[0]].layout is not Layout.LINEAR):
        return False
    if op.op_type == "Transpose" and leading < 3:
        return False
    source, target = ag.tensors[op.inputs[0]], ag.tensors[op.outputs[0]]
    whole = _whole_band_operands([op])
    # The runtime bands only operands of rank 2 to 6, whole-band inputs aside.
    if any(not 2 <= len(serialized_shape(ag.tensors[n].shape, ag.tensors[n].layout)) <= 6
           for n in [*op.inputs, *op.outputs]
           if not ag.tensors[n].is_constant and not (n in whole and n in op.inputs)):
        return False
    if not leading and any(not ag.tensors[n].is_constant for n in whole):
        return False
    trailing = leading == 2
    explicit = leading >= 3
    view = (lambda info: _leading_view(info, trailing, leading - 3 if explicit else None)) if leading else _row_view if row_tiled else _height_view
    first, last = view(source), view(target)
    if first is None or last is None or first[1] != last[1] or (not (trailing or explicit) and first[0] != last[0]):
        return False
    rank = len(source.shape)
    row = rank - 2 if row_tiled else 1
    if leading:
        shape = serialized_shape(source.shape, source.layout)
        row = leading - 3 if explicit else rank - 1 if trailing else next((i for i, extent in enumerate(shape) if extent != 1), 0)
        for name in [*op.inputs, *op.outputs]:
            info = ag.tensors[name]
            if info.is_constant or name in whole:
                continue
            other = serialized_shape(info.shape, info.layout)
            axis = len(other) - 1 if trailing else row
            dropped_after = (op.op_type in {"ArgMax", "ArgMin"} and len(other) == rank - 1
                             and op.attrs["axes"][0] > row)
            if ((not trailing and ((len(other) != rank and not dropped_after) or (not explicit and math.prod(other[:row]) != 1))) or
                    other[axis] != shape[row] or shape[row] <= 1):
                return False
    if not leading and not row_tiled and (len(target.shape) != rank or first[1] <= 1):
        return False
    if any(name not in whole and not ag.tensors[name].is_constant and (view(ag.tensors[name]) is None or
           view(ag.tensors[name])[1] != first[1] or
           (not (trailing or explicit) and view(ag.tensors[name])[0] != first[0])) for name in op.inputs[1:]):
        return False
    if unary:
        return source.shape == target.shape and source.dtype != 6
    if op.op_type == "Transpose":
        perm = serialized_transpose_perm(op.attrs["perm"], source.layout, target.layout)
        return _transpose_band_groups(perm) is None and perm[row] == row
    if op.op_type in {"Split", "Concat"}:
        if op.op_type == "Concat" and any(ag.tensors[n].is_constant for n in op.inputs):
            return False
        return op.attrs["kernel_shape"][0] != row
    if op.op_type == "Pad":
        pads = op.attrs.get("pad_amounts", [])
        axis = serialized_axis_map(rank, source.layout).index(row)
        return len(pads) == 2 * rank and pads[axis] == 0 and pads[rank + axis] == 0
    if op.op_type in _ROW_REDUCTIONS:
        axes = op.attrs.get("axes", [])
        return len(axes) == 1 and serialized_axis_map(rank, source.layout)[axes[0]] != row
    metadata = op.attrs.get("movement", [])
    if not metadata:
        return False
    if op.op_type in {"Gather", "GatherND", "EmbeddingLookup"}:
        if len(op.inputs) != 2:
            return False
        if op.op_type == "GatherND":
            return metadata[metadata[0]] <= row
        return metadata[0] != row and metadata[1] <= row
    if op.op_type == "StridedSlice":
        shrink = metadata[3 * rank] if len(metadata) > 3 * rank else 0
        return not shrink & (1 << row) and metadata[3 * row:3 * row + 3] == [0, serialized_shape(source.shape, source.layout)[row], 1]
    if op.op_type == "MirrorPad":
        return metadata[1 + 2 * row:3 + 2 * row] == [0, 0]
    if op.op_type == "ReverseV2":
        return not metadata[0] & (1 << row)
    if op.op_type == "DynamicUpdateSlice" and len(op.inputs) == 3 and len(metadata) == rank:
        return metadata[row] == serialized_shape(source.shape, source.layout)[row]
    return (len(op.inputs) == 2 and not ag.tensors[op.inputs[1]].is_constant
            and len(metadata) == 2 * rank and metadata[row] == 0
            and metadata[rank + row] == serialized_shape(source.shape, source.layout)[row])


def _independent_mode(ag: AnalyzedGraph, op: OpNode) -> int:
    if any(name not in ag.tensors for name in [*op.inputs, *op.outputs]):
        return 0
    dynamic_metadata = any(not ag.tensors[n].is_constant for n in _whole_band_operands([op]))
    if op.op_type in {"Split", "Concat", "Pad", "Transpose"} | BINARY_OPS or dynamic_metadata:
        info = ag.tensors[op.outputs[0] if op.op_type in BINARY_OPS else op.inputs[0]]
        shape = serialized_shape(info.shape, info.layout)
        def cost(axis):
            if op.op_type not in BINARY_OPS:
                return 0, -shape[axis], axis
            total = 0
            for name in dict.fromkeys([*op.inputs, *op.outputs]):
                tensor = ag.tensors[name]
                if tensor.is_constant:
                    continue
                stored = serialized_shape(tensor.shape, tensor.layout)
                extent = stored[axis] if len(stored) == len(shape) else 1
                total += align_up(tensor.size_bytes // extent, _BAND_COST_ALIGN)
            return total, -shape[axis], axis
        for axis in sorted(range(len(shape)), key=cost):
            if _independent_band(ag, op, leading=axis + 3):
                return axis + 3
    return next((mode for mode in (1, 2) if _independent_band(ag, op, leading=mode)), 0)


def _band_mode(op: OpNode, mode: int) -> int:
    """The tile record's band mode for an `_independent_mode` result."""
    if op.op_type in {"Svdf", "Lstm", "Gru"}:
        return TILE_BAND_MODE_TIME_MAJOR_BATCH if op.attrs.get("time_major", False) else TILE_BAND_MODE_BATCH
    if mode == 1:
        return TILE_BAND_MODE_LEADING
    if mode == 2:
        return TILE_BAND_MODE_TRAILING
    return TILE_BAND_MODE_AXIS_BASE + mode - 3


def _banded(plan: TilePlan, kind: int, mode: int = 0) -> TilePlan:
    """The plan, stating how the runtime bands the stage when it tiles."""
    if plan.tileable:
        plan.band_kind, plan.band_mode = kind, mode
    return plan


def _row_band_axis(ag: AnalyzedGraph, stage: Stage, stage_ops: list[OpNode]) -> int:
    """The matrix-row axis of the first stage input a row band cuts."""
    batch, rows, _ = _row_view(ag.tensors[stage_ops[0].outputs[0]])
    whole = _whole_band_operands(stage_ops)
    for name in stage.input_tensors:
        view = _row_view(ag.tensors[name])
        if name not in whole and view is not None and view[:2] == (batch, rows):
            return len(ag.tensors[name].shape) - 2
    return 0


def _leading_band_axis(ag: AnalyzedGraph, op: OpNode, mode: int) -> int:
    """The serialized axis of the operator's first input that a mode bands.

    Mirrors tigris_band_axis in the runtime, whose operand list holds no
    constants.
    """
    source = next(ag.tensors[n] for n in op.inputs if n and not ag.tensors[n].is_constant)
    shape = serialized_shape(source.shape, source.layout)
    if op.op_type in {"Svdf", "Lstm", "Gru"}:
        return int(bool(op.attrs.get("time_major", False)) and len(shape) == 3)
    if mode == 1:
        return next((i for i in range(len(shape) - 1) if shape[i] != 1), len(shape) - 1)
    if mode == 2:
        return len(shape) - 1
    return mode - 3


def _reads_constants_whole(ag: AnalyzedGraph, op: OpNode, axis: int) -> bool:
    """Whether a band may hand a binary operator's constants to the kernel whole.

    ``axis`` is the innermost stored axis the band cuts. The kernel repeats the
    constant unshifted, so it has to hold one run of the axes behind that one.
    Any other constant meets the wrong elements or is refused by the kernel,
    and only the leading band offsets it. Mirrors reads_constant_whole in the
    runtime.
    """
    if op.op_type not in BINARY_OPS or not any(name and is_constant(ag, name) for name in op.inputs):
        return True
    operands = stored_operands(ag, op)
    return operands is not None and all(
        not constant or (how == PERIODIC and all(extent == 1 for extent in stored[:axis + 1]))
        for _, constant, stored, how in operands)


def _stage_is_row_tiled(
    ag: AnalyzedGraph, stage: Stage, stage_ops: list[OpNode]
) -> bool:
    """A rank-2 matrix pipeline whose rows can be taken a band at a time.

    Rank 2 has no batch or spatial axis, so the stripe contract never reaches
    it, yet a projection's rows are independent. Every tensor the stage touches
    has to agree on the row count, which is what makes a band mean the same
    thing on each of them.
    """
    if not stage_ops or any(_has_unequal_binary_operands(ag, op)
                            for op in stage_ops):
        return False

    # Every tensor the band cuts has to agree on the batch and the row count,
    # which is what makes a band mean the same thing on each of them. The
    # outputs settle it: an output is always banded.
    banded: tuple[int, int] | None = None
    produced = [name for op in stage_ops for name in op.outputs]
    for name in [*stage.output_tensors, *produced]:
        info = ag.tensors.get(name)
        view = _row_view(info) if info is not None else None
        if view is None:
            return False
        if banded is None:
            banded = (view[0], view[1])
        if (view[0], view[1]) != banded:
            return False
    if banded is None or banded[1] <= 1:
        return False

    whole_operands = _whole_band_operands(stage_ops)
    for op in stage_ops:
        if ((op.op_type not in _ROW_TILING_OPS and not _independent_band(ag, op))
                or len(op.inputs) < 1 or len(op.outputs) != 1
                or not _reads_constants_whole(ag, op, len(ag.tensors[op.outputs[0]].shape) - 2)):
            return False
        for position, name in enumerate(op.inputs):
            if not name:
                continue
            info = ag.tensors.get(name)
            if info is None or info.is_constant:
                continue
            if name in whole_operands:
                # The band cuts an operand or reads it whole; it cannot do
                # both, so a tensor some product reads whole may not also be
                # the operand the band cuts.
                if position == 0:
                    return False
                continue
            view = _row_view(info)
            if view is not None and (view[0], view[1]) == banded:
                continue
            return False

    # A stage input the band does not cut is the whole operand of some matrix
    # product inside the stage, which the loop above has already allowed.
    for name in stage.input_tensors:
        info = ag.tensors.get(name)
        if info is None:
            return False
        if name in whole_operands:
            continue
        view = _row_view(info)
        if view is None:
            return False

    return True


def _solve_row_tile(
    ag: AnalyzedGraph, stage: Stage, stage_ops: list[OpNode], budget: int, view_of=_row_view,
    independent: bool = False, *, band_axis: int, output_rows: bool = False,
) -> TilePlan:
    """Size the band of rows a matrix pipeline takes at a time.

    Mirrors the runtime: the stage inputs and every op output are resident
    together, each its own aligned allocation, and a row costs the same on
    every tensor whatever the band.
    """
    first_output = stage_ops[0].outputs[0]
    batch, rows, _ = view_of(ag.tensors[first_output])

    # A tensor the band cuts costs its row size for every row in the band, on
    # every batch. One it does not cut is resident whole for the whole stage,
    # which is what a matrix product's second operand is.
    per_row: list[int] = []
    whole: int = 0
    seen: set[str] = set()
    whole_operands = _whole_band_operands(stage_ops)
    names = [*stage.input_tensors]
    for op in stage_ops:
        names.extend(op.outputs)
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        info = ag.tensors[name]
        view = view_of(info)
        if (name not in whole_operands and view is not None
                and view[1] == rows and (independent or view[0] == batch)):
            per_row.append(view[0] * view[2] * info.elem_size)
        else:
            whole += align_up(info.size_bytes)

    def working_set(band: int) -> int:
        return whole + sum(align_up(row * band) for row in per_row)

    if working_set(1) > budget:
        return TilePlan(
            tileable=False,
            min_tile_bytes=working_set(1),
            warnings=[
                f"Stage {stage.stage_id} minimum row band still exceeds "
                f"budget ({budget:,} bytes)"
            ],
        )

    band = _largest_fitting(lambda n: working_set(n) <= budget, rows, 1)
    num_tiles = math.ceil(rows / band)
    if not _plan_extents_fit(band, num_tiles, rows):
        return TilePlan(
            tileable=False,
            warnings=[
                f"Stage {stage.stage_id} has {rows:,} rows, more than the "
                f"{_MAX_PLAN_EXTENT:,} a tile plan can state"
            ],
        )

    return TilePlan(
        tileable=True,
        axis=TILE_AXIS_HEIGHT_OR_LENGTH,
        tile_height=band,
        num_tiles=num_tiles,
        halo=0,
        receptive_field=1,
        original_height=rows,
        tiled_peak_bytes=working_set(band),
        overhead_bytes=0,
        warnings=[],
        band_axis=band_axis,
        band_in_output_rows=output_rows,
    )


def _stage_is_global_reduction(
    ag: AnalyzedGraph, stage: Stage, stage_ops: list[OpNode]
) -> bool:
    """A stage that reduces a whole rank-4 plane and nothing else.

    GlobalAveragePool stays UNTILEABLE in _OP_CATEGORY because it collapses
    the height the stripe contract propagates. The runtime instead walks such
    a stage along its input, a band of rows at a time, carrying one partial
    per channel between bands. That only works when the reduction is the
    whole stage: with another op present there would be a height to carry.
    Mirrors tigris_stage_input_driven_reduction in the runtime.
    """
    if len(stage_ops) != 1 or stage_ops[0].op_type != "GlobalAveragePool":
        return False
    op = stage_ops[0]
    if len(op.inputs) != 1 or len(op.outputs) != 1:
        return False
    if stage.input_tensors != op.inputs or stage.output_tensors != op.outputs:
        return False

    source = ag.tensors.get(op.inputs[0])
    result = ag.tensors.get(op.outputs[0])
    if source is None or result is None:
        return False
    if len(source.shape) != 4 or len(result.shape) != 4:
        return False
    # NCHW: the reduction collapses H and W, keeping N and C.
    return (
        int(source.shape[2]) * int(source.shape[3]) > 0
        and int(source.shape[3]) > 0
        and int(result.shape[0]) == int(source.shape[0])
        and int(result.shape[1]) == int(source.shape[1])
        and int(result.shape[2]) == 1
        and int(result.shape[3]) == 1
    )


def _solve_grouped_global_reduction(ag: AnalyzedGraph, stage: Stage, budget: int) -> TilePlan:
    source = ag.tensors[stage.input_tensors[0]]
    result = ag.tensors[stage.output_tensors[0]]
    batch, channels, height, width = map(int, source.shape)
    spatial = height * width
    best = None
    minimum = 3 * TENSOR_ALIGN
    for group in range(1, min(channels, budget // (4 + source.elem_size + result.elem_size)) + 1):
        fixed = align_up(group * 4) + align_up(group * result.elem_size)
        available = max(0, (budget - fixed) // TENSOR_ALIGN * TENSOR_ALIGN)
        interval = min(spatial, available // (group * source.elem_size))
        if interval == 0:
            continue
        count = batch * math.ceil(channels / group) * math.ceil(spatial / interval)
        cost = (count, math.ceil(channels / group), -group, -interval)
        peak = fixed + align_up(group * interval * source.elem_size)
        if best is None or cost < best[0]:
            best = cost, group, interval, peak
    if best is None:
        return TilePlan(
            tileable=False,
            min_tile_bytes=minimum,
            warnings=[
                f"Stage {stage.stage_id} minimum reduction group still "
                f"exceeds budget ({budget:,} bytes)"
            ],
        )
    cost, group, interval, peak = best
    # The intervals run over the positions of both spatial axes.
    return TilePlan(tileable=True, axis=TILE_AXIS_HEIGHT_OR_LENGTH,
                    num_tiles=cost[0], original_height=spatial,
                    tiled_peak_bytes=peak, input_channel_group=group,
                    input_spatial_interval=interval, band_axis=1)


def _solve_global_reduction(
    ag: AnalyzedGraph, stage: Stage, stage_ops: list[OpNode], budget: int
) -> TilePlan:
    """Size the band of input rows a global reduction reads at a time.

    Mirrors the runtime's arena accounting: one accumulator of four bytes per
    (batch, channel) held for the whole stage, plus one band of input rows and
    the collapsed output, all resident together.
    """
    op = stage_ops[0]
    source = ag.tensors[op.inputs[0]]
    result = ag.tensors[op.outputs[0]]

    batch = int(source.shape[0])
    channels = int(source.shape[1])
    full_h = int(source.shape[2])
    full_w = int(source.shape[3])

    # The accumulator is int32 for the int8 kernels and float for the float32
    # ones, four bytes either way.
    acc_bytes = align_up(batch * channels * 4)
    out_bytes = align_up(batch * channels * result.elem_size)
    row_elems = batch * full_w * channels

    def working_set(rows: int) -> int:
        return (
            acc_bytes
            + align_up(rows * row_elems * source.elem_size)
            + out_bytes
        )

    if working_set(1) > budget:
        return _solve_grouped_global_reduction(ag, stage, budget)

    rows = _largest_fitting(lambda n: working_set(n) <= budget, full_h, 1)
    return TilePlan(
        tileable=True,
        axis=TILE_AXIS_HEIGHT_OR_LENGTH,
        tile_height=rows,
        num_tiles=math.ceil(full_h / rows),
        halo=0,
        receptive_field=1,
        original_height=full_h,
        tiled_peak_bytes=working_set(rows),
        overhead_bytes=0,
        warnings=[],
        band_axis=1,
    )

def _stage_is_tiled_transpose(
    ag: AnalyzedGraph, stage: Stage, stage_ops: list[OpNode]
) -> bool:
    """A stage that is one transpose the runtime can band.

    Transpose stays UNTILEABLE in _OP_CATEGORY because it moves the axis the
    stripe contract propagates. The runtime instead walks the longer of the
    two extents it transposes, which only works when the transpose is the
    whole stage.

    What decides this is the permutation of stored axes, not why it is there.
    A layout conversion and an attention block's key transpose emit the same
    permutation, and the runtime cannot tell them apart, so neither does this.
    """
    if len(stage_ops) != 1 or stage_ops[0].op_type != "Transpose":
        return False
    op = stage_ops[0]
    if len(op.inputs) != 1 or len(op.outputs) != 1:
        return False
    if stage.input_tensors != op.inputs or stage.output_tensors != op.outputs:
        return False

    source = ag.tensors.get(op.inputs[0])
    result = ag.tensors.get(op.outputs[0])
    if source is None or result is None:
        return False
    if len(source.shape) != len(result.shape):
        return False

    raw_perm = op.attrs.get("perm")
    if raw_perm is None or len(raw_perm) != len(source.shape):
        return False
    stored_perm = serialized_transpose_perm(
        raw_perm, source.layout, result.layout)
    extents = _transpose_band_extents(source, stored_perm)
    if extents is None:
        return False
    # The far side has to be the permutation of the near one. The runtime
    # only asks for a matching batch and byte count, because it writes the
    # band through strides it computes from the extents rather than through
    # the output's shape, but a stage where those disagree is a plan defect
    # and not something to band.
    from_stored = serialized_shape(source.shape, source.layout)
    to_stored = serialized_shape(result.shape, result.layout)
    if len(to_stored) != len(stored_perm):
        return False
    return to_stored == tuple(from_stored[axis] for axis in stored_perm)


def _solve_layout_conversion(
    ag: AnalyzedGraph, stage: Stage, stage_ops: list[OpNode], budget: int
) -> TilePlan:
    """Size the band a transpose swaps at a time.

    Mirrors the runtime: the band runs along the longer of the two permuted
    axes, and the two slices hold the same element count but are separate
    allocations, so each is aligned on its own.
    """
    op = stage_ops[0]
    source = ag.tensors[op.inputs[0]]
    result = ag.tensors[op.outputs[0]]
    stored_perm = serialized_transpose_perm(
        op.attrs["perm"], source.layout, result.layout)
    batch, rows, cols = _transpose_band_extents(source, stored_perm)
    prefix, split, _ = _transpose_band_groups(stored_perm)
    band_on_columns = cols >= rows
    banded = cols if band_on_columns else rows
    other = rows if band_on_columns else cols

    # A transposed position includes the unchanged trailing dimensions.
    position_bytes = source.size_bytes // (batch * rows * cols)

    def working_set(band: int) -> int:
        return 2 * align_up(batch * other * band * position_bytes)

    if working_set(1) > budget:
        return TilePlan(
            tileable=False,
            min_tile_bytes=working_set(1),
            warnings=[
                f"Stage {stage.stage_id} minimum conversion band still "
                f"exceeds budget ({budget:,} bytes)"
            ],
        )

    band = _largest_fitting(lambda n: working_set(n) <= budget, banded, 1)
    num_tiles = math.ceil(banded / band)
    if not _plan_extents_fit(band, num_tiles, banded):
        return TilePlan(
            tileable=False,
            warnings=[
                f"Stage {stage.stage_id} transposes {banded:,} rows, more "
                f"than the {_MAX_PLAN_EXTENT:,} a tile plan can state"
            ],
        )

    return TilePlan(
        tileable=True,
        axis=TILE_AXIS_HEIGHT_OR_LENGTH,
        tile_height=band,
        num_tiles=num_tiles,
        halo=0,
        receptive_field=1,
        original_height=banded,
        tiled_peak_bytes=working_set(band),
        overhead_bytes=0,
        band_on_columns=band_on_columns,
        warnings=[],
        band_axis=prefix + split if band_on_columns else prefix,
    )


def _stage_rank4_input_infos(ag: AnalyzedGraph, stage: Stage) -> list:
    """The stage's external activation inputs that are rank-4 tensors.

    Mirrors the runtime's stage_inputs (tigris_stage_inputs): only the declared
    external activation inputs, never an op's weight/bias operands. No fallback
    to op inputs, which would wrongly pull in the ConvTranspose weight tensor.
    """
    infos = []
    for name in stage.input_tensors:
        info = ag.tensors.get(name)
        if info and len(info.shape) == 4:
            infos.append(info)
    return infos


def _solve_convtranspose_2d(
    ag: AnalyzedGraph, stage: Stage, stage_ops: list[OpNode], budget: int
) -> TilePlan:
    """Emit a 2D (HW) tile plan for an over-budget ConvTranspose stage.

    The tile grid is normalized over the expanded OUTPUT extent, but the
    per-tile working set is sized the SAME way the runtime does in
    stage_2d_fast_bytes (tigris_executor.c): a resident packed INPUT tile plus
    every op's packed output tile, all live at once. This matters because a
    ConvTranspose's input tile does NOT shrink by the output-area ratio - it
    inverts to a fixed-halo rectangle
    ``in_tile = (out_tile + eff_k + stride - 1)//stride + 2`` (clamped to the
    full input), which a proportional peak model under-counts. Under-counting
    made the runtime reject every emitted tile (ERR_TILE); this models the real
    working set so every emitted tile fits.

    Fails closed (a non-tileable TilePlan) when the output/input extent cannot
    be determined, or when no output tile - not even a 1x1 core - fits budget.
    """
    ct = next(op for op in stage_ops if op.op_type == "ConvTranspose")
    out_h = _find_output_dim_extent(ag, stage, axis=1, ranks={3, 4})
    out_w = _find_output_dim_extent(ag, stage, axis=2, ranks={4})
    if out_h <= 0 or out_w <= 0:
        return TilePlan(
            tileable=False,
            warnings=[
                f"Stage {stage.stage_id}: cannot determine ConvTranspose "
                f"output extent"
            ],
        )

    in_infos = _stage_rank4_input_infos(ag, stage)
    if not in_infos:
        return TilePlan(
            tileable=False,
            warnings=[
                f"Stage {stage.stage_id}: cannot determine ConvTranspose "
                f"input extent"
            ],
        )
    full_in_h = int(in_infos[0].shape[2])  # NCHW: H at dim 2
    full_in_w = int(in_infos[0].shape[3])  # NCHW: W at dim 3

    # group == 1 and unit dilation are enforced by _stage_is_convtranspose_2d;
    # compute eff_k with dilation folded in anyway to match the runtime exactly.
    weight_shapes = _ag_weight_shapes(ag)
    eff_kh, stride_h = _window(ct, 0, weight_shapes)
    eff_kw, stride_w = _window(ct, 1, weight_shapes)
    if full_in_h <= 0 or full_in_w <= 0 or stride_h <= 0 or stride_w <= 0:
        return TilePlan(
            tileable=False,
            warnings=[
                f"Stage {stage.stage_id}: malformed ConvTranspose geometry"
            ],
        )

    def input_tile(th, tw):
        # A ConvTranspose input tile inverts to a smaller fixed-halo rectangle.
        return (
            np.minimum((th + eff_kh + stride_h - 1) // stride_h + 2, full_in_h),
            np.minimum((tw + eff_kw + stride_w - 1) // stride_w + 2, full_in_w),
        )

    return _solve_output_tile_2d(
        ag, stage, stage_ops, budget, ct, in_infos, out_h, out_w, input_tile,
        what="ConvTranspose tile",
    )


def _solve_output_tile_2d(
    ag: AnalyzedGraph,
    stage: Stage,
    stage_ops: list[OpNode],
    budget: int,
    spatial: OpNode | None,
    in_infos: list,
    out_h: int,
    out_w: int,
    input_tile,
    *,
    what: str,
    receptive_field: int = 1,
) -> TilePlan:
    """The largest 2D output tile whose runtime working set fits the budget.

    The runtime executes a (tile_height, tile_width) grid over the stage
    OUTPUT and checks each tile with stage_2d_fast_bytes (tigris_executor.c):
    one packed input tile per stage input plus every op's packed output tile,
    all resident at once. ``input_tile`` maps output tiles, as arrays, to the input
    rectangle the spatial op reads, as the runtime computes it. Sizing the
    tile any other way, for example by a proportional share of the stage peak
    over the input extent, emits tiles the runtime rejects.
    """

    def working_set(th, tw):
        in_tile_h, in_tile_w = input_tile(th, tw)
        total = 0
        for info in in_infos:
            total += align_up(
                int(info.shape[0]) * in_tile_h * in_tile_w
                * int(info.shape[1]) * info.elem_size
            )
        # The running tile extent starts at the input tile, the spatial op
        # resizes it to the output tile, pointwise ops keep it.
        cur_h, cur_w = in_tile_h, in_tile_w
        for op in stage_ops:
            is_spatial = op is spatial
            ah = th if is_spatial else cur_h
            aw = tw if is_spatial else cur_w
            for name in op.outputs:
                info = ag.tensors.get(name)
                if info and len(info.shape) == 4:
                    total += align_up(
                        int(info.shape[0]) * ah * aw
                        * int(info.shape[1]) * info.elem_size
                    )
            if is_spatial:
                cur_h, cur_w = th, tw
        return total

    smallest = int(working_set(np.array([1]), np.array([1]))[0])
    if smallest > budget:
        return TilePlan(
            tileable=False,
            min_tile_bytes=smallest,
            warnings=[
                f"Stage {stage.stage_id} minimum 2D {what} still exceeds "
                f"budget ({budget:,} bytes)"
            ],
        )

    # Maximize tile area (fewest tiles), the lowest such tile. A working set never
    # shrinks as a tile grows, so a bisection finds the widest tile of each height.
    heights = np.arange(1, out_h + 1)
    widths, above = np.zeros(out_h, dtype=np.int64), np.full(out_h, out_w + 1)
    while (above - widths > 1).any():
        middle = np.maximum((widths + above) // 2, 1)
        fits = working_set(heights, middle) <= budget
        widths, above = np.where(fits, middle, widths), np.where(fits, above, middle)
    row = int((widths * heights).argmax())
    best_th, best_tw = row + 1, int(widths[row])

    return TilePlan(
        tileable=True,
        axis=TILE_AXIS_HW,
        tile_height=best_th,
        tile_width=best_tw,
        num_tiles=math.ceil(out_h / best_th) * math.ceil(out_w / best_tw),
        halo=receptive_field - 1,
        receptive_field=receptive_field,
        original_height=out_h,
        tiled_peak_bytes=int(working_set(np.array([best_th]), np.array([best_tw]))[0]),
        overhead_bytes=0,
        warnings=[],
        band_axis=1,
    )


def _solve_forward_2d(
    ag: AnalyzedGraph, stage: Stage, stage_ops: list[OpNode], budget: int,
    receptive_field: int, weight_shapes: dict[str, tuple[int, ...]],
) -> TilePlan:
    """2D (HW) tile plan for a stage whose single spatial op is a Conv or Pool.

    The input rectangle of an output tile is ``(t - 1) * stride + eff_k``,
    clamped to the full input, exactly as the runtime back-computes it; a
    stage without a spatial op reads the output rectangle itself. The caller
    asks only for a stage the stripe solve found positive extents for and
    _stage_2d_eligible admits, so the stage has a rank-4 input and output.
    """
    spatial = next(
        (op for op in stage_ops
         if op_category(op) in (TileCategory.CONV, TileCategory.POOL)),
        None,
    )
    out_h = _find_output_dim_extent(ag, stage, axis=1, ranks={3, 4})
    out_w = _find_output_dim_extent(ag, stage, axis=2, ranks={4})
    in_infos = _stage_rank4_input_infos(ag, stage)
    full_in_h = int(in_infos[0].shape[2])
    full_in_w = int(in_infos[0].shape[3])
    if spatial is None:
        def input_tile(th, tw):
            return np.minimum(th, full_in_h), np.minimum(tw, full_in_w)
    else:
        eff_kh, stride_h = _window(spatial, 0, weight_shapes)
        eff_kw, stride_w = _window(spatial, 1, weight_shapes)

        def input_tile(th, tw):
            return (
                np.minimum((th - 1) * stride_h + eff_kh, full_in_h),
                np.minimum((tw - 1) * stride_w + eff_kw, full_in_w),
            )

    return _solve_output_tile_2d(
        ag, stage, stage_ops, budget, spatial, in_infos, out_h, out_w,
        input_tile, what="tile", receptive_field=receptive_field,
    )


def _solve_resize_height(ag: AnalyzedGraph, stage: Stage, ops: list[OpNode], budget: int) -> TilePlan:
    """Size output bands from the same source-coordinate bounds as the runtime."""
    resizes = [op for op in ops if op_category(op) is TileCategory.UPSAMPLE]
    resize = resizes[0]
    seen_resize = False
    seen_output = False
    for op in ops:
        if op is resize:
            if seen_output:
                return TilePlan(tileable=False, warnings=["Resize cannot band an earlier stage output"])
            seen_resize = True
        elif (op_category(op) is not TileCategory.POINTWISE or
              ((op.op_type in _BINARY_OPS or op.op_type == "Concat") and
               (seen_resize or not _cotileable_skip_operands(ag, stage, op)))):
            return TilePlan(tileable=False, warnings=["Resize requires one spatial operator per band"])
        seen_output |= any(name in stage.output_tensors for name in op.outputs)
    if not _ops_read_the_running_band(ag, stage, carries_operands=False):
        return TilePlan(tileable=False, warnings=[_OFF_BAND_WARNING.format(stage.stage_id)])
    source, result = ag.tensors[resize.inputs[0]], ag.tensors[resize.outputs[0]]
    ih, oh = int(source.shape[2]), int(result.shape[2])
    if max(ih, oh) > _MAX_PLAN_EXTENT:
        return TilePlan(tileable=False, warnings=["Resize height exceeds the tile-plan extent"])
    coordinate = resize.attrs.get("coordinate_transformation_mode", "half_pixel")
    explicit = resize.attrs.get("resize_scales")
    align = coordinate == "align_corners" and oh > 1
    ni, no = (ih - 1, oh - 1) if align else (ih, oh)
    scale = (np.float32(1.0) / np.float32(explicit[0])
             if explicit and coordinate != "align_corners" else np.float32(ni) / np.float32(no))
    integer = (resize.op_type == "ResizeLinear" and source.quant is not None and
               result.quant is not None and
               np.array_equal(source.quant.scale, result.quant.scale) and
               np.array_equal(source.quant.zero_point, result.quant.zero_point))
    scale_10 = (math.floor(1024.0 / explicit[0] + 0.5) if explicit and coordinate != "align_corners"
                else (1024 * ni + no // 2) // no)
    taps = 2 if resize.op_type == "ResizeLinear" else 1

    def working_set(rows):
        span = taps
        if rows > 1:
            span += (((rows - 1) * scale_10 + 1023) // 1024 if integer
                     else math.ceil((rows - 1) * float(scale)) + 1)
        input_rows = min(ih, span)

        def size(name, extent):
            info = ag.tensors[name]
            return align_up(info.size_bytes // int(info.shape[2]) * extent)

        total = sum(size(name, input_rows) for name in stage.input_tensors)
        current = input_rows
        for op in ops:
            if op is resize:
                current = rows
            total += sum(size(name, current) for name in op.outputs)
        return total

    minimum = working_set(1)
    if minimum > budget:
        return TilePlan(tileable=False, min_tile_bytes=minimum,
                        warnings=[f"Stage {stage.stage_id} minimum Resize band exceeds budget ({budget:,} bytes)"])
    best = _largest_fitting(lambda n: working_set(n) <= budget, oh, 1)
    return TilePlan(tileable=True, axis=TILE_AXIS_HEIGHT_OR_LENGTH,
                    tile_height=best, num_tiles=math.ceil(oh / best), original_height=oh,
                    receptive_field=taps, halo=taps - 1, tiled_peak_bytes=working_set(best),
                    band_axis=1, band_in_output_rows=True)


def _solve_leading_band(ag: AnalyzedGraph, stage: Stage, budget: int, mode: int) -> TilePlan:
    """The band of a one-operator stage for an `_independent_mode` result."""
    op = ag.ops[stage.op_indices[0]]
    view = (lambda info: _batch_view(info, op.attrs.get("time_major", False))) \
        if op.op_type in {"Svdf", "Lstm", "Gru"} else \
        (lambda info: _leading_view(info, mode == 2, mode - 3 if mode >= 3 else None))
    return _banded(_solve_row_tile(
        ag, stage, [op], budget, view, independent=True,
        band_axis=_leading_band_axis(ag, op, mode)), TILE_BAND_KIND_LEADING, _band_mode(op, mode))


def solve_tile_plan(ag: AnalyzedGraph, stage: Stage, budget: int, *,
                    whole_rows: bool = False) -> TilePlan | None:
    """How a stage tiles to hold at most `budget` fast bytes; None for control flow, which holds none.
    With `whole_rows` no tile cuts the rows that a stripe could take whole."""
    stage_ops = [ag.ops[i] for i in stage.op_indices]
    if any(op.op_type in CONTROL_FLOW for op in stage_ops):
        return None  # runs in slow memory; its subgraphs are tiled apart

    reshape = _reshape_band(ag, stage)
    if reshape is not None:
        return _banded(_reshape_tile_for_bytes(
            reshape, budget, ag.tensors[stage.input_tensors[0]].elem_size),
            TILE_BAND_KIND_RESHAPE)

    if any(op_category(op) is TileCategory.UPSAMPLE for op in stage_ops):
        return _banded(_solve_resize_height(ag, stage, stage_ops, budget),
                       TILE_BAND_KIND_STRIPE)

    # ConvTranspose stays UNTILEABLE in _OP_CATEGORY on purpose (so it is
    # auto-excluded from chains, the 1D height solve, and receptive-field
    # composition). Its 2D tiling is handled here by a dedicated isolated
    # branch that grids the expanded OUTPUT extent. Every other stage falls
    # through to the existing byte-identical path below.
    if _stage_is_convtranspose_2d(stage_ops):
        if not _ops_read_the_running_band(ag, stage, carries_operands=False, columns=True):
            return TilePlan(
                tileable=False, warnings=[_OFF_BAND_WARNING.format(stage.stage_id)])
        return _banded(_solve_convtranspose_2d(ag, stage, stage_ops, budget),
                       TILE_BAND_KIND_HW)

    # Rank 2 has no axis the stripe contract names, but a matrix
    # pipeline's rows are independent, so it bands along them.
    if _stage_is_row_tiled(ag, stage, stage_ops):
        return _banded(_solve_row_tile(
            ag, stage, stage_ops, budget, band_axis=_row_band_axis(ag, stage, stage_ops)),
            TILE_BAND_KIND_ROWS)

    # The runtime runs this band as a height stripe, so it counts the output's rows.
    banded = None
    if len(stage_ops) == 1 and _independent_band(ag, stage_ops[0], row_tiled=False):
        banded = _banded(_solve_row_tile(
            ag, stage, stage_ops, budget, _height_view, band_axis=1, output_rows=True),
            TILE_BAND_KIND_STRIPE)
    elif len(stage_ops) == 1 and (mode := _independent_mode(ag, stage_ops[0])):
        banded = _solve_leading_band(ag, stage, budget, mode)
    if (len(stage_ops) == 1 and stage_ops[0].op_type in _ANY_AXIS_BAND
            and not (banded is not None and banded.tileable)):
        # No such axis, or one step along it is too large; a longer axis has smaller ones.
        op = stage_ops[0]
        shape = serialized_shape(ag.tensors[op.inputs[0]].shape, ag.tensors[op.inputs[0]].layout)
        longest = max((axis for axis in range(len(shape)) if _independent_band(ag, op, leading=axis + 3)),
                      key=lambda axis: shape[axis], default=None)
        if longest is not None:
            banded = _solve_leading_band(ag, stage, budget, longest + 3)
    if banded is not None:
        return banded

    # A global reduction has no output axis to tile, so the runtime walks
    # its input instead. Like ConvTranspose it stays UNTILEABLE in
    # _OP_CATEGORY and reaches its execution path only through this branch.
    if _stage_is_global_reduction(ag, stage, stage_ops):
        return _banded(_solve_global_reduction(ag, stage, stage_ops, budget),
                       TILE_BAND_KIND_BY_INPUT)

    # A conversion permutes the two axes the stripe contract propagates,
    # so it reaches its own execution path the same way.
    if _stage_is_tiled_transpose(ag, stage, stage_ops):
        return _banded(_solve_layout_conversion(ag, stage, stage_ops, budget),
                       TILE_BAND_KIND_TRANSPOSE)

    tile_axis = _stage_tile_axis(ag, stage, stage_ops)

    # Check if all ops are tileable
    untileable: list[tuple[str, str]] = []
    for op in stage_ops:
        cat = op_category(op)
        if (cat == TileCategory.UNTILEABLE
                or not _op_supports_axis(op, tile_axis)
                or (_has_unequal_binary_operands(ag, op)
                    and not (tile_axis == TILE_AXIS_HEIGHT_OR_LENGTH
                             and len(ag.tensors[op.inputs[0]].shape) == 4))):
            untileable.append((op.name, op.op_type))

    if tile_axis != TILE_AXIS_NONE and not _external_outputs_keep_their_rows(
        stage, stage_ops
    ):
        return TilePlan(
            tileable=False,
            warnings=[
                f"Stage {stage.stage_id} emits a tensor whose rows a tile "
                f"would leave unwritten"
            ],
        )

    if tile_axis == TILE_AXIS_NONE or untileable:
        return TilePlan(
            tileable=False,
            untileable_ops=untileable,
            warnings=[
                f"Stage {stage.stage_id} has no audited common tile axis"
                if tile_axis == TILE_AXIS_NONE
                else f"Stage {stage.stage_id} contains untileable ops"
            ],
        )

    if not _ops_read_the_running_band(ag, stage, carries_operands=False):
        return TilePlan(
            tileable=False, warnings=[_OFF_BAND_WARNING.format(stage.stage_id)]
        )

    weight_shapes = _ag_weight_shapes(ag)
    rf_h, _ = compute_receptive_field(stage_ops, weight_shapes)
    halo = rf_h - 1

    # Stored axis 1 is the height or length.
    input_h = _find_source_dim_extent(ag, stage, axis=1, ranks={3, 4})
    output_h = _band_output_extent(ag, stage, stage_ops)
    if input_h <= 0 or output_h <= 0:
        return TilePlan(
            tileable=False,
            warnings=[f"Stage {stage.stage_id}: cannot determine spatial height"],
        )

    # The largest output band whose working set, as the runtime allocates it, fits.
    def band_peak(band: int) -> int:
        rows = band
        for op in reversed(stage_ops):
            rows = _op_input_rows(op, rows, weight_shapes)
        return _stage_band_bytes(ag, stage, rows, weight_shapes)

    band, largest = 1, output_h
    while band < largest:
        middle = (band + largest + 1) // 2
        if band_peak(middle) <= budget:
            band = middle
        else:
            largest = middle - 1
    num_tiles = math.ceil(output_h / band)

    def rows_read(rows: int) -> int:
        return sum(high - low for low, high in _tile_spans(
            stage_ops, output_h, rows, input_h, weight_shapes))

    # The smallest band with that tile count that reads no more input rows. Reads stop
    # at the input's edges, so a short last band can read fewer rows in all.
    reads = rows_read(band)
    band = next(rows for rows in range(math.ceil(output_h / num_tiles), band + 1)
                if rows_read(rows) <= reads)
    tiled_peak = band_peak(band)

    stripe_read = _stripe_bytes_read(ag, stage, _tile_spans(
        stage_ops, output_h, band, input_h, weight_shapes))
    input_bytes = _stripe_bytes_read(ag, stage, [(0, input_h)])

    # Take the 2D tile when no stripe fits, or when it loads fewer input bytes than the stripe.
    min_2d_tile_infeasible = False
    min_2d_bytes = 0
    if (
        not whole_rows
        and _stage_2d_eligible(ag, stage, stage_ops)
        and _find_source_dim_extent(ag, stage, axis=2, ranks={4}) > 0
    ):
        plan_2d = _solve_forward_2d(ag, stage, stage_ops, budget, rf_h, weight_shapes)
        if plan_2d.tileable:
            grid_read = _forward_2d_bytes_read(ag, stage, stage_ops, plan_2d, weight_shapes)
            if tiled_peak > budget or grid_read < stripe_read:
                return _banded(replace(plan_2d, overhead_bytes=max(grid_read - input_bytes, 0)),
                               TILE_BAND_KIND_HW)

        # Even a 1x1 output tile does not fit the budget. Mark this
        # stage distinctly so the surfaced diagnostic names the 2D
        # tile instead of falling back to the generic 1D minimum-tile
        # message below. The 1x1 tile is what the stage needs.
        if tiled_peak > budget:
            min_2d_tile_infeasible = True
            min_2d_bytes = plan_2d.min_tile_bytes

    warnings: list[str] = []
    if min_2d_tile_infeasible:
        warnings.append(
            f"Stage {stage.stage_id} minimum 2D tile still exceeds "
            f"budget ({budget:,} bytes)"
        )
    elif tiled_peak > budget:
        warnings.append(
            f"Stage {stage.stage_id} tiled peak ({tiled_peak:,} bytes) "
            f"still exceeds budget ({budget:,} bytes)"
        )

    return TilePlan(
        tileable=True,
        axis=tile_axis,
        band_axis=1,
        band_in_output_rows=True,
        tile_height=band,
        num_tiles=num_tiles,
        halo=halo,
        receptive_field=rf_h,
        original_height=output_h,
        tiled_peak_bytes=tiled_peak,
        overhead_bytes=max(stripe_read - input_bytes, 0),
        warnings=warnings,
        min_2d_tile_infeasible=min_2d_tile_infeasible,
        min_tile_bytes=min_2d_bytes,
        band_kind=TILE_BAND_KIND_STRIPE,
    )


def _stage_io_ranks(ag: AnalyzedGraph, stage: Stage) -> set[int]:
    """Return concrete ranks for a stage's external activation tensors."""
    names = [*stage.input_tensors, *stage.output_tensors]
    if not names:
        return set()
    ranks: set[int] = set()
    for name in names:
        info = ag.tensors.get(name)
        if info is None:
            return set()
        ranks.add(len(info.shape))
    return ranks


def _stage_tile_axis(
    ag: AnalyzedGraph, stage: Stage, stage_ops: list[OpNode]
) -> int:
    """Select an audited serialized activation axis for a standalone stage."""
    ranks = _stage_io_ranks(ag, stage)
    if ranks == {4} and all(op.op_type != "Conv1D" for op in stage_ops):
        # A post-spatial binary/Concat with a stage-external operand mis-tiles on
        # the height path exactly as on the 2D path (the skip is loaded at the
        # spatial op's input rows, not its output rows). Fail closed so the stage
        # runs untiled via exec_stage_normal, matching _stage_2d_eligible.
        if _has_post_spatial_binary(stage_ops):
            return TILE_AXIS_NONE
        # The runtime's stripe holds one window or resize per standalone stage.
        if sum(op_category(op) in (TileCategory.CONV, TileCategory.POOL, TileCategory.UPSAMPLE)
               for op in stage_ops) > 1:
            return TILE_AXIS_NONE
        return TILE_AXIS_HEIGHT_OR_LENGTH
    if ranks == {3} and stage_ops:
        op_types = [op.op_type for op in stage_ops]
        conv_count = op_types.count("Conv1D")
        if (
            all(op_type in _RANK3_AXIS1_OPS for op_type in op_types)
            and conv_count <= 1
            and not (
                conv_count == 1
                and any(
                    op_type in _BINARY_OPS
                    for op_type in op_types
                )
            )
        ):
            return TILE_AXIS_HEIGHT_OR_LENGTH
    return TILE_AXIS_NONE


def _op_supports_axis(op: OpNode, axis: int) -> bool:
    """Fail closed unless an operator implements the selected tile contract."""
    if axis == TILE_AXIS_HEIGHT_OR_LENGTH:
        return op.op_type in _OP_CATEGORY
    if axis == TILE_AXIS_HW:
        # Rank-4 spatial/pointwise/channel-Concat set only; Conv1D is rank-3
        # and has no width axis to tile, even though it shares the CONV
        # category with Conv in _OP_CATEGORY, so it must be excluded here
        # explicitly rather than relying on the membership check alone.
        if op.op_type == "Conv1D":
            return False
        return op.op_type in _OP_CATEGORY
    return False


def _stage_candidates(ag: AnalyzedGraph, stage: Stage, outputs: bool = False) -> list[str]:
    """The stage's external inputs, else the first op's inputs that are tensors;
    with ``outputs``, its external outputs, else the last op's outputs."""
    names = stage.output_tensors if outputs else stage.input_tensors
    if names:
        return list(names)
    op = ag.ops[stage.op_indices[-1 if outputs else 0]]
    return [n for n in (op.outputs if outputs else op.inputs) if n in ag.tensors]


def _find_source_dim_extent(
    ag: AnalyzedGraph, stage: Stage, axis: int, ranks: set[int]
) -> int:
    """A stage's input extent along the stored ``axis`` among tensors of ``ranks``."""
    # A one-row operand is broadcast over every band (a per-channel gate), so
    # it does not say how far the band runs while another input does.
    one_row = False
    for name in _stage_candidates(ag, stage):
        info = ag.tensors.get(name)
        if info and len(info.shape) in ranks:
            extent = int(serialized_shape(info.shape, info.layout)[axis])
            if extent == 1:
                one_row = True
                continue
            return extent
    if one_row:
        return 1

    return 0


def _find_output_dim_extent(
    ag: AnalyzedGraph, stage: Stage, axis: int, ranks: set[int]
) -> int:
    """A stage's OUTPUT extent along the stored ``axis`` among tensors of ``ranks``,
    so ConvTranspose tiling grids over the expanded output extent rather than
    the pre-upsample input."""
    for name in _stage_candidates(ag, stage, outputs=True):
        info = ag.tensors.get(name)
        if info and len(info.shape) in ranks:
            return int(serialized_shape(info.shape, info.layout)[axis])

    return 0


def _band_output_extent(ag: AnalyzedGraph, stage: Stage, stage_ops: list[OpNode]) -> int:
    """The height or length of the tensor whose rows a stripe's output bands
    cover: the output of its spatial op, else its first output. A stage output
    produced ahead of the spatial op has the input's rows."""
    spatial = next((op for op in stage_ops
                    if op_category(op) in (TileCategory.CONV, TileCategory.POOL)), None)
    if spatial is None:
        return _find_output_dim_extent(ag, stage, axis=1, ranks={3, 4})
    shape = ag.tensors[spatial.outputs[0]].shape
    return int(shape[2]) if len(shape) in (3, 4) else 0


def _external_outputs_keep_their_rows(
    stage: Stage, stage_ops: list[OpNode]
) -> bool:
    """Whether every tensor leaving the stage has all of its rows written.

    A tiled stage writes each of its outputs at the row range of the op that
    produced it. For an output produced ahead of a spatial op that range is the
    spatial op's INPUT range, and the tiles cover the whole tensor only while
    the ops after it map rows one to one. A stride above one drops the trailing
    rows no output row reads, which would leave them unwritten in slow memory.
    """
    external = set(stage.output_tensors)
    seen_external = False
    for op in stage_ops:
        if seen_external:
            cat = op_category(op)
            if cat in (TileCategory.CONV, TileCategory.POOL) and _window(op, 0)[1] != 1:
                return False
        if any(name in external for name in op.outputs):
            seen_external = True
    return True


def _maps_one_to_one(op: OpNode, axis: int, weight_shapes) -> bool:
    """A convolution or pool whose output index i along ``axis`` (0 the height
    or length, 1 the width) reads input index i only."""
    pads = op.attrs.get("pads") or []
    # ONNX lists every axis's leading pad, then every axis's trailing pad.
    half = len(pads) // 2
    begin, end = (int(pads[axis]), int(pads[half + axis])) if len(pads) > half + axis else (0, 0)
    return _window(op, axis, weight_shapes) == (1, 1) and begin == 0 and end == 0


def _keeps_the_band(ag: AnalyzedGraph, op: OpNode, weight_shapes, columns: bool) -> bool:
    """Whether a convolution or pool leaves the band where it is.

    Its output rows are its input rows, and its output is as wide as its
    input. With ``columns``, as for an HW tile, which holds a column halo,
    every output column also reads only its own input column.
    """
    if not _maps_one_to_one(op, 0, weight_shapes):
        return False
    if columns:
        return _maps_one_to_one(op, 1, weight_shapes)
    source, result = ag.tensors[op.inputs[0]].shape, ag.tensors[op.outputs[0]].shape
    return len(source) != 4 or len(result) != 4 or int(source[3]) == int(result[3])


def _band_extents(info) -> tuple[int, ...]:
    """The extents a banded executor hands an op: the rank, the stored rows
    and, at rank 4, the stored width."""
    stored = serialized_shape(info.shape, info.layout)
    return (len(stored), *stored[1:3 if len(stored) == 4 else 2])


def _one_row_operand(info) -> bool:
    """A rank-4 tensor one stored row high, which the height stripe loads whole."""
    stored = serialized_shape(info.shape, info.layout)
    return len(stored) == 4 and stored[1] == 1


def _ops_read_the_running_band(
    ag: AnalyzedGraph, stage: Stage, carries_operands: bool = True, columns: bool = False
) -> bool:
    """Whether every op of a stage reads the band its executor holds.

    The chain executor, the height stripe and the HW tile run a stage as one
    band. The band starts at the stage input, and each resample, each
    ConvTranspose, and each convolution or pool that does not keep the band
    (see _keeps_the_band), moves it to that op's output. Every op is handed
    the current band's height and width. An op that reads a tensor from an
    earlier point of the band, such as a branch off the input of a strided
    convolution, would be handed rows or columns of the wrong extent and
    position. With ``carries_operands``, as in the chain executor, a
    two-operand binary op is the exception: the executor offsets a carried
    operand to the band's rows. The height stripe and the HW tile offset none.
    ``columns`` states that the band is an HW tile, which also writes every
    stage output at the output tile, so each has to be on the final band.

    The executor sizes each op by the band's extents (_band_extents), which
    the band input sets and each move takes from the moving op's output, so a
    tensor is on the band only with those extents and every op output has
    them. The band input is the first stage input, for the height stripe the
    first that is not one row high. The stripe loads a one-row operand whole,
    so a binary op there may read one before the first move. No executor
    offsets a constant operand (_reads_constants_whole).
    """
    weight_shapes = _ag_weight_shapes(ag)
    stripe = not carries_operands and not columns
    inputs = [ag.tensors[name] for name in stage.input_tensors
              if name in ag.tensors and not ag.tensors[name].is_constant]
    if not inputs:
        return False
    extents = _band_extents(next((info for info in inputs
                                  if not (stripe and _one_row_operand(info))), inputs[0]))
    level = dict.fromkeys(stage.input_tensors, 0)
    current = 0
    for op_i in stage.op_indices:
        op = ag.ops[op_i]
        dynamic = [name for name in op.inputs
                   if name in ag.tensors and not ag.tensors[name].is_constant]
        binary = op.op_type in _BINARY_OPS and len(dynamic) >= 2
        on_band = [name for name in dynamic if level.get(name) == current and (
            _band_extents(ag.tensors[name]) == extents
            or (stripe and binary and _one_row_operand(ag.tensors[name])))]
        if carries_operands and binary and len(dynamic) == 2:
            if not on_band:
                return False
        elif len(on_band) != len(dynamic):
            return False
        outputs = [ag.tensors[name] for name in op.outputs
                   if name in ag.tensors and not ag.tensors[name].is_constant]
        if outputs and not _reads_constants_whole(ag, op, 2 if columns else 1):
            return False
        category = op_category(op)
        if category is TileCategory.UPSAMPLE or op.op_type == "ConvTranspose" or (
                category in (TileCategory.CONV, TileCategory.POOL)
                and not _keeps_the_band(ag, op, weight_shapes, columns)):
            current += 1
            if outputs:
                extents = _band_extents(outputs[0])
        if any(_band_extents(info) != extents for info in outputs):
            return False
        for name in op.outputs:
            level[name] = current
    return not columns or all(level.get(name) == current for name in stage.output_tensors)


def _is_stage_tileable(ag: AnalyzedGraph, stage: Stage) -> bool:
    """Check if a stage may be part of a streamable chain: all ops implement the schema-v4 height-stripe contract and
    all stage I/O is 4D.

    The runtime composes Conv, DepthwiseConv, MaxPool, and AveragePool geometry
    while pointwise operators preserve the current stripe height.

    The stripe is a spatial height, so every stage tensor has to be one the
    runtime stores channels-last. A rank-4 tensor that states its own axis
    order is a batch of matrices and has no height to stripe: banding its rows
    is a different contract, and running it through the chain executor reads
    the head axis as an image.
    """
    for op_i in stage.op_indices:
        cat = op_category(ag.ops[op_i])
        # A resample stays out of a chain: the chain executor composes one
        # receptive field across its members and has no fractional stride.
        if cat in (TileCategory.UNTILEABLE, TileCategory.UPSAMPLE):
            return False
        if _has_unequal_binary_operands(ag, ag.ops[op_i]):
            return False
    for name in (*stage.input_tensors, *stage.output_tensors):
        info = ag.tensors.get(name)
        if not info or len(info.shape) != 4:
            return False
        if info.layout is not Layout.SPATIAL:
            return False
    if not _ops_read_the_running_band(ag, stage):
        return False
    return _external_outputs_keep_their_rows(
        stage, [ag.ops[i] for i in stage.op_indices]
    )


def _get_stage_spatial_params(
    ag: AnalyzedGraph, stage: Stage, weight_shapes: dict[str, tuple[int, ...]]
) -> tuple[int, int]:
    """(effective kernel height, stride) of a stage's spatial ops composed.

    The runtime executor composes receptive fields from Conv, DepthwiseConv,
    MaxPool, and AveragePool ops in a stage when validating chain tile heights,
    so the compiler must match by composing here too. A pointwise-only stage
    is (1, 1).
    """
    return _compose_windows([ag.ops[i] for i in stage.op_indices], 0, weight_shapes)


def _back_propagate_tile_heights(
    chain_params: list[tuple[int, int]],
    last_out_h: int,
) -> list[tuple[int, int]]:
    """Back-propagate tile heights through a chain.

    Given the output tile height of the last stage, compute (in_h, out_h) for
    each stage from last to first.

    Args:
        chain_params: [(effective kernel height, stride)] per stage.
        last_out_h: output tile height for the last stage.

    Returns:
        [(in_h, out_h)] per stage, indexed from first to last.
    """
    heights: list[tuple[int, int]] = []
    out_h = last_out_h

    for eff_kh, sh in reversed(chain_params):
        in_h = out_h * sh + max(eff_kh - sh, 0)
        heights.append((in_h, out_h))
        out_h = in_h  # this stage's input = previous stage's output

    heights.reverse()
    return heights


def _op_band_rows(op: OpNode, rows: int, weight_shapes) -> int:
    """Rows an operator writes from `rows` input rows of a height band."""
    if op_category(op) not in (TileCategory.CONV, TileCategory.POOL):
        return rows
    ekh, stride = _window(op, 0, weight_shapes)
    return max((rows - ekh) // stride + 1, 1)


def _op_input_rows(op: OpNode, rows: int, weight_shapes) -> int:
    """Input rows an operator reads to write `rows` rows of a height band."""
    if op_category(op) not in (TileCategory.CONV, TileCategory.POOL):
        return rows
    ekh, stride = _window(op, 0, weight_shapes)
    return (rows - 1) * stride + ekh


def _op_input_span(
    op: OpNode, start: int, stop: int, extent: int, weight_shapes, axis: int = 0
) -> tuple[int, int]:
    """The rows (``axis`` 0) or columns (1) of an input `extent` long an operator reads for its
    output positions [start, stop)."""
    if op_category(op) not in (TileCategory.CONV, TileCategory.POOL):
        return start, stop
    eff, stride = _window(op, axis, weight_shapes)
    pads = op.attrs.get("pads") or ()
    before = int(pads[axis]) if len(pads) > axis else 0
    return max(start * stride - before, 0), min((stop - 1) * stride - before + eff, extent)


def _tile_spans(
    stage_ops: list[OpNode], out_extent: int, tile: int, in_extent: int, weight_shapes, axis: int = 0
) -> list[tuple[int, int]]:
    """The input span each tile of `tile` output positions reads along one axis, clamped to the
    input as the runtime's tile loops clamp it."""
    spans = []
    for start in range(0, out_extent, tile):
        low, high = start, min(start + tile, out_extent)
        for op in reversed(stage_ops):
            low, high = _op_input_span(op, low, high, in_extent, weight_shapes, axis)
        spans.append((low, high))
    return spans


def _band_rows_bytes(info, rows: int) -> int:
    """Bytes of `rows` rows of a tensor along serialized axis 1, the axis a band cuts."""
    if len(info.shape) not in (3, 4):
        return info.size_bytes
    axis_map = serialized_axis_map(len(info.shape), info.layout)
    height = int(info.shape[axis_map.index(1)])
    if height <= 0:
        return info.size_bytes
    return -(-info.size_bytes * min(rows, height) // height)


def _stage_band_bytes(ag: AnalyzedGraph, stage: Stage, in_rows: int, weight_shapes) -> int:
    """Fast memory one band of a height-striped stage takes, as the runtime
    allocates it: every stage input and every op output its own aligned band,
    op heights carried forward through the spatial ops."""
    total = 0
    for name in stage.input_tensors:
        info = ag.tensors.get(name)
        if info is not None and not info.is_constant:
            total += align_up(_band_rows_bytes(info, in_rows))
    rows = in_rows
    for op_i in stage.op_indices:
        op = ag.ops[op_i]
        rows = _op_band_rows(op, rows, weight_shapes)
        for name in op.outputs:
            info = ag.tensors.get(name)
            if info is not None:
                total += align_up(_band_rows_bytes(info, rows))
    return total


def _stripe_bytes_read(ag: AnalyzedGraph, stage: Stage, spans: list[tuple[int, int]]) -> int:
    """Bytes a height stripe loads from its stage inputs, each input over the rows of every span."""
    infos = [info for info in map(ag.tensors.get, stage.input_tensors)
             if info is not None and not info.is_constant]
    return sum(_band_rows_bytes(info, high - low) for low, high in spans for info in infos)


def _forward_2d_bytes_read(
    ag: AnalyzedGraph, stage: Stage, stage_ops: list[OpNode], plan: TilePlan, weight_shapes
) -> int:
    """Bytes a 2D tile grid loads from its stage inputs, each input over the rectangle every
    tile reads."""
    in_infos = _stage_rank4_input_infos(ag, stage)
    in_h, in_w = int(in_infos[0].shape[2]), int(in_infos[0].shape[3])
    out_h = _find_output_dim_extent(ag, stage, axis=1, ranks={3, 4})
    out_w = _find_output_dim_extent(ag, stage, axis=2, ranks={4})
    rows = sum(high - low for low, high in _tile_spans(
        stage_ops, out_h, plan.tile_height, in_h, weight_shapes))
    columns = sum(high - low for low, high in _tile_spans(
        stage_ops, out_w, plan.tile_width, in_w, weight_shapes, axis=1))
    return rows * columns * sum(info.size_bytes // (in_h * in_w) for info in in_infos)


def _chain_buffers(
    ag: AnalyzedGraph,
    chain_stages: list[Stage],
    heights: list[tuple[int, int]],
    weight_shapes: dict[str, tuple[int, ...]],
) -> list[tuple[int, int]]:
    """(bytes of a row, rows) of every buffer one tile of a chain holds.

    With bump allocation (no mid-chain reset), all buffers accumulate:
      - First stage's input tile (loaded from slow)
      - All op output tiles across all stages, but one for a LeakyRelu and
        the operator before it where nothing else reads what lies between

    Within each stage, forward-computes the intermediate height through
    spatial ops to match the runtime executor's memory calculation.
    """
    buffers: list[tuple[int, int]] = []

    def hold(name: str, rows: int) -> None:
        info = ag.tensors.get(name)
        if info and len(info.shape) == 4:
            N, C, H, W = info.shape  # NCHW in Python IR
            buffers.append((N * W * C * info.elem_size, rows))

    for name in chain_stages[0].input_tensors:
        hold(name, heights[0][0])
    before = None
    for stage, (rows, _) in zip(chain_stages, heights):
        for op_i in stage.op_indices:
            op = ag.ops[op_i]
            rows = _op_band_rows(op, rows, weight_shapes)
            if not _runs_in_place(ag, chain_stages, before, op):
                for name in op.outputs:
                    hold(name, rows)
            before = op
    return buffers


def _runs_in_place(ag: AnalyzedGraph, chain_stages: list[Stage], before: OpNode | None, op: OpNode) -> bool:
    """Whether a chain computes the operator over the output of the one before.
    Mirrors chain_in_place in the runtime."""
    if op.op_type != "LeakyRelu" or before is None or before.outputs != op.inputs[:1]:
        return False
    name = op.inputs[0]
    readers = sum(name in ag.ops[i].inputs for stage in chain_stages for i in stage.op_indices)
    return (readers == 1 and name not in chain_stages[-1].output_tensors
            and ag.tensors[name].size_bytes == ag.tensors[op.outputs[0]].size_bytes)


def _chain_fast_bytes(
    ag: AnalyzedGraph,
    chain_stages: list[Stage],
    heights: list[tuple[int, int]],
    weight_shapes: dict[str, tuple[int, ...]],
) -> int:
    """Fast memory one tile of a chain needs, each buffer aligned as the
    runtime's bump allocator aligns it."""
    return sum(align_up(row_bytes * rows)
               for row_bytes, rows in _chain_buffers(ag, chain_stages, heights, weight_shapes))


class ChainTiles:
    """The fast memory of a chain at any tile height.

    Back-propagation makes every buffer's rows a linear function of the last
    stage's output rows, so two heights state them all.
    """

    def __init__(self, ag: AnalyzedGraph, chain_stages: list[Stage]):
        weight_shapes = _ag_weight_shapes(ag)
        params = [_get_stage_spatial_params(ag, stage, weight_shapes) for stage in chain_stages]
        one, two = (np.array(_chain_buffers(
            ag, chain_stages, _back_propagate_tile_heights(params, rows), weight_shapes)) for rows in (1, 2))
        self._first, self._more = one[:, 0] * one[:, 1], one[:, 0] * (two - one)[:, 1]
        # Chain members hold rank-4 NCHW tensors only (_is_stage_tileable). The tiles cover the last
        # operator's rows: a stage output written ahead of a spatial operator can have more.
        last_op = ag.ops[chain_stages[-1].op_indices[-1]]
        self.output_height = int(ag.tensors[last_op.outputs[0]].shape[2])

    @cached_property
    def _bytes(self) -> list[int]:
        """The fast memory of a tile by its output rows, from one."""
        more = np.arange(self.output_height)[:, None] * self._more
        return align_up(self._first + more).sum(axis=1).tolist()

    def fast_bytes(self, rows: int) -> int:
        """The fast memory a tile of `rows` output rows needs."""
        return self._bytes[rows - 1]

    def largest(self, budget: int) -> int:
        """The most output rows a tile fits in `budget` bytes; 0 when one row does not fit."""
        return bisect_right(self._bytes, budget)
