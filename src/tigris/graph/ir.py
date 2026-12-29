"""Core dataclasses for the tigris graph IR."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from tigris import SCHEMA_VERSION, TILE_AXIS_NONE

DTYPE_BYTES: dict[int, int] = {
    1: 4,   # FLOAT
    2: 1,   # UINT8
    3: 1,   # INT8
    5: 2,   # INT16
    6: 4,   # INT32
    7: 8,   # INT64
    9: 1,   # BOOL
    10: 2,  # FLOAT16
    11: 8,  # DOUBLE
    12: 4,  # UINT32
    13: 8,  # UINT64
    16: 2,  # BFLOAT16
}

def _elem_size(dtype: int) -> int:
    return DTYPE_BYTES.get(dtype, 4)


@dataclass
class QuantParam:
    """Per-tensor or per-channel quantization parameters."""

    scale: np.ndarray       # float32, shape [1] or [num_channels]
    zero_point: np.ndarray  # int8 or int32, shape [1] or [num_channels]
    axis: int = -1          # channel axis for per-channel (-1 = per-tensor)

    def same_scale_and_zero_point(self, other: "QuantParam") -> bool:
        """Whether both state equal scales and equal zero points; the axis is not compared."""
        return (np.array_equal(np.asarray(self.scale), np.asarray(other.scale))
                and np.array_equal(np.asarray(self.zero_point), np.asarray(other.zero_point)))


class Layout(Enum):
    """How a tensor's IR axes map onto the order the runtime stores them.

    The IR states shapes the way ONNX does. The runtime stores activations
    channels-last, so the two disagree at rank 3 and rank 4 and the emitter has
    to permute. Which permutation is right is a property of the tensor, not of
    its rank: a convolution activation is spatial and must be permuted, while a
    matrix operand already lists its axes in storage order and must not be.
    Recording it per tensor is what lets both live in one graph.
    """

    SPATIAL = "spatial"
    """Rank 4 is NCHW stored NHWC, rank 3 is NCL stored NLC."""

    LINEAR = "linear"
    """Axes are already in storage order; the emitter permutes nothing."""


def serialized_axis_map(rank: int, layout: Layout = Layout.SPATIAL) -> list[int]:
    """Map an ONNX axis to the axis the runtime stores it at."""
    if layout is Layout.LINEAR:
        return list(range(rank))
    if rank == 4:
        return [0, 3, 1, 2]  # NCHW -> NHWC
    if rank == 3:
        return [0, 2, 1]     # NCL -> NLC
    return list(range(rank))


def serialized_shape(
    shape: Sequence[int], layout: Layout = Layout.SPATIAL
) -> tuple[int, ...]:
    """The extents in the order the runtime stores them."""
    axes = serialized_axis_map(len(shape), layout)
    stored = [0] * len(shape)
    for raw_axis, serialized_axis in enumerate(axes):
        stored[serialized_axis] = int(shape[raw_axis])
    return tuple(stored)


def serialized_transpose_perm(
    raw_perm: Sequence[int], input_layout: Layout, output_layout: Layout
) -> tuple[int, ...]:
    """The permutation a Transpose performs on stored axes.

    The operator names ONNX axes on both sides while the runtime holds stored
    ones, so the emitted permutation is the ONNX one conjugated by each side's
    axis map. Both the emitter and the tile solver read it from here: a
    permutation the compiler judges tileable and then emits differently is
    exactly the kind of drift the four-place tiling contract keeps producing.
    """
    rank = len(raw_perm)
    input_axes = serialized_axis_map(rank, input_layout)
    output_axes = serialized_axis_map(rank, output_layout)
    output_raw_by_serialized = [0] * rank
    for raw_axis, serialized_axis in enumerate(output_axes):
        output_raw_by_serialized[serialized_axis] = raw_axis
    return tuple(
        input_axes[int(raw_perm[output_raw_by_serialized[serialized_axis]])]
        for serialized_axis in range(rank)
    )


@dataclass
class TensorInfo:
    """Static metadata for a single tensor in the graph."""

    name: str
    shape: tuple[int, ...]
    dtype: int  # ONNX TensorProto.DataType enum value
    is_constant: bool = False  # weights / initializers
    quant: QuantParam | None = None
    layout: Layout = Layout.SPATIAL

    @property
    def elem_size(self) -> int:
        return _elem_size(self.dtype)

    @property
    def num_elements(self) -> int:
        if not self.shape:
            return 1
        return int(math.prod(self.shape))

    @property
    def size_bytes(self) -> int:
        return self.num_elements * self.elem_size


@dataclass
class TensorLifetime:
    """Activation lifetime: when it is produced and when it is last consumed."""

    tensor_name: str
    birth_step: int   # step index of producing op (-1 for model inputs)
    death_step: int   # step index of last consuming op (len(ops) for model outputs)
    size_bytes: int


@dataclass
class OpNode:
    """A single operator in the execution graph."""

    name: str
    op_type: str
    inputs: list[str]   # tensor names
    outputs: list[str]  # tensor names
    attrs: dict[str, Any] = field(default_factory=dict)
    step: int = -1      # assigned after topological sort
    stage: int = -1     # assigned after partitioning


@dataclass
class TilePlan:
    """Tiling analysis result for a single stage."""

    tileable: bool
    axis: int = TILE_AXIS_NONE
    tile_height: int = 0
    tile_width: int = 0
    num_tiles: int = 0
    halo: int = 0
    receptive_field: int = 1
    original_height: int = 0
    tiled_peak_bytes: int = 0
    overhead_bytes: int = 0         # input bytes the tiles read more than once
    # (name, op_type) of each operator that keeps the stage from tiling.
    untileable_ops: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # Which of the two swapped axes a layout conversion's band runs along.
    # The solver states it; the extents cannot tell the two axes apart when
    # they are equal.
    band_on_columns: bool = False
    # The band, its count and its extent are in output rows (height stripes and Resize).
    band_in_output_rows: bool = False
    input_channel_group: int = 0
    input_spatial_interval: int = 0
    # Serialized axis the bands run along: on the input they cut, or the first output for output rows.
    band_axis: int = 0
    # How the runtime bands the stage (TILE_BAND_KIND_*), and a leading band's mode (TILE_BAND_MODE_*).
    band_kind: int = 0
    band_mode: int = 0
    # Set when a stage was eligible for 2D (HW) tiling and solve_2d_tile
    # attempted the search but even a 1x1 core tile did not fit the budget.
    # Distinguishes this case from the generic 1D minimum-tile shortfall so
    # the compiler can surface a diagnostic naming the 2D tile explicitly.
    min_2d_tile_infeasible: bool = False
    # When tileable is False only because even the smallest tile exceeds the
    # budget, that smallest tile's working set; 0 otherwise.
    min_tile_bytes: int = 0


@dataclass
class UnchainedRun:
    """Stages that would run as a chain, but where no two neighbors fit the
    fast budget as one: the tensors between them pass through slow memory."""

    stages: list[int]
    # The bytes of the tensors the stages before the last write for the next.
    slow_bytes: int
    # The fast memory the smallest chain of two neighbors needs, at one row a tile.
    smallest_chain_bytes: int


@dataclass
class Stage:
    """A partition of the graph that fits within the SRAM budget."""

    stage_id: int
    op_indices: list[int]              # step indices of ops in this stage
    input_tensors: list[str] = field(default_factory=list)   # must be loaded from slow mem
    output_tensors: list[str] = field(default_factory=list)  # must be spilled after stage
    peak_bytes: int = 0
    warnings: list[str] = field(default_factory=list)
    tile_plan: TilePlan | None = None

    # Chain fields
    chain_id: int = 0xFFFF   # stage index of chain head, or 0xFFFF = standalone
    chain_len: int = 0       # number of stages in chain (0 = not in chain)
    chain_tile_h: int = 0    # output tile height for last stage (set on head only)
    line_buffered: bool = False  # chain recomputes (set on head only)


@dataclass(frozen=True)
class MemoryBudget:
    """Deployment memory budget across tiers, in bytes.

    ``fast`` is the activation arena represented in the binary plan (the total
    fast pool minus ``fast_reserve``); the total fast pool the caller supplied
    is ``fast + fast_reserve``. ``slow`` and ``flash`` are 0 when unconstrained.
    ``shared`` is the one RAM that holds both arenas, 0 when each has its own.
    """

    fast: int = 0
    slow: int = 0
    flash: int = 0
    # Bytes deliberately held outside the activation arena by the deployment
    # harness, so ``fast`` is always exactly the arena represented in the
    # binary plan. The compiler currently uses this for compressed-weight
    # blocks; it also makes an explicit target scratch reservation possible
    # without making activation feasibility ambiguous.
    fast_reserve: int = 0
    shared: int = 0


@dataclass
class StatePort:
    input: int
    output: int | None
    initial: np.ndarray


@dataclass
class AnalyzedGraph:
    """Central object enriched by each pipeline stage."""

    # Populated by loader
    model_name: str = ""
    # The ai.onnx opset the model declares. Several operators changed their
    # default behaviour across versions, so a pass that reads an attribute's
    # default has to know which version's default applies.
    opset: int = 0
    ops: list[OpNode] = field(default_factory=list)
    tensors: dict[str, TensorInfo] = field(default_factory=dict)
    model_inputs: list[str] = field(default_factory=list)
    model_outputs: list[str] = field(default_factory=list)

    # Populated by loader - the dtype the model file declares for each input
    # and output, positionally. Normalization folds the quantization at the
    # boundary into the tensor, so the tensor's own dtype stops being what the
    # caller hands over; these keep the declared contract recoverable.
    model_input_dtypes: list[int] = field(default_factory=list)
    model_output_dtypes: list[int] = field(default_factory=list)

    # Populated by loader - True when the model file states tensors of rank 3
    # and 4 channels-last, as TFLite does, and the graph carries them
    # channels-first. Every such input and output is then held channels-last,
    # a terminal Transpose included, and reports give shapes in the file's
    # order. A plain ONNX model keeps a terminal Transpose in ONNX order.
    channels_last_source: bool = False
    # Populated by loader - True when float32 quantizes to int8 with ties to
    # even, as ONNX QuantizeLinear does; False for a TFLite model, whose
    # QUANTIZE rounds ties away from zero. The plan's header flags record it.
    quantize_ties_even: bool = True
    # True when float32 is scaled by the float32 reciprocal of the scale before
    # rounding, as PyTorch's quantize_per_tensor does; False when it is divided
    # by the scale. The plan's header flags record it.
    quantize_reciprocal: bool = False
    # True when a stage may write its output over inputs nothing reads again,
    # model inputs included. The plan's header flags record it.
    overwrite_inputs: bool = False
    # True when the application supplies the one model input row by row while
    # the first stage or chain reads it, so it takes no slow memory. The plan's
    # header flags record it.
    stream_input: bool = False
    # Variables kept across invocations: each a model input holding the value
    # from the last invocation and, when this one assigns it, a model output,
    # by position in model_inputs and model_outputs, with its initial value.
    state_ports: list["StatePort"] = field(default_factory=list)
    # Graphs a control-flow operator runs, referenced by index from its attributes.
    subgraphs: list["AnalyzedGraph"] = field(default_factory=list)

    # Populated by loader - raw weight arrays keyed by initializer name
    weight_data: dict[str, np.ndarray] = field(default_factory=dict)

    # Populated by loader - one line per input dimension that had no concrete
    # extent in the model file and was given one, so the caller can report
    # which shape the plan was actually built for.
    shape_bindings: list[str] = field(default_factory=list)

    # Populated by lifetime analysis
    lifetimes: dict[str, TensorLifetime] = field(default_factory=dict)

    # Populated by memory analysis
    peak_memory_bytes: int = 0

    # Populated by partitioner
    stages: list[Stage] = field(default_factory=list)
    unchained: list[UnchainedRun] = field(default_factory=list)

    # Populated by partitioner / CLI. Single source of truth for all tiers.
    budget: MemoryBudget = field(default_factory=MemoryBudget)

    # Quantization
    is_quantized: bool = False

    # Plan schema the graph runs under: the compiler's, or the file's for a graph read from a plan.
    schema_version: int = SCHEMA_VERSION

    @property
    def mem_budget(self) -> int:
        """Activation arena (fast tier). Compatibility accessor over ``budget``."""
        return self.budget.fast

    @property
    def fast_memory_reserve_bytes(self) -> int:
        """Bytes held outside the activation arena. Compat accessor over ``budget``."""
        return self.budget.fast_reserve


def weight_output_axis(op: "OpNode", weight_ndim: int) -> int:
    """The weight axis of a convolution or matrix product that runs along its
    output channels."""
    if op.op_type == "ConvTranspose":
        return 1
    if op.op_type in {"Conv", "DepthwiseConv", "Conv1D"}:
        return 0
    return 0 if op.attrs.get("transB", 0) else weight_ndim - 1


def state_tensor_names(ag: "AnalyzedGraph") -> set[str]:
    """The model inputs and outputs that carry variables, not the interface."""
    names = set()
    for port in ag.state_ports:
        names.add(ag.model_inputs[port.input])
        if port.output is not None:
            names.add(ag.model_outputs[port.output])
    return names
