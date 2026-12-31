"""TFLite models rewritten so that TFLite Micro runs them in a smaller arena.

A run of int8 operators that ends at or after a strided or pooling operator is
computed in row bands. Per band, SLICE takes the input rows the band reads,
halo included; PAD (or PADV2 with -128 in front of a max pool) adds the
padding rows the original operator applied at that band's edge and its column
padding; copies of the operators run with VALID padding; CONCATENATION joins
the band outputs into the original output tensor. An explicit PAD that equals
the SAME padding of the convolution reading it is folded into that
convolution. Every candidate is scored by the arena head TFLite Micro plans
for it, tensors and kernel scratch buffers, plus the bytes its persistent
allocations grow by on the target. The best one that lowers that total is
searched again, a band's own operators included, until no candidate does.
"""

import functools
import io
import itertools
import math
import zipfile
import zlib
from dataclasses import dataclass, field, replace

import numpy as np

from tigris.frontends import tflite_writer as tw
from tigris.frontends.tflite import _check_indices, window
from tigris.frontends.tflite_schema import BUILTIN_OPERATORS, SAME, TENSOR_TYPES, VALID
from tigris.frontends.tflm import (
    TFLM_KERNELS,
    TFLM_TARGETS,
    TflmTarget,
    tflm_arena,
    tflm_bound,
    tflm_head,
    tflm_lifetimes,
    tflm_persistent,
    tflm_place,
    tflm_placements,
    tflm_planning,
    tflm_preparing,
    tflm_scratch_requests,
    tflm_temps,
    tflm_tensor_bytes,
    tflm_written_shape,
)

# CONCATENATION takes at most this many inputs in TFLite Micro.
MAX_BANDS = 10
# Longest run of operators tried as one region.
MAX_REGION = 12
# The reason when the arena figures decided against every rewrite.
NO_SMALLER = "no smaller arena found"
# The TFLM_TARGETS entry export plans for unless told otherwise.
DEFAULT_TARGET = "arm-none-eabi"
# The tflite-micro package's interpreter: a 64-bit build with compression whose
# allocator records its allocations.
HOST_TARGET = TFLM_TARGETS["lp64"]

_INT8, _INT32 = TENSOR_TYPES.index("INT8"), TENSOR_TYPES.index("INT32")
_CODES = {name: code for code, name in enumerate(BUILTIN_OPERATORS)}
# BuiltinOptions union types of the operators the rewrite adds.
_OPTION_TYPES = {"CONCATENATION": 10, "PAD": 22, "PADV2": 43, "SLICE": 48}
_CONVS = ("CONV_2D", "DEPTHWISE_CONV_2D")
_POOLS = ("MAX_POOL_2D", "AVERAGE_POOL_2D")
_PADS = ("PAD", "PADV2")
_UNARY = ("RELU", "RELU6", "LOGISTIC", "TANH", "HARD_SWISH", "LEAKY_RELU", "QUANTIZE", "ABS")
_BINARY = ("ADD", "SUB", "MUL", "MAXIMUM", "MINIMUM")
# Kernels whose scratch tflm_arena does not place; int4 weights fail earlier as an unknown type.
_UNMODELED_SCRATCH = ("CUSTOM", "MIRROR_PAD", "UNIDIRECTIONAL_SEQUENCE_LSTM", "SVDF",
                       "TRANSPOSE_CONV", "ADD_N")
# TensorType names past the schema module's, by code.
_HOST_TYPES = {19: "INT2", 20: "UINT4", 21: "FLOAT8_E4M3FN", 22: "FLOAT8_E5M2"}
# Subgraph index fields of the operators TFLite Micro plans other subgraphs through.
_HOST_CALLS = {"IF": 2, "WHILE": 2, "CALL_ONCE": 1}
# Metadata that holds no tensor index, so it stays valid when tensors are renumbered;
# TFLITE_METADATA describes the model's inputs and outputs by their position.
_METADATA = (b"min_runtime_version", b"CONVERSION_METADATA", b"keep_stablehlo_constant",
             b"TFLITE_METADATA")
# Follows the original text in the description of a rewritten model.
DESCRIPTION = b"Rewritten by TiGrIS to run in less RAM (https://tigris-ml.dev)"

def input_rows(out_start: int, out_end: int, stride: int, kernel: int, pad_top: int,
               in_rows: int) -> tuple[int, int, int, int]:
    """The input rows [start, end) a spatial operator reads to produce output
    rows [out_start, out_end), and the padding rows it adds above and below
    them: `kernel` is the effective kernel height, dilation included, and
    `pad_top` the operator's padding above the whole input. This is the
    runtime's tile mapping, clamped to the input."""
    start = out_start * stride - pad_top
    end = (out_end - 1) * stride - pad_top + kernel
    return max(start, 0), min(end, in_rows), max(-start, 0), max(end - in_rows, 0)


@dataclass
class Region:
    """Operators `first` to `last` of the input computed in `bands` row bands;
    `inside` is the earlier region they are one band of, by its position."""
    first: int
    last: int
    bands: int
    inside: int | None = None


@dataclass
class Export:
    """What export found for a model. `data` is the rewritten model, None when
    no rewrite lowers TFLite Micro's total and `reason` says why.
    `arena_before` is None when the model was declined before its head was planned."""
    arena_before: int | None
    arena_after: int | None = None
    persistent_growth: int = 0
    data: bytes | None = None
    reason: str | None = None
    regions: list[Region] = field(default_factory=list)
    folded: int = 0
    operators_before: int = 0
    operators_after: int = 0
    macs: int = 0
    extra_macs: int = 0
    target: str = DEFAULT_TARGET

    @property
    def change(self) -> int:
        """Change of TFLite Micro's total arena in bytes."""
        if self.data is None:
            return 0
        return self.arena_after - self.arena_before + self.persistent_growth


@dataclass
class _Geometry:
    stride: int
    kernel: int
    top: int
    bottom: int
    left: int
    right: int


@dataclass
class _Node:
    """An operator a region may hold: its activation inputs by position, its
    output, the row geometry of a spatial operator and its MACs."""
    kind: str
    inputs: list
    output: int
    geometry: _Geometry | None = None
    macs: int = 0
    downsamples: bool = False


def _kind(model: tw.Model, op: tw.Operator) -> str:
    return _code_kind(model, op.opcode)


def _code_kind(model: tw.Model, index: int) -> str:
    code = model.operator_codes[index]
    if code.custom_code is not None:
        return "CUSTOM"
    builtin = max(code.builtin_code, code.deprecated_builtin_code)
    return BUILTIN_OPERATORS[builtin] if 0 <= builtin < len(BUILTIN_OPERATORS) else "UNKNOWN"


def _option(op: tw.Operator, slot: int, fmt: str, default):
    options = op.options
    if options is None:
        return default
    if slot in options.fields:
        return options.fields[slot][1]
    return options.source.scalar(slot, fmt, default) if options.source is not None else default


def _data(model: tw.Model, tensor: tw.Tensor) -> bytes | None:
    return model.buffers[tensor.buffer] if tensor.buffer < len(model.buffers) else None


def _is_constant(model: tw.Model, tensor: tw.Tensor) -> bool:
    return bool(_data(model, tensor))


def _values(model: tw.Model, tensor: tw.Tensor) -> np.ndarray | None:
    dtype = {_INT32: "<i4", TENSOR_TYPES.index("INT64"): "<i8"}.get(tensor.type)
    data = _data(model, tensor)
    if dtype is None or not data:
        return None
    return np.frombuffer(data, dtype).reshape(tensor.shape)


def _same_quantization(a: tw.Tensor, b: tw.Tensor) -> bool:
    qa, qb = a.quantization, b.quantization
    return (qa is not None and qb is not None and qa.scale == qb.scale
            and qa.zero_point == qb.zero_point)


def _band_tensor(tensor: tw.Tensor) -> bool:
    shape = tensor.shape or []
    return (len(shape) == 4 and shape[0] == 1 and tensor.type == _INT8
            and not tensor.is_variable and tensor.quantization is not None
            and len(tensor.quantization.scale or ()) == 1)


def _conv_geometry(model: tw.Model, sg: tw.Subgraph, op: tw.Operator, kind: str):
    x, y = sg.tensors[op.inputs[0]], sg.tensors[op.outputs[0]]
    weights = None
    if kind in _CONVS:
        w = sg.tensors[op.inputs[1]]
        if not _is_constant(model, w) or len(w.shape or []) != 4:
            return None
        weights = w.shape
    win = window(kind, functools.partial(_option, op), weights)
    if win.padding not in (SAME, VALID) or min(*win.kernel, *win.strides, *win.dilations) < 1:
        return None
    (h, w_), (oh, ow) = x.shape[1:3], y.shape[1:3]
    if win.padding == VALID and (h < win.spans[0] or w_ < win.spans[1]):
        return None
    if [oh, ow] != win.outputs((h, w_)):
        return None
    (top, bottom), (left, right) = win.pads((h, w_), (oh, ow))
    return _Geometry(win.strides[0], win.spans[0], top, bottom, left, right)


def _node(model: tw.Model, sg: tw.Subgraph, op: tw.Operator) -> _Node | None:
    """The operator as a region member, or None when a region cannot hold it."""
    kind = _kind(model, op)
    if len(op.outputs) != 1 or op.options2 is not None or op.intermediates:
        return None
    y = sg.tensors[op.outputs[0]]
    if not _band_tensor(y) or y.shape[1] < 2:
        return None
    if kind in _CONVS or kind in _POOLS:
        if not _band_tensor(sg.tensors[op.inputs[0]]):
            return None
        if kind in _CONVS and len(op.inputs) > 2 and op.inputs[2] >= 0 and not _is_constant(
                model, sg.tensors[op.inputs[2]]):
            return None
        geometry = _conv_geometry(model, sg, op, kind)
        if geometry is None:
            return None
        # A padded average pool divides by the taps inside the image, which no PAD reproduces.
        if kind == "AVERAGE_POOL_2D" and any((geometry.top, geometry.bottom, geometry.left,
                                              geometry.right)):
            return None
        return _Node(kind, [(0, op.inputs[0])], op.outputs[0], geometry,
                     _op_macs(sg, op, kind), geometry.stride > 1 or kind in _POOLS)
    if kind in _PADS:
        x = sg.tensors[op.inputs[0]]
        pads = _values(model, sg.tensors[op.inputs[1]])
        if not _band_tensor(x) or pads is None or pads.shape != (4, 2) or pads[0].any() \
                or pads[3].any():
            return None
        if kind == "PADV2" and (len(op.inputs) < 3 or not _is_constant(
                model, sg.tensors[op.inputs[2]])):
            return None
        (top, bottom), (left, right) = (int(v) for v in pads[1]), (int(v) for v in pads[2])
        if min(top, bottom, left, right) < 0:
            return None
        return _Node(kind, [(0, op.inputs[0])], op.outputs[0],
                     _Geometry(1, 1, top, bottom, left, right))
    if kind in _UNARY:
        x = sg.tensors[op.inputs[0]]
        if not _band_tensor(x) or x.shape != y.shape:
            return None
        return _Node(kind, [(0, op.inputs[0])], op.outputs[0])
    if kind in _BINARY:
        inputs = []
        for position, index in enumerate(op.inputs):
            t = sg.tensors[index]
            if _is_constant(model, t):
                # Broadcasting aligns trailing axes, so a constant's row axis is its third last.
                if len(t.shape or []) >= 3 and t.shape[-3] > 1:
                    return None
                continue
            if not _band_tensor(t) or t.shape[1] not in (1, y.shape[1]):
                return None
            inputs.append((position, index))
        return _Node(kind, inputs, op.outputs[0])
    return None


def _op_macs(sg: tw.Subgraph, op: tw.Operator, kind: str) -> int:
    """Multiply-accumulates of a convolution or fully connected operator, else 0."""
    if kind not in (*_CONVS, "FULLY_CONNECTED") or len(op.inputs) < 2:
        return 0
    w, y = sg.tensors[op.inputs[1]], sg.tensors[op.outputs[0]]
    if not w.shape or not y.shape:
        return 0
    per_output = int(np.prod(w.shape[1:])) if kind != "DEPTHWISE_CONV_2D" else \
        w.shape[1] * w.shape[2]
    return int(np.prod(y.shape)) * per_output


def _macs(model: tw.Model, sg: tw.Subgraph) -> int:
    """Multiply-accumulates of the model's convolutions and fully connected operators."""
    return sum(_op_macs(sg, op, _kind(model, op)) for op in sg.operators)


class _Edit:
    """A subgraph being rewritten: the original records are shared and new
    tensors, buffers and operator codes appended."""

    def __init__(self, model: tw.Model, sg: tw.Subgraph):
        self.model, self.sg = model, sg
        self.tensors = list(sg.tensors)
        self.buffers = list(model.buffers)
        self.codes = list(model.operator_codes)
        self.names = {t.name for t in sg.tensors}
        self.constants = {}
        self.added_tensors = 0
        self.empty = next((i for i, data in enumerate(self.buffers) if not data), None)
        if self.empty is None:
            self.buffers.append(None)
            self.empty = len(self.buffers) - 1

    def _name(self, prefix: str) -> bytes:
        k = self.added_tensors
        while (name := f"{prefix}{k}".encode()) in self.names:
            k += 1
        self.names.add(name)
        self.added_tensors = k + 1
        return name

    def activation(self, like: int, rows: int, columns: int | None = None) -> int:
        source = self.tensors[like]
        shape = [1, rows, source.shape[2] if columns is None else columns, source.shape[3]]
        self.tensors.append(tw.Tensor(shape, source.type, self.empty, self._name("t"),
                                      source.quantization, has_rank=source.has_rank))
        return len(self.tensors) - 1

    def constant(self, values, type_: int, quantization=None) -> int:
        dtype = "<i4" if type_ == _INT32 else "i1"
        array = np.asarray(values, dtype)
        key = (type_, array.shape, array.tobytes(),
               None if quantization is None else (tuple(quantization.scale),
                                                  tuple(quantization.zero_point)))
        if key not in self.constants:
            self.buffers.append(array.tobytes())
            self.tensors.append(tw.Tensor(list(array.shape), type_, len(self.buffers) - 1,
                                          self._name("c"), quantization))
            self.constants[key] = len(self.tensors) - 1
        return self.constants[key]

    def opcode(self, kind: str) -> int:
        code = _CODES[kind]
        for index, entry in enumerate(self.codes):
            if (entry.custom_code is None and entry.version == 2
                    and max(entry.builtin_code, entry.deprecated_builtin_code) == code):
                return index
        # Version 2 of each added operator is its int8 form.
        self.codes.append(tw.OperatorCode(code, 2, None, min(code, 127)))
        return len(self.codes) - 1

    def operator(self, kind: str, inputs: list, output: int, fields=None) -> tw.Operator:
        return tw.Operator(self.opcode(kind), inputs, [output],
                           tw.Options(_OPTION_TYPES[kind], None, fields or {}))

    def model_with(self, operators: list) -> tw.Model:
        sg = replace(self.sg, tensors=self.tensors, operators=operators)
        return replace(self.model, subgraphs=[sg], buffers=self.buffers,
                       operator_codes=self.codes)


def _band_ranges(rows: int, bands: int) -> list[tuple[int, int]]:
    edges = [round(i * rows / bands) for i in range(bands + 1)]
    return [(edges[i], edges[i + 1]) for i in range(bands)]


@dataclass
class _Candidate:
    """A rewritten model: for each operator the input's operator it computes or
    serves and the region it is a copy in, if any, then what the rewrite did."""
    model: tw.Model
    origin: list[tuple[int, int | None]]
    regions: list[Region] = field(default_factory=list)
    folded: int = 0
    macs: int = 0
    head: int = 0
    growth: int = 0

    @property
    def total(self) -> int:
        return self.head + self.growth


def _band_region(base: _Candidate, nodes: list, a: int, b: int, bands: int) -> _Candidate | None:
    """Operators a..b of `base` computed in `bands` row bands, or None when a band
    would read no row of a tensor: its rows all fall in an operator's padding."""
    sg = base.model.subgraphs[0]
    edit = _Edit(base.model, sg)
    region = nodes[a:b + 1]
    internal = {node.output for node in region}
    last = region[-1].output
    operators = list(sg.operators[:a])
    origin = list(base.origin[:a])
    position_of = len(base.regions)
    joined, macs = [], 0
    for band, (lo, hi) in enumerate(_band_ranges(sg.tensors[last].shape[1], bands)):
        need = {last: (lo, hi)}
        uses = {}
        for k in range(len(region) - 1, -1, -1):
            node = region[k]
            out = need[node.output]
            for position, index in node.inputs:
                if node.geometry is not None:
                    g = node.geometry
                    start, end, above, below = input_rows(
                        out[0], out[1], g.stride, g.kernel, g.top, sg.tensors[index].shape[1])
                elif sg.tensors[index].shape[1] == 1:
                    continue
                else:
                    (start, end), above, below = out, 0, 0
                uses[k, position] = (start, end, above, below)
                have = need.get(index)
                need[index] = (start, end) if have is None else (min(have[0], start),
                                                                 max(have[1], end))
        if any(end <= start for start, end, _, _ in uses.values()):
            return None
        produced, slices = {}, {}
        for k, node in enumerate(region):
            op = sg.operators[a + k]
            inputs = list(op.inputs)
            for position, index in node.inputs:
                if (k, position) not in uses:
                    continue
                start, end, above, below = uses[k, position]
                source = sg.tensors[index]
                if index in internal:
                    current, (have_start, have_end) = produced[index]
                    if (have_start, have_end) != (start, end):
                        sliced = edit.activation(index, end - start)
                        operators.append(edit.operator("SLICE", [
                            current,
                            edit.constant([0, start - have_start, 0, 0], _INT32),
                            edit.constant([1, end - start, *source.shape[2:]], _INT32)], sliced))
                        current = sliced
                else:
                    current = slices.get((index, start, end))
                    if current is None:
                        current = edit.activation(index, end - start)
                        operators.append(edit.operator("SLICE", [
                            index, edit.constant([0, start, 0, 0], _INT32),
                            edit.constant([1, end - start, *source.shape[2:]], _INT32)], current))
                        slices[index, start, end] = current
                g = node.geometry
                if g is not None and node.kind not in _PADS and (above or below or g.left
                                                                   or g.right):
                    padded = edit.activation(index, end - start + above + below,
                                             source.shape[2] + g.left + g.right)
                    pads = edit.constant([[0, 0], [above, below], [g.left, g.right], [0, 0]],
                                         _INT32)
                    if node.kind == "MAX_POOL_2D":
                        # The lowest int8 value never wins a max over a window holding real values.
                        fill = edit.constant(np.int8(-128).reshape([]), _INT8, source.quantization)
                        operators.append(edit.operator("PADV2", [current, pads, fill], padded))
                    else:
                        # Int8 PAD fills with the zero point, which a padded tap of the operator reads.
                        operators.append(edit.operator("PAD", [current, pads], padded))
                    current = padded
                inputs[position] = current
            rows = need[node.output]
            output = edit.activation(node.output, rows[1] - rows[0])
            copy = replace(op, inputs=inputs, outputs=[output])
            if node.kind in _PADS:
                _, _, above, below = uses[k, 0]
                g = node.geometry
                copy.inputs[1] = edit.constant([[0, 0], [above, below], [g.left, g.right], [0, 0]],
                                                _INT32)
            elif node.geometry is not None:
                copy.options = replace(op.options, fields={**op.options.fields, 0: ("b", VALID)})
            operators.append(copy)
            origin += [(base.origin[a + k][0], position_of)] * (len(operators) - len(origin))
            macs += node.macs // sg.tensors[node.output].shape[1] * (rows[1] - rows[0])
            produced[node.output] = (output, rows)
        joined.append(produced[last][0])
    operators.append(edit.operator("CONCATENATION", joined, last,
                                   {0: ("i", 1), 1: ("b", 0)}))
    end = len(operators)
    operators += sg.operators[b + 1:]
    origin += [(base.origin[b][0], position_of), *base.origin[b + 1:]]
    macs -= sum(node.macs for node in region)
    model, kept = _fold_pads(edit.model_with(operators), range(a, end))
    (first, inside), (final, _) = base.origin[a], base.origin[b]
    return replace(base, model=model, origin=[origin[k] for k in kept], macs=base.macs + macs,
                   regions=[*base.regions, Region(first, final, bands, inside)])


def _fold_pads(model: tw.Model, within: range | None = None) -> tuple[tw.Model, list[int]]:
    """Each PAD read only by a VALID convolution, with the zero-point fill and
    exactly that convolution's SAME padding, folded into the convolution;
    `within` limits it to those operators, which alone read each other's pads. Also the original index of each
    remaining operator."""
    sg = model.subgraphs[0]
    within = within or range(len(sg.operators))
    readers = {}
    for k in within:
        for index in sg.operators[k].inputs:
            readers.setdefault(index, []).append(k)
    folded, changed = set(), {}
    for k in within:
        op = sg.operators[k]
        if _kind(model, op) != "PAD" or len(op.inputs) != 2 or op.outputs[0] in sg.outputs:
            continue
        users = readers.get(op.outputs[0], [])
        if len(users) != 1:
            continue
        conv = sg.operators[users[0]]
        kind = _kind(model, conv)
        x, padded = sg.tensors[op.inputs[0]], sg.tensors[op.outputs[0]]
        if (kind not in _CONVS or conv.inputs[0] != op.outputs[0] or conv.inputs.count(op.outputs[0]) != 1
                or not _band_tensor(x) or not _same_quantization(x, padded)
                or _option(conv, 0, "b", SAME) != VALID):
            continue
        pads = _values(model, sg.tensors[op.inputs[1]])
        g = _conv_geometry(model, sg, conv, kind)
        if pads is None or pads.shape != (4, 2) or pads[0].any() or pads[3].any() or g is None:
            continue
        y = sg.tensors[conv.outputs[0]]
        h, w = x.shape[1:3]
        oh, ow = y.shape[1:3]
        same = window(kind, functools.partial(_option, conv),
                      sg.tensors[conv.inputs[1]].shape)._replace(padding=SAME)
        if [oh, ow] != same.outputs((h, w)):
            continue
        if [tuple(int(v) for v in pads[1]), tuple(int(v) for v in pads[2])] != same.pads((h, w), (oh, ow)):
            continue
        folded.add(k)
        changed[users[0]] = replace(conv, inputs=[op.inputs[0], *conv.inputs[1:]],
                                    options=replace(conv.options, fields={
                                        **conv.options.fields, 0: ("b", SAME)}))
    kept = [k for k in range(len(sg.operators)) if k not in folded]
    operators = [changed.get(k, sg.operators[k]) for k in kept]
    return replace(model, subgraphs=[replace(sg, operators=operators)]), kept


def _kept(model: tw.Model) -> list[int]:
    """The tensors an operator, the graph boundary or a signature references."""
    sg = model.subgraphs[0]
    used = set(sg.inputs) | set(sg.outputs)
    for op in sg.operators:
        used.update(i for i in (*op.inputs, *op.outputs, *(op.intermediates or ())) if i >= 0)
    for signature in model.signatures or ():
        used.update(index for _, index in (*signature.inputs, *signature.outputs))
    return sorted(used)


def _prune(model: tw.Model) -> tw.Model:
    """The model without the tensors no operator, graph boundary or signature
    references and without the buffers nothing references, renumbered."""
    sg = model.subgraphs[0]
    keep = _kept(model)
    number = {old: new for new, old in enumerate(keep)}
    buffers_used = {0, *(sg.tensors[i].buffer for i in keep),
                    *(buffer for _, buffer in model.metadata or ()), *(model.metadata_buffer or ())}
    buffer_keep = [i for i in range(len(model.buffers)) if i in buffers_used]
    buffer_number = {old: new for new, old in enumerate(buffer_keep)}

    def renumber(indices):
        return None if indices is None else [number[i] if i >= 0 else i for i in indices]

    tensors = [replace(sg.tensors[i], buffer=buffer_number[sg.tensors[i].buffer]) for i in keep]
    operators = [replace(op, inputs=renumber(op.inputs), outputs=renumber(op.outputs),
                         intermediates=renumber(op.intermediates)) for op in sg.operators]
    signatures = None if model.signatures is None else [
        replace(s, inputs=[(n, number[i]) for n, i in s.inputs],
                outputs=[(n, number[i]) for n, i in s.outputs]) for s in model.signatures]
    return replace(
        model, buffers=[model.buffers[i] for i in buffer_keep],
        subgraphs=[replace(sg, tensors=tensors, operators=operators, inputs=renumber(sg.inputs),
                           outputs=renumber(sg.outputs))],
        metadata=None if model.metadata is None else [
            (name, buffer_number[buffer]) for name, buffer in model.metadata],
        metadata_buffer=None if model.metadata_buffer is None else [
            buffer_number[buffer] for buffer in model.metadata_buffer],
        signatures=signatures)


def _tensors(model: tw.Model, kept: list[int] | None = None) -> list:
    """Each tensor as tflm_arena takes it: (storage type, shape, placed). With
    `kept`, the others are not placed."""
    sg = model.subgraphs[0]
    used = None if kept is None else set(kept)
    return [(TENSOR_TYPES[t.type] if 0 <= t.type < len(TENSOR_TYPES) else None, t.shape or [],
             not (_is_constant(model, t) or t.is_variable) and (used is None or i in used))
            for i, t in enumerate(sg.tensors)]


def arena(model: tw.Model, kept: list[int] | None = None, limit: float = math.inf) -> int | None:
    """TFLite Micro's arena head for a single-subgraph model, tflm_arena's
    figure for the model as written. With `kept`, the figure once the other
    tensors are pruned. None when a tensor has a storage type the planner
    model does not know."""
    sg = model.subgraphs[0]
    return tflm_arena(_tensors(model, kept),
                      [(_kind(model, op), op.inputs, op.outputs) for op in sg.operators],
                      sg.inputs, sg.outputs, limit)


def tflm_tensor_arena(data: bytes) -> int | None:
    """TFLite Micro's arena head for the model in `data`, as `arena` plans it.
    None for a file `tw.read` refuses, a model with more than one subgraph, or
    a tensor of a storage type the planner model does not know."""
    try:
        model = tw.read(data)
    except ValueError:
        return None
    return arena(model) if len(model.subgraphs) == 1 else None


def persistent(model: tw.Model, target: TflmTarget, compression: bool = False,
               recording: bool = False, kept: list[int] | None = None,
               prepared: bool = False) -> int | None:
    """TFLite Micro's persistent bytes for a single-subgraph model, as
    tflm_persistent models them, with `prepared` once every kernel prepared;
    None when it does not model the model. With `kept`, as the model is once
    the other tensors are pruned."""
    sg = model.subgraphs[0]
    keep = range(len(sg.tensors)) if kept is None else kept
    number = {old: new for new, old in enumerate(keep)}
    kinds = [_code_kind(model, index) for index in range(len(model.operator_codes))]

    def renumber(indices):
        return [number[i] if i >= 0 else i for i in indices]

    tensors = []
    for i in keep:
        t = sg.tensors[i]
        q = t.quantization
        tensors.append((TENSOR_TYPES[t.type] if 0 <= t.type < len(TENSOR_TYPES) else None,
                        t.shape or [], t.is_variable,
                        len(q.scale or ()) if q else 0, len(q.zero_point or ()) if q else 0))
    operators = []
    for op in sg.operators:
        kind = kinds[op.opcode]
        options = {"adj_x": bool(_option(op, 0, "b", 0)),
                   "adj_y": bool(_option(op, 1, "b", 0))} if kind == "BATCH_MATMUL" else {}
        operators.append((kind, renumber(op.inputs), renumber(op.outputs), options))
    return tflm_persistent(tensors, operators, renumber(sg.inputs), renumber(sg.outputs), target,
                           compression, recording, prepared)


def _live(model: tw.Model) -> list[int]:
    """Live tensor bytes at each operator scope, 16-byte aligned as planned:
    a lower bound of the arena head at that scope."""
    sg = model.subgraphs[0]
    sizes = tflm_tensor_bytes(_tensors(model), [(_kind(model, op), op.inputs, op.outputs)
                                                for op in sg.operators])
    scopes = len(sg.operators) + 1
    first, last = tflm_lifetimes(len(sg.tensors), [(op.inputs, op.outputs) for op in sg.operators],
                                 sg.inputs, sg.outputs)
    change = [0] * (scopes + 1)
    for index, start in enumerate(first):
        if start == -1:
            continue
        size = (sizes[index] + 15) // 16 * 16
        change[start] += size
        change[last[index] + 1] -= size
    return list(itertools.accumulate(change[:-1]))


def _regions(model: tw.Model, nodes: list):
    """Operator runs [a, b] a region can cover: every operator bandable, every
    intermediate read only inside the run, and a strided or pooling operator
    in it."""
    sg = model.subgraphs[0]
    last_reader = {}
    for k, op in enumerate(sg.operators):
        for index in op.inputs:
            last_reader[index] = k
    outputs = set(sg.outputs)
    for a in range(len(nodes)):
        if nodes[a] is None:
            continue
        downsamples = False
        for b in range(a, min(len(nodes), a + MAX_REGION)):
            if nodes[b] is None:
                break
            downsamples = downsamples or nodes[b].downsamples
            inner = (nodes[k].output for k in range(a, b))
            if downsamples and all(index not in outputs and a < last_reader.get(index, -1) <= b
                                   for index in inner):
                yield a, b


class _Bounds:
    """What a region of a model leaves of its arena: the buffers it neither writes
    nor last reads, and the live bytes at the scopes outside it."""

    def __init__(self, model: tw.Model):
        sg = model.subgraphs[0]
        self.requests = [entry[:3] for entry in tflm_placements(
            _tensors(model, _kept(model)),
            [(_kind(model, op), op.inputs, op.outputs) for op in sg.operators],
            sg.inputs, sg.outputs)]
        live = _live(model)
        self.before = list(itertools.accumulate(live, max))
        self.after = [*itertools.accumulate(live[::-1], max)][::-1] + [0]

    def outside(self, a: int, b: int) -> int:
        """The most live bytes at a scope outside operators a..b."""
        return max(self.before[a], self.after[b + 2])

    def above(self, a: int, b: int, limit: int) -> bool:
        """Whether the arena stays above `limit` without a buffer operators a..b
        write or last read: then their row bands do not bring it below."""
        scopes = range(a + 1, b + 2)
        return self.outside(a, b) > limit or tflm_head(tflm_place(
            request for request in self.requests
            if request[1] not in scopes and request[2] not in scopes), limit) > limit


def _check_operands(model: tw.Model, sg: tw.Subgraph | None = None) -> None:
    """Raise ValueError for an operator code or a tensor index of an operator
    or the graph boundary of `sg`, the first subgraph unless given, outside
    its table; the arena model reads them."""
    sg = model.subgraphs[0] if sg is None else sg
    _check_indices("model inputs", "tensor", sg.inputs, len(sg.tensors))
    _check_indices("model outputs", "tensor", sg.outputs, len(sg.tensors))
    for k, op in enumerate(sg.operators):
        _check_indices(f"operator {k}", "operator code", (op.opcode,), len(model.operator_codes))
        # -1 is an operand left out.
        _check_indices(f"operator {k}", "tensor", (*op.inputs, *(op.intermediates or ())),
                       len(sg.tensors), -1)
        _check_indices(f"operator {k}", "tensor", op.outputs, len(sg.tensors))


def _modeled_arena(model: tw.Model) -> int:
    """The arena head `arena` plans for a single-subgraph model that
    `_check_operands` accepts; raises ValueError when the arena model leaves
    out a tensor type, a kernel's scratch buffers or its persistent
    allocations."""
    head = arena(model)
    if head is None:
        raise ValueError("a tensor type TFLite Micro's arena model does not know")
    kinds = [_kind(model, op) for op in model.subgraphs[0].operators]
    for kind in kinds:
        if kind in _UNMODELED_SCRATCH:
            raise ValueError(f"TFLite Micro's scratch buffers for {kind} are not modeled")
    for kind in kinds:
        if kind not in TFLM_KERNELS:
            raise ValueError(f"TFLite Micro's persistent allocations for {kind} are not modeled")
    return head


def _host_kind(model: tw.Model, index: int) -> str:
    """The name TFLite Micro looks operator code `index` up by: the builtin's,
    or a custom operator's custom code."""
    code = model.operator_codes[index]
    builtin = max(code.builtin_code, code.deprecated_builtin_code)
    kind = BUILTIN_OPERATORS[builtin] if 0 <= builtin < len(BUILTIN_OPERATORS) else "UNKNOWN"
    return (code.custom_code or b"").decode(errors="replace") if kind == "CUSTOM" else kind


def _host_options(op: tw.Operator, kind: str) -> dict:
    """The options of `op` that tflm_written_shape, BATCH_MATMUL's persistent
    allocations, the custom kernels and tflm_bound's subgraph walk read."""
    if kind in _HOST_CALLS:
        return {"subgraphs": [_option(op, slot, "i", 0) for slot in range(_HOST_CALLS[kind])]}
    if kind == "BATCH_MATMUL":
        return {"adj_x": bool(_option(op, 0, "b", 0)), "adj_y": bool(_option(op, 1, "b", 0))}
    if kind == "GATHER":
        return {"axis": _option(op, 0, "i", 0), "batch_dims": _option(op, 1, "i", 0)}
    if kind in ("DEPTH_TO_SPACE", "SPACE_TO_DEPTH"):
        return {"block_size": _option(op, 0, "i", 0)}
    if kind == "L2_POOL_2D":
        return {name: _option(op, slot, fmt, 0) for slot, (name, fmt) in enumerate(
            (("padding", "b"), ("stride_w", "i"), ("stride_h", "i"), ("filter_w", "i"),
             ("filter_h", "i")))}
    return {"custom": op.custom_options}


def _host_tensors(model: tw.Model, sg: tw.Subgraph) -> list:
    """Each tensor of `sg` as tflm_bound takes it: (storage type, shape,
    variable, scale count, zero point count, constant)."""
    tensors = []
    for t in sg.tensors:
        q = t.quantization
        tensors.append((TENSOR_TYPES[t.type] if 0 <= t.type < len(TENSOR_TYPES)
                        else _HOST_TYPES.get(t.type), t.shape or [], t.is_variable,
                        len(q.scale or ()) if q else 0, len(q.zero_point or ()) if q else 0,
                        _is_constant(model, t)))
    return tensors


def _host_metadata(model: tw.Model) -> tuple[list | None, bool]:
    """The offline planned offset of every tensor of every subgraph, as the
    OfflineMemoryAllocation metadata holds them, or None; and whether the
    model has compressed tensors."""
    names = {name: buffer for name, buffer in model.metadata or ()}
    offline = None
    data = model.buffers[names[b"OfflineMemoryAllocation"]] if b"OfflineMemoryAllocation" in (
        names) and names[b"OfflineMemoryAllocation"] < len(model.buffers) else None
    if data and len(data) >= 12:
        count = int.from_bytes(data[8:12], "little")
        total = sum(len(sg.tensors) for sg in model.subgraphs)
        if count == total and len(data) >= 12 + 4 * count:
            offline = list(np.frombuffer(data, "<i4", count, 12))
    return offline, b"COMPRESSION_METADATA" in names


def _host_exact(model: tw.Model) -> int | None:
    """host_arena's figure where the arena model covers the model, else None."""
    if len(model.subgraphs) != 1 or _host_metadata(model) != (None, False):
        return None
    head = arena(model)
    sg = model.subgraphs[0]
    kinds = [_kind(model, op) for op in sg.operators]
    if head is None or any(kind in _UNMODELED_SCRATCH or kind not in TFLM_KERNELS
                           for kind in kinds):
        return None
    tensors = _host_tensors(model, sg)
    # Shapes as the kernels that rewrite their output's dims leave them: the
    # arena model takes the written shape, and resolves only a RESHAPE's -1.
    shapes = [list(t[1]) for t in tensors]
    for kind, op in zip(kinds, sg.operators):
        written = tflm_written_shape(kind, shapes, op.inputs, op.outputs, _host_options(op, kind))
        if written is not None:
            if kind != "RESHAPE" and written != shapes[op.outputs[0]]:
                return None
            shapes[op.outputs[0]] = written
    if any(d < 0 for shape in shapes for d in shape):
        return None
    temps = max((tflm_temps(kind, tensors, op.inputs, op.outputs, HOST_TARGET)
                 for kind, op in zip(kinds, sg.operators)), default=0)
    scratch = tflm_scratch_requests(_tensors(model), [(kind, op.inputs, op.outputs)
                                                      for kind, op in zip(kinds, sg.operators)])
    tail = functools.partial(persistent, model, HOST_TARGET, compression=True, recording=True)
    return max(tail() + head + tflm_planning(len(sg.tensors), scratch, HOST_TARGET),
               tail(prepared=True) + tflm_preparing(temps, scratch, HOST_TARGET))


def host_arena(data: bytes) -> int:
    """The arena the tflite-micro package's interpreter runs the model in
    `data` in. Where the arena model covers the model: the head `arena` plans,
    the tail `persistent` models for that build and `tflm_planning`'s bound
    of what planning takes on top of the head, or where it is larger the
    tail as it stands while the kernels prepare and `tflm_preparing`'s bound
    of what one of them takes past it. Elsewhere `tflm_bound`'s upper bound
    over every subgraph. Raises ValueError for a file `tw.read` refuses, a
    model without subgraphs, an index outside its table, custom options a
    kernel would read past, or scratch buffers TFLite Micro leaves unplanned."""
    model = tw.read(data)
    if not model.subgraphs:
        raise ValueError("the model has no subgraphs")
    for sg in model.subgraphs:
        _check_operands(model, sg)
    exact = _host_exact(model)
    if exact is not None:
        return exact
    offline, compressed = _host_metadata(model)
    subgraphs = [(_host_tensors(model, sg),
                  [(kind, op.inputs, op.outputs, _host_options(op, kind)) for op, kind in (
                      (op, _host_kind(model, op.opcode)) for op in sg.operators)],
                  sg.inputs, sg.outputs) for sg in model.subgraphs]
    return tflm_bound(subgraphs, HOST_TARGET, compression=True, recording=True, offline=offline,
                      compressed=compressed)


def _check_references(model: tw.Model) -> None:
    """Raise ValueError for a buffer index of a tensor or the metadata, or a
    subgraph or tensor index of a signature, outside its table; only a
    rewrite reads them."""
    sg = model.subgraphs[0]
    buffers = len(model.buffers)
    for t, tensor in enumerate(sg.tensors):
        _check_indices(f"tensor {t}", "buffer", (tensor.buffer,), buffers)
    for s, signature in enumerate(model.signatures or ()):
        _check_indices(f"signature {s}", "subgraph", (signature.subgraph_index,), 1)
        _check_indices(f"signature {s}", "tensor",
                       [index for _, index in (*signature.inputs, *signature.outputs)],
                       len(sg.tensors))
    for name, buffer in model.metadata or ():
        _check_indices(f"metadata {name.decode(errors='replace')}", "buffer", (buffer,), buffers)
    _check_indices("metadata_buffer", "buffer", model.metadata_buffer or (), buffers)


def _packed_files(data: bytes) -> list[tuple[zipfile.ZipInfo, bytes]]:
    """The files in the ZIP archive behind the model, such as the labels its
    TFLITE_METADATA names."""
    if not zipfile.is_zipfile(io.BytesIO(data)):
        return []
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return [(info, archive.read(info)) for info in archive.infolist()]
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError) as exc:
        raise ValueError(f"the files packed behind the model cannot be read: {exc}") from exc


def _pack_files(data: bytes, files: list[tuple[zipfile.ZipInfo, bytes]]) -> bytes:
    if not files:
        return data
    out = io.BytesIO(data)
    with zipfile.ZipFile(out, "a") as archive:
        for info, content in files:
            archive.writestr(info, content)
    return out.getvalue()


def export(data: bytes, target: str = DEFAULT_TARGET) -> Export:
    """The model rewritten for a smaller TFLite Micro arena on `target`, a key
    of TFLM_TARGETS, or the reason there is none."""
    abi = TFLM_TARGETS[target]
    try:
        model = tw.read(data)
        if len(model.subgraphs) != 1:
            raise ValueError("models with several subgraphs are not exported")
        for name, _ in model.metadata or ():
            if name not in _METADATA:
                raise ValueError(f"metadata {name.decode(errors='replace')} is not supported")
        _check_operands(model)
        before = _modeled_arena(model)
        _check_references(model)
        files = _packed_files(data)
    except ValueError as exc:
        return Export(None, reason=str(exc), target=target)
    tail = persistent(model, abi)
    operators = len(model.subgraphs[0].operators)
    result = Export(before, operators_before=operators, macs=_macs(model, model.subgraphs[0]),
                    target=target)
    found = _Candidate(model, [(k, None) for k in range(operators)], head=before)
    reason, like = None, None
    while True:
        better, why = _search(found, abi, tail, like)
        reason = reason or why
        if better is not None:
            # What saves in one band of a region often saves in its others.
            added = better.regions[len(found.regions):]
            like = added[0] if added and added[0].inside is not None else None
            found = replace(better, model=_prune(better.model))
        elif like is not None:
            like = None
        else:
            break
    if found.model is model:
        result.reason = reason
        return result
    candidate = found.model
    if DESCRIPTION not in (candidate.description or b""):
        candidate = replace(candidate, description=b" ".join(
            text for text in (candidate.description, DESCRIPTION) if text))
    written = tw.write(candidate)
    check = tw.read(written)
    if arena(check) != found.head or persistent(check, abi) - tail != found.growth:
        raise RuntimeError("the written model's arena differs from the planned one")
    # The tensors the rewrite added take names the input does not use.
    names = {t.name for t in model.subgraphs[0].tensors}
    if any(d < 1 for t in check.subgraphs[0].tensors if t.name not in names
           for d in t.shape or ()):
        raise RuntimeError("the written model has a tensor with a non-positive dimension")
    result.arena_after, result.persistent_growth = found.head, found.growth
    result.data = _pack_files(written, files)
    result.regions, result.folded, result.extra_macs = found.regions, found.folded, found.macs
    result.operators_after = len(candidate.subgraphs[0].operators)
    return result


def _search(start: _Candidate, abi: TflmTarget, tail: int,
            like: Region | None = None) -> tuple[_Candidate | None, str]:
    """The best model with the pads of `start` folded, a further region of it in
    row bands, or both, whose total is below the one of `start`: the lowest
    total, then the fewest operators. Else None and the reason. `tail` is the
    input's persistent bytes. With `like`, only that region is tried, in the
    other bands of the region it is inside."""
    best, limit = None, start.total - 1
    bandable = banded = False

    def scored(candidate, least_growth):
        """`candidate` with its figures, or None when its total is above `limit`."""
        kept = _kept(candidate.model)
        head = arena(candidate.model, kept, limit - least_growth)
        if head + least_growth > limit:
            return None
        growth = persistent(candidate.model, abi, kept=kept) - tail
        return replace(candidate, head=head, growth=growth) if head + growth <= limit else None

    def offer(candidate):
        nonlocal best, limit
        if candidate is not None and (best is None or candidate.total < best.total
                                      or len(candidate.origin) < len(best.origin)):
            best, limit = candidate, candidate.total

    bases = [start]
    model, kept = _fold_pads(start.model)
    if like is None and len(kept) < len(start.origin):
        folded = replace(start, model=model, origin=[start.origin[k] for k in kept],
                         folded=start.folded + len(start.origin) - len(kept))
        folded.growth = persistent(model, abi, kept=_kept(model)) - tail
        bases.append(folded)
        offer(scored(folded, folded.growth))
    for base in bases:
        sg = base.model.subgraphs[0]
        nodes = [_node(base.model, sg, op) for op in sg.operators]
        bandable = bandable or any(node is not None for node in nodes)
        bounds = _Bounds(base.model)
        regions = [(a, b) for a, b in _regions(base.model, nodes)
                   if like is None or (base.origin[a], base.origin[b]) == (
                       (like.first, like.inside), (like.last, like.inside))]
        banded = banded or bool(regions)
        for a, b in sorted(regions, key=lambda region: (bounds.outside(*region), region)):
            # A rewrite only adds persistent allocations to those of its base.
            if bounds.above(a, b, limit - base.growth):
                continue
            rows = sg.tensors[nodes[b].output].shape[1]
            for bands in range(2, min(MAX_BANDS, rows) + 1) if like is None else [like.bands]:
                rewrite = _band_region(base, nodes, a, b, bands)
                if rewrite is not None:
                    offer(scored(rewrite, base.growth))
    return best, (NO_SMALLER if banded or len(bases) > 1 else
                  "no strided or pooling operator can run in row bands" if bandable else
                  "no operator can run in row bands")
