"""Binary plan format - constants, enums, and canonical wire layouts.

Keep in sync with tigris-runtime/include/tigris.h
"""

import struct

from tigris.operator_contract import OP_C_NAMES as OP_C_NAMES, OP_TYPE_MAP as OP_TYPE_MAP

# Magic
MAGIC = b"TGRS"

# Section type IDs
SEC_TENSORS = 1
SEC_OPS = 2
SEC_STAGES = 3
SEC_TILE_PLANS = 4
SEC_INDEX_POOL = 5
SEC_SHAPE_POOL = 6
SEC_STRINGS = 7
SEC_WEIGHTS = 8
SEC_QUANT_PARAMS = 9
SEC_WEIGHT_BLOCKS = 10
SEC_OP_ATTRIBUTES = 11
# Variables kept across invocations: offsets in the caller's state buffer and
# initial values.
SEC_STATE = 12
SEC_SUBGRAPHS = 13  # u16 count, u16 0, then per graph (main first): u16 first stage,
                    # u16 stages, u16 inputs offset, u16 inputs, u16 outputs offset,
                    # u16 outputs (offsets into the index pool)
# The plan's fast-arena figure (schema 11+): MEMORY_STRUCT.
SEC_MEMORY = 14

# Per-operator attribute kinds stored in SEC_OP_ATTRIBUTES. The loader refuses
# a kind it does not know, so an older runtime rejects a plan that carries a
# newer kind instead of running it with different semantics; kinds can be added
# without a schema version. Payloads are little-endian, and their length is the
# record's data_len.
OP_ATTR_TRANSPOSE_PERM = 1   # uint8[rank], the serialized axis permutation
OP_ATTR_EPSILON = 2          # float32, a normalization's floor
OP_ATTR_ALPHA = 3            # float32, a leaky activation's negative slope
OP_ATTR_CLIP_BOUNDS = 4      # float32[2], a clip's lower then upper bound
OP_ATTR_PADS = 5             # int32[2 * rank], leading then trailing per axis
OP_ATTR_AXES = 6             # uint8[n], the axes a reduction collapses
# Which of the two swapped axes a layout conversion's band runs along, in the
# tile plan's flags field.
TILE_FLAG_BAND_ON_COLUMNS = 0x0001
# The last byte of a schema 11 tile record: the band kind in the low four bits
# and, for a leading band, its band mode in the high four.
TILE_BAND_KIND_RESHAPE = 1
TILE_BAND_KIND_LEADING = 2
TILE_BAND_KIND_ROWS = 3
TILE_BAND_KIND_TRANSPOSE = 4
TILE_BAND_KIND_BY_INPUT = 5
TILE_BAND_KIND_HW = 6
TILE_BAND_KIND_STRIPE = 7
TILE_BAND_MODE_LEADING = 2           # the first axis whose extent is not 1
TILE_BAND_MODE_BATCH = 3             # axis 0
TILE_BAND_MODE_TIME_MAJOR_BATCH = 4  # axis 1 of a rank-3 tensor, else axis 0
TILE_BAND_MODE_TRAILING = 5          # the last axis of each tensor
TILE_BAND_MODE_AXIS_BASE = 6         # plus the serialized axis

OP_ATTR_BINARY_REQUANT = 7   # int32[6], three Q0.31 (multiplier, shift) pairs:
                             # the first operand's, the second's, the result's
OP_ATTR_POOL_ROUNDING = 8    # uint8[1], POOL_ROUNDING_AVERAGE on an int8 global
                             # average pool that rounds like AVERAGE_POOL_2D
POOL_ROUNDING_AVERAGE = 1
OP_ATTR_CONSTANT_OPERAND = 9  # uint8[4]: the constant operand's position (0 to 2),
                              # a zero byte, and its quant param index (u16 LE,
                              # NO_QUANT_PARAM for float or bool)
OP_ATTR_RESIZE_SCALES = 10  # float32[2], explicit output/input H/W scales
# DynamicUpdateSlice stores [starts..., shape...] for constant starts and
# [shape...] for an int32 start tensor in the final input slot.
OP_ATTR_MOVEMENT = 12  # int32 metadata, interpreted by the data movement opcode
OP_ATTR_CUMSUM_OPTIONS = 11  # uint8[2], exclusive then reverse (each 0 or 1)

OP_ATTR_COMPARISON_REQUANT = 13  # int32[5]: left shift, then two multiplier/shift pairs
OP_ATTR_CONSTANTS = 14  # uint16 weight index per constant operand, in operand order;
                        # NO_WEIGHT for an absent optional one
OP_ATTR_SVDF = 15  # int32: rank; for int8 also the state zero point and the
                   # input-to-state and state-to-output multiplier/shift pairs
OP_ATTR_SUBGRAPHS = 17  # u16 graph indices a control-flow operator runs
                        # (If: then, else; While: condition, body)
OP_ATTR_LSTM = 16  # int32 time_major (0 or 1), float32 cell clip (0: none); int8
                   # adds zero points, cell power, clip and 11 multiplier pairs
OP_ATTR_DETECTION = 18  # uint16 max detections, detections per class, classes; uint8
                        # regular (1) or fast (0), a zero byte; float32 score and IoU
                        # thresholds, y, x, h, w scales

OP_ATTR_GELU_APPROXIMATE = 19  # uint8[1], exact (0) or tanh approximation (1)
OP_ATTR_TABLE_SHAPE = 20  # int32 extents of a constant Gather data operand
OP_ATTR_GRU = 21  # int32 time_major (0 or 1), int32 linear_before_reset (0 or 1)
OP_ATTR_HARD_SIGMOID = 22  # float32 alpha, then beta

# Each kind's name and payload layout: struct codes for a fixed head, then one
# code repeated to the end of the payload.
OP_ATTR_KINDS = {
    OP_ATTR_TRANSPOSE_PERM: ("transpose_perm", "", "B"),
    OP_ATTR_EPSILON: ("epsilon", "", "f"),
    OP_ATTR_ALPHA: ("alpha", "", "f"),
    OP_ATTR_CLIP_BOUNDS: ("clip_bounds", "", "f"),
    OP_ATTR_PADS: ("pads", "", "i"),
    OP_ATTR_AXES: ("axes", "", "B"),
    OP_ATTR_BINARY_REQUANT: ("binary_requant", "", "i"),
    OP_ATTR_POOL_ROUNDING: ("pool_rounding", "", "B"),
    OP_ATTR_CONSTANT_OPERAND: ("constant_operand", "", "B"),
    OP_ATTR_RESIZE_SCALES: ("resize_scales", "", "f"),
    OP_ATTR_CUMSUM_OPTIONS: ("cumsum_options", "", "B"),
    OP_ATTR_MOVEMENT: ("movement", "", "i"),
    OP_ATTR_COMPARISON_REQUANT: ("comparison_requant", "", "i"),
    OP_ATTR_CONSTANTS: ("constants", "", "H"),
    OP_ATTR_SVDF: ("svdf", "", "i"),
    OP_ATTR_LSTM: ("lstm", "if", "i"),
    OP_ATTR_SUBGRAPHS: ("subgraphs", "", "H"),
    OP_ATTR_DETECTION: ("detection", "3H2B", "f"),
    OP_ATTR_GELU_APPROXIMATE: ("gelu_approximate", "", "B"),
    OP_ATTR_TABLE_SHAPE: ("table_shape", "", "i"),
    OP_ATTR_GRU: ("gru", "", "i"),
    OP_ATTR_HARD_SIGMOID: ("hard_sigmoid", "", "f"),
}

# Compression types
COMPRESS_NONE = 0
COMPRESS_LZ4 = 1

# Header flags
FLAG_XIP = 0x01  # written by earlier compilers; selects nothing
# Schema 12+: float32 quantizes to int8 with ties to even (ONNX QuantizeLinear);
# clear, ties go away from zero (TFLite QUANTIZE). Both divide in float32.
FLAG_QUANTIZE_TIES_EVEN = 0x02
# Schema 12+: float32 is multiplied by the float32 reciprocal of the scale
# (PyTorch quantize_per_tensor) instead of divided by it, then rounded as above.
FLAG_QUANTIZE_RECIPROCAL = 0x04
# A stage may write its output over inputs nothing reads again, model inputs included.
FLAG_OVERWRITE_INPUTS = 0x08
# The application supplies the one model input row by row while the first stage or chain reads it.
FLAG_STREAM_INPUT = 0x10

# Tensor flags
TENSOR_FLAG_CONSTANT = 0x01
TENSOR_FLAG_MODEL_INPUT = 0x02
TENSOR_FLAG_MODEL_OUTPUT = 0x04
# Axes are stored in the order the model states them rather than channels-last.
# Without this the order a boundary tensor arrives in is not recoverable from
# the plan: a model output written by a terminal Transpose keeps ONNX order
# while every other output is channels-last, and nothing said which.
TENSOR_FLAG_LINEAR = 0x08
# A variable's value entering or leaving an invocation through the state buffer.
TENSOR_FLAG_STATE = 0x10

# Stage flags, stored in the head stage's _reserved1 field.
STAGE_FLAG_LINE_BUFFERED = 0x0001

# Canonical little-endian wire layouts.  Writer, reader, and size estimates all
# consume these definitions so a schema edit cannot silently leave one of them
# using a stale hand-maintained byte count.
HEADER_STRUCT = struct.Struct("<4sIIIHHHHIIIHBBHHI")
SECTION_ENTRY_STRUCT = struct.Struct("<II")
TENSOR_STRUCT = struct.Struct("<IIHBBBHB")

# An operator is emitted in four pieces because its spatial fields are built by
# a dedicated validator.  Their combined size is the packed tigris_op_t size.
OP_PREFIX_STRUCT = struct.Struct("<IBBBBHH")
SPATIAL_ATTRS_STRUCT = struct.Struct("<4B7H")
OP_WEIGHT_BIAS_STRUCT = struct.Struct("<HH")
OP_ACTIVATION_STRUCT = struct.Struct("<Bbbx")

# slow_units, the ninth field: slow memory in use while the stage or its chain
# runs, in units of SLOW_UNIT bytes rounded up. 0 where the plan does not state
# it, as with control flow, and NO_SLOW_UNITS where it does not fit the field.
STAGE_STRUCT = struct.Struct("<I12H")
SLOW_UNIT = 64
NO_SLOW_UNITS = 0xFFFF
TILE_PLAN_STRUCT = struct.Struct("<BB5H2I2H")
TILE_PLAN_V10_STRUCT = struct.Struct("<BBH7I")
# The schema 10 fields, then the stated tiling: extent, tiles, original (u32), halo (u16), axis (u8), band (u8).
TILE_PLAN_V11_STRUCT = struct.Struct("<BBH7I3IHBB")
WEIGHT_ENTRY_STRUCT = struct.Struct("<III")
QUANT_PARAM_STRUCT = struct.Struct("<fiHHHH")
# first_weight_idx is the block's lowest weight index and num_weights its weight count, not a range.
WEIGHT_BLOCK_STRUCT = struct.Struct("<HHHHIII")
OP_ATTRIBUTE_STRUCT = struct.Struct("<HBBI")
# scheduled_peak(u32): fast bytes the largest stage or chain holds, as validated; no decompressed weights.
MEMORY_STRUCT = struct.Struct("<I")

# Section-local headers and primitive pool elements are part of the wire
# contract too, even though they are not named C record types.
QUANT_SECTION_HEADER_STRUCT = struct.Struct("<HH")
WEIGHT_BLOCK_SECTION_HEADER_STRUCT = struct.Struct("<HH")
OP_ATTRIBUTE_SECTION_HEADER_STRUCT = struct.Struct("<HH")
SUBGRAPH_HEADER_STRUCT = struct.Struct("<HH")
SUBGRAPH_ENTRY_STRUCT = struct.Struct("<6H")
STATE_HEADER_STRUCT = struct.Struct("<HHI")
STATE_ENTRY_STRUCT = struct.Struct("<HHIII")
QUANT_DATA_STRUCT = struct.Struct("<i")

# Every section begins on this boundary.  The weights section receives an
# additional pre-padding adjustment so its blob begins on the same boundary.
PLAN_SECTION_ALIGNMENT = 16

# Derived sizes remain available under the established public names.
HEADER_SIZE = HEADER_STRUCT.size
SECTION_ENTRY_SIZE = SECTION_ENTRY_STRUCT.size
TENSOR_SIZE = TENSOR_STRUCT.size
OP_SIZE = (
    OP_PREFIX_STRUCT.size
    + SPATIAL_ATTRS_STRUCT.size
    + OP_WEIGHT_BIAS_STRUCT.size
    + OP_ACTIVATION_STRUCT.size
)
STAGE_SIZE = STAGE_STRUCT.size
TILE_PLAN_V11_SIZE = TILE_PLAN_V11_STRUCT.size
TILE_PLAN_V10_SIZE = TILE_PLAN_V10_STRUCT.size
TILE_PLAN_SIZE = TILE_PLAN_STRUCT.size
WEIGHT_ENTRY_SIZE = WEIGHT_ENTRY_STRUCT.size
QUANT_PARAM_SIZE = QUANT_PARAM_STRUCT.size
WEIGHT_BLOCK_SIZE = WEIGHT_BLOCK_STRUCT.size
OP_ATTRIBUTE_SIZE = OP_ATTRIBUTE_STRUCT.size
MEMORY_SIZE = MEMORY_STRUCT.size
SUBGRAPH_HEADER_SIZE = SUBGRAPH_HEADER_STRUCT.size
SUBGRAPH_ENTRY_SIZE = SUBGRAPH_ENTRY_STRUCT.size
STATE_HEADER_SIZE = STATE_HEADER_STRUCT.size
STATE_ENTRY_SIZE = STATE_ENTRY_STRUCT.size

# Derived field offsets used for staged decoding.
OP_SPATIAL_OFFSET = OP_PREFIX_STRUCT.size
OP_WEIGHT_BIAS_OFFSET = OP_SPATIAL_OFFSET + SPATIAL_ATTRS_STRUCT.size
OP_ACTIVATION_OFFSET = OP_WEIGHT_BIAS_OFFSET + OP_WEIGHT_BIAS_STRUCT.size

# Sentinels for an absent u16 index
NO_WEIGHT = 0xFFFF
NO_QUANT_PARAM = 0xFFFF
NO_TILE_PLAN = 0xFFFF
NO_CHAIN = 0xFFFF  # a stage's chain_id when it belongs to no chain
NO_STATE_OUTPUT = 0xFFFF  # a state entry's output when the value leaves unchanged

# Fused activation enum
ACT_NONE = 0
ACT_RELU = 1
ACT_RELU6 = 2
