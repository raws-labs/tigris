#!/usr/bin/env python3
"""Generate or verify the release-carried TiGrIS plan-schema artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tigris import (
    SCHEMA_VERSION,
    TILE_AXIS_HEIGHT_OR_LENGTH,
    TILE_AXIS_NONE,
    TILE_AXIS_HW,
    TILE_AXIS_WIDTH,
)
from tigris.emitters.binary import defs


def schema_package() -> dict[str, object]:
    """Return the deterministic machine-readable current wire contract."""
    return {
        "artifact_format": 1,
        "endianness": "little",
        "magic_ascii": defs.MAGIC.decode("ascii"),
        "op_attribute_types": {name: kind for kind, (name, _, _) in defs.OP_ATTR_KINDS.items()},
        "op_attribute_contract": {
            "duplicates": "rejected by (op_index, type)",
            "ordering": ["op_index", "type"],
            "payload_length_bits": 8,
        },
        "header_flags": {
            "overwrite_inputs": defs.FLAG_OVERWRITE_INPUTS,
            "quantize_reciprocal": defs.FLAG_QUANTIZE_RECIPROCAL,
            "quantize_ties_even": defs.FLAG_QUANTIZE_TIES_EVEN,
            "stream_input": defs.FLAG_STREAM_INPUT,
            "xip": defs.FLAG_XIP,
        },
        "op_types": dict(sorted(defs.OP_TYPE_MAP.items())),
        "record_sizes": {
            "header": defs.HEADER_SIZE,
            "memory": defs.MEMORY_SIZE,
            "op": defs.OP_SIZE,
            "op_attribute": defs.OP_ATTRIBUTE_SIZE,
            "quant_param": defs.QUANT_PARAM_SIZE,
            "section_entry": defs.SECTION_ENTRY_SIZE,
            "state_entry": defs.STATE_ENTRY_SIZE,
            "subgraph_entry": defs.SUBGRAPH_ENTRY_SIZE,
            "subgraph_header": defs.SUBGRAPH_HEADER_SIZE,
            "state_header": defs.STATE_HEADER_SIZE,
            "stage": defs.STAGE_SIZE,
            "tensor": defs.TENSOR_SIZE,
            "tile_plan": defs.TILE_PLAN_V11_SIZE,
            "tile_plan_v10": defs.TILE_PLAN_V10_SIZE,
            "tile_plan_through_v9": defs.TILE_PLAN_SIZE,
            "weight_block": defs.WEIGHT_BLOCK_SIZE,
            "weight_entry": defs.WEIGHT_ENTRY_SIZE,
        },
        "schema_version": SCHEMA_VERSION,
        "versioning": {
            "capability_growth_requires_schema_bump": False,
            "scope": "wire_format",
            "stage_assignment_v5": (
                "stage table authoritative; operator byte is canonical low-byte hint"
            ),
            "quantize_rule_v12": (
                "header flag quantize_ties_even set: float32 quantizes to int8 with ties to "
                "even, as ONNX QuantizeLinear; clear, or before schema 12, ties away from zero, "
                "as TFLite QUANTIZE; both divide by the scale in float32, or with header flag "
                "quantize_reciprocal set multiply by its float32 reciprocal, as PyTorch "
                "quantize_per_tensor; from schema 12 the runtime refuses a header flag it does "
                "not know"
            ),
            "memory_v11": (
                "every plan is written at schema 11 with a memory section; scheduled_peak "
                "is the fast-arena bytes the largest stage or chain holds at once, "
                "decompressed weights excluded"
            ),
            "tile_facts_v11": (
                "a tile record states the band axis, the extent the bands divide, the band, "
                "the tile count and the halo; a height stripe states its band in output rows, "
                "as Resize and 2D records do; the runtime's loader derives them from the plan "
                "and refuses a record that disagrees"
            ),
            "tile_band_v11": (
                "a tileable record states the band kind the runtime runs the stage by in the "
                "low four bits of its band byte, and a leading band's mode in the high four; "
                "the loader refuses a kind the stage does not meet, and an untileable record "
                "states 0"
            ),
            "state_v10": "state, subgraphs and grouped tiles need schema 10 or later",
            "state_int16": "int16 (ONNX dtype 5) is stored only on state tensors",
            "subgraphs_v10": "control flow needs schema 10 or later; graph 0 is the main graph",
        },
        "section_alignment": defs.PLAN_SECTION_ALIGNMENT,
        "tensor_flags": {
            "constant": defs.TENSOR_FLAG_CONSTANT,
            "linear": defs.TENSOR_FLAG_LINEAR,
            "model_input": defs.TENSOR_FLAG_MODEL_INPUT,
            "model_output": defs.TENSOR_FLAG_MODEL_OUTPUT,
            "state": defs.TENSOR_FLAG_STATE,
        },
        "tile_plan_v11": {
            "struct": defs.TILE_PLAN_V11_STRUCT.format,
            "fields": {"tileable": [0, 1], "axis": [1, 1], "flags": [2, 2],
                       "input_band_extent": [4, 4], "output_band_extent": [8, 4],
                       "output_width_extent": [12, 4], "input_channel_group": [16, 4],
                       "input_spatial_interval": [20, 4], "output_linear_segment": [24, 4],
                       "tiled_peak_bytes": [28, 4], "tile_extent": [32, 4],
                       "num_tiles": [36, 4], "original_extent": [40, 4], "halo": [44, 2],
                       "band_axis": [46, 1], "band": [47, 1]},
            "band_kinds": {"reshape": defs.TILE_BAND_KIND_RESHAPE, "leading": defs.TILE_BAND_KIND_LEADING,
                           "rows": defs.TILE_BAND_KIND_ROWS, "transpose": defs.TILE_BAND_KIND_TRANSPOSE,
                           "by_input": defs.TILE_BAND_KIND_BY_INPUT, "hw": defs.TILE_BAND_KIND_HW,
                           "stripe": defs.TILE_BAND_KIND_STRIPE},
            "band_modes": {"leading": defs.TILE_BAND_MODE_LEADING, "batch": defs.TILE_BAND_MODE_BATCH,
                           "time_major_batch": defs.TILE_BAND_MODE_TIME_MAJOR_BATCH,
                           "trailing": defs.TILE_BAND_MODE_TRAILING,
                           "axis_base": defs.TILE_BAND_MODE_AXIS_BASE},
        },
        "tile_axes": {
            "height_or_length": TILE_AXIS_HEIGHT_OR_LENGTH,
            "hw": TILE_AXIS_HW,
            "none": TILE_AXIS_NONE,
            "width_reserved": TILE_AXIS_WIDTH,
        },
        "section_types": {
            "index_pool": defs.SEC_INDEX_POOL,
            "memory": defs.SEC_MEMORY,
            "op_attributes": defs.SEC_OP_ATTRIBUTES,
            "ops": defs.SEC_OPS,
            "quant_params": defs.SEC_QUANT_PARAMS,
            "shape_pool": defs.SEC_SHAPE_POOL,
            "state": defs.SEC_STATE,
            "subgraphs": defs.SEC_SUBGRAPHS,
            "stages": defs.SEC_STAGES,
            "strings": defs.SEC_STRINGS,
            "tensors": defs.SEC_TENSORS,
            "tile_plans": defs.SEC_TILE_PLANS,
            "weight_blocks": defs.SEC_WEIGHT_BLOCKS,
            "weights": defs.SEC_WEIGHTS,
        },
    }


def encoded_package() -> str:
    return json.dumps(schema_package(), indent=2, sort_keys=True) + "\n"


def artifact_main(encoded: str, name: str) -> int:
    """Print the artifact, write it with --output PATH, or compare it with --check PATH."""
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", type=Path, metavar="PATH")
    group.add_argument("--output", type=Path, metavar="PATH")
    args = parser.parse_args()
    if args.check:
        if not args.check.is_file() or args.check.read_text() != encoded:
            parser.error(f"{name} artifact is stale: {args.check}")
        print(f"{name.capitalize()} artifact is current: {args.check}")
    elif args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    else:
        print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(artifact_main(encoded_package(), "schema"))
