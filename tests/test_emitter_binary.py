"""Tests for the binary plan emitter."""

import hashlib
import struct
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
from click.testing import CliRunner
from onnx import TensorProto, helper, numpy_helper

from tigris import (
    SCHEMA_VERSION,
    SCHEMA_VERSION_SCHEDULED_PEAK,
    SUPPORTED_SCHEMA_VERSIONS,
    TILE_AXIS_HEIGHT_OR_LENGTH,
    TILE_AXIS_HW,
)
from tigris.cli import cli
from tigris.emitters.binary import defs
from tigris.emitters.binary.defs import (
    HEADER_SIZE,
    MAGIC,
    OP_ATTR_AXES,
    OP_ATTR_BINARY_REQUANT,
    OP_ATTR_EPSILON,
    OP_TYPE_MAP,
    TENSOR_FLAG_LINEAR,
    TENSOR_FLAG_MODEL_INPUT,
    TENSOR_FLAG_MODEL_OUTPUT,
    TILE_BAND_KIND_HW,
    TILE_BAND_KIND_LEADING,
    TILE_BAND_KIND_STRIPE,
    TILE_BAND_MODE_LEADING,
)
from tigris.emitters.binary.reader import read_binary_plan
from tigris.emitters.binary.writer import (
    _build_quant_params,
    _build_tile_plans,
    _pack_spatial_attrs,
    emit_binary,
    emit_binary_bytes,
)
from tigris.graph.ir import (
    AnalyzedGraph,
    MemoryBudget,
    OpNode,
    QuantParam,
    Stage,
    TensorInfo,
    TilePlan,
)
from tigris.pipeline import plan_model

from conftest import save_onnx, section_entries


# Quant param pages


def test_v3_quant_data_pages_keep_offsets_in_uint16_range():
    """A large aggregate quant pool uses v3 pages instead of wrapping offsets."""
    large = QuantParam(
        scale=np.full(32768, 0.125, dtype=np.float32),
        zero_point=np.zeros(32768, dtype=np.int32),
        axis=0,
    )
    small = QuantParam(
        scale=np.array([0.25], dtype=np.float32),
        zero_point=np.array([0], dtype=np.int32),
    )
    ag = SimpleNamespace(
        is_quantized=True,
        ops=[],
        tensors=OrderedDict([
            ("large", TensorInfo("large", (32768,), 3, quant=large)),
            ("small", TensorInfo("small", (1,), 3, quant=small)),
        ]),
    )

    section, indices = _build_quant_params(ag)

    assert indices == {"large": 0, "small": 1}
    assert struct.unpack_from("<HH", section, 0) == (2, 2)
    first = struct.unpack_from("<fiHHHH", section, 4)
    second = struct.unpack_from("<fiHHHH", section, 20)
    assert first[2:] == (32768, 0, 32768, 0)
    assert second[2:] == (1, 0, 1, 1)


def test_v3_quant_param_rejects_arrays_that_cannot_fit_one_page():
    too_large = QuantParam(
        scale=np.full(32769, 0.125, dtype=np.float32),
        zero_point=np.zeros(32769, dtype=np.int32),
        axis=0,
    )
    ag = SimpleNamespace(
        is_quantized=True,
        ops=[],
        tensors=OrderedDict([
            ("too_large", TensorInfo("too_large", (32769,), 3, quant=too_large)),
        ]),
    )

    with pytest.raises(ValueError, match="quantization channels for .too_large. exceed the per-param limit \\(32769 > 32768\\)"):
        _build_quant_params(ag)


# Round-trip tests


def test_roundtrip_linear(linear_3op_path, tmp_path):
    ag = plan_model(linear_3op_path)
    out = tmp_path / "test.tgrs"
    emit_binary(ag, out)
    data = out.read_bytes()

    assert data[:4] == MAGIC
    version = struct.unpack_from("<I", data, 4)[0]
    # Every plan carries its scheduled peak, so every plan is written at the newest schema.
    assert version == SCHEMA_VERSION
    assert struct.unpack_from("<I", data, 8)[0] == len(data), "file size"

    plan = read_binary_plan(data)
    assert plan["model_name"] == "linear_3op"
    assert plan["num_ops"] == 3
    assert plan["version"] == SCHEMA_VERSION

    # All activation tensors (non-constant) should be present
    tensor_names = {t["name"] for t in plan["tensors"]}
    assert "input" in tensor_names
    assert "output" in tensor_names

    for t in plan["tensors"]:
        name = t["name"]
        if name in ag.tensors:
            assert t["shape"] == list(ag.tensors[name].shape), f"Shape mismatch for {name}"
            assert t["dtype"] == ag.tensors[name].dtype, f"Dtype mismatch for {name}"
        if name in ag.model_inputs:
            assert t["flags"] & 0x02, f"{name} lacks MODEL_INPUT"
        if name in ag.model_outputs:
            assert t["flags"] & 0x04, f"{name} lacks MODEL_OUTPUT"

    for i, op in enumerate(plan["ops"]):
        assert op["op_type"] == OP_TYPE_MAP[ag.ops[i].op_type], f"op {i} type"

    assert len(plan["model_inputs"]) == 1
    assert len(plan["model_outputs"]) == 1
    assert plan["tensors"][plan["model_inputs"][0]]["name"] == "input"
    assert plan["tensors"][plan["model_outputs"][0]]["name"] == "output"


def test_roundtrip_conv_chain(conv_relu_chain_path):
    ag = plan_model(conv_relu_chain_path, (6144,), chains=False)
    data = emit_binary_bytes(ag)
    plan = read_binary_plan(data)

    assert plan["model_name"] == "conv_relu_chain"
    assert plan["num_ops"] == 2  # Relu absorbed into first Conv

    assert len(ag.stages) >= 2
    assert plan["num_stages"] == len(ag.stages)
    for i, stage in enumerate(plan["stages"]):
        assert stage["peak_bytes"] == ag.stages[i].peak_bytes

    # Check Conv op has spatial attrs
    conv_ops = [op for op in plan["ops"] if op["op_type"] == OP_TYPE_MAP["Conv"]]
    assert len(conv_ops) == 2
    for cop in conv_ops:
        assert cop["spatial"]["kernel_h"] == 3
        assert cop["spatial"]["kernel_w"] == 3
        assert cop["spatial"]["stride_h"] == 1
        assert cop["spatial"]["stride_w"] == 1

    # First Conv should have fused Relu activation
    from tigris.emitters.binary.defs import ACT_RELU
    assert conv_ops[0]["fused_act"] == ACT_RELU


def test_roundtrip_conv_pool(conv_pool_chain_path):
    # This fixture has a feasible 4 KiB tile plan: both Conv stages take 2D tiles, the pool a stripe.
    ag = plan_model(conv_pool_chain_path, (4096,), chains=False)
    data = emit_binary_bytes(ag)
    plan = read_binary_plan(data)

    assert plan["model_name"] == "conv_pool_chain"

    # Find the MaxPool op
    pool_ops = [op for op in plan["ops"] if op["op_type"] == OP_TYPE_MAP["MaxPool"]]
    assert len(pool_ops) == 1
    assert pool_ops[0]["spatial"]["kernel_h"] == 2
    assert pool_ops[0]["spatial"]["stride_h"] == 2

    tiled_stages = [s for s in ag.stages if s.tile_plan is not None]
    assert tiled_stages
    assert plan["num_tile_plans"] == len(tiled_stages)

    for tp_bin, stage in zip(plan["tile_plans"], tiled_stages):
        tp = stage.tile_plan
        assert tp_bin["tileable"] == tp.tileable
        assert tp_bin["axis"] == tp.axis
        assert tp_bin["tile_extent"] == tp.tile_height
        assert tp_bin["output_width_extent"] == tp.tile_width
        assert tp_bin["num_tiles"] == tp.num_tiles
        assert tp_bin["halo"] == tp.halo
        assert tp_bin["original_extent"] == tp.original_height
        assert tp_bin["band_axis"] == tp.band_axis
        assert (tp_bin["band_kind"], tp_bin["band_mode"]) == (tp.band_kind, tp.band_mode)
        assert tp.band_kind == (TILE_BAND_KIND_HW if tp.axis == TILE_AXIS_HW else TILE_BAND_KIND_STRIPE)
    assert [stage.tile_plan.axis for stage in tiled_stages] == [
        TILE_AXIS_HW, TILE_AXIS_HEIGHT_OR_LENGTH, TILE_AXIS_HW]


# Tensor validation


def test_tensor_sizes(conv_relu_chain_path):
    ag = plan_model(conv_relu_chain_path)
    data = emit_binary_bytes(ag)
    plan = read_binary_plan(data)

    for t in plan["tensors"]:
        name = t["name"]
        if name in ag.tensors:
            assert t["size_bytes"] == ag.tensors[name].size_bytes


# Stage and tile plan tests


def test_schema_v5_stage_table_supports_more_than_256_stages():
    stage_count = 300
    tensor_names = [f"value_{index}" for index in range(stage_count + 1)]
    ops = [
        OpNode(
            name=f"relu_{index}",
            op_type="Relu",
            inputs=[tensor_names[index]],
            outputs=[tensor_names[index + 1]],
            step=index,
            stage=index,
        )
        for index in range(stage_count)
    ]
    stages = [
        Stage(
            stage_id=index,
            op_indices=[index],
            input_tensors=[tensor_names[index]],
            output_tensors=[tensor_names[index + 1]],
            peak_bytes=64,
        )
        for index in range(stage_count)
    ]
    graph = AnalyzedGraph(
        model_name="many_stages",
        ops=ops,
        tensors=OrderedDict(
            (name, TensorInfo(name, (1,), 1)) for name in tensor_names
        ),
        model_inputs=[tensor_names[0]],
        model_outputs=[tensor_names[-1]],
        stages=stages,
        budget=MemoryBudget(fast=64),
        peak_memory_bytes=64,
    )

    plan = read_binary_plan(emit_binary_bytes(graph))

    assert plan["num_stages"] == stage_count
    assert [op["stage"] for op in plan["ops"]] == list(range(stage_count))


def test_writer_rejects_reserved_width_axis(conv_pool_chain_path):
    ag = plan_model(conv_pool_chain_path, (4096,), chains=False)
    stage = next(item for item in ag.stages if item.tile_plan is not None)
    stage.tile_plan.axis = 2

    with pytest.raises(ValueError, match="unsupported tile axis 2"):
        emit_binary_bytes(ag)


@pytest.mark.parametrize("kind,mode", [(0, 0), (8, 0), (TILE_BAND_KIND_STRIPE, TILE_BAND_MODE_LEADING),
                                       (TILE_BAND_KIND_LEADING, 0), (TILE_BAND_KIND_LEADING, 16)])
def test_writer_rejects_a_tile_plan_without_a_band_kind(conv_pool_chain_path, kind, mode):
    ag = plan_model(conv_pool_chain_path, (4096,), chains=False)
    stage = next(item for item in ag.stages if item.tile_plan is not None)
    stage.tile_plan.band_kind, stage.tile_plan.band_mode = kind, mode

    with pytest.raises(ValueError, match="states no band kind the runtime runs"):
        emit_binary_bytes(ag)


# All fixtures produce valid binaries


@pytest.mark.parametrize("plan_kind", ["no-budget", "budget", "lz4"])
@pytest.mark.parametrize(
    ("fixture", "model_name", "num_ops", "num_weights"),
    [
        ("linear_3op_path", "linear_3op", 3, 2),
        ("diamond_path", "diamond", 3, 0),
        ("large_activations_path", "large_chain", 5, 0),
        ("conv_relu_chain_path", "conv_relu_chain", 2, 4),
        ("conv_with_flatten_path", "conv_flatten", 3, 2),
        ("conv_pool_chain_path", "conv_pool_chain", 3, 4),
    ],
)
def test_all_fixtures(request, fixture, model_name, num_ops, num_weights, plan_kind):
    path = request.getfixturevalue(fixture)
    if plan_kind == "lz4":
        ag = plan_model(str(path), ("32K",), compress="lz4")
        plan = read_binary_plan(emit_binary_bytes(ag, compress="lz4"))
    else:
        ag = plan_model(path, (8192,) if plan_kind == "budget" else (), chains=False)
        plan = read_binary_plan(emit_binary_bytes(ag))

    assert plan["magic"] == MAGIC
    assert plan["model_name"] == model_name
    assert plan["num_ops"] == len(ag.ops) == num_ops
    assert len(ag.weight_data) == num_weights
    assert plan["num_weights"] == num_weights
    assert len(plan["weights"]) == num_weights
    if plan_kind == "budget":
        assert plan["budget"] == 8192
        assert plan["num_stages"] == len(ag.stages) >= 1
    if plan_kind == "lz4":
        assert (len(plan["weight_blocks"]) > 0) == (num_weights > 0)
        if num_weights:
            assert plan["weight_blocks_compression"] == 1  # LZ4


# Error handling


def test_immutable_supported_schema_fixtures():
    # Each artifact comes from the compiler revision that introduced the
    # corresponding schema and exercises a version-specific wire feature.
    fixtures = (
        (
            4,
            "schema-v4-transpose.tgrs",
            "c6892a319b4ca319dfca2f44cbaf6f0f36fca502cdbd493c52b67f2d2aa03e93",
            0,
            1,
        ),  # 208b322cab7f97c9960c63a8075944374fdfff2c
        (
            5,
            "schema-v5-conv1d-axis.tgrs",
            "7f0ac56ffe4100feb957917e36bace42e34c3236ebd45a7585d2d13a33b030c6",
            0,
            0,
        ),
        (
            6,
            "schema-v6-interface-dtype.tgrs",
            "1af3f363eb98db197898f89d1e1d70b4174b5cbb2356cd54778fce590a5276a9",
            3,
            0,
        ),
        (
            7,
            "schema-v7-tensor-layout.tgrs",
            "6657ccd48dafa81e1f9eeada700d705621a62f3adf61bcbf64b6af943857540f",
            0,
            2,
        ),
        (
            8,
            "schema-v8-layer-norm.tgrs",
            "cb675bf404c94af8f80e854a5d52175efd3e61ce313989b26f68c18dc5152365",
            0,
            3,
        ),
        (
            9,
            "schema-v9-binary-requant.tgrs",
            "856d250b3a6bffbdc99a752813d652d720965abf0ee4aba33e9276847baa22c0",
            3,
            1,
        ),
        (
            10,
            "schema-v10-state.tgrs",
            "fe2148637eeb705040f0aba7f829dbdd0464d21a57b37a871bd8d2f73d478f32",
            0,
            3,
        ),
        (
            11,
            "schema-v11-scheduled-peak.tgrs",
            "f4b2101c500eea2adbe418a990714374e68e7015043d3ffa1cb7997a3309c26b",
            2,
            0,
        ),
        (
            12,
            "schema-v12-quantize-ties-even.tgrs",
            "5a6d60e4790b56e6dfa5a9be217555d43ba199b62edbff387389eff100bcac2b",
            2,
            0,
        ),
    )
    assert tuple(item[0] for item in fixtures) == SUPPORTED_SCHEMA_VERSIONS

    fixture_dir = Path(__file__).parent / "schema_compat"
    for version, filename, digest, quant_params, op_attributes in fixtures:
        data = (fixture_dir / filename).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
        plan = read_binary_plan(data)
        assert plan["version"] == version
        assert len(plan["quant_params"]) == quant_params
        assert len(plan["op_attributes"]) == op_attributes
        if version == 9:
            # The quantized sum states the three pairs that scale its two
            # operands and its result, which is what schema 9 added.
            attribute = plan["op_attributes"][0]
            assert attribute["type"] == OP_ATTR_BINARY_REQUANT
            assert len(attribute["data"]) == 24
        if version == 10:
            # A variable enters and leaves through the state buffer, outside
            # the model's interface, starting from its initial value.
            (entry,) = plan["state"]["entries"]
            assert entry["bytes"] == 48 and plan["state"]["bytes"] == 48
            assert entry["input"] not in plan["model_inputs"]
            assert entry["output"] not in plan["model_outputs"]
            assert entry["initial"] == bytes(48)
        if version == 11:
            # A compressed tiled stage under its budget: seven bands of one of seven rows, halo 2.
            assert plan["scheduled_peak"] == 233
            assert plan["budget"] == 512 - 256
            assert len(plan["weight_blocks"]) == 1
            (tile,) = plan["tile_plans"]
            assert (tile["tile_extent"], tile["num_tiles"], tile["original_extent"],
                    tile["halo"], tile["band_axis"]) == (1, 7, 7, 2, 1)
            assert (tile["band_kind"], tile["band_mode"]) == (TILE_BAND_KIND_STRIPE, 0)
        elif version < SCHEMA_VERSION_SCHEDULED_PEAK:
            assert plan["scheduled_peak"] is None
        if version == 12:
            # An ONNX QDQ model: its float32 input quantizes with ties to even.
            assert plan["flags"] == defs.FLAG_QUANTIZE_TIES_EVEN
            assert plan["quantize_ties_even"]
        else:
            assert plan["flags"] == 0 and not plan["quantize_ties_even"]
        if version == 5:
            assert plan["tile_plans"][0]["axis"] == 1
            assert plan["tile_plans"][0]["num_tiles"] > 1
        if version == 7:
            # Schema 7 records storage order per tensor. The batched matrix
            # product this fixture holds converts its operand to the model's
            # own axis order and converts the result back, so the linear
            # tensors are internal and the boundaries are not.
            linear = [
                t for t in plan["tensors"] if t["flags"] & TENSOR_FLAG_LINEAR
            ]
            assert linear
            boundary = TENSOR_FLAG_MODEL_INPUT | TENSOR_FLAG_MODEL_OUTPUT
            assert not any(t["flags"] & boundary for t in linear)
        if version == 8:
            # Schema 8 opens the attribute section to kinds beyond the
            # Transpose permutation. This fixture carries a normalization
            # whose variance floor is one of them.
            epsilons = [
                a for a in plan["op_attributes"] if a["type"] == OP_ATTR_EPSILON
            ]
            assert len(epsilons) == 1
            assert struct.unpack("<f", epsilons[0]["data"])[0] > 0.0
        if version == 6:
            # A quantized boundary states the float interface the model
            # declares, which is what schema 6 added.
            for index in plan["model_inputs"] + plan["model_outputs"]:
                tensor = plan["tensors"][index]
                assert tensor["dtype"] == 3
                assert tensor["iface_dtype"] == 1


@pytest.mark.parametrize(
    "version",
    [0, 1, max(SUPPORTED_SCHEMA_VERSIONS), max(SUPPORTED_SCHEMA_VERSIONS) + 1],
)
def test_schema_version_validation(linear_3op_path, version):
    ag = plan_model(linear_3op_path)
    data = bytearray(emit_binary_bytes(ag))
    struct.pack_into("<I", data, 4, version)

    if version in SUPPORTED_SCHEMA_VERSIONS:
        assert read_binary_plan(bytes(data))["version"] == version
    else:
        with pytest.raises(ValueError) as exc_info:
            read_binary_plan(bytes(data))
        supported = ", ".join(str(item) for item in SUPPORTED_SCHEMA_VERSIONS)
        assert str(exc_info.value) == (
            f"Unsupported schema version: {version} (expected one of: {supported})"
        )


@pytest.mark.parametrize("version", [2, 3])
def test_schemas_before_4_are_refused(version):
    """Schemas 2 and 3 left operators outside their table unvalidated, and no
    release emitted either, so the reader refuses them as the runtime does."""
    data = bytearray((Path(__file__).parent / "schema_compat" / "schema-v4-transpose.tgrs").read_bytes())
    struct.pack_into("<I", data, 4, version)
    supported = ", ".join(str(item) for item in range(4, SCHEMA_VERSION + 1))
    with pytest.raises(ValueError) as exc_info:
        read_binary_plan(bytes(data))
    assert str(exc_info.value) == (
        f"Unsupported schema version: {version} (expected one of: {supported})"
    )


@pytest.mark.parametrize("compress", [None, "lz4"])
def test_plan_states_its_scheduled_fast_peak(conv_relu_chain_path, compress):
    """The memory section holds the figure the compiler validated against the
    budget, without the decompressed weights."""
    from tigris.analysis.validation import scheduled_fast_peak, validate_memory_plan

    if compress:
        ag = plan_model(str(conv_relu_chain_path), ("16K",), compress="lz4")
    else:
        ag = plan_model(conv_relu_chain_path, (4096,))
    plan = read_binary_plan(emit_binary_bytes(ag, compress=compress))
    assert plan["scheduled_peak"] == scheduled_fast_peak(ag) > 0
    assert plan["scheduled_peak"] == validate_memory_plan(ag).scheduled_peak_bytes
    assert plan["scheduled_peak"] <= plan["budget"]
    assert bool(plan["weight_blocks"]) == bool(compress)


def test_memory_section_belongs_to_schema_11(linear_3op_path):
    data = emit_binary_bytes(plan_model(linear_3op_path, (4096,)))
    entry = section_entries(data)[defs.SEC_MEMORY][0]
    older = bytearray(data)
    struct.pack_into("<I", older, 4, 10)
    with pytest.raises(ValueError, match="Schema 10 plan has a memory section"):
        read_binary_plan(bytes(older))
    # The memory section is the last directory entry, so the sentinel moves up.
    missing = bytearray(data)
    struct.pack_into("<II", missing, entry, 0, 0)
    with pytest.raises(ValueError, match=r"Missing required section type\(s\): \[14\]"):
        read_binary_plan(bytes(missing))
    struct.pack_into("<I", missing, 4, 10)
    assert read_binary_plan(bytes(missing))["scheduled_peak"] is None


def test_missing_required_section_is_rejected_cleanly(linear_3op_path):
    ag = plan_model(linear_3op_path)
    data = bytearray(emit_binary_bytes(ag))
    struct.pack_into("<II", data, HEADER_SIZE, 0, 0)

    with pytest.raises(ValueError, match="Missing required section type"):
        read_binary_plan(bytes(data))


@pytest.fixture
def reader_plan():
    data = bytearray((Path(__file__).parent / "schema_compat" / "schema-v6-interface-dtype.tgrs").read_bytes())
    header = list(defs.HEADER_STRUCT.unpack_from(data))
    return data, header, {kind: start for kind, (_, start) in section_entries(data).items()}


def test_reader_rejects_directory_overlapping_header(reader_plan):
    data, header, _ = reader_plan
    header[3] = HEADER_SIZE - 1
    defs.HEADER_STRUCT.pack_into(data, 0, *header)
    with pytest.raises(ValueError, match="Section directory overlaps header"):
        read_binary_plan(bytes(data))


def test_reader_rejects_section_overlapping_directory(reader_plan):
    data, header, _ = reader_plan
    defs.SECTION_ENTRY_STRUCT.pack_into(data, header[3], defs.SEC_TENSORS,
                                       header[3] + defs.SECTION_ENTRY_SIZE)
    with pytest.raises(ValueError, match="Section overlaps header or directory"):
        read_binary_plan(bytes(data))


@pytest.mark.parametrize("field, kind, size", [
    (4, defs.SEC_TENSORS, defs.TENSOR_SIZE),
    (5, defs.SEC_OPS, defs.OP_SIZE),
    (6, defs.SEC_STAGES, defs.STAGE_SIZE),
    (7, defs.SEC_TILE_PLANS, defs.TILE_PLAN_SIZE),
    (14, defs.SEC_WEIGHTS, defs.WEIGHT_ENTRY_SIZE),
])
def test_reader_rejects_count_crossing_section_end(reader_plan, field, kind, size):
    data, header, sections = reader_plan
    start = sections[kind]
    end = min(offset for offset in sections.values() if offset > start)
    header[field] = (end - start) // size + 1
    assert start + header[field] * size <= len(data)
    defs.HEADER_STRUCT.pack_into(data, 0, *header)
    with pytest.raises(ValueError, match=f"Data exceeds section {kind}"):
        read_binary_plan(bytes(data))


@pytest.mark.parametrize("flags", [0, defs.FLAG_XIP, defs.FLAG_QUANTIZE_TIES_EVEN,
                                   defs.FLAG_XIP | defs.FLAG_QUANTIZE_TIES_EVEN,
                                   defs.FLAG_QUANTIZE_TIES_EVEN | defs.FLAG_QUANTIZE_RECIPROCAL])
def test_reader_accepts_known_header_flags(flags):
    data = bytearray((Path(__file__).parent / "schema_compat" / "schema-v12-quantize-ties-even.tgrs").read_bytes())
    struct.pack_into("<I", data, 44, flags)
    plan = read_binary_plan(bytes(data))
    assert plan["quantize_ties_even"] == bool(flags & defs.FLAG_QUANTIZE_TIES_EVEN)
    assert plan["quantize_reciprocal"] == bool(flags & defs.FLAG_QUANTIZE_RECIPROCAL)


@pytest.mark.parametrize("flags", [0x20, 0x80000000])
def test_reader_rejects_unknown_header_flags_from_schema_12(flags):
    data = bytearray((Path(__file__).parent / "schema_compat" / "schema-v12-quantize-ties-even.tgrs").read_bytes())
    struct.pack_into("<I", data, 44, flags | defs.FLAG_QUANTIZE_TIES_EVEN)
    with pytest.raises(ValueError, match="Unknown header flags"):
        read_binary_plan(bytes(data))


def test_reader_ignores_header_flags_before_schema_12(reader_plan):
    """An older plan rounds ties away from zero, whatever its flags say."""
    data, header, _ = reader_plan
    header[-1] = 0xFFFFFFFE
    defs.HEADER_STRUCT.pack_into(data, 0, *header)
    plan = read_binary_plan(bytes(data))
    assert plan["version"] == 6 and not plan["quantize_ties_even"]


def test_reader_rejects_unterminated_string(reader_plan):
    data, _, sections = reader_plan
    start = sections[defs.SEC_STRINGS]
    end = min(offset for offset in sections.values() if offset > start)
    data[start:end] = b"x" * (end - start)
    assert 0 in data[end:]
    with pytest.raises(ValueError):
        read_binary_plan(bytes(data))


def test_bad_magic():
    data = b"XXXX" + b"\x00" * 100
    try:
        read_binary_plan(data)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "Bad magic" in str(e)


def test_truncated():
    try:
        read_binary_plan(b"TGRS")
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "too small" in str(e)


def test_a_tile_extent_that_does_not_fit_names_the_field_and_the_stage():
    """struct.pack alone would abort the compile with no diagnosis: the writer
    says which field of the 32-bit tile record overflowed on which stage."""
    ag = SimpleNamespace(ops=[], stages=[
        SimpleNamespace(
            stage_id=3,
            op_indices=[],
            tile_plan=TilePlan(
                tileable=True,
                axis=TILE_AXIS_HEIGHT_OR_LENGTH,
                tile_height=1 << 32,
                num_tiles=1,
                original_height=1 << 32,
                tiled_peak_bytes=262_144,
            ),
        ),
    ])

    with pytest.raises(ValueError, match=r"stage 3 tile plan tile_height=4294967296 exceeds uint32"):
        _build_tile_plans(ag)


def _reduce_mean_model(path, shape, axes, keepdims, projected=False):
    """A ReduceMean over *axes*, optionally over a projected sequence.

    A matrix product ahead of the mean is what makes its operand state its own
    axis order, which is the difference between a mean over a sequence's
    tokens and one over a feature map's channels.
    """
    initializers = []
    nodes = []
    source = "input"
    if projected:
        initializers.append(numpy_helper.from_array(
            np.eye(shape[-1], dtype=np.float32), "w"))
        nodes.append(helper.make_node("MatMul", ["input", "w"], ["tokens"]))
        source = "tokens"
    nodes.append(helper.make_node(
        "ReduceMean", [source], ["output"], axes=list(axes),
        keepdims=1 if keepdims else 0, name="pool"))
    collapsed = {a % len(shape) for a in axes}
    if keepdims:
        out_shape = [
            1 if axis in collapsed else extent
            for axis, extent in enumerate(shape)
        ]
    else:
        out_shape = [
            extent for axis, extent in enumerate(shape)
            if axis not in collapsed
        ]
    return save_onnx(path.parent, "reduce_mean", nodes,
                     [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
                     [helper.make_tensor_value_info("output", TensorProto.FLOAT, out_shape)],
                     initializers, opset=17, ir_version=8, check=True, filename=path.name)


def test_a_spatial_mean_over_both_image_axes_becomes_a_global_pool(tmp_path):
    ag = plan_model(_reduce_mean_model(
        tmp_path / "gap.onnx", [1, 4, 8, 8], (2, 3), keepdims=True))
    assert [op.op_type for op in ag.ops] == ["GlobalAveragePool"]


def test_a_mean_over_one_axis_keeps_its_operator_and_states_the_axis(tmp_path):
    ag = plan_model(_reduce_mean_model(
        tmp_path / "tokens.onnx", [1, 12, 8], (1,), keepdims=True,
        projected=True))
    assert "ReduceMean" in [op.op_type for op in ag.ops]
    plan = read_binary_plan(emit_binary_bytes(ag))
    axes = [a for a in plan["op_attributes"] if a["type"] == OP_ATTR_AXES]
    assert len(axes) == 1
    # The operand states its own axis order, so the emitted axis is the one
    # the model named.
    assert list(axes[0]["data"]) == [1]


def test_a_mean_over_a_stored_axis_is_emitted_where_the_runtime_holds_it(
    tmp_path,
):
    """A rank-3 feature map is stored channels-last, so its axis 1 moves.

    The compiler names ONNX axes and the runtime holds serialized ones. A mean
    over the channel axis of an NCL tensor is a mean over the last stored axis,
    and emitting the model's own number would collapse the wrong one.
    """
    ag = plan_model(_reduce_mean_model(
        tmp_path / "channels.onnx", [1, 12, 8], (1,), keepdims=True))
    plan = read_binary_plan(emit_binary_bytes(ag))
    axes = [a for a in plan["op_attributes"] if a["type"] == OP_ATTR_AXES]
    assert len(axes) == 1
    assert list(axes[0]["data"]) == [2]


@pytest.mark.parametrize("attribute, label, count, limit", [
    ("kernel_shape", "kernel", 2, 255), ("strides", "stride", 2, 255),
    ("pads", "padding", 4, 65535), ("dilations", "dilation", 2, 65535),
    ("group", "group count", 1, 65535)])
def test_a_window_attribute_past_its_plan_field_is_refused(attribute, label, count, limit):
    def pack(position, value):
        values = [1] * count
        values[position] = value
        attrs = {"kernel_shape": [1, 1], attribute: values[0] if attribute == "group" else values}
        return _pack_spatial_attrs(OpNode("pool", "MaxPool", ["x"], ["y"], attrs))

    for position in range(count):
        assert limit in defs.SPATIAL_ATTRS_STRUCT.unpack(pack(position, limit))
        for value in (limit + 1, -1):
            with pytest.raises(ValueError) as refused:
                pack(position, value)
            assert str(refused.value) == (
                f"operator 'pool' (MaxPool): {label} {value} is outside 0 to {limit}, "
                "the range a plan can hold")


def test_analyze_and_compile_refuse_a_kernel_past_its_plan_field(tmp_path):
    path = save_onnx(
        tmp_path, "wide", [helper.make_node("Conv", ["x", "w"], ["y"], name="conv")],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 512])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 257])],
        [numpy_helper.from_array(np.ones((1, 1, 256), np.float32), "w")])
    reason = ("operator 'conv' (Conv1D): kernel 256 is outside 0 to 255, "
              "the range a plan can hold")
    plan = tmp_path / "wide.tgrs"

    analyzed = CliRunner().invoke(cli, ["analyze", str(path), "-m", "64K"])
    compiled = CliRunner().invoke(cli, ["compile", str(path), "-m", "64K", "-o", str(plan)])

    assert f"cannot compile: {reason}" in analyzed.output
    assert compiled.exit_code == 1
    assert f"no plan written: {reason}" in compiled.output
    assert not plan.exists()


def _pool_model(path, pool, quantized):
    """A [1, 4, 5, 3] map pooled to [1, 4, 1, 1], optionally wrapped in QDQ."""
    nodes, inits = [], []
    source = "input"
    if quantized:
        inits += [numpy_helper.from_array(np.array(0.05, np.float32), "s"),
                  numpy_helper.from_array(np.array(-3, np.int8), "z")]
        nodes += [helper.make_node("QuantizeLinear", ["input", "s", "z"], ["iq"]),
                  helper.make_node("DequantizeLinear", ["iq", "s", "z"], ["idq"])]
        source = "idq"
    if pool == "AveragePool":
        nodes.append(helper.make_node("AveragePool", [source], ["pooled"],
                                      kernel_shape=[5, 3], strides=[1, 1]))
    else:
        nodes.append(helper.make_node("GlobalAveragePool", [source], ["pooled"]))
    result = "pooled"
    if quantized:
        nodes += [helper.make_node("QuantizeLinear", ["pooled", "s", "z"], ["oq"]),
                  helper.make_node("DequantizeLinear", ["oq", "s", "z"], ["odq"])]
        result = "odq"
    if quantized:
        nodes += [helper.make_node("Flatten", [result], ["flat"], axis=1),
                  helper.make_node("QuantizeLinear", ["flat", "s", "z"], ["fq"]),
                  helper.make_node("DequantizeLinear", ["fq", "s", "z"], ["output"])]
    else:
        nodes.append(helper.make_node("Flatten", [result], ["output"], axis=1))
    return save_onnx(path.parent, "pool", nodes,
                     [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4, 5, 3])],
                     [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4])], inits,
                     ir_version=8, filename=path.name)


def _pool_rounding_records(tmp_path, pool, quantized):
    ag = plan_model(_pool_model(tmp_path / "pool.onnx", pool, quantized))
    assert "GlobalAveragePool" in [op.op_type for op in ag.ops]
    plan = read_binary_plan(emit_binary_bytes(ag))
    return [a for a in plan["op_attributes"] if a["type"] == defs.OP_ATTR_POOL_ROUNDING]


def test_an_int8_whole_map_average_pool_keeps_average_pool_rounding(tmp_path):
    """The rewrite to a global pool must not turn AVERAGE_POOL_2D rounding into
    a mean's: the emitted pool carries the attribute that selects it."""
    records = _pool_rounding_records(tmp_path, "AveragePool", quantized=True)
    assert len(records) == 1
    assert list(records[0]["data"]) == [defs.POOL_ROUNDING_AVERAGE]


def test_a_float_whole_map_average_pool_carries_no_rounding(tmp_path):
    assert _pool_rounding_records(tmp_path, "AveragePool", quantized=False) == []


def test_an_int8_global_average_pool_stays_a_mean(tmp_path):
    assert _pool_rounding_records(tmp_path, "GlobalAveragePool", quantized=True) == []


@pytest.mark.parametrize("name, constants", [("vww_96_int8.tflite", 0),
                                             ("ops/add_constant_channels.tflite", 1)])
def test_quantization_entries_are_only_those_the_plan_reads(name, constants):
    """Convolution weights and biases need no entry: their scales are folded
    into the effective scale of the activation they produce."""
    from tigris.emitters.binary.writer import _build_quant_params

    graph = plan_model(str(Path(__file__).parent / "fixtures" / "tflite" / name), ("256K",))
    _, index = _build_quant_params(graph)
    activations = {n for n, t in graph.tensors.items() if t.quant is not None and not t.is_constant}
    assert activations <= set(index)
    assert len(set(index) - activations) == constants
    assert all(graph.tensors[n].quant is not None for n in index)


@pytest.mark.parametrize("scale, expected", [(0.75 * 2.0 ** -31, (1610612736, -31)),
                                             (0.75 * 2.0 ** -32, (0, 0)),
                                             (2.0 ** -40, (0, 0))])
def test_a_scale_below_the_shift_range_quantizes_to_zero(scale, expected):
    from tigris.emitters.binary.writer import _compute_multiplier_shift

    assert _compute_multiplier_shift(scale) == expected


def test_vww_plan_shifts_stay_within_31_bits():
    """VWW has channels whose effective scale is below 2^-32."""

    graph = plan_model(str(Path(__file__).parent / "fixtures" / "tflite" / "vww_96_int8.tflite"), ("256K",))
    shifts = [s for qp in read_binary_plan(emit_binary_bytes(graph))["quant_params"]
              for s in qp.get("shifts", [])]
    assert shifts and min(shifts) >= -31


def test_attribute_payloads_start_four_byte_aligned(tmp_path):
    """A three-byte transpose permutation ahead of a Pad's int32 pads must not
    leave the pads at an offset the loader refuses."""
    from tigris.emitters.binary.defs import (OP_ATTR_PADS, OP_ATTRIBUTE_SECTION_HEADER_STRUCT,
                                             OP_ATTRIBUTE_STRUCT)
    from tigris.emitters.binary.writer import _build_op_attributes, _op_attribute_records

    path = save_onnx(tmp_path, "aligned",
                     [helper.make_node("Transpose", ["input"], ["moved"], perm=[0, 2, 1]),
                      helper.make_node("Pad", ["moved", "pads"], ["output"])],
                     [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 5])],
                     [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 7, 3])],
                     [numpy_helper.from_array(np.array([0, 1, 0, 0, 1, 0], dtype=np.int64), "pads")],
                     opset=17, ir_version=8)
    graph = plan_model(str(path), ("64K",))
    tensor_idx = {name: i for i, name in enumerate(n for n, t in graph.tensors.items() if not t.is_constant)}
    section = _build_op_attributes(_op_attribute_records(graph, tensor_idx, {}, {}))
    count, _ = OP_ATTRIBUTE_SECTION_HEADER_STRUCT.unpack_from(section)
    entries = [OP_ATTRIBUTE_STRUCT.unpack_from(section, OP_ATTRIBUTE_SECTION_HEADER_STRUCT.size
                                               + k * OP_ATTRIBUTE_STRUCT.size) for k in range(count)]
    assert any(entry[1] == OP_ATTR_PADS for entry in entries)
    assert any(entry[2] % 4 for entry in entries), "the case needs a payload of odd length"
    assert all(entry[3] % 4 == 0 for entry in entries)


def _restore_matmul(graph):
    gemm = next(op for op in graph.ops if op.op_type == "Gemm")
    gemm.op_type = "MatMul"
    return "product (MatMul: 1 runtime input, the runtime takes 2)"


def _fuse_into_softmax(graph):
    next(op for op in graph.ops if op.op_type == "Softmax").attrs["fused_activation"] = "Relu"
    return "scores (Softmax: fused activation Relu is not accepted)"


def _softmax_over_a_constant(graph):
    next(op for op in graph.ops if op.op_type == "Softmax").inputs = ["w"]
    return "scores (Softmax: reads no runtime tensor)"


def _contract_graph(tmp_path):

    path = save_onnx(tmp_path, "contract",
                     [helper.make_node("MatMul", ["input", "w"], ["h"], name="product"),
                      helper.make_node("Softmax", ["h"], ["output"], axis=-1, name="scores")],
                     [helper.make_tensor_value_info("input", TensorProto.FLOAT, [4, 8])],
                     [helper.make_tensor_value_info("output", TensorProto.FLOAT, [4, 8])],
                     [numpy_helper.from_array(np.eye(8, dtype=np.float32), "w")], opset=17,
                     ir_version=8)
    graph = plan_model(str(path), ("64K",))
    return graph


@pytest.mark.parametrize("violate, check", [
    (_restore_matmul, "unsupported operators"),
    (_fuse_into_softmax, "operators outside their runtime contract"),
    (_softmax_over_a_constant, "unsupported operators")])
def test_an_operator_outside_its_contract_row_is_refused_by_name(tmp_path, violate, check):
    """The writer refuses what the loader's contract table refuses, naming the
    operator; operator validation refuses operand counts first, with the
    contract check's reason."""
    from tigris.emitters.binary.writer import _contract_violations, _op_attribute_records

    graph = _contract_graph(tmp_path)
    emit_binary_bytes(graph)
    reason = violate(graph)

    with pytest.raises(ValueError) as refusal:
        emit_binary_bytes(graph)
    assert str(refusal.value) == f"Cannot emit a plan with {check}: " + reason
    tensor_idx = {name: i for i, name in enumerate(n for n, t in graph.tensors.items() if not t.is_constant)}
    assert _contract_violations(graph, tensor_idx, {}, _op_attribute_records(graph, tensor_idx, {}, {})) == [reason]


def test_a_tensor_outside_its_operator_dtype_slots_is_named(tmp_path):
    """Dtype validation refuses this first; the contract check states the same slots."""
    from tigris.emitters.binary.writer import _contract_violations, _op_attribute_records

    graph = _contract_graph(tmp_path)
    graph.tensors["h"].dtype = 6
    tensor_idx = {name: i for i, name in enumerate(n for n, t in graph.tensors.items() if not t.is_constant)}

    assert _contract_violations(graph, tensor_idx, {}, _op_attribute_records(graph, tensor_idx, {}, {})) == [
        "product (Gemm: output 0 has ONNX dtype 6, which its slot does not take)",
        "scores (Softmax: input 0 has ONNX dtype 6, which its slot does not take)"]


def test_an_operator_writing_no_runtime_tensor_is_named(tmp_path):
    """The declared-output check refuses this first; the contract check names it alone."""
    from tigris.emitters.binary.writer import _contract_violations, _op_attribute_records

    graph = _contract_graph(tmp_path)
    next(op for op in graph.ops if op.op_type == "Softmax").outputs = ["w"]
    tensor_idx = {name: i for i, name in enumerate(n for n, t in graph.tensors.items() if not t.is_constant)}

    assert _contract_violations(graph, tensor_idx, {}, _op_attribute_records(graph, tensor_idx, {}, {})) == [
        "scores (Softmax: writes no runtime tensor)"]


@pytest.mark.parametrize("state", [False, True])
def test_tile_wire_layout(tmp_path, state):
    from scripts.contract_cases.common import _state_tile_case
    from scripts.contract_cases.reduction import _tiled_global_reduction_case

    case = _tiled_global_reduction_case()
    if state:
        case = _state_tile_case(case)
    path = tmp_path / "reduction.onnx"
    onnx.save(case.compile_model, path)
    graph = plan_model(str(path), (case.mem_budget,))
    data = emit_binary_bytes(graph)
    plan = read_binary_plan(data)
    tile = next(stage.tile_plan for stage in graph.stages if stage.tile_plan is not None)
    # With or without state the plan is at the newest schema, whose tile record states its tiling.
    assert plan["version"] == SCHEMA_VERSION
    assert plan["tile_plans"] and plan["tile_plans"][0]["num_tiles"] > 1
    # Read the record at its directory offset, independent of the reader.
    start = section_entries(data)[defs.SEC_TILE_PLANS][1]
    fields = struct.unpack_from("<BBH7I3IHBB", data, start)
    assert fields[:3] == (1, 1, 0)
    assert fields[3] == tile.tile_height
    assert fields[4:9] == (0, 0, 0, 0, 0)
    assert fields[9] == tile.tiled_peak_bytes
    # The last byte is the band kind: a global reduction walked along its input.
    assert fields[10:] == (tile.tile_height, tile.num_tiles, tile.original_height,
                           tile.halo, tile.band_axis, defs.TILE_BAND_KIND_BY_INPUT)
    assert defs.TILE_PLAN_V11_SIZE == 48


@pytest.mark.usefixtures("require_host_library")
def test_compact_preserved_axis_transpose(tmp_path):
    from scripts.contract_cases.common import _state_tile_case
    from scripts.contract_cases.movement import _fixed_axis_transpose_case
    from tigris.runtime import Session

    case = _state_tile_case(_fixed_axis_transpose_case())
    source = tmp_path / "transpose.onnx"
    onnx.save(case.compile_model, source)
    outputs = []
    for budget in ("512", "8K"):
        graph = plan_model(str(source), (budget, "16K"))
        path = tmp_path / (budget + ".tgrs")
        path.write_bytes(emit_binary_bytes(graph))
        plan = read_binary_plan(path.read_bytes())
        if budget == "512":
            tile = next(tile for tile in plan["tile_plans"] if tile["tileable"])
            assert tile["input_band_extent"] > 0 and tile["output_band_extent"] == 0
            assert tile["original_extent"] == 17
        with Session(path, slow_capacity=16384) as session:
            outputs.append(session.run(case.inputs)["y"])
    expected = case.inputs["x"].transpose(0, 1, 4, 3, 2)
    assert np.array_equal(outputs[0], expected)
    assert np.array_equal(outputs[1], expected)


@pytest.mark.parametrize("field_offset", [16, 20])
@pytest.mark.usefixtures("require_host_library")
def test_loader_refuses_incomplete_group_geometry(tmp_path, field_offset):
    from scripts.contract_cases.reduction import _grouped_global_reduction_case
    from tigris.runtime import Session, RuntimeError as HostError

    case = _grouped_global_reduction_case(False, True)
    source = tmp_path / "gap.onnx"
    onnx.save(case.compile_model, source)
    graph = plan_model(str(source), (case.mem_budget, "16K"))
    data = bytearray(emit_binary_bytes(graph))
    struct.pack_into("<I", data, section_entries(data)[defs.SEC_TILE_PLANS][1] + field_offset, 0)
    plan = read_binary_plan(data)
    field = "input_channel_group" if field_offset == 16 else "input_spatial_interval"
    assert plan["tile_plans"][0][field] == 0
    path = tmp_path / "incomplete.tgrs"
    path.write_bytes(data)
    with pytest.raises(HostError):
        Session(path)


@pytest.mark.usefixtures("require_host_library")
def test_weights_with_equal_stored_bytes_share_them(tmp_path):
    """A tied embedding: Gather reads E, MatMul reads its transpose, which the
    writer stores in E's own byte order, so the plan holds E once."""
    from tigris.analysis.findings import compute_findings
    from tigris.runtime import Session

    rng = np.random.default_rng(0)
    table = rng.standard_normal((64, 16)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("Gather", ["E", "ids"], ["emb"]),
         helper.make_node("Transpose", ["E"], ["Et"], perm=[1, 0]),
         helper.make_node("MatMul", ["x", "Et"], ["logits"])],
        "tied",
        [helper.make_tensor_value_info("ids", TensorProto.INT64, [1, 4]),
         helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 16])],
        [helper.make_tensor_value_info("emb", TensorProto.FLOAT, [1, 4, 16]),
         helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 64])],
        [numpy_helper.from_array(table, "E")])
    path = tmp_path / "tied.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), path)
    ag = plan_model(str(path), ("8M",))
    data = emit_binary_bytes(ag)
    weights = read_binary_plan(data)["weights"]
    assert len(weights) == 2 and weights[0]["offset"] == weights[1]["offset"]
    assert compute_findings(ag).total_weight_bytes == table.nbytes
    plan = tmp_path / "tied.tgrs"
    plan.write_bytes(data)
    ids = np.array([[3, 63, 0, 17]], np.int64)
    x = rng.standard_normal((1, 16)).astype(np.float32)
    with Session(plan) as session:
        out = session.run({"ids": ids, "x": x})
    np.testing.assert_array_equal(out["emb"].transpose(0, 2, 1), table[ids])
    np.testing.assert_allclose(out["logits"], x @ table.T, rtol=1e-6, atol=1e-6)
