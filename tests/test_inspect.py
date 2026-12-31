"""Inspection preserves source metadata and never executes model code."""

import json
import re
import struct
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from click.testing import CliRunner
from onnx import TensorProto, helper, numpy_helper

from tigris import TILE_AXIS_HW
from tigris.cli import cli
from tigris.emitters.binary import defs
from tigris.emitters.binary.reader import read_binary_plan
from tigris.inspection import inspect_file

from conftest import save_onnx, section_entries


FIXTURES = Path(__file__).parent / "schema_compat"
TFLITE_OPS = Path(__file__).parent / "fixtures" / "tflite" / "ops"


def test_onnx_original_graph(linear_3op_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Inspection must not infer shapes or load external weights")

    monkeypatch.setattr(onnx.shape_inference, "infer_shapes", forbidden)
    monkeypatch.setattr(onnx, "load_external_data_for_model", forbidden)
    report = inspect_file(linear_3op_path)
    assert report["format"] == "onnx"
    assert report["operator_counts"] == {"Add": 2, "Relu": 1}
    assert report["graph"]["value_info"] == []
    assert report["graph"]["inputs"][0]["shape"] == [1, 64]
    assert report["graph"]["initializers"][0]["size_bytes"] == 256
    assert report["graph"]["operators"][1]["inputs"] == ["t0", "w0"]


def test_symbolic_unknown_scalar_and_external_data(tmp_path):
    x = helper.make_tensor_value_info("[red]x[/red]", TensorProto.FLOAT, ["batch", None, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, None)
    scalar = helper.make_tensor_value_info("scalar", TensorProto.INT64, [])
    weight = TensorProto(name="weight", data_type=TensorProto.FLOAT, dims=[3])
    weight.data_location = TensorProto.EXTERNAL
    item = weight.external_data.add()
    item.key, item.value = "location", "missing-weights.bin"
    model = helper.make_model(helper.make_graph([], "[bold]graph[/bold]", [x], [y, scalar], [weight]))
    path = tmp_path / "not-an-onnx-extension.tgrs"
    path.write_bytes(model.SerializeToString())
    report = inspect_file(path)
    assert report["format"] == "onnx"
    assert report["graph"]["inputs"][0]["shape"] == ["batch", None, 3]
    assert [tensor["shape"] for tensor in report["graph"]["outputs"]] == [None, []]
    assert report["graph"]["initializers"][0]["storage"] == "external"
    result = CliRunner().invoke(cli, ["inspect", str(path)])
    assert result.exit_code == 0, result.output
    assert "[red]x[/red]" in result.output
    assert "[bold]graph[/bold]" in result.output
    assert "unknown shape" in result.output


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.tgrs")), ids=lambda path: path.stem)
def test_supported_schemas_and_json(path):
    report = inspect_file(path)
    assert report["format"] == "tgrs"
    assert report["file_size_bytes"] == path.stat().st_size
    assert report["plan"]["ops"]
    result = CliRunner().invoke(cli, ["inspect", str(path), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == report
    verbose = CliRunner().invoke(cli, ["inspect", str(path), "-v"])
    assert verbose.exit_code == 0, verbose.output
    assert "stored tensors" in verbose.output


def test_tile_records_list_the_fields_their_schema_states(tmp_path):
    """Version 2 of the document lists each tile record by the fields its schema states."""
    from tigris.analysis.plan_graph import graph_from_plan

    data = (FIXTURES / "schema-v11-scheduled-peak.tgrs").read_bytes()
    report = inspect_file(FIXTURES / "schema-v11-scheduled-peak.tgrs")
    assert report["inspection_version"] == 2
    (tile,) = report["plan"]["tile_plans"]
    assert (tile["input_band_extent"], tile["output_band_extent"], tile["tile_extent"],
            tile["num_tiles"], tile["original_extent"], tile["halo"],
            tile["band_axis"]) == (0, 1, 1, 7, 7, 2, 1)
    assert (tile["band_kind"], tile["band_mode"]) == (defs.TILE_BAND_KIND_STRIPE, 0)
    assert not {"tile_height", "original_height", "receptive_field", "overhead_bytes"} & set(tile)

    # The same plan at schema 10: its one record's first 32 bytes are the schema 10 record.
    older = bytearray(data)
    struct.pack_into("<I", older, 4, 10)
    entries = section_entries(older)
    # Below schema 11 a height stripe states its band in input rows.
    struct.pack_into("<II", older, entries[defs.SEC_TILE_PLANS][1] + 4, 1, 0)
    struct.pack_into("<II", older, entries[defs.SEC_MEMORY][0], 0, 0)
    path = tmp_path / "schema-10.tgrs"
    path.write_bytes(bytes(older))
    (tile,) = inspect_file(path)["plan"]["tile_plans"]
    assert tile["input_band_extent"] == 1
    assert [tile[key] for key in ("tile_extent", "num_tiles", "original_extent", "halo",
                                  "band_axis", "band_kind", "band_mode")] == [None] * 7
    read = graph_from_plan(read_binary_plan(bytes(older))).stages[0].tile_plan
    assert (read.tile_height, read.num_tiles, read.original_height) == (1, 0, 0)
    verbose = CliRunner().invoke(cli, ["inspect", str(path), "-v"])
    assert verbose.exit_code == 0, verbose.output
    assert "tiled, axis 1" in verbose.output

    (legacy,) = inspect_file(FIXTURES / "schema-v5-conv1d-axis.tgrs")["plan"]["tile_plans"]
    assert (legacy["tile_height"], legacy["num_tiles"], legacy["receptive_field"]) == (49, 6, 3)


def test_a_layout_conversion_counts_the_compilers_band(tmp_path):
    from tigris.pipeline import plan_model
    from tigris.emitters.binary.writer import emit_binary_bytes

    shape = [1, 4096, 8]
    source = save_onnx(tmp_path, "softmax", [helper.make_node("Softmax", ["x"], ["y"], axis=-1)],
                       [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
                       [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)])
    compiled = plan_model(str(source), ("32000",))
    path = tmp_path / "softmax.tgrs"
    path.write_bytes(emit_binary_bytes(compiled))
    stages = [[compiled.ops[i].op_type for i in stage.op_indices] for stage in compiled.stages]
    assert stages == [["Transpose"], ["Softmax"], ["Transpose"]]

    result = CliRunner().invoke(cli, ["inspect", str(path), "-v"])
    assert result.exit_code == 0, result.output
    for index in (0, 2):
        tile = compiled.stages[index].tile_plan
        assert tile.tileable and tile.num_tiles > 1
        assert f"{tile.num_tiles} tiles planned, axis {tile.axis}, band sized at run time" in result.output
    softmax = compiled.stages[1].tile_plan
    assert f"{softmax.num_tiles} tiles, axis {softmax.axis}, halo {softmax.halo}" in result.output


def test_a_2d_tile_is_listed_by_its_output_tile(conv_relu_chain_path, tmp_path):
    from tigris.pipeline import plan_model
    from tigris.emitters.binary.writer import emit_binary_bytes

    path = tmp_path / "hw.tgrs"
    path.write_bytes(emit_binary_bytes(plan_model(str(conv_relu_chain_path), ("4K",))))
    result = CliRunner().invoke(cli, ["inspect", str(path), "-v"])
    assert result.exit_code == 0, result.output
    assert "16 tiles of 9 x 9, halo 2" in result.output and "20 tiles of 6 x 8, halo 2" in result.output

    # Below schema 10 the record states the output tile as tile height and tile width.
    older = bytearray((FIXTURES / "schema-v5-conv1d-axis.tgrs").read_bytes())
    record = section_entries(older)[defs.SEC_TILE_PLANS][1]
    struct.pack_into("<B", older, record + 1, TILE_AXIS_HW)
    struct.pack_into("<H", older, record + 20, 7)
    legacy = tmp_path / "schema-5-hw.tgrs"
    legacy.write_bytes(bytes(older))
    (tile,) = inspect_file(legacy)["plan"]["tile_plans"]
    assert (tile["tile_height"], tile["tile_width"], tile["num_tiles"]) == (49, 7, 6)
    result = CliRunner().invoke(cli, ["inspect", str(legacy), "-v"])
    assert result.exit_code == 0, result.output
    assert f"6 tiles of 49 x 7, halo {tile['halo']}" in result.output


def test_plan_detected_by_content(tmp_path):
    path = tmp_path / "plan.onnx"
    path.write_bytes((FIXTURES / "schema-v7-tensor-layout.tgrs").read_bytes())
    report = inspect_file(path)
    assert report["format"] == "tgrs"
    assert {tensor["layout"] for tensor in report["plan"]["tensors"]} == {"NLC", "model order"}


def test_interface_dtype_and_attributes():
    report = inspect_file(FIXTURES / "schema-v6-interface-dtype.tgrs")
    inputs = [report["plan"]["tensors"][index] for index in report["plan"]["model_inputs"]]
    assert any(tensor["dtype"] != tensor["interface_dtype"] for tensor in inputs)
    report = inspect_file(FIXTURES / "schema-v8-layer-norm.tgrs")
    assert any(attr["type"] == "epsilon" for op in report["plan"]["ops"] for attr in op["attributes"])


def test_every_attribute_kind_is_named_and_decoded(tmp_path):
    from tigris.pipeline import plan_model
    from tigris.emitters.binary.writer import emit_binary_bytes

    attributes = {}
    for name in ("cumsum_exclusive_reverse", "less", "svdf", "float_lstm_time_major_clip", "float_if",
                 "detection_regular", "gelu_approximate", "embedding_table"):
        path = tmp_path / f"{name}.tgrs"
        path.write_bytes(emit_binary_bytes(plan_model(str(TFLITE_OPS / f"{name}.tflite"), ("256K",))))
        for op in inspect_file(path)["plan"]["ops"]:
            attributes.update((attr["type"], attr["values"]) for attr in op["attributes"])
    # GRU comes from ONNX: a batch-first one that applies the reset after its product.
    weights = [numpy_helper.from_array(np.full(shape, 0.1, np.float32), name)
               for name, shape in (("W", (1, 6, 3)), ("R", (1, 6, 2)))]
    source = save_onnx(tmp_path, "gru", [helper.make_node(
        "GRU", ["x", "W", "R"], ["", "h"], hidden_size=2, layout=1, linear_before_reset=1)],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4, 3])],
        [helper.make_tensor_value_info("h", TensorProto.FLOAT, [2, 1, 2])], weights, opset=14)
    (tmp_path / "gru.tgrs").write_bytes(emit_binary_bytes(plan_model(str(source), ("256K",))))
    for op in inspect_file(tmp_path / "gru.tgrs")["plan"]["ops"]:
        attributes.update((attr["type"], attr["values"]) for attr in op["attributes"])
    source = save_onnx(tmp_path, "hard_sigmoid", [helper.make_node(
        "HardSigmoid", ["x"], ["y"], alpha=0.25)],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])])
    (tmp_path / "hard_sigmoid.tgrs").write_bytes(emit_binary_bytes(plan_model(str(source), ("256K",))))
    for op in inspect_file(tmp_path / "hard_sigmoid.tgrs")["plan"]["ops"]:
        attributes.update((attr["type"], attr["values"]) for attr in op["attributes"])
    assert not [kind for kind in attributes if kind.startswith("unknown")]
    assert {name for name, _, _ in defs.OP_ATTR_KINDS.values()} == attributes.keys() | {
        "epsilon", "alpha", "clip_bounds", "pads", "binary_requant", "pool_rounding", "resize_scales"}
    assert attributes["cumsum_options"] == [1, 1]
    assert attributes["comparison_requant"][0] == 8 and len(attributes["comparison_requant"]) == 5
    assert attributes["svdf"][0] == 2
    # Lstm: int32 time_major, then a float32 cell clip; detection: three uint16, two uint8, six float32.
    assert attributes["lstm"] == [1, pytest.approx(0.8)]
    assert attributes["detection"][:5] == [8, 3, 3, 1, 0]
    assert attributes["detection"][5:] == pytest.approx([0.7, 0.45, 10.0, 10.0, 5.0, 5.0])
    assert attributes["subgraphs"] == [1, 2]
    assert attributes["gelu_approximate"] == [1]
    assert attributes["table_shape"] == [32, 16]
    # Gru: int32 time_major, then int32 linear_before_reset.
    assert attributes["gru"] == [0, 1]
    # HardSigmoid: float32 alpha, then beta, ONNX's 0.5 when absent.
    assert attributes["hard_sigmoid"] == [0.25, 0.5]


def test_compressed_metadata_without_decompression(linear_3op_path, tmp_path, monkeypatch):
    import lz4.block
    from tigris.pipeline import plan_model
    from tigris.emitters.binary.writer import emit_binary_bytes

    graph = plan_model(str(linear_3op_path), ("256K",), compress="lz4")
    data = emit_binary_bytes(graph, compress="lz4")
    assert read_binary_plan(data)["weight_blocks"][0]["decompressed"]

    def forbidden(*args, **kwargs):
        pytest.fail("Inspection must not decompress weight blocks")

    monkeypatch.setattr(lz4.block, "decompress", forbidden)
    path = tmp_path / "compressed.tgrs"
    path.write_bytes(data)
    report = inspect_file(path)
    assert report["plan"]["weight_blocks_compression"] == defs.COMPRESS_LZ4
    assert all("decompressed" not in block for block in report["plan"]["weight_blocks"])


@pytest.mark.parametrize("data, message", [
    (b"TGRS", "File too small"),
    (b"", "model is not an ONNX model, a TFLite model, an exported PyTorch program or a plan"),
    (b"not a model", "model is not an ONNX model, a TFLite model, an exported PyTorch program or a plan"),
])
def test_invalid_files_are_cli_errors(tmp_path, data, message):
    path = tmp_path / "model"
    path.write_bytes(data)
    result = CliRunner().invoke(cli, ["inspect", str(path), "--json"])
    assert result.exit_code == 1
    assert message in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("data", [b"", b"not a model"])
@pytest.mark.parametrize("command", [["analyze", "-m", "32K"], ["compile", "-m", "32K"]])
def test_a_file_that_is_no_model_is_a_cli_error(tmp_path, data, command):
    path = tmp_path / "model.onnx"
    path.write_bytes(data)
    result = CliRunner().invoke(cli, [command[0], str(path), *command[1:]])
    assert result.exit_code == 1
    assert result.output.strip().endswith(
        "Error: model.onnx is not an ONNX model, a TFLite model, an exported PyTorch program or a plan")


@pytest.mark.parametrize("data", [b"", b"not a model"])
def test_run_names_what_it_runs_for_a_file_that_is_no_model(tmp_path, data):
    path = tmp_path / "model.onnx"
    path.write_bytes(data)
    result = CliRunner().invoke(cli, ["run", str(path), "--input", "x.bin", "--output", "y.bin"])
    assert result.exit_code == 1
    assert result.output.splitlines() == [
        "Error: model.onnx is not a plan, a TFLite model or an ExecuTorch program"]


def test_run_points_a_model_to_compile(linear_3op_path, tmp_path):
    result = CliRunner().invoke(cli, ["run", str(linear_3op_path), "--input", "x.bin",
                                      "--output", str(tmp_path / "y.bin")])
    assert result.exit_code == 1
    assert result.output.splitlines() == [
        f"Error: {linear_3op_path.name} is an ONNX model; compile it with tigris compile and run "
        f"the plan"]


def test_unsupported_schema(tmp_path):
    data = bytearray((FIXTURES / "schema-v7-tensor-layout.tgrs").read_bytes())
    struct.pack_into("<I", data, 4, 9999)
    path = tmp_path / "future.tgrs"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="Unsupported schema version"):
        inspect_file(path)


def test_bad_tensor_reference(tmp_path):
    data = bytearray((FIXTURES / "schema-v4-transpose.tgrs").read_bytes())
    start = section_entries(data)[defs.SEC_INDEX_POOL][1]
    struct.pack_into("<H", data, start + defs.HEADER_STRUCT.unpack_from(data)[11] * 2, 65534)
    path = tmp_path / "bad.tgrs"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="Invalid tensors reference"):
        inspect_file(path)


def test_tensor_attributes_do_not_include_weight_values(tmp_path):
    value = helper.make_tensor("constant", TensorProto.FLOAT, [2], [123.0, 456.0])
    node = helper.make_node("Constant", [], ["y"], value=value)
    output = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])
    model = helper.make_model(helper.make_graph([node], "constant", [], [output]))
    path = tmp_path / "constant.onnx"
    path.write_bytes(model.SerializeToString())
    report = inspect_file(path)
    attr = report["graph"]["operators"][0]["attributes"][0]
    assert attr["value"]["size_bytes"] == 8
    assert "123.0" not in json.dumps(report)


def test_chain_mode_and_fused_activation(conv_relu_chain_path, tmp_path):
    from tigris.pipeline import plan_model
    from tigris.emitters.binary.writer import emit_binary_bytes

    graph = plan_model(str(conv_relu_chain_path), ("16K",))
    path = tmp_path / "chain.tgrs"
    path.write_bytes(emit_binary_bytes(graph))
    report = inspect_file(path)
    heads = [(index, stage) for index, stage in enumerate(graph.stages)
             if stage.chain_id == index and stage.chain_len >= 2]
    assert heads, "Fixture must exercise a tiled chain"
    for index, head in heads:
        stored = report["plan"]["stages"][index]
        assert bool(stored["flags"] & defs.STAGE_FLAG_LINE_BUFFERED) == head.line_buffered
        result = CliRunner().invoke(cli, ["inspect", str(path), "-v"])
        assert result.exit_code == 0, result.output
        assert ("line buffered" if head.line_buffered else "tile buffered") in result.output
    assert any(op["fused_activation"] == "Relu" for op in report["plan"]["ops"])
    assert "Activation clamp" not in result.output


@pytest.mark.parametrize("compress, storage", [
    (None, "read in place, uncompressed"), ("lz4", "loaded by stage, LZ4")])
def test_inspect_states_how_the_weights_are_read(conv_relu_chain_path, tmp_path, compress, storage):
    from tigris.pipeline import plan_model
    from tigris.emitters.binary.writer import emit_binary_bytes

    path = tmp_path / "chain.tgrs"
    graph = plan_model(str(conv_relu_chain_path), ("16K",), compress=compress)
    path.write_bytes(emit_binary_bytes(graph, compress=compress))
    result = CliRunner().invoke(cli, ["inspect", str(path)], env={"NO_COLOR": "1"})
    assert result.exit_code == 0, result.output
    assert re.search(rf"^  weights .*  {storage}$", result.output, re.M), result.output


def test_nonfinite_attributes_produce_standard_json(tmp_path):
    node = helper.make_node("Custom", ["x"], ["y"], domain="example", alpha=float("inf"))
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
    model = helper.make_model(helper.make_graph([node], "custom", [x], [y]))
    path = tmp_path / "custom.onnx"
    path.write_bytes(model.SerializeToString())
    result = CliRunner().invoke(cli, ["inspect", str(path), "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["operator_counts"] == {"example::Custom": 1}
    assert report["graph"]["operators"][0]["attributes"][0]["value"] == "inf"


@pytest.mark.parametrize("kind, field, value", [
    (defs.SEC_TENSORS, 2, 65535),
    (defs.SEC_WEIGHTS, 1, 0xFFFFFFFF),
])
def test_pool_and_weight_bounds(tmp_path, kind, field, value):
    data = bytearray((FIXTURES / "schema-v6-interface-dtype.tgrs").read_bytes())
    start = section_entries(data)[kind][1]
    record = defs.TENSOR_STRUCT if kind == defs.SEC_TENSORS else defs.WEIGHT_ENTRY_STRUCT
    values = list(record.unpack_from(data, start))
    values[field] = value
    record.pack_into(data, start, *values)
    path = tmp_path / "bad-offset.tgrs"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="Data exceeds section"):
        inspect_file(path)


TFLITE = Path(__file__).parent / "fixtures" / "tflite"


def test_tflite_costs_quantization_and_activations():
    report = inspect_file(TFLITE / "ops" / "conv_bias.tflite")
    # 7x7x6 outputs, each a 3x3x4 dot product.
    assert report["costs"]["operators"] == [
        {"type": "CONV_2D", "count": 1, "weight_bytes": 240, "macs": 7 * 7 * 6 * 3 * 3 * 4}]
    assert report["quantization"] == {"activation_dtypes": ["int8"], "int8_weights": 1,
                                      "per_channel": 1, "asymmetric": 0, "float_islands": 0}
    report = inspect_file(TFLITE / "vww_96_int8.tflite")
    costs = report["costs"]
    assert costs["weight_bytes"] == sum(item["size_bytes"] for item in report["graph"]["initializers"])
    assert costs["macs"] == sum(kind["macs"] for kind in costs["operators"])
    largest = costs["largest_activations"][0]
    assert (largest["shape"], largest["bytes"], largest["step"]) == ([1, 48, 48, 16], 36864, 2)
    assert any(item["step"] is None for item in costs["largest_activations"])
    result = CliRunner().invoke(cli, ["inspect", str(TFLITE / "vww_96_int8.tflite")])
    assert result.exit_code == 0, result.output
    assert "largest activations" in result.output
    assert "int8 weights 27 of 28 per channel, symmetric" in result.output


def test_onnx_costs_mark_undeclared_shapes(conv_relu_chain_path):
    report = inspect_file(conv_relu_chain_path)
    assert report["quantization"] is None
    conv = next(kind for kind in report["costs"]["operators"] if kind["type"] == "Conv")
    # The intermediate shapes are not declared, so the multiply-accumulates are unknown.
    assert conv["macs"] is None and report["costs"]["macs"] is None
    assert conv["weight_bytes"] > 0
    result = CliRunner().invoke(cli, ["inspect", str(conv_relu_chain_path)])
    assert result.exit_code == 0, result.output
    assert re.search(r"Conv +2 +\S+ \S+ +\S+ +\?", result.output)


def test_plan_requirements_name_the_build_limits(tmp_path):
    report = inspect_file(FIXTURES / "schema-v10-state.tgrs")
    needs = report["requirements"]
    assert needs["fast_arena_bytes"] == report["plan"]["budget"]
    assert needs["state_bytes"] == 48
    limits = {item["name"]: item for item in needs["build_limits"]}
    assert limits["TIGRIS_MAX_TENSORS"]["needed"] == len(report["plan"]["tensors"])
    result = CliRunner().invoke(cli, ["inspect", str(FIXTURES / "schema-v10-state.tgrs")])
    assert "default limits suffice" in result.output
    assert "kept between runs" in result.output


def test_qdq_weights_belong_to_the_operator_that_uses_them(qdq_conv_path, tmp_path):
    # Declare the Conv output so its multiply-accumulates are computable.
    model = onnx.load(qdq_conv_path)
    conv = next(node for node in model.graph.node if node.op_type == "Conv")
    model.graph.value_info.append(helper.make_tensor_value_info(conv.output[0], TensorProto.FLOAT, [1, 2, 2, 2]))
    path = tmp_path / "qdq.onnx"
    onnx.save(model, path)
    report = inspect_file(path)
    kinds = {kind["type"]: kind for kind in report["costs"]["operators"]}
    # The weight reaches Conv through QuantizeLinear and DequantizeLinear, and
    # its bytes, scales and zero points count where it is used.
    assert kinds["Conv"]["weight_bytes"] == report["costs"]["weight_bytes"] - kinds["QuantizeLinear"]["weight_bytes"] \
        - kinds["DequantizeLinear"]["weight_bytes"]
    assert kinds["Conv"]["weight_bytes"] >= 2 * 1 * 3 * 3 * 4
    assert kinds["Conv"]["macs"] == 2 * 2 * 2 * 1 * 3 * 3
    names = {item["name"] for item in report["costs"]["activations"]}
    produced_from_constants = {node.output[0] for node in model.graph.node
                               if node.input[0] in {init.name for init in model.graph.initializer}}
    assert not names & produced_from_constants


def test_inspect_lists_five_conversion_reasons_then_counts_the_rest(monkeypatch):
    model = TFLITE / "vww_96_int8.tflite"
    report = inspect_file(model)
    report["unsupported"] = [f"reason {k}" for k in range(7)]
    monkeypatch.setattr(sys.modules["tigris.cli.inspect"], "inspect_file", lambda path: report)
    result = CliRunner().invoke(cli, ["inspect", str(model)])
    assert result.exit_code == 0
    assert "no, 7 reasons" in result.output
    assert "reason 4" in result.output and "reason 5" not in result.output
    assert "and 2 more; --json lists all" in result.output


def test_a_plan_states_its_slow_arena_and_the_one_sram_total(conv_relu_chain_path, tmp_path):
    from tigris.utils import fmt_bytes

    path = tmp_path / "plan.tgrs"
    assert CliRunner().invoke(cli, ["compile", str(conv_relu_chain_path), "-m", "10K+8M", "-o", str(path)]).exit_code == 0
    analyzed = json.loads(CliRunner().invoke(cli, ["analyze", str(conv_relu_chain_path), "-m", "10K+8M", "--json"]).output)
    needs = inspect_file(path)["requirements"]
    assert needs["slow_arena_bytes"] == analyzed["slow"]["peak_bytes"] > 0
    output = CliRunner().invoke(cli, ["inspect", str(path)]).output
    total = fmt_bytes(needs["fast_arena_bytes"] + needs["slow_arena_bytes"])
    assert re.search(rf"slow arena +{re.escape(fmt_bytes(needs['slow_arena_bytes']))}$", output, re.M)
    assert re.search(rf"fast \+ slow +{re.escape(total)} +RAM when one SRAM holds both arenas$", output, re.M)
    assert CliRunner().invoke(cli, ["compile", str(conv_relu_chain_path), "-m", "64K", "-o", str(path)]).exit_code == 0
    assert inspect_file(path)["requirements"]["slow_arena_bytes"] == 0
    untiled = CliRunner().invoke(cli, ["inspect", str(path)]).output
    assert "slow arena" not in untiled and "fast + slow" not in untiled


def test_a_compressed_plan_counts_its_decompression_buffer_in_both_commands(conv_relu_chain_path, tmp_path):
    from tigris.utils import fmt_bytes

    path = tmp_path / "plan.tgrs"
    compiled = CliRunner().invoke(cli, ["compile", str(conv_relu_chain_path), "-m", "24K+8M", "-c", "lz4",
                                        "-o", str(path)])
    assert compiled.exit_code == 0, compiled.output
    needs = inspect_file(path)["requirements"]
    assert needs["decompression_bytes"] > 0
    fast, total = (fmt_bytes(needs["fast_arena_bytes"]),
                   fmt_bytes(needs["fast_arena_bytes"] + needs["slow_arena_bytes"]))
    assert re.search(rf"this plan +{re.escape(fast)} +{re.escape(fmt_bytes(24 * 1024 - needs['fast_arena_bytes']))} headroom$",
                     compiled.output, re.M)
    for output in (compiled.output, CliRunner().invoke(cli, ["inspect", str(path)]).output):
        assert re.search(rf"fast \+ slow +{re.escape(total)} ", output)
