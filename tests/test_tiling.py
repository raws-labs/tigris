"""Tests for tigris.analysis.partition_spatial - op classification, receptive field, tile solver."""

import pytest
import numpy as np
from onnx import TensorProto, helper, numpy_helper

from tigris.graph.ir import AnalyzedGraph, OpNode, Stage, TensorInfo
from tigris.analysis.partition_spatial import (
    TileCategory,
    classify_op,
    compute_receptive_field,
    _stage_tile_axis,
)
from tigris.analysis.validation import validate_memory_plan
from tigris.pipeline import plan_model
from scripts.contract_cases.fixtures import build_tcn

from conftest import save_onnx


def _write_conv1d(path, length=32):
    model_input = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [1, 2, length]
    )
    model_output = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, [1, 3, length]
    )
    weights = numpy_helper.from_array(
        np.linspace(-0.75, 0.75, 18, dtype=np.float32).reshape(3, 2, 3),
        "weights",
    )
    bias = numpy_helper.from_array(
        np.array([0.1, -0.2, 0.3], dtype=np.float32), "bias"
    )
    return save_onnx(path.parent, "conv1d_tiling",
                     [helper.make_node("Conv", ["input", "weights", "bias"], ["output"],
                                       name="conv1d", kernel_shape=[3], pads=[1, 1])],
                     [model_input], [model_output], [weights, bias], opset=17, filename=path.name)


def _write_rank3_pointwise(path, op_type, length=64):
    inputs = [
        helper.make_tensor_value_info(
            "left", TensorProto.FLOAT, [1, 4, length]
        )
    ]
    node_inputs = ["left"]
    if op_type in {"Add", "Mul"}:
        inputs.append(
            helper.make_tensor_value_info(
                "right", TensorProto.FLOAT, [1, 4, length]
            )
        )
        node_inputs.append("right")
    output = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, [1, 4, length]
    )
    return save_onnx(path.parent, f"rank3_{op_type.lower()}",
                     [helper.make_node(op_type, node_inputs, ["output"], name="pointwise")], inputs,
                     [output], opset=17, filename=path.name)


# Op classification


@pytest.mark.parametrize("op_type, category", [
    ("Conv", TileCategory.CONV),
    ("Relu", TileCategory.POINTWISE),
    ("MaxPool", TileCategory.POOL),
    ("AveragePool", TileCategory.POOL),
    # The output has more rows than the input, so the tile loop divides to find the source band.
    ("Resize", TileCategory.UPSAMPLE),
    ("ResizeLinear", TileCategory.UPSAMPLE),
    ("Flatten", TileCategory.UNTILEABLE),
    ("MyCustomOp", TileCategory.UNTILEABLE),
    ("Gemm", TileCategory.UNTILEABLE),
    # No schema v4 height contract.
    ("BatchNormalization", TileCategory.UNTILEABLE),
    ("GlobalAveragePool", TileCategory.UNTILEABLE),
])
def test_classify_op(op_type, category):
    assert classify_op(op_type) == category


# Receptive field computation


_CONV3 = ("Conv", {"kernel_shape": [3, 3], "strides": [1, 1]})


class TestReceptiveField:
    @pytest.mark.parametrize("layers, expected", [
        ([_CONV3], (3, 3)),
        ([_CONV3, _CONV3], (5, 5)),
        # Reversed: conv1 rf=3 j=1, pool(k=2,s=2) rf=4 j=2, conv0 rf=8 j=2.
        ([_CONV3, ("MaxPool", {"kernel_shape": [2, 2], "strides": [2, 2]}), _CONV3], (8, 8)),
        # Effective kernel 2*(3-1)+1 = 5.
        ([("Conv", {"kernel_shape": [3, 3], "strides": [1, 1], "dilations": [2, 2]})], (5, 5)),
        ([_CONV3, ("Relu", {})], (3, 3)),
        ([("Relu", {}), ("Add", {})], (1, 1)),
        ([("Conv", {"kernel_shape": [5, 3], "strides": [2, 1], "dilations": [1, 1]})], (5, 3)),
        # A stride multiplies the extent of every later kernel, so a stride-2 conv
        # before a 3x3 conv reaches 7 input rows and after it only 5.
        ([("Conv", {"kernel_shape": [3, 3], "strides": [2, 2]}), _CONV3], (7, 7)),
        ([_CONV3, ("Conv", {"kernel_shape": [3, 3], "strides": [2, 2]})], (5, 5)),
        # Height and width keep their own strides.
        ([("Conv", {"kernel_shape": [3, 3], "strides": [2, 1]}), _CONV3], (7, 5)),
    ], ids=["conv3x3", "two-conv3x3", "conv-pool-conv", "dilated", "pointwise-passthrough",
            "pointwise-only", "asymmetric", "stride-first", "stride-last", "stride-per-axis"])
    def test_fixed_geometry(self, layers, expected):
        ops = [OpNode(name=f"op{i}", op_type=op_type, inputs=[], outputs=[], attrs=dict(attrs))
               for i, (op_type, attrs) in enumerate(layers)]
        assert compute_receptive_field(ops) == expected

    def test_kernel_inferred_from_weight_when_shape_absent(self):
        """A Conv omitting kernel_shape recovers its 3x3 kernel from the weight.

        Mirrors the emitter's inference so a recomputing chain that drops the
        attribute is not silently treated as a 1x1 kernel (understated halo).
        """
        op = OpNode(name="c", op_type="Conv", inputs=["x", "w"], outputs=["y"],
                    attrs={"strides": [1, 1]})
        # ONNX Conv weight is [out_ch, in_ch/group, kH, kW].
        rf_h, rf_w = compute_receptive_field([op], {"w": (8, 4, 3, 3)})
        assert rf_h == 3
        assert rf_w == 3

    def test_kernel_shape_absent_without_weights_falls_back_to_1(self):
        """Negative control: no weight_shapes keeps the prior 1x1 fallback."""
        op = OpNode(name="c", op_type="Conv", inputs=["x", "w"], outputs=["y"],
                    attrs={"strides": [1, 1]})
        rf_h, rf_w = compute_receptive_field([op])
        assert rf_h == 1
        assert rf_w == 1


# Integration: full pipeline with ONNX fixtures


class TestTilingIntegration:
    def test_spatial_stages_get_exact_tile_plans(self, conv_relu_chain_path, conv_pool_chain_path):
        """Each stage holds one spatial op and tiles on that op's own receptive field."""
        for path, budget, expected in [
            (conv_relu_chain_path, 1024, [(2, 60, 2, 3), (2, 98, 2, 3)]),
            (conv_pool_chain_path, 512, [(1, 150, 2, 3), (1, 75, 1, 2), (1, 91, 2, 3)]),
        ]:
            ag = plan_model(path, (budget,))
            plans = [s.tile_plan for s in ag.stages]
            assert all(tp is not None and tp.tileable for tp in plans)
            assert [(tp.tile_height, tp.num_tiles, tp.halo, tp.receptive_field)
                    for tp in plans] == expected

    def test_untileable_stage_flagged(self, conv_with_flatten_path):
        """At 256 B the Flatten stage has no tile plan: every operator bands,
        but its smallest band is larger than the budget."""
        ag = plan_model(conv_with_flatten_path, (256,))

        flatten = next(s for s in ag.stages if ag.ops[s.op_indices[0]].op_type == "Flatten")
        assert not flatten.tile_plan.tileable
        assert flatten.tile_plan.untileable_ops == []
        assert flatten.tile_plan.min_tile_bytes > 256

    def test_no_tiling_when_fits(self, conv_relu_chain_path):
        """With a large budget, no stages should need tiling."""
        ag = plan_model(conv_relu_chain_path, (10 * 1024 * 1024,))

        # No stage should have a tile plan
        for s in ag.stages:
            assert s.tile_plan is None

    def test_conv1d_uses_serialized_length_axis(self, tmp_path):
        ag = plan_model(_write_conv1d(tmp_path / "conv1d.onnx"), (128,))

        assert len(ag.stages) == 1
        tile_plan = ag.stages[0].tile_plan
        assert tile_plan is not None
        assert tile_plan.tileable
        assert tile_plan.axis == 1
        assert tile_plan.original_height == 32
        assert tile_plan.num_tiles > 1

    @pytest.mark.parametrize("op_type", ["Tanh", "Sigmoid", "Add", "Mul"])
    def test_rank3_pointwise_uses_serialized_length_axis(
        self, tmp_path, op_type
    ):
        model = _write_rank3_pointwise(
            tmp_path / f"rank3_{op_type.lower()}.onnx", op_type
        )
        ag = plan_model(model, (256,))

        assert len(ag.stages) == 1
        tile_plan = ag.stages[0].tile_plan
        assert tile_plan is not None
        assert tile_plan.tileable
        assert tile_plan.axis == 1
        assert tile_plan.original_height == 64
        assert tile_plan.num_tiles > 1

    @pytest.mark.parametrize("op_type", ["Relu", "Relu6", "Sigmoid", "Tanh"])
    def test_rank3_unary_may_compose_with_one_conv1d(self, op_type):
        ops = [
            OpNode("conv", "Conv1D", ["input"], ["mid"]),
            OpNode("pointwise", op_type, ["mid"], ["output"]),
        ]
        graph = AnalyzedGraph(
            ops=ops,
            stages=[
                Stage(
                    stage_id=0,
                    op_indices=[0, 1],
                    input_tensors=["input"],
                    output_tensors=["output"],
                )
            ],
            tensors={
                name: TensorInfo(name, (1, 4, 64), TensorProto.FLOAT)
                for name in ("input", "mid", "output")
            },
        )

        assert _stage_tile_axis(graph, graph.stages[0], ops) == 1

    @pytest.mark.parametrize("op_type", ["Add", "Mul"])
    def test_rank3_binary_does_not_compose_with_conv1d(self, op_type):
        ops = [
            OpNode("conv", "Conv1D", ["input"], ["mid"]),
            OpNode("binary", op_type, ["mid", "residual"], ["output"]),
        ]
        stage = Stage(
            stage_id=0,
            op_indices=[0, 1],
            input_tensors=["input", "residual"],
            output_tensors=["output"],
        )
        graph = AnalyzedGraph(
            ops=ops,
            stages=[stage],
            tensors={
                name: TensorInfo(name, (1, 4, 64), TensorProto.FLOAT)
                for name in ("input", "mid", "residual", "output")
            },
        )

        assert _stage_tile_axis(graph, stage, ops) == 0

    def test_rank3_concat_remains_untileable(self):
        op = OpNode("concat", "Concat", ["left", "right"], ["output"])
        stage = Stage(
            stage_id=0,
            op_indices=[0],
            input_tensors=["left", "right"],
            output_tensors=["output"],
        )
        graph = AnalyzedGraph(
            ops=[op],
            stages=[stage],
            tensors={
                "left": TensorInfo("left", (1, 2, 64), TensorProto.FLOAT),
                "right": TensorInfo("right", (1, 2, 64), TensorProto.FLOAT),
                "output": TensorInfo("output", (1, 4, 64), TensorProto.FLOAT),
            },
        )

        assert _stage_tile_axis(graph, stage, [op]) == 0

    def test_tcn_rank3_pointwise_stages_fit_16k(self, tmp_path):
        model_path = tmp_path / "tcn.onnx"
        model_path.write_bytes(build_tcn().SerializeToString())

        ag = plan_model(model_path, (16 * 1024,))
        pointwise = {"Tanh", "Sigmoid", "Mul"}
        placed = set()
        for stage in ag.stages:
            held = {ag.ops[i].op_type for i in stage.op_indices} & pointwise
            if not held:
                continue
            placed |= held
            if stage.peak_bytes <= 16 * 1024:
                continue
            # Which ops share a stage is the partitioner's call; that an
            # oversized one carries a tile plan is not.
            assert stage.tile_plan is not None and stage.tile_plan.tileable, (
                f"stage {stage.stage_id} holds {sorted(held)} over budget "
                "without a tile plan"
            )
        assert placed == pointwise

        validation = validate_memory_plan(ag)
        assert validation.feasible, [issue.describe() for issue in validation.issues]
        assert validation.scheduled_peak_bytes <= 16 * 1024


class TestOversizedStagesCarryTilePlan:
    def test_oversized_stages_carry_tile_plan(self, conv_relu_chain_path):
        ag = plan_model(conv_relu_chain_path, (1024,))

        tiled = [s for s in ag.stages if s.tile_plan is not None]
        assert len(tiled) == 2
        for s in tiled:
            assert s.tile_plan.tileable
            assert s.tile_plan.tile_height > 0
            assert s.tile_plan.halo > 0


def _gated_map_path(tmp_path, channels=16, side=12):
    """GlobalAveragePool -> 1x1 Conv -> Sigmoid gates the map it came from."""
    weight = np.full((channels, channels, 1, 1), 0.1, dtype=np.float32)
    return save_onnx(tmp_path, "gated_map",
                     [helper.make_node("GlobalAveragePool", ["input"], ["pooled"]),
                      helper.make_node("Conv", ["pooled", "w"], ["fc"], kernel_shape=[1, 1]),
                      helper.make_node("Sigmoid", ["fc"], ["gate"]),
                      helper.make_node("Mul", ["gate", "input"], ["output"])],
                     [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, channels, side, side])],
                     [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, channels, side, side])],
                     [numpy_helper.from_array(weight, "w")], ir_version=8)


def test_per_channel_operand_stage_is_banded_over_the_full_operand(tmp_path):
    """The gate is one row high and listed first; the band runs over the map."""
    from tigris import TILE_AXIS_HEIGHT_OR_LENGTH

    ag = plan_model(str(_gated_map_path(tmp_path)), ("2K",))
    stage = next(s for s in ag.stages
                 if any(ag.ops[i].op_type == "Mul" for i in s.op_indices))
    plan = stage.tile_plan
    assert plan is not None and plan.tileable
    assert plan.axis == TILE_AXIS_HEIGHT_OR_LENGTH and plan.tile_width == 0
    assert plan.original_height == 12 and plan.num_tiles > 1
    assert stage.chain_id == 0xFFFF


def test_half_pixel_bilinear_band_reaches_one_row_further():
    """Half-pixel places output row o at (o + 0.5) / s - 0.5, a row ahead of o / s."""
    half = OpNode(name="up", op_type="ResizeLinear", inputs=["x"], outputs=["y"],
                  attrs={"coordinate_transformation_mode": "half_pixel"})
    asym = OpNode(name="up", op_type="ResizeLinear", inputs=["x"], outputs=["y"],
                  attrs={"coordinate_transformation_mode": "asymmetric"})
    nearest = OpNode(name="up", op_type="Resize", inputs=["x"], outputs=["y"])
    assert compute_receptive_field([half]) == (3, 3)
    assert compute_receptive_field([asym]) == (2, 2)
    assert compute_receptive_field([nearest]) == (1, 1)


_BAND_KINDS = ["ReduceMean", "ReduceMax", "ReduceMin", "ReduceSum", "ReduceAll",
               "CumSum", "ArgMax", "ArgMin", "Gather", "GatherND", "EmbeddingLookup",
               "StridedSlice", "MirrorPad", "ReverseV2", "DynamicUpdateSlice"]


# The ReduceAll case has no quantized variant.
@pytest.mark.parametrize("quantized, kind", [
    (quantized, kind) for quantized in (False, True) for kind in _BAND_KINDS
    if not (quantized and kind == "ReduceAll")
])
def test_independent_operator_band_fits_256_bytes(tmp_path, kind, quantized):
    import onnx
    from scripts.contract_cases.movement import _movement_case
    from scripts.contract_cases.reduction import _arg_case, _reduce_all_case, _reduction_case

    if kind in {"ArgMax", "ArgMin"}:
        case = _arg_case(kind, 2, quantized, True, tiled=True)
    elif kind == "ReduceAll":
        case = _reduce_all_case(2, True, tiled=True)
    elif kind in {"ReduceMean", "ReduceMax", "ReduceMin", "ReduceSum", "CumSum"}:
        case = _reduction_case(kind, 2, quantized=quantized, tiled=True)
    else:
        case = _movement_case(kind, quantized, 2 if kind == "Gather" else 0, tiled=True)
    path = tmp_path / "band.onnx"
    onnx.save(case.compile_model, path)
    graph = plan_model(str(path), ("256", "16K"))
    stage = next(s for s in graph.stages if any(graph.ops[i].op_type == kind for i in s.op_indices))
    assert stage.tile_plan and stage.tile_plan.tileable and stage.tile_plan.num_tiles > 1
    assert stage.tile_plan.tiled_peak_bytes <= 256
    assert validate_memory_plan(graph).feasible


@pytest.mark.parametrize("kind", ["ReduceMax", "ReduceMin", "ReduceSum", "CumSum", "ArgMax", "ArgMin",
                                  "Gather", "GatherND", "EmbeddingLookup", "StridedSlice", "MirrorPad",
                                  "ReverseV2", "DynamicUpdateSlice"])
def test_band_cannot_cut_a_reduced_indexed_or_modified_axis(kind):
    from tigris.analysis.partition_spatial import _independent_band
    from tigris.graph.ir import Layout

    tensors = {name: TensorInfo(name, (2, 7, 4), dtype=1, layout=Layout.LINEAR) for name in ("x", "y", "u")}
    tensors["indices"] = TensorInfo("indices", (7,), dtype=6, is_constant=True)
    attributes = {"axes": [1]}
    inputs = ["x"]
    if kind in {"Gather", "EmbeddingLookup"}:
        attributes = {"movement": [1, 0, 1, 7]}
        inputs.append("indices")
    elif kind == "GatherND":
        attributes = {"movement": [2, 7, 2]}
        inputs.append("indices")
    elif kind == "StridedSlice":
        attributes = {"movement": [0, 2, 1, 0, 7, 2, 0, 4, 1]}
    elif kind == "MirrorPad":
        attributes = {"movement": [0, 0, 0, 1, 1, 0, 0]}
    elif kind == "ReverseV2":
        attributes = {"movement": [2]}
    elif kind == "DynamicUpdateSlice":
        attributes = {"movement": [0, 1, 0, 2, 6, 4]}
        inputs.append("u")
    op = OpNode("band", kind, inputs, ["y"], attrs=attributes)
    graph = AnalyzedGraph(tensors=tensors, ops=[op])
    assert not _independent_band(graph, op)
    assert not _independent_band(graph, op, row_tiled=False)


@pytest.mark.parametrize("source,target,expected", [
    ((2, 11, 12), (2, 33, 4), (2, 11, 12, 33, 4, 1)),
    ((2, 33, 4), (2, 11, 12), (2, 33, 4, 11, 12, 1)),
    ((1, 3, 3, 8), (1, 3, 3, 2, 2, 2), (1, 3, 24, 3, 24, 1)),
    ((1, 6, 6, 4), (1, 36, 4), (1, 6, 24, 36, 4, 1)),
    ((1, 6, 6, 4), (36, 1, 4), (1, 6, 24, 36, 4, 1)),
    ((36, 1, 4), (1, 6, 6, 4), (1, 36, 4, 6, 24, 0)),
    ((1, 1, 6, 6, 4), (36, 1, 4), (1, 6, 24, 36, 4, 2)),
])
def test_reshape_band_mapping(source, target, expected):
    from tigris.analysis.partition_spatial import _reshape_band
    from tigris.graph.ir import Layout, Stage

    graph = AnalyzedGraph(tensors={name: TensorInfo(name, shape, dtype=1, layout=Layout.LINEAR)
                                  for name, shape in (("x", source), ("y", target))},
                          ops=[OpNode("reshape", "Reshape", ["x"], ["y"])])
    stage = Stage(0, [0], ["x"], ["y"])
    assert _reshape_band(graph, stage) == expected
    stage.chain_len = 2
    stage.chain_id = 0
    assert _reshape_band(graph, stage) is None
    stage.chain_len = 0
    graph.tensors["x"].layout = Layout.SPATIAL
    assert _reshape_band(graph, stage) is None


def test_reshape_band_solver_preserves_integral_endpoints():
    from tigris.analysis.partition_spatial import _reshape_tile_for_bytes

    mapping = (2, 33, 4, 11, 12, 1)
    plan = _reshape_tile_for_bytes(mapping, 256, 4)
    assert plan.tileable and plan.tile_height == 6 and plan.num_tiles == 6
    assert plan.original_height == 33 and plan.band_axis == 1
    assert plan.tiled_peak_bytes == 192
    for start in range(0, 33, plan.tile_height):
        end = min(33, start + plan.tile_height)
        assert start * 4 % 12 == 0 and end * 4 % 12 == 0
    refused = _reshape_tile_for_bytes(mapping, 95, 4)
    assert not refused.tileable and refused.min_tile_bytes == 96


@pytest.mark.parametrize("source,target,expected", [
    ((2, 3, 4), (3, 2, 4), (1, 2, 12, 3, 8, 0)),
    ((3, 2, 4), (2, 3, 4), (1, 3, 8, 2, 12, 0)),
])
def test_reshape_refuses_strided_intervals_as_contiguous(source, target, expected):
    from tigris.analysis.partition_spatial import _reshape_band, _reshape_tile_for_bytes
    from tigris.graph.ir import Layout, Stage

    graph = AnalyzedGraph(tensors={name: TensorInfo(name, shape, dtype=1, layout=Layout.LINEAR)
                                  for name, shape in (("x", source), ("y", target))},
                          ops=[OpNode("reshape", "Reshape", ["x"], ["y"])])
    mapping = _reshape_band(graph, Stage(0, [0], ["x"], ["y"]))
    # Axis 1 has multiple leading blocks on each side. Only whole axis-0
    # intervals are contiguous, and their first integral band is the tensor.
    assert mapping == expected
    assert not _reshape_tile_for_bytes(mapping, 64, 4).tileable


def test_contiguous_reshape_rounds_bands_to_integral_endpoints():
    from tigris.analysis.partition_spatial import _reshape_tile_for_bytes

    mapping = (1, 36, 4, 6, 24, 0)
    plan = _reshape_tile_for_bytes(mapping, 255, 4)
    assert plan.tileable and plan.tile_height == 12 and plan.num_tiles == 3
    for start in range(0, 36, plan.tile_height):
        assert start * 4 % 24 == 0
        assert min(36, start + plan.tile_height) * 4 % 24 == 0
    assert not _reshape_tile_for_bytes(mapping, 95, 4).tileable


@pytest.mark.parametrize("kind", ["ReduceMean", "ReduceMax", "ReduceMin", "ReduceSum", "ReduceAll",
                                  "CumSum", "ArgMax", "ArgMin", "Gather", "GatherND", "EmbeddingLookup",
                                  "StridedSlice", "MirrorPad", "ReverseV2", "DynamicUpdateSlice"])
def test_leading_independent_operator_band(kind):
    from tigris.analysis.partition_spatial import (
        _independent_band, _leading_band_axis, _leading_view, _solve_row_tile)
    from tigris.graph.ir import Layout, Stage

    shape = (1, 1, 37, 1, 4) if kind in {"GatherND", "EmbeddingLookup"} else (37, 1, 4)
    rank = len(shape)
    tensors = {n: TensorInfo(n, shape, dtype=1, layout=Layout.LINEAR) for n in ("x", "y", "u")}
    tensors["indices"] = TensorInfo("indices", (1,), dtype=6, is_constant=True)
    inputs, attrs = ["x"], {"axes": [rank - 1]}
    if kind in {"Gather", "EmbeddingLookup"}:
        attrs = {"movement": [2 if kind == "Gather" else 0, 0, 1, 1]}
        inputs.append("indices")
    elif kind == "GatherND":
        attrs = {"movement": [3, 1, 1, 2]}
        inputs.append("indices")
    elif kind == "StridedSlice":
        attrs = {"movement": [0, 37, 1, 0, 1, 1, 0, 4, 1]}
    elif kind == "MirrorPad":
        attrs = {"movement": [0, 0, 0, 0, 0, 0, 0]}
    elif kind == "ReverseV2":
        attrs = {"movement": [4]}
    elif kind == "DynamicUpdateSlice":
        attrs = {"movement": [0, 0, 0, 37, 1, 4]}
        inputs.append("u")
    op = OpNode("band", kind, inputs, ["y"], attrs=attrs)
    graph = AnalyzedGraph(tensors=tensors, ops=[op])
    assert _independent_band(graph, op, leading=True)
    stage = Stage(0, [0], [n for n in inputs if n != "indices"], ["y"])
    tile = _solve_row_tile(graph, stage, [op], 256, _leading_view,
                           band_axis=_leading_band_axis(graph, op, 1))
    assert tile.tileable and tile.original_height == 37 and tile.num_tiles > 1
    assert tile.band_axis == rank - 3
    assert tile.tiled_peak_bytes <= 256
    tensors["y"].shape = (2, *shape[1:])
    assert not _independent_band(graph, op, leading=True)


@pytest.mark.parametrize("kind", ["ReduceMean", "ReduceMax", "ReduceMin", "ReduceSum", "ReduceAll",
                                  "CumSum", "ArgMax", "ArgMin", "ReverseV2"])
def test_leading_band_cannot_cut_the_operator_axis(kind):
    from tigris.analysis.partition_spatial import _independent_band
    from tigris.graph.ir import Layout

    tensors = {n: TensorInfo(n, (37, 1, 4), dtype=1, layout=Layout.LINEAR) for n in ("x", "y")}
    attrs = {"movement": [1]} if kind == "ReverseV2" else {"axes": [0]}
    op = OpNode("band", kind, ["x"], ["y"], attrs=attrs)
    assert not _independent_band(AnalyzedGraph(tensors=tensors, ops=[op]), op, leading=True)


def test_a_leading_band_takes_no_operand_of_rank_1_outside_a_table_gather():
    """The runtime bands operands of rank 2 to 6 only."""
    from tigris.analysis.partition_spatial import _independent_band
    from tigris.graph.ir import Layout

    tensors = {"x": TensorInfo("x", (6, 4), dtype=1, layout=Layout.LINEAR),
               "y": TensorInfo("y", (6,), dtype=6, layout=Layout.LINEAR)}
    op = OpNode("band", "ArgMax", ["x"], ["y"], attrs={"axes": [1]})
    assert not _independent_band(AnalyzedGraph(tensors=tensors, ops=[op]), op, leading=True)


def test_an_arg_max_into_a_gather_compiles_to_a_plan_the_loader_takes(tmp_path):
    """Its rank-1 index output cannot be banded, so 96 B is too small for
    the stage and 128 B, the smallest budget, gives a plan the loader takes."""
    import json
    from pathlib import Path

    from click.testing import CliRunner

    from tigris.cli import cli
    from tigris.runtime import check_plan

    path = str(Path(__file__).parent / "fixtures" / "tflite" / "ops" / "float_arg_max_gather.tflite")
    report = json.loads(CliRunner().invoke(cli, ["analyze", path, "-m", "96+8M", "--json"]).output)
    assert report["fast"]["blocking_stages"] == [
        {"stage": 0, "required_bytes": 128, "reason": "runs untiled: ArgMax_0"}]
    assert report["smallest_fit"]["budget_bytes"] == 128
    output = tmp_path / "arg_max_gather.tgrs"
    result = CliRunner().invoke(cli, ["compile", path, "-m", "96+8M", "-o", str(output)])
    assert result.exit_code == 1 and result.output.endswith("Error: no plan written\n")
    assert not output.exists()
    result = CliRunner().invoke(cli, ["compile", path, "-m", "128+8M", "-o", str(output)])
    assert result.exit_code == 0, result.output
    check_plan(output.read_bytes())


@pytest.mark.parametrize("source,target", [((1, 37, 8), (2, 37, 4)), ((2, 37, 4), (1, 37, 8))])
def test_leading_band_requires_one_block_before_its_axis(source, target):
    from tigris.analysis.partition_spatial import _independent_band
    from tigris.graph.ir import Layout

    tensors = {n: TensorInfo(n, shape, dtype=1, layout=Layout.LINEAR)
               for n, shape in (("x", source), ("y", target))}
    op = OpNode("band", "ReverseV2", ["x"], ["y"], attrs={"movement": [4]})
    assert not _independent_band(AnalyzedGraph(tensors=tensors, ops=[op]), op, leading=True)


@pytest.mark.parametrize("combined", [False, True])
def test_leading_bands_do_not_extend_chains_or_combined_stages(combined):
    from tigris.analysis.partition_spatial import _is_stage_tileable, solve_tile_plan
    from tigris.emitters.binary.defs import TILE_BAND_KIND_LEADING
    from tigris.graph.ir import Layout, Stage

    tensors = {n: TensorInfo(n, shape, dtype=1, layout=Layout.LINEAR)
               for n, shape in (("x", (37, 1, 4)), ("y", (37, 1, 1)), ("z", (37, 1, 1)))}
    ops = [OpNode("max", "ReduceMax", ["x"], ["y"], attrs={"axes": [2]})]
    if combined:
        ops.append(OpNode("relu", "Relu", ["y"], ["z"]))
    stage = Stage(0, list(range(len(ops))), ["x"], ["z" if combined else "y"], peak_bytes=1024)
    graph = AnalyzedGraph(tensors=tensors, ops=ops, stages=[stage])
    tile_plan = solve_tile_plan(graph, stage, 256)
    if combined:
        assert not tile_plan.tileable
    else:
        assert tile_plan.tileable and tile_plan.band_kind == TILE_BAND_KIND_LEADING
        assert not _is_stage_tileable(graph, stage)


@pytest.mark.parametrize("kind", ["Add", "Sub", "Mul", "Div", "FloorDiv", "FloorMod",
                                  "Max", "Min", "SquaredDifference"])
@pytest.mark.parametrize("constant,row_band", [
    ((64, 8), False), ((64, 1), False), ((8,), True), ((1, 8), True), ((), True)])
def test_row_band_takes_only_a_constant_every_row_reads_alike(kind, constant, row_band):
    from tigris.analysis.partition_spatial import _stage_is_row_tiled

    tensors = {n: TensorInfo(n, (64, 8), dtype=1) for n in ("x", "y")}
    tensors["k"] = TensorInfo("k", constant, dtype=1, is_constant=True)
    op = OpNode("op", kind, ["x", "k"], ["y"])
    graph = AnalyzedGraph(tensors=tensors, ops=[op],
                          weight_data={"k": np.ones(constant, dtype=np.float32)})
    assert _stage_is_row_tiled(graph, Stage(0, [0], ["x"], ["y"]), [op]) is row_band


@pytest.mark.parametrize("layout,shape,constant,kind", [
    ("LINEAR", (1, 30, 3, 104), (1, 1, 1, 104), "ROWS"), ("LINEAR", (1, 30, 3, 104), (), "ROWS"),
    ("LINEAR", (1, 30, 3, 104), (1, 30, 1, 1), "LEADING"), ("LINEAR", (1, 30, 3, 104), (3, 104), "LEADING"),
    ("LINEAR", (1, 64, 104), (64, 1), "LEADING"), ("LINEAR", (4, 16, 104), (4, 1, 1), "LEADING"),
    ("LINEAR", (4, 16, 104), (1, 16, 104), "LEADING"), ("LINEAR", (4, 16, 104), (16, 104), "LEADING"),
    ("SPATIAL", (3, 8, 16, 20), (1, 8, 16, 20), "LEADING"), ("SPATIAL", (3, 8, 16, 20), (16, 1), "LEADING"),
    ("SPATIAL", (3, 16, 20), (1, 16, 20), "LEADING"), ("SPATIAL", (3, 8, 16, 20), (8, 1, 20), "STRIPE"),
    ("SPATIAL", (3, 8, 16, 20), (8, 1, 1), "STRIPE"), ("SPATIAL", (3, 8, 16, 20), (), "STRIPE")])
def test_a_constant_that_varies_in_a_batch_takes_the_leading_band(layout, shape, constant, kind):
    from tigris.analysis.partition_spatial import solve_tile_plan
    from tigris.emitters.binary import defs
    from tigris.graph.ir import Layout

    tensors = {n: TensorInfo(n, shape, dtype=1, layout=Layout[layout]) for n in ("x", "y")}
    tensors["k"] = TensorInfo("k", constant, dtype=1, is_constant=True)
    op = OpNode("op", "Add", ["x", "k"], ["y"])
    graph = AnalyzedGraph(tensors=tensors, ops=[op],
                          weight_data={"k": np.ones(constant, dtype=np.float32)})
    stage = Stage(0, [0], ["x"], ["y"], peak_bytes=1 << 20)
    plan = solve_tile_plan(graph, stage, 32768 if layout == "LINEAR" else 16384)
    assert plan.tileable and plan.band_kind == getattr(defs, f"TILE_BAND_KIND_{kind}")


def test_a_binary_operator_above_rank_4_is_not_banded():
    """The kernels take no tile of rank 5, so a constant that varies in the batch leaves no band."""
    from tigris.analysis.partition_spatial import solve_tile_plan

    tensors = {n: TensorInfo(n, (2, 3, 8, 16, 20), dtype=1) for n in ("x", "y")}
    tensors["k"] = TensorInfo("k", (3, 8, 16, 20), dtype=1, is_constant=True)
    graph = AnalyzedGraph(tensors=tensors, ops=[OpNode("op", "Add", ["x", "k"], ["y"])],
                          weight_data={"k": np.ones((3, 8, 16, 20), dtype=np.float32)})
    assert not solve_tile_plan(graph, Stage(0, [0], ["x"], ["y"], peak_bytes=1 << 20), 1 << 16).tileable


@pytest.mark.parametrize("shape", [(1, 30, 1, 104), (1, 30, 104)])
def test_a_stripe_counts_the_stored_rows_of_a_matrix_ordered_tensor(shape):
    from tigris.analysis.partition_spatial import solve_tile_plan
    from tigris.graph.ir import Layout

    tensors = {n: TensorInfo(n, shape, dtype=1, layout=Layout.LINEAR) for n in ("x", "y", "z")}
    graph = AnalyzedGraph(tensors=tensors, ops=[OpNode("op", "Add", ["x", "y"], ["z"])])
    plan = solve_tile_plan(graph, Stage(0, [0], ["x", "y"], ["z"], peak_bytes=37440), 12800)
    assert plan.tileable and plan.original_height == 30 and plan.num_tiles == 3
    assert plan.tiled_peak_bytes == 3 * 10 * 416


def test_row_band_operators_are_the_contract_row_mode():
    from tigris.analysis.partition_spatial import _ROW_TILING_OPS
    from tigris.operator_contract import OPERATOR_CONTRACT

    assert _ROW_TILING_OPS == {name for name, row in OPERATOR_CONTRACT.items() if "row" in row.modes}


def test_a_strided_stripe_states_the_output_band_it_runs(strided_conv_path):
    """Three input rows and the halo give a stride-2 conv two output rows, so the plan states
    eight bands of two of the sixteen output rows, not eleven bands of the 32 input rows."""
    from tigris.emitters.binary.reader import read_binary_plan
    from tigris.emitters.binary.writer import emit_binary_bytes

    ag = plan_model(str(strided_conv_path), ("1280",))
    (stage,) = ag.stages
    tp = stage.tile_plan
    assert (tp.tile_height, tp.num_tiles, tp.original_height, tp.halo) == (2, 8, 16, 2)
    # Five input rows of 128 bytes and two output rows of 256; seven boundaries read the halo again.
    assert (tp.tiled_peak_bytes, tp.overhead_bytes) == (1152, 7 * 128)
    (record,) = read_binary_plan(emit_binary_bytes(ag))["tile_plans"]
    assert (record["input_band_extent"], record["output_band_extent"]) == (0, 2)
    assert (record["tile_extent"], record["num_tiles"], record["original_extent"],
            record["halo"], record["band_axis"]) == (2, 8, 16, 2, 1)


@pytest.mark.parametrize("budget,band,tiles", [
    (640, 1, 16), (1280, 2, 8), (1663, 2, 8), (1664, 3, 6), (2688, 4, 4), (3712, 6, 3)])
def test_a_stripe_states_the_working_set_of_its_band(strided_conv_path, budget, band, tiles):
    """A band of B output rows reads 2B+1 input rows of 128 bytes and writes B rows of 256, and
    the plan states exactly that working set. The band is the smallest one with the tile count
    of the largest band the budget holds, since every such band reads the same input rows here:
    at 2688 bytes a band of 5 fits, and 4 rows cover the 16 in the same 4 tiles. At 640 bytes
    one output row fits as a height stripe, so the stage needs no 2D tile."""
    from tigris import TILE_AXIS_HEIGHT_OR_LENGTH

    # The largest band the budget holds needs as many tiles; one row less than `band` needs more.
    largest = (budget - 128) // 512
    assert -(-16 // largest) == tiles and (band == 1 or -(-16 // (band - 1)) > tiles)
    ag = plan_model(str(strided_conv_path), (str(budget),))
    tp = ag.stages[0].tile_plan
    assert tp.axis == TILE_AXIS_HEIGHT_OR_LENGTH and tp.tile_width == 0
    assert (tp.tile_height, tp.num_tiles) == (band, tiles)
    assert tp.tiled_peak_bytes == (2 * band + 1) * 128 + band * 256 <= budget
    assert not tp.warnings


@pytest.mark.parametrize("budget,band", [(4864, 7), (5119, 7), (5120, 13), (5375, 13)])
def test_a_stripe_band_reads_no_more_rows_than_the_largest_that_fits(edge_conv_path, budget, band):
    """Each band reads its rows plus two above and two below, within the 14 input rows. The
    working set of a band of B rows is min(B+4, 14) input rows of 128 bytes plus B output rows
    of 256. Up to 5119 bytes the largest band that fits is 12 or less, and two bands of 7 read
    9 + 9 rows, as many as two bands of 12. At 5120 bytes a band of 13 fits, and its two bands
    read 14 + 3 rows, one fewer, so the plan keeps it."""
    ag = plan_model(str(edge_conv_path), (str(budget),))
    tp = ag.stages[0].tile_plan
    assert (tp.tile_height, tp.num_tiles, tp.tile_width) == (band, 2, 0)
    assert tp.tiled_peak_bytes == min(band + 4, 14) * 128 + band * 256 <= budget
    assert not tp.warnings


@pytest.mark.parametrize("budget,band,tile,two_d", [
    (4096, 2, (6, 12), True), (8192, 4, (10, 15), True), (10240, 6, (6, 32), False),
    (17408, 8, (14, 24), False)])
def test_a_stage_takes_the_tile_that_loads_fewer_input_bytes(wide_conv_path, budget, band, tile, two_d):
    """Where a height stripe and a 2D tile both fit, the stage takes the one that loads fewer input
    bytes, halo included, and a tie keeps the stripe. Every tile reads one more input row and column
    on each side, within the 32; an input row is 512 bytes and an input pixel 16. At 4096 bytes
    bands of 2 rows load 62 rows (31,744 bytes) and 6x12 tiles 42 x 36 pixels (24,192 bytes). At
    10240 bytes the largest 2D tile is a full-width band of 6 rows, which loads as much as the
    stripe. At 17408 bytes bands of 8 rows load 38 rows (19,456 bytes) and 14x24 tiles 36 x 34
    pixels (19,584 bytes)."""
    from tigris import TILE_AXIS_HEIGHT_OR_LENGTH, TILE_AXIS_HW

    def span(n):
        return sum(min(start + n + 1, 32) - max(start - 1, 0) for start in range(0, 32, n))

    th, tw = tile
    # Both candidates fit: the stripe's input and output band, the tile's input and output rectangle.
    assert (band + 2) * 512 + band * 1024 <= budget
    assert min(th + 2, 32) * min(tw + 2, 32) * 16 + th * tw * 32 <= budget
    assert (span(th) * span(tw) * 16 < span(band) * 512) == two_d
    ag = plan_model(str(wide_conv_path), (str(budget),))
    tp = ag.stages[0].tile_plan
    if two_d:
        assert (tp.axis, tp.tile_height, tp.tile_width) == (TILE_AXIS_HW, th, tw)
        assert tp.num_tiles == -(-32 // th) * -(-32 // tw)
    else:
        assert (tp.axis, tp.tile_height, tp.tile_width) == (TILE_AXIS_HEIGHT_OR_LENGTH, band, 0)
    assert tp.tiled_peak_bytes <= budget and not tp.warnings


def _add_nothing_reads(tmp_path, name, nodes, init=()):
    """Save ``nodes`` with an Add of x and a constant that does not broadcast
    with it, so its output's shape stays unresolved, and nothing reads it."""
    constant = numpy_helper.from_array(np.ones((1, 8, 5, 7), np.float32), "c")
    return save_onnx(tmp_path, name, nodes + [helper.make_node("Add", ["x", "c"], ["unread"])],
                     [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 64, 64])],
                     [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, 64, 64])],
                     [constant, *init], opset=17, ir_version=8)


def test_an_add_nothing_reads_leaves_no_stage(tmp_path):
    """Normalization removes the Add, and the Relu's stage is tiled."""
    path = _add_nothing_reads(tmp_path, "unread_add", [helper.make_node("Relu", ["x"], ["y"])])
    ag = plan_model(str(path), ("16K",))
    assert "unread" not in ag.tensors
    (stage,) = ag.stages
    assert [ag.ops[i].op_type for i in stage.op_indices] == ["Relu"]
    assert (stage.input_tensors, stage.output_tensors) == (["x"], ["y"])
    assert stage.tile_plan.tileable and not stage.tile_plan.warnings


def test_a_stripe_needs_the_rows_of_an_output(tmp_path):
    """Normalization leaves a graph with a Loop as it is, so the Add's stage
    has no output and no op output of known shape. The stripe cannot state
    how many rows its bands cover, and the stage is not tiled."""
    body = helper.make_graph(
        [helper.make_node("Identity", ["go"], ["go_out"]), helper.make_node("Relu", ["v"], ["v_out"])],
        "body", [helper.make_tensor_value_info("i", TensorProto.INT64, []),
                 helper.make_tensor_value_info("go", TensorProto.BOOL, []),
                 helper.make_tensor_value_info("v", TensorProto.FLOAT, [1, 8, 64, 64])],
        [helper.make_tensor_value_info("go_out", TensorProto.BOOL, []),
         helper.make_tensor_value_info("v_out", TensorProto.FLOAT, [1, 8, 64, 64])])
    path = _add_nothing_reads(tmp_path, "loop_unread_add",
                              [helper.make_node("Loop", ["n", "", "x"], ["y"], body=body)],
                              [numpy_helper.from_array(np.asarray(2, np.int64), "n")])
    ag = plan_model(str(path), ("16K",))
    assert "unread" not in ag.tensors
    stage = next(s for s in ag.stages if [ag.ops[i].op_type for i in s.op_indices] == ["Add"])
    assert (stage.input_tensors, stage.output_tensors) == (["x"], [])
    assert not stage.tile_plan.tileable
    assert stage.tile_plan.warnings == [f"Stage {stage.stage_id}: cannot determine spatial height"]
