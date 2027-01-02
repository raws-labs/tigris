"""Numerical and interface checks against an installed host library."""

import hashlib
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from tigris.cli import cli
from tigris.emitters.binary.writer import emit_binary_bytes
from tigris import SCHEMA_VERSION, runtime
from tigris.pipeline import plan_model
from tigris.runtime import Session, runtime_info, runtime_version

from conftest import save_onnx


pytestmark = pytest.mark.usefixtures("require_host_library")


@pytest.fixture
def linear_plan(linear_3op_path, tmp_path):
    graph = plan_model(str(linear_3op_path), ("64K",))
    path = tmp_path / "linear.tgrs"
    path.write_bytes(emit_binary_bytes(graph))
    return path


@pytest.mark.parametrize("path", sorted((Path(__file__).parent / "schema_compat").glob("*.tgrs")),
                         ids=lambda path: path.stem)
def test_runtime_places_inputs_where_the_compiler_says(path):
    """The runtime reads model inputs in the fast pool exactly for the plans
    the compiler sizes without slow memory for them, older schemas included."""
    from tigris.analysis.plan_graph import graph_from_plan
    from tigris.analysis.validation import io_in_fast
    from tigris.emitters.binary.reader import read_binary_plan

    in_fast = io_in_fast(graph_from_plan(read_binary_plan(path.read_bytes())))
    with Session(path) as session:
        inputs = {item["name"]: np.zeros(item["shape"], item["dtype"]) for item in session.inputs}
        _, events, counters = session.trace(inputs)
    allocations = [event["pool"] for event in events if event["kind"] == "alloc"]
    assert allocations[0] == ("fast" if in_fast else "slow")
    assert (counters["load_bytes"] == 0) == in_fast


@pytest.mark.parametrize("path", sorted((Path(__file__).parent / "schema_compat").glob("*.tgrs")),
                         ids=lambda path: path.stem)
def test_a_slow_arena_that_cannot_hold_an_input_is_reported(path):
    """With one byte of slow memory, a plan that reads its inputs in place
    runs and any other plan reports that the arena cannot hold the input."""
    from tigris.analysis.plan_graph import graph_from_plan
    from tigris.analysis.validation import io_in_fast
    from tigris.emitters.binary.reader import read_binary_plan

    in_fast = io_in_fast(graph_from_plan(read_binary_plan(path.read_bytes())))
    with Session(path, slow_capacity=1) as session:
        inputs = {item["name"]: np.zeros(item["shape"], item["dtype"]) for item in session.inputs}
        if in_fast:
            session.run(inputs)
        else:
            with pytest.raises(runtime.RuntimeError, match="^arena cannot hold the tensor$"):
                session.run(inputs)


@pytest.mark.parametrize("budget,rows,bands", [("640", 1, 16), ("1280", 2, 8), ("2688", 4, 4)])
def test_a_strided_stripe_runs_the_bands_its_plan_states(strided_conv_path, tmp_path, budget, rows, bands):
    """The runtime runs the output bands the plan states within the working set it states,
    and they reproduce the unbanded result exactly. At 640 bytes the stage stripes one output
    row at a time; at 2688 bytes it runs 4 bands of 4 rows."""
    from tigris.emitters.binary.reader import read_binary_plan

    results = []
    for size in (budget, "64K"):
        graph = plan_model(str(strided_conv_path), (size,))
        path = tmp_path / f"strided-{size}.tgrs"
        path.write_bytes(emit_binary_bytes(graph))
        with Session(path) as session:
            (item,) = session.inputs
            image = np.random.default_rng(0).standard_normal(item["shape"]).astype(np.float32)
            outputs, _, counters = session.trace({item["name"]: image})
        results.append((read_binary_plan(path.read_bytes())["tile_plans"], outputs, counters))
    (banded, outputs, counters), (unbanded, reference, _) = results
    assert [(record["axis"], record["tile_extent"], record["num_tiles"]) for record in banded] == [
        (1, rows, bands)] and not unbanded
    assert counters["tiles"] == bands
    assert outputs.keys() == reference.keys()
    for key in outputs:
        np.testing.assert_array_equal(outputs[key], reference[key])


def test_a_2d_tile_that_loads_fewer_bytes_runs_as_stated(wide_conv_path, tmp_path):
    """At 4096 bytes the stage runs 18 tiles of 6x12 output pixels, which load 24,192 input bytes
    against 31,744 for the stripe that also fits, and they reproduce the unbanded result exactly."""
    from tigris.emitters.binary.reader import read_binary_plan

    results = []
    for size in ("4096", "64K"):
        graph = plan_model(str(wide_conv_path), (size,))
        path = tmp_path / f"wide-{size}.tgrs"
        path.write_bytes(emit_binary_bytes(graph))
        with Session(path) as session:
            (item,) = session.inputs
            image = np.random.default_rng(0).standard_normal(item["shape"]).astype(np.float32)
            outputs, _, counters = session.trace({item["name"]: image})
        results.append((read_binary_plan(path.read_bytes())["tile_plans"], outputs, counters))
    (tiled, outputs, counters), (untiled, reference, _) = results
    assert [(record["axis"], record["tile_extent"], record["output_width_extent"], record["num_tiles"])
            for record in tiled] == [(3, 6, 12, 18)] and not untiled
    assert (counters["tiles"], counters["load_bytes"]) == (18, 24192)
    assert outputs.keys() == reference.keys()
    for key in outputs:
        np.testing.assert_array_equal(outputs[key], reference[key])


@pytest.fixture
def override_library(tmp_path):
    directory = Path(runtime.__file__).with_name("native")
    manifest = json.loads((directory / "manifest.json").read_text())
    return Path(shutil.copy2(directory / manifest["library"], tmp_path / manifest["library"]))


def test_override_execution_and_origin(linear_plan, override_library, monkeypatch, tmp_path):
    expected_version = runtime_version()
    monkeypatch.setenv("TIGRIS_HOST_LIBRARY", str(override_library))
    source = f"TIGRIS_HOST_LIBRARY={override_library.resolve()}"
    assert runtime_info() == {"version": expected_version, "source": source}
    x = np.arange(-32, 32, dtype=np.float32).reshape(1, 64)
    with Session(linear_plan) as session:
        monkeypatch.delenv("TIGRIS_HOST_LIBRARY")
        assert session.runtime_source == source
        np.testing.assert_array_equal(session.run({"input": x})["output"], np.maximum(x, 0))
    monkeypatch.setenv("TIGRIS_HOST_LIBRARY", str(override_library))
    result = CliRunner().invoke(cli, ["--version"])
    assert result.exit_code == 0, result.output
    assert source in result.output
    assert expected_version in result.output
    np.save(tmp_path / "input.npy", x)
    result = CliRunner().invoke(cli, ["run", str(linear_plan), "--input", str(tmp_path / "input.npy"),
                                     "--output", str(tmp_path / "result.npy"), "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["runtime_source"] == source
    assert report["runtime_version"] == expected_version
    np.testing.assert_array_equal(np.load(tmp_path / "result.npy"), np.maximum(x, 0))


@pytest.mark.parametrize("kind", ["missing", "unloadable", "empty"])
def test_invalid_override_never_falls_back(kind, linear_plan, monkeypatch, tmp_path):
    path = tmp_path / "library"
    if kind == "unloadable":
        path.write_text("Not a shared library")
    monkeypatch.setenv("TIGRIS_HOST_LIBRARY", "" if kind == "empty" else str(path))
    with pytest.raises(ValueError, match="Cannot load TIGRIS_HOST_LIBRARY"):
        Session(linear_plan)
    result = CliRunner().invoke(cli, ["--version"])
    assert result.exit_code == 1
    assert "Cannot load TIGRIS_HOST_LIBRARY" in result.output


def test_override_rejects_wrong_abi(override_library, monkeypatch):
    lib = runtime.ct.CDLL(str(override_library))
    lib.tigris_host_abi = lambda: 999
    monkeypatch.setattr(runtime.ct, "CDLL", lambda path: lib)
    monkeypatch.setenv("TIGRIS_HOST_LIBRARY", str(override_library))
    with pytest.raises(ValueError, match="Unsupported host library ABI.*TIGRIS_HOST_LIBRARY"):
        runtime_info()


def test_unresolvable_override_names_variable(monkeypatch):
    monkeypatch.setenv("TIGRIS_HOST_LIBRARY", "library")

    def unresolved(path, **kwargs):
        raise RuntimeError("Cannot resolve library path")

    monkeypatch.setattr(Path, "resolve", unresolved)
    with pytest.raises(ValueError, match="Cannot load TIGRIS_HOST_LIBRARY"):
        runtime_info()


def test_override_reports_library_version(linear_plan, override_library, monkeypatch):
    lib = runtime.ct.CDLL(str(override_library))
    lib.tigris_host_version = lambda: b"9.8.7"
    monkeypatch.setattr(runtime.ct, "CDLL", lambda path: lib)
    monkeypatch.setenv("TIGRIS_HOST_LIBRARY", str(override_library))
    assert runtime_version() == "9.8.7"
    with Session(linear_plan) as session:
        assert session.runtime_version == "9.8.7"


def test_float_inference_and_repeated_calls(linear_plan):
    result = CliRunner().invoke(cli, ["--version"])
    assert result.exit_code == 0, result.output
    assert "; bundled" in result.output
    x = np.arange(-32, 32, dtype=np.float32).reshape(1, 64)
    with Session(linear_plan) as session:
        assert session.runtime_version == runtime_version()
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: session.run({"input": x}), range(6)))
        for result in results:
            np.testing.assert_array_equal(result["output"], np.maximum(x, 0))
        assert session.memory["fast_peak_bytes"] <= session.memory["fast_capacity_bytes"]
    with pytest.raises(ValueError, match="closed"):
        session.run({"input": x})


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_conv_matches_onnx_runtime(conv_relu_chain_path, qdq_conv_path, tmp_path, quantized, compressed):
    import onnxruntime as ort

    model = qdq_conv_path if quantized else conv_relu_chain_path
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    reference = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(7)
    x = rng.uniform(-0.5, 0.5, reference.get_inputs()[0].shape).astype(np.float32)
    expected = reference.run(None, {reference.get_inputs()[0].name: x})[0]
    if compressed:
        graph = plan_model(str(model), ("64K",), compress="lz4")
    else:
        graph = plan_model(str(model), ("16K",))
    path = tmp_path / "conv.tgrs"
    path.write_bytes(emit_binary_bytes(graph, compress="lz4" if compressed else None))
    with Session(path) as session:
        inputs = {session.inputs[0]["name"]: x.transpose(0, 2, 3, 1)}
        actual = next(iter(session.run(inputs).values())).transpose(0, 3, 1, 2)
    # Quantized kernels may differ by one output quantization step at rounding boundaries.
    np.testing.assert_allclose(actual, expected, atol=0.100001 if quantized else 1e-5, rtol=0 if quantized else 1e-5)


def test_fixed_int8_reference():
    # A 1x1 int8 Conv of weight 2 at scale 0.25 between float boundaries at scale 0.25.
    path = Path(__file__).parent / "schema_compat" / "schema-v6-interface-dtype.tgrs"
    x = (np.arange(16, dtype=np.float32) * 2 - 16).reshape(1, 4, 4, 1) * 0.25
    with Session(path) as session:
        actual = session.run({"input": x})
    np.testing.assert_array_equal(actual["conv"], x * 0.5)


def test_input_validation_and_recovery(linear_plan):
    with Session(linear_plan) as session:
        for inputs in ({}, {"wrong": np.zeros((1, 64), np.float32)},
                       {"input": np.zeros((64,), np.float32)}, {"input": np.zeros((1, 64), np.float64)}):
            with pytest.raises(ValueError):
                session.run(inputs)
        assert session.run({"input": np.ones((1, 64), np.float32)})["output"].sum() == 64


def test_bad_plan(tmp_path):
    path = tmp_path / "bad.tgrs"
    path.write_bytes(b"TGRS")
    with pytest.raises(ValueError):
        Session(path)


def test_incompatible_schema(linear_plan):
    data = bytearray(linear_plan.read_bytes())
    data[4:8] = (9999).to_bytes(4, "little")
    linear_plan.write_bytes(data)
    with pytest.raises(ValueError, match="version"):
        Session(linear_plan)


def test_compile_refuses_a_plan_the_runtime_loader_refuses(tmp_path, monkeypatch):
    """With the writer's contract check turned off, a Softmax that reads only
    a constant reaches the plan; compile refuses it with the loader's reason
    and writes nothing."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    from tigris import pipeline
    from tigris.analysis import validation
    from tigris.emitters.binary import writer

    model = helper.make_model(helper.make_graph(
        [helper.make_node("MatMul", ["input", "w"], ["h"], name="product"),
         helper.make_node("Softmax", ["h"], ["output"], axis=-1, name="scores")],
        "contract", [helper.make_tensor_value_info("input", TensorProto.FLOAT, [4, 8])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [4, 8])],
        [numpy_helper.from_array(np.eye(8, dtype=np.float32), "w")]),
        opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    source = tmp_path / "contract.onnx"
    onnx.save(model, source)

    plan_graph = pipeline.Plans.plan

    def planned(*args, **kwargs):
        graph = plan_graph(*args, **kwargs)
        next(op for op in graph.ops if op.op_type == "Softmax").inputs = ["w"]
        return graph

    monkeypatch.setattr(pipeline.Plans, "plan", planned)
    monkeypatch.setattr(writer, "_contract_violations", lambda *args: [])
    monkeypatch.setattr(validation, "operand_count_reasons", lambda *args: [])
    plan = tmp_path / "contract.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", "64K+8M", "-o", str(plan)])
    assert result.exit_code == 1, result.output
    assert result.output.endswith("Error: no plan written: the runtime loader refuses the plan: "
                                  "operator contract is not executable\n")
    assert not plan.exists()


@pytest.mark.parametrize("model, mem", [("vww_96_int8.tflite", "32K+8M"), ("ops/float_while.tflite", "64K+8M")],
                         ids=["bands", "while"])
def test_traffic_counts_what_a_full_run_moves(model, mem, tmp_path):
    """A loop still computes: its values decide how often it runs."""
    path = tmp_path / "plan.tgrs"
    source = Path(__file__).parent / "fixtures" / "tflite" / model
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", mem, "-o", str(path)])
    assert result.exit_code == 0, result.output
    with Session(path) as session:
        inputs = {info["name"]: np.zeros(info["shape"], info["dtype"]) for info in session.inputs}
        outputs = session.run(inputs)
        full = session.counters
        assert session.traffic() == full and full["load_bytes"] + full["copy_bytes"]
        for name, value in session.run(inputs).items():
            np.testing.assert_array_equal(value, outputs[name])


def test_a_plan_beyond_the_default_build_limits_loads_and_states_its_needs(tmp_path, loop_past_512_tensors_path):
    """The host runtime allows every build limit at its maximum, so a plan
    with more than 512 tensors loads, and the loader states the same needs as
    the compiler's build-limit report."""
    from tigris.inspection import _plan, _plan_requirements

    source, _ = loop_past_512_tensors_path
    plan = tmp_path / "loop.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", "256K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    data = plan.read_bytes()
    needs = runtime.check_plan(data)
    assert needs["TIGRIS_MAX_TENSORS"] > 512
    assert needs == {limit["name"]: limit["needed"] for limit in _plan_requirements(_plan(data))["build_limits"]}
    with Session(plan) as session:
        assert session.inputs


def test_the_loader_states_a_chain_s_needs_as_the_compiler_does(tmp_path):
    from tigris.inspection import _plan, _plan_requirements

    source = Path(__file__).parent / "fixtures" / "tflite" / "vww_96_int8.tflite"
    plan = tmp_path / "vww.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", "16K", "-m", "8M", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    data = plan.read_bytes()
    needs = runtime.check_plan(data)
    assert needs == {limit["name"]: limit["needed"] for limit in _plan_requirements(_plan(data))["build_limits"]}
    assert needs["TIGRIS_MAX_CHAIN_STAGES"] == 3 and needs["TIGRIS_MAX_SPATIAL_OPS_PER_STAGE"] == 1


def test_compile_without_a_host_runtime_writes_the_plan_unchecked(linear_3op_path, tmp_path, monkeypatch):
    """A pure wheel has no host runtime to load the plan with; the writer's
    contract check is all compile has."""
    def unavailable():
        raise AssertionError("no host runtime is loaded without one installed")

    monkeypatch.setattr(runtime, "_NATIVE", tmp_path / "native")
    monkeypatch.setattr(runtime, "_library", unavailable)
    assert runtime.check_plan(b"TGRS") is None
    plan = tmp_path / "linear.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(linear_3op_path), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    assert plan.exists()


def test_check_plan_names_the_loader_s_refusal(linear_plan):
    data = bytearray(linear_plan.read_bytes())
    data[0] ^= 0xFF
    with pytest.raises(ValueError, match="^the runtime loader refuses the plan: bad magic"):
        runtime.check_plan(bytes(data))


@pytest.fixture
def zoo_plan(linear_plan):
    """The linear plan as a fetched zoo artifact would hold it, with its manifest and receipt."""
    plan = linear_plan.rename(linear_plan.with_name("model.tgrs"))
    data = plan.read_bytes()
    manifest = {
        "format_version": 1, "id": "example", "model": "example", "category": "classification",
        "quantization": "float32", "published_at": "2026-01-01T00:00:00Z", "schema": SCHEMA_VERSION,
        "runtime": {"min": "0.0.1", "max": None}, "backends": ["reference"],
        "memory": {"fast_bytes": 65536, "slow_bytes": 0, "flash_bytes": len(data)},
        "inputs": [{"name": "input", "shape": [1, 64], "dtype": "float32"}],
        "outputs": [{"name": "output", "shape": [1, 64], "dtype": "float32"}],
        "license": "apache-2.0", "compiler": {"version": "0.0.1"}, "source": {"model": "example"},
        "evaluation": {"test_cases": 1},
        "files": [{"path": "model.tgrs", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}],
    }
    receipt = {"artifact_id": "example", "runtime": {"min": "0.0.1", "max": None}}
    return plan, manifest, receipt


def _write(plan, name, value):
    plan.with_name(name).write_text(json.dumps(value))


def _cli_run(plan):
    np.save(plan.with_name("input.npy"), np.zeros((1, 64), np.float32))
    output = plan.with_name("output.npy")
    result = CliRunner().invoke(cli, ["run", str(plan), "--input", str(plan.with_name("input.npy")),
                                      "--output", str(output)])
    return result, output.exists()


def test_zoo_dependency_record(zoo_plan):
    plan, manifest, receipt = zoo_plan
    _write(plan, "manifest.json", manifest)
    with Session(plan):
        pass
    _write(plan, "download.json", receipt)
    with Session(plan):
        pass
    _write(plan, "download.json", dict(receipt, runtime={"min": "999.0.0", "max": None}))
    with pytest.raises(ValueError, match="requires runtime"):
        Session(plan)
    _write(plan, "download.json", dict(receipt, artifact_id="other"))
    with pytest.raises(ValueError, match="belongs to another artifact"):
        Session(plan)
    plan.with_name("download.json").unlink()
    _write(plan, "manifest.json", dict(manifest, files=[dict(manifest["files"][0], sha256="0" * 64)]))
    with pytest.raises(ValueError, match="checksum differs"):
        Session(plan)


@pytest.mark.parametrize("manifest", [
    {"id": "other", "files": [{"path": "other.tgrs", "sha256": "0" * 64}]},
    {}, [], "model.tgrs", {"files": "model.tgrs"}, {"files": ["model.tgrs"]}, {"files": None},
], ids=["other-plan", "empty", "list", "string", "files-string", "files-names", "files-null"])
def test_manifest_not_listing_the_plan_is_ignored(zoo_plan, manifest):
    plan, _, _ = zoo_plan
    _write(plan, "manifest.json", manifest)
    _write(plan, "download.json", {})
    with Session(plan):
        pass
    result, written = _cli_run(plan)
    assert result.exit_code == 0, result.output
    assert written


@pytest.mark.parametrize("field, value, message", [
    ("runtime", None, "Invalid zoo manifest: malformed artifact metadata: 'runtime'"),
    ("runtime", {"min": "0.0.1"}, "Invalid zoo manifest: runtime requires min and max"),
    ("format_version", None, "Invalid zoo manifest: malformed artifact metadata: 'format_version'"),
])
def test_malformed_zoo_manifest_is_named(zoo_plan, field, value, message):
    plan, manifest, receipt = zoo_plan
    manifest = dict(manifest, **{field: value}) if value is not None else \
        {key: item for key, item in manifest.items() if key != field}
    _write(plan, "manifest.json", manifest)
    _write(plan, "download.json", receipt)
    with pytest.raises(ValueError, match=re.escape(message)):
        Session(plan)
    result, written = _cli_run(plan)
    assert result.exit_code == 1
    assert f"Error: {message}" in result.output
    assert isinstance(result.exception, SystemExit) and not written


@pytest.mark.parametrize("receipt, message", [
    ({"artifact_id": "example"}, "runtime requires min and max (null when no upper bound is known)"),
    ([], "runtime requires min and max (null when no upper bound is known)"),
    ({"artifact_id": "example", "runtime": {"min": "latest", "max": None}},
     "runtime versions must be release versions such as 0.9.1"),
])
def test_malformed_download_record_is_named(zoo_plan, receipt, message):
    plan, manifest, _ = zoo_plan
    _write(plan, "manifest.json", manifest)
    _write(plan, "download.json", receipt)
    message = f"Invalid zoo download record: {message}"
    with pytest.raises(ValueError, match=re.escape(message)):
        Session(plan)
    result, written = _cli_run(plan)
    assert result.exit_code == 1
    assert f"Error: {message}" in result.output
    assert isinstance(result.exception, SystemExit) and not written


@pytest.mark.parametrize("suffix", [".bin", ".npy", ".npz"])
def test_cli_execution(linear_plan, tmp_path, suffix):
    x = np.arange(-32, 32, dtype=np.float32).reshape(1, 64)
    input_path = tmp_path / "input.npy"
    np.save(input_path, x)
    output = tmp_path / f"result{suffix}"
    args = ["run", str(linear_plan), "--input", str(input_path), "--output", str(output), "--json"]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["runtime_version"] == runtime_version()
    assert json.loads(result.output)["runtime_source"] == "bundled"
    if suffix == ".bin":
        actual = np.fromfile(output, dtype="<f4").reshape(x.shape)
    elif suffix == ".npy":
        actual = np.load(output, allow_pickle=False)
    else:
        with np.load(output, allow_pickle=False) as values:
            actual = values["output"]
    np.testing.assert_array_equal(actual, np.maximum(x, 0))
    assert CliRunner().invoke(cli, args).exit_code == 1


def test_multiple_inputs_and_named_outputs(tmp_path):
    from onnx import TensorProto, helper

    inputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 4]) for name in ("a", "b")]
    outputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 4]) for name in ("file", "allow_pickle")]
    nodes = [helper.make_node("Add", ["a", "b"], ["file"]),
             helper.make_node("Sub", ["a", "b"], ["allow_pickle"])]
    source = save_onnx(tmp_path, "two_inputs", nodes, inputs, outputs, opset=17, ir_version=8,
                       filename="model.onnx")
    graph = plan_model(str(source), ("4K",))
    path = tmp_path / "model.tgrs"
    path.write_bytes(emit_binary_bytes(graph))
    a = np.array([[1, 2, 3, 4]], dtype=np.float32)
    b = np.array([[4, 3, 2, 1]], dtype=np.float32)
    a.tofile(tmp_path / "a.bin")
    np.save(tmp_path / "b.npy", b)
    destination = tmp_path / "outputs.npz"
    result = CliRunner().invoke(cli, ["run", str(path), "--input", f"a={tmp_path / 'a.bin'}",
                                     "--input", f"b={tmp_path / 'b.npy'}", "--output", str(destination)])
    assert result.exit_code == 0, result.output
    with np.load(destination, allow_pickle=False) as values:
        np.testing.assert_array_equal(values["file"], a + b)
        np.testing.assert_array_equal(values["allow_pickle"], a - b)


def test_bool_passthrough_boundary_selects_data_dispatcher(tmp_path):
    from onnx import TensorProto, helper
    from tigris.emitters.binary.reader import read_binary_plan
    from tigris.emitters.codegen import generate_c

    flag = helper.make_tensor_value_info("flag", TensorProto.BOOL, [4])
    data = helper.make_tensor_value_info("data", TensorProto.FLOAT, [4])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [4])
    model_path = save_onnx(tmp_path, "boundary", [helper.make_node("Relu", ["data"], ["output"])],
                           [flag, data], [flag, output], ir_version=8)
    graph = plan_model(str(model_path), ("4K",))
    plan = emit_binary_bytes(graph)
    assert "t->dtype == 9u" in generate_c(read_binary_plan(plan), "reference")
    path = tmp_path / "boundary.tgrs"
    path.write_bytes(plan)
    flags = np.array([True, False, True, False], np.bool_)
    with Session(path) as session:
        result = session.run({"flag": flags, "data": np.array([-1, 2, -3, 4], np.float32)})
        assert result["flag"].dtype == np.dtype("bool")
        np.testing.assert_array_equal(result["flag"], flags)
        np.testing.assert_array_equal(result["output"], [0, 2, 0, 4])


@pytest.mark.parametrize("compressed", [False, True])
def test_inspect_fast_arena_matches_the_runtime(conv_relu_chain_path, tmp_path, compressed):
    import platform

    from tigris.inspection import inspect_file

    if compressed:
        graph = plan_model(str(conv_relu_chain_path), ("64K",), compress="lz4")
    else:
        graph = plan_model(str(conv_relu_chain_path), ("16K",))
    path = tmp_path / "conv.tgrs"
    path.write_bytes(emit_binary_bytes(graph, compress="lz4" if compressed else None))
    needs = inspect_file(path)["requirements"]
    assert (needs["decompression_bytes"] > 0) == compressed
    with Session(path) as session:
        required = session.memory["fast_capacity_bytes"]
    # inspect sizes the decompression buffer at the largest tensor alignment,
    # which is the host's own on x86_64.
    assert needs["fast_arena_bytes"] >= required
    if platform.machine() == "x86_64":
        assert needs["fast_arena_bytes"] == required


def test_analyze_trace_runs_the_plan_and_matches_the_counters(conv_relu_chain_path):
    result = CliRunner().invoke(cli, ["analyze", str(conv_relu_chain_path), "-m", "8K+8M", "--trace", "-v"])
    assert result.exit_code == 0, result.output
    assert "traced on runtime" in result.output
    assert "their bytes equal the runtime's own counters" in result.output
    assert "mismatch" not in result.output
    assert "tile 0" in result.output


def test_analyze_reports_measured_slow_traffic(conv_relu_chain_path):
    result = CliRunner().invoke(cli, ["analyze", str(conv_relu_chain_path), "-m", "8K+8M", "--trace"])
    moved = next(line for line in result.output.splitlines() if line.strip().startswith("moved"))
    result = CliRunner().invoke(cli, ["analyze", str(conv_relu_chain_path), "-m", "8K+8M"])
    assert result.exit_code == 0, result.output
    row = next(line for line in result.output.splitlines() if "slow traffic" in line)
    written, read = moved.split(None, 1)[1].replace(" written", "").replace(" read", "").split(", ")
    assert f"per inference: {written} written, {read} read" in row
    report = json.loads(CliRunner().invoke(
        cli, ["analyze", str(conv_relu_chain_path), "-m", "8K+8M", "--json"]).output)
    assert report["slow"]["traffic"]["written"] > 0 and report["slow"]["traffic"]["read"] > 0


def test_analyze_traces_and_measures_a_plan_whose_slow_pool_fits(conv_relu_chain_path):
    model = str(conv_relu_chain_path)
    result = CliRunner().invoke(cli, ["analyze", model, "-m", "16K", "-m", "64K", "--trace"])
    assert result.exit_code == 0, result.output
    assert "their bytes equal the runtime's own counters" in result.output
    result = CliRunner().invoke(cli, ["analyze", model, "-m", "16K", "-m", "64K"])
    assert result.exit_code == 0, result.output
    row = next(line for line in result.output.splitlines() if "slow traffic" in line)
    assert "per inference:" in row


def test_analyze_measures_a_loop_with_a_fixed_iteration_count():
    model = str(Path(__file__).parent / "fixtures" / "tflite" / "ops" / "float_while_counter.tflite")
    result = CliRunner().invoke(cli, ["analyze", model, "-m", "64K"])
    assert result.exit_code == 0, result.output
    row = next(line for line in result.output.splitlines() if "slow traffic" in line)
    assert "per inference:" in row
    report = json.loads(CliRunner().invoke(cli, ["analyze", model, "-m", "64K", "--json"]).output)
    assert report["slow"]["traffic"]["written"] > 0 and report["slow"]["traffic"]["read"] > 0


def test_analyze_names_why_the_host_runtime_cannot_run_the_plan(tmp_path):
    """The host runtime sizes its slow arena at twice the bytes of every
    tensor; three 1 GiB tensors exceed its 32-bit capacity, so the session
    is refused and analyze reports the refusal instead of the traffic."""
    from onnx import TensorProto, helper

    shape = [1, 4, 8192, 8192]
    model = str(save_onnx(tmp_path, "large", [helper.make_node("Relu", ["x"], ["h"]),
                                              helper.make_node("Relu", ["h"], ["y"])],
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)]))
    result = CliRunner().invoke(cli, ["analyze", model, "-m", "1M+4096M"], env={"NO_COLOR": "1"})
    assert result.exit_code == 0, result.output
    row = next(line for line in result.output.splitlines() if "slow traffic" in line)
    assert row.split() == ["slow", "traffic", "not", "measured:", "Host", "slow", "capacity", "exceeds",
                           "the", "runtime", "limit"]
    report = json.loads(CliRunner().invoke(cli, ["analyze", model, "-m", "1M+4096M", "--json"]).output)
    assert report["slow"]["traffic"] is None


def test_trace_runs_an_input_dependent_loop_on_the_given_input(tmp_path):
    ops = Path(__file__).parent / "fixtures" / "tflite" / "ops"
    recorded = np.load(ops / "float_while_two_variables.npz")
    for name, key in (("x", "input_0"), ("y", "input_1")):
        np.save(tmp_path / f"{name}.npy", recorded[key][0])
    result = CliRunner().invoke(cli, ["analyze", str(ops / "float_while_two_variables.tflite"), "-m", "64K",
                                      "--trace", "--input", f"x={tmp_path / 'x.npy'}",
                                      "--input", f"y={tmp_path / 'y.npy'}"])
    assert result.exit_code == 0, result.output
    assert "traced on runtime" in result.output and "given input" in result.output
    assert "mismatch" not in result.output


def test_session_trace_reports_events_in_order(linear_plan):
    with Session(linear_plan) as session:
        outputs, events, counters = session.trace({"input": np.ones((1, 64), np.float32)})
    assert outputs["output"].sum() == 64
    # One stage: the input is allocated in fast first and read there.
    kinds = [event["kind"] for event in events]
    assert (kinds[0], events[0]["pool"], events[0]["stage"]) == ("alloc", "fast", None)
    assert counters["load_bytes"] == 0
    assert kinds.count("stage_begin") == kinds.count("stage_end") == 1
    assert kinds.index("stage_begin") < kinds.index("stage_end") == len(kinds) - 2
    assert [event["op"] for event in events if event["kind"] == "op"] == [0, 1, 2]
    assert sum(event["bytes"] for event in events if event["kind"] == "load") == counters["load_bytes"]


def test_a_trace_that_outgrows_its_buffer_reruns_from_the_session_state(tmp_path, monkeypatch):
    """A trace whose first buffer holds too few events runs again from the
    variables the session held before the call, so its outputs, events and the
    state it leaves are those of a trace whose buffer fits."""
    model = Path(__file__).parent / "fixtures" / "tflite" / "ops" / "float_variable_window.tflite"
    x = np.load(model.with_suffix(".npz"))["input_0"]
    plan = tmp_path / "window.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(model), "-m", "256K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    with Session(plan) as fits, Session(plan) as retried:
        name, output = fits.inputs[0]["name"], fits.outputs[0]["name"]
        for session in (fits, retried):
            session.run({name: x[0]})
        expected = fits.trace({name: x[1]})
        monkeypatch.setattr(runtime, "_TRACE_EVENTS", 1)
        traced = retried.trace({name: x[1]})
        assert len(traced[1]) > 1
        np.testing.assert_array_equal(traced[0][output], expected[0][output])
        assert traced[1:] == expected[1:]
        np.testing.assert_array_equal(retried.run({name: x[2]})[output], fits.run({name: x[2]})[output])


@pytest.mark.parametrize("axes_input", [False, True])
def test_spatial_mean_without_kept_axes_runs_as_a_global_pool(tmp_path, axes_input):
    """ReduceMean over H and W with keepdims=0, as ShuffleNet and MNASNet end."""
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    weight = numpy_helper.from_array(np.random.default_rng(3).normal(size=(6, 3, 3, 3)).astype(np.float32), "w")
    mean_inputs, opset, attrs = ["conv"], 13, {"axes": [2, 3]}
    initializers = [weight]
    if axes_input:
        initializers.append(numpy_helper.from_array(np.array([2, 3], dtype=np.int64), "axes"))
        mean_inputs, opset, attrs = ["conv", "axes"], 18, {}
    nodes = [helper.make_node("Conv", ["input", "w"], ["conv"], pads=[1, 1, 1, 1]),
             helper.make_node("ReduceMean", mean_inputs, ["output"], keepdims=0, **attrs)]
    source = save_onnx(tmp_path, "mean", nodes,
                       [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
                       [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 6])],
                       initializers, opset=opset, ir_version=8)
    plan = tmp_path / "mean.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", "4K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    x = np.random.default_rng(4).uniform(-1, 1, (1, 3, 8, 8)).astype(np.float32)
    expected = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    with Session(plan) as session:
        actual = session.run({"input": x.transpose(0, 2, 3, 1)})["output"]
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("quantized", [False, True], ids=["float", "int8"])
@pytest.mark.parametrize("kind, length, attrs", [
    ("GlobalAveragePool", 1, {}), ("GlobalMaxPool", 1, {}),
    ("MaxPool", 128, {"kernel_shape": [3], "strides": [2], "pads": [1, 1]}),
    ("AveragePool", 64, {"kernel_shape": [5], "strides": [4], "pads": [2, 1]}),
    ("ConvTranspose", 513, {"kernel_shape": [4], "strides": [2], "pads": [1, 0]}),
], ids=lambda value: value if isinstance(value, str) else "")
def test_one_dimensional_pools_and_transposed_convolutions_match_onnx_runtime(
        tmp_path, kind, length, attrs, quantized):
    """Over a width of one, whole and in bands of rows that the signal needs at 1 KiB."""
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(6)
    initializers, inputs, nodes = [], ["input"], []
    if kind == "ConvTranspose":
        initializers.append(numpy_helper.from_array(rng.normal(scale=0.2, size=(4, 4, 4)).astype(np.float32), "w"))
        inputs.append("w")
    if quantized:
        initializers += [numpy_helper.from_array(np.float32(0.02), "s"), numpy_helper.from_array(np.int8(0), "z")]
        nodes += [helper.make_node("QuantizeLinear", ["input", "s", "z"], ["q"]),
                  helper.make_node("DequantizeLinear", ["q", "s", "z"], ["x"])]
        inputs[0] = "x"
        if kind == "ConvTranspose":
            initializers[0] = numpy_helper.from_array(rng.integers(-100, 100, (4, 4, 4)).astype(np.int8), "wq")
            initializers.append(numpy_helper.from_array(np.float32(0.004), "ws"))
            nodes.append(helper.make_node("DequantizeLinear", ["wq", "ws", "z"], ["w"]))
    nodes.append(helper.make_node(kind, inputs, ["f" if quantized else "output"], **attrs))
    if quantized:
        nodes += [helper.make_node("QuantizeLinear", ["f", "s", "z"], ["fq"]),
                  helper.make_node("DequantizeLinear", ["fq", "s", "z"], ["output"])]
    source = save_onnx(tmp_path, "signal", nodes,
                       [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4, 256])],
                       [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, length])],
                       initializers, opset=17, ir_version=8)
    x = rng.uniform(-2, 2, (1, 4, 256)).astype(np.float32)
    expected = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    # A global maximum reads the signal whole.
    for budget in ("64K", "64K+64K" if kind == "GlobalMaxPool" else "1K+64K"):
        plan = tmp_path / "signal.tgrs"
        result = CliRunner().invoke(cli, ["compile", str(source), "-m", budget, "-o", str(plan)])
        assert result.exit_code == 0, result.output
        with Session(plan) as session:
            actual = session.run({"input": x.transpose(0, 2, 1)})["output"]
        np.testing.assert_allclose(actual.transpose(0, 2, 1), expected, rtol=1e-5,
                                   atol=0.0201 if quantized else 1e-5)


@pytest.mark.parametrize("middle", [
    [("Sigmoid", ["turned"], ["changed"])],
    [("Sigmoid", ["turned"], ["gate"]), ("Mul", ["turned", "gate"], ["changed"])],
    [("Mul", ["turned", "scalar"], ["changed"])],
    [("Add", ["turned", "per_element"], ["changed"])],
    [("Add", ["turned", "per_row"], ["half"]), ("Abs", ["half"], ["changed"])],
], ids=lambda nodes: "_".join(node[0] for node in nodes))
def test_operators_between_two_products_run_without_transposes(tmp_path, middle):
    """Turned to the other axis order and back by the model, they run on the
    products' rows as they are; the two Transposes left convert the model's
    input and output. One value per row would not tile, so that Add stays."""
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(5)
    shapes = {"w1": (6, 6), "w2": (6, 6), "scalar": (), "per_element": (1, 6, 24), "per_row": (1, 24)}
    source = save_onnx(
        tmp_path, "between",
        [helper.make_node("MatMul", ["input", "w1"], ["rows"]),
         helper.make_node("Transpose", ["rows"], ["turned"], perm=[0, 2, 1]),
         *(helper.make_node(*node) for node in middle),
         helper.make_node("Transpose", ["changed"], ["back"], perm=[0, 2, 1]),
         helper.make_node("MatMul", ["back", "w2"], ["output"])],
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 24, 6])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 24, 6])],
        [numpy_helper.from_array(np.asarray(rng.normal(size=shape), np.float32), name)
         for name, shape in shapes.items()], opset=17, ir_version=8)
    graph = plan_model(str(source), ("64K",))
    assert [op.op_type for op in graph.ops].count("Transpose") == (4 if "per_row" in middle[0][1] else 2)
    x = rng.normal(size=(1, 24, 6)).astype(np.float32)
    expected = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    for budget in ("64K", "1K+64K"):
        plan = tmp_path / "between.tgrs"
        result = CliRunner().invoke(cli, ["compile", str(source), "-m", budget, "-o", str(plan)])
        assert result.exit_code == 0, result.output
        with Session(plan) as session:
            actual = session.run({"input": x.transpose(0, 2, 1)})["output"]
        np.testing.assert_allclose(actual.transpose(0, 2, 1), expected, rtol=1e-5, atol=1e-5)


def _mul_model(full, shape, constant, quantized):
    """a * b with b of `shape`, a constant or an input, in float or int8."""
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(1)
    values = rng.integers(-100, 100, shape)
    nodes, initializers, operands = [], [], []
    inputs = [helper.make_tensor_value_info("a", TensorProto.FLOAT, full)]
    if constant:
        initializers.append(numpy_helper.from_array(values.astype(np.int8 if quantized else np.float32), "b"))
    else:
        inputs.append(helper.make_tensor_value_info("b", TensorProto.FLOAT, shape))
    for name, scale, zero in (("a", 0.05, 3), ("b", 0.03, 0), ("y", 0.1, 1)):
        initializers += [numpy_helper.from_array(np.float32(scale), name + "_s"),
                         numpy_helper.from_array(np.int8(zero), name + "_z")]
    for name in "ab":
        held = name
        if quantized and name not in [i.name for i in initializers]:
            held = name + "_q"
            nodes.append(helper.make_node("QuantizeLinear", [name, name + "_s", name + "_z"], [held]))
        if quantized:
            nodes.append(helper.make_node("DequantizeLinear", [held, name + "_s", name + "_z"], [name + "_f"]))
        operands.append(name + "_f" if quantized else name)
    nodes.append(helper.make_node("Mul", operands, ["product" if quantized else "y"]))
    if quantized:
        nodes += [helper.make_node("QuantizeLinear", ["product", "y_s", "y_z"], ["y_q"]),
                  helper.make_node("DequantizeLinear", ["y_q", "y_s", "y_z"], ["y"])]
    graph = helper.make_graph(nodes, "broadcast", inputs,
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, full)], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    return model, {i.name: rng.normal(size=[d.dim_value for d in i.type.tensor_type.shape.dim]).astype(np.float32)
                   for i in inputs}


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("constant", [False, True])
def test_every_rank_5_broadcast_matches_onnx_runtime(tmp_path, constant, quantized):
    """Each set of repeated axes in the second operand."""
    import itertools

    import onnx
    import onnxruntime as ort

    full = (2, 3, 2, 3, 4)
    for kept in itertools.product((False, True), repeat=5):
        shape = tuple(extent if keep else 1 for extent, keep in zip(full, kept))
        model, feeds = _mul_model(full, shape, constant, quantized)
        expected, = ort.InferenceSession(model.SerializeToString(),
                                         providers=["CPUExecutionProvider"]).run(None, feeds)
        plan = tmp_path / "broadcast.tgrs"
        onnx.save(model, tmp_path / "broadcast.onnx")
        result = CliRunner().invoke(cli, ["compile", str(tmp_path / "broadcast.onnx"), "-m", "16K", "-o", str(plan)])
        assert result.exit_code == 0, result.output
        with Session(plan) as session:
            actual, = session.run({i["name"]: feeds[i["name"]] for i in session.inputs}).values()
        assert np.allclose(actual, expected, atol=0.1001 if quantized else 1e-5), shape


def test_a_rank_6_broadcast_inside_an_operand_is_refused(tmp_path):
    import onnx

    for shape, accepted in (((1, 1, 1, 2, 3, 2), True), ((2, 1, 1, 2, 3, 2), False)):
        model, _ = _mul_model((2, 2, 3, 2, 3, 2), shape, False, False)
        onnx.save(model, tmp_path / "broadcast.onnx")
        result = CliRunner().invoke(cli, ["compile", str(tmp_path / "broadcast.onnx"), "-m", "16K",
                                          "-o", str(tmp_path / "broadcast.tgrs")])
        assert (result.exit_code == 0) == accepted, result.output
        assert accepted or "broadcasting inside an operand needs an output of rank at most 5" in result.output


@pytest.mark.usefixtures("require_host_library")
def test_the_loader_refuses_a_rank_6_broadcast_inside_an_operand(tmp_path, monkeypatch):
    import onnx

    monkeypatch.setattr("tigris.analysis.broadcast.MAX_RANK", 6)
    model, _ = _mul_model((2, 2, 3, 2, 3, 2), (2, 1, 1, 2, 3, 2), False, False)
    onnx.save(model, tmp_path / "broadcast.onnx")
    result = CliRunner().invoke(cli, ["compile", str(tmp_path / "broadcast.onnx"), "-m", "16K",
                                      "-o", str(tmp_path / "broadcast.tgrs")])
    assert "the runtime loader refuses the plan: operator contract is not executable" in result.output


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("bounds", [
    ((0,), (1,), (0,)), ((2,), (9,), (0,)), ((1,), (3,), (2,)), ((-1,), (99,), (-1,)),
    ((1, 0), (3, 1), (0, 3)), ((0, 1, 1), (2, 2, 3), (1, 2, 4))])
def test_slices_of_five_axes_match_onnx_runtime(tmp_path, bounds, quantized):
    """Query, key and value of an attention layer are slices of the leading axis of five."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    shape = (3, 2, 4, 2, 5)
    ints = [numpy_helper.from_array(np.asarray(v, np.int64), n) for n, v in zip(("start", "end", "axes"), bounds)]
    ints += [numpy_helper.from_array(np.float32(0.05), "s"), numpy_helper.from_array(np.int8(3), "z")]
    pair = lambda name, made: [helper.make_node("QuantizeLinear", [name, "s", "z"], [name + "_q"]),  # noqa: E731
                               helper.make_node("DequantizeLinear", [name + "_q", "s", "z"], [made])]
    nodes = [*(pair("a", "x") if quantized else [helper.make_node("Relu", ["a"], ["x"])]),
             helper.make_node("Slice", ["x", "start", "end", "axes"], ["part" if quantized else "y"]),
             *(pair("part", "y") if quantized else [])]
    model = helper.make_model(helper.make_graph(
        nodes, "slice", [helper.make_tensor_value_info("a", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)], ints),
        opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    model = onnx.shape_inference.infer_shapes(model)
    data = np.random.default_rng(1).normal(size=shape).astype(np.float32)
    expected, = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"a": data})
    onnx.save(model, tmp_path / "slice.onnx")
    plan = tmp_path / "slice.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(tmp_path / "slice.onnx"), "-m", "16K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    with Session(plan) as session:
        actual, = session.run({"a": data}).values()
    assert np.allclose(actual, expected, atol=1e-6)


def _float_model(nodes, inputs, result, tmp_path, name):
    """A float model of `nodes` over named shapes: its path, inputs and ONNX Runtime's output."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node(*node, **attrs) for *node, attrs in nodes], name,
        [helper.make_tensor_value_info(k, TensorProto.FLOAT, s) for k, s in inputs.items()],
        [helper.make_tensor_value_info(result, TensorProto.FLOAT, None)])
    model = onnx.shape_inference.infer_shapes(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8))
    onnx.save(model, tmp_path / f"{name}.onnx")
    rng = np.random.default_rng(1)
    feeds = {k: rng.normal(size=s).astype(np.float32) for k, s in inputs.items()}
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return tmp_path / f"{name}.onnx", feeds, session.run(None, feeds)[0]


def _assert_runs_as(path, feeds, expected):
    """Ranks 3 and 4 pass the boundary channels-last, unless the plan keeps the model's order."""
    plan = path.with_suffix(".tgrs")
    result = CliRunner().invoke(cli, ["compile", str(path), "-m", "16K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    last = lambda x: np.moveaxis(x, 1, -1) if x.ndim in (3, 4) else x  # noqa: E731
    with Session(plan) as session:
        given = {i["name"]: feeds[i["name"]] if i["shape"] == feeds[i["name"]].shape else last(feeds[i["name"]])
                 for i in session.inputs}
        actual, = session.run(given).values()
    expected = expected if actual.shape == expected.shape else last(expected)
    assert np.allclose(actual, expected, atol=1e-5)


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("rank,axis", [(rank, axis) for rank in (1, 2, 3, 4, 5) for axis in range(rank)])
def test_a_concat_on_any_axis_matches_onnx_runtime(tmp_path, rank, axis, batch):
    """Joined feature vectors in front of a dense layer are rank 2."""
    first = [batch, 3, 5, 7, 2][:rank]
    second = [extent + (a == axis) for a, extent in enumerate(first)]
    _assert_runs_as(*_float_model([
        ("Relu", ["a"], ["x"], {}), ("Tanh", ["b"], ["z"], {}),
        ("Concat", ["x", "z"], ["y"], {"axis": axis})], {"a": first, "b": second}, "y", tmp_path, "concat"))


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("kind", ["Add", "Sub", "Div", "Max"])
@pytest.mark.parametrize("shape", [(5,), (4, 5), (4, 1), (3, 4, 5), (3, 1, 1)])
def test_an_operand_of_fewer_axes_matches_onnx_runtime(tmp_path, kind, shape):
    _assert_runs_as(*_float_model([
        ("Relu", ["a"], ["x"], {}), ("Exp", ["b"], ["z"], {}), (kind, ["x", "z"], ["y"], {})],
        {"a": [2, 3, 4, 5], "b": shape}, "y", tmp_path, "operands"))


@pytest.mark.usefixtures("require_host_library")
def test_an_int8_layer_norm_takes_a_quantized_scale_and_bias(tmp_path):
    """A static quantizer stores both as int8 and int32; the kernel reads float32."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(4)
    constant = lambda name, value: numpy_helper.from_array(np.asarray(value), name)  # noqa: E731
    initializers = [constant("x_s", np.float32(0.03)), constant("x_z", np.int8(-5)),
                    constant("y_s", np.float32(0.02)), constant("y_z", np.int8(2)),
                    constant("g_s", np.float32(0.01)), constant("g_z", np.int8(0)),
                    constant("b_s", np.float32(0.0003)), constant("b_z", np.int32(0)),
                    constant("g", rng.integers(60, 127, 8).astype(np.int8)),
                    constant("b", rng.integers(-900, 900, 8).astype(np.int32))]
    nodes = [helper.make_node("QuantizeLinear", ["x", "x_s", "x_z"], ["x_q"]),
             *(helper.make_node("DequantizeLinear", [source, scale + "_s", scale + "_z"], [scale + "_f"])
               for source, scale in (("x_q", "x"), ("g", "g"), ("b", "b"))),
             helper.make_node("LayerNormalization", ["x_f", "g_f", "b_f"], ["n"], axis=-1),
             helper.make_node("QuantizeLinear", ["n", "y_s", "y_z"], ["y_q"]),
             helper.make_node("DequantizeLinear", ["y_q", "y_s", "y_z"], ["y"])]
    model = helper.make_model(helper.make_graph(
        nodes, "norm", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [6, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [6, 8])], initializers),
        opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    path = tmp_path / "norm.onnx"
    onnx.save(model, path)
    data = rng.normal(size=(6, 8)).astype(np.float32)
    expected, = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": data})
    result = CliRunner().invoke(cli, ["compile", str(path), "-m", "16K", "-o", str(tmp_path / "norm.tgrs")])
    assert result.exit_code == 0, result.output
    with Session(tmp_path / "norm.tgrs") as session:
        actual, = session.run({"x": data}).values()
    assert np.allclose(actual, expected, atol=0.0201)


@pytest.mark.usefixtures("require_host_library")
def test_two_recurrent_layers_run_in_a_float_section(tmp_path):
    """Between two layers a Transpose and a Reshape drop the direction axis of one."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(4)
    constant = lambda name, value: numpy_helper.from_array(np.asarray(value), name)  # noqa: E731
    initializers = [constant("shape", np.int64([5, 1, 4])), constant("s", np.float32(0.01)), constant("z", np.int8(0)),
                    constant("g", rng.integers(-99, 99, (4, 3)).astype(np.int8)), constant("g_s", np.float32(0.01))]
    nodes, value = [], "x"
    for layer, width in enumerate((6, 4)):
        initializers += [constant(f"w{layer}", rng.normal(size=(1, 16, width)).astype(np.float32)),
                         constant(f"r{layer}", rng.normal(size=(1, 16, 4)).astype(np.float32))]
        nodes += [helper.make_node("LSTM", [value, f"w{layer}", f"r{layer}"], [f"h{layer}"], hidden_size=4),
                  helper.make_node("Transpose", [f"h{layer}"], [f"t{layer}"], perm=[0, 2, 1, 3]),
                  helper.make_node("Reshape", [f"t{layer}", "shape"], [f"o{layer}"])]
        value = f"o{layer}"
    nodes += [helper.make_node("QuantizeLinear", [value, "s", "z"], ["q"]),
              helper.make_node("DequantizeLinear", ["q", "s", "z"], ["d"]),
              helper.make_node("DequantizeLinear", ["g", "g_s", "z"], ["g_f"]),
              helper.make_node("MatMul", ["d", "g_f"], ["m"]),
              helper.make_node("QuantizeLinear", ["m", "s", "z"], ["m_q"]),
              helper.make_node("DequantizeLinear", ["m_q", "s", "z"], ["y"])]
    model = onnx.shape_inference.infer_shapes(helper.make_model(helper.make_graph(
        nodes, "recurrent", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [5, 1, 6])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [5, 1, 3])], initializers),
        opset_imports=[helper.make_opsetid("", 17)], ir_version=8))
    path = tmp_path / "recurrent.onnx"
    onnx.save(model, path)
    data = rng.normal(size=(5, 1, 6)).astype(np.float32)
    expected, = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": data})
    plan = tmp_path / "recurrent.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(path), "-m", "16K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    with Session(plan) as session:
        given = session.inputs[0]
        actual, = session.run({"x": data if given["shape"] == data.shape else np.moveaxis(data, 1, -1)}).values()
    expected = expected if actual.shape == expected.shape else np.moveaxis(expected, 1, -1)
    assert np.allclose(actual, expected, atol=0.0101)


def _repeat(name, source, shape, axis, count):
    """Nodes, constants and result shape of repeating each element along ``axis`` ``count`` times."""
    from onnx import helper, numpy_helper

    opened = [*shape[:axis + 1], 1, *shape[axis + 1:]]
    copies = [count if a == axis + 1 else 1 for a in range(len(opened))]
    closed = [extent * count if a == axis else extent for a, extent in enumerate(shape)]
    return ([helper.make_node("Reshape", [source, f"{name}_open"], [f"{name}_o"]),
             helper.make_node("Tile", [f"{name}_o", f"{name}_copies"], [f"{name}_t"]),
             helper.make_node("Reshape", [f"{name}_t", f"{name}_close"], [name])],
            [numpy_helper.from_array(np.array(value, np.int64), f"{name}_{what}")
             for what, value in (("open", opened), ("copies", copies), ("close", closed))], closed)


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("form", ["picture", "channels_last", "signal", "resize_1d", "tile", "expand"])
def test_copies_match_onnx_runtime(tmp_path, form, quantized):
    """Repeated rows and columns run as one Resize between two convolutions;
    a Tile of whole runs and an Expand run as copies."""
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    from tigris.emitters.binary.defs import OP_TYPE_MAP
    from tigris.emitters.binary.reader import read_binary_plan

    rng = np.random.default_rng(21)
    shape = [1, 6, 10] if form in ("signal", "resize_1d") else [1, 6, 10, 8]
    spatial = len(shape) - 2
    constant = lambda name, value: numpy_helper.from_array(np.asarray(value), name)  # noqa: E731
    initializers = [constant("s", np.float32(0.02)), constant("z", np.int8(3))]
    nodes = []

    def conv(source, name):
        weight, bias = (rng.uniform(-0.3, 0.3, size).astype(np.float32)
                        for size in ((6, 6, *[3] * spatial), 6))
        initializers.extend([constant(f"{name}_b", bias), constant(f"{name}_ws", np.float32(0.003)),
                             constant(f"{name}_wz", np.int8(0)),
                             constant(f"{name}_w", np.round(weight / 0.003).astype(np.int8) if quantized else weight)])
        if quantized:
            nodes.append(helper.make_node(
                "DequantizeLinear", [f"{name}_w", f"{name}_ws", f"{name}_wz"], [f"{name}_wf"]))
        nodes.append(helper.make_node("Conv", [source, f"{name}_wf" if quantized else f"{name}_w", f"{name}_b"],
                                      [name], pads=[1] * 2 * spatial))
        return encoded(name)

    def encoded(name):
        if not quantized:
            return name
        nodes.extend([helper.make_node("QuantizeLinear", [name, "s", "z"], [f"{name}_q"]),
                      helper.make_node("DequantizeLinear", [f"{name}_q", "s", "z"], [f"{name}_f"])])
        return f"{name}_f"

    value = conv(encoded("input") if quantized else "input", "first")
    if form in ("picture", "channels_last", "signal"):
        held = shape
        if form == "channels_last":
            nodes.append(helper.make_node("Transpose", [value], ["last"], perm=[0, 2, 3, 1]))
            value, held = "last", [1, 10, 8, 6]
        first = 1 if form == "channels_last" else 2
        for step, count in enumerate((2, 3)[:spatial]):
            made, constants, held = _repeat(f"up{step}", value, held, first + step, count)
            nodes.extend(made)
            initializers.extend(constants)
            value = f"up{step}"
        if form == "channels_last":
            nodes.append(helper.make_node("Transpose", [value], ["up"], perm=[0, 3, 1, 2]))
            value = "up"
    elif form == "resize_1d":
        initializers.append(constant("scales", np.array([1, 1, 2], np.float32)))
        nodes.append(helper.make_node("Resize", [value, "", "scales"], ["up"], mode="nearest",
                                      coordinate_transformation_mode="asymmetric", nearest_mode="floor"))
        value = "up"
    elif form == "tile":
        initializers.append(constant("copies", np.array([1, 1, 2, 3], np.int64)))
        nodes.append(helper.make_node("Tile", [value, "copies"], ["up"]))
        value = "up"
    else:
        initializers.append(constant("whole", np.array([1, 6, 5, 8], np.int64)))
        nodes.append(helper.make_node("MaxPool", [value], ["row"], kernel_shape=[10, 1]))
        nodes.append(helper.make_node("Expand", [encoded("row"), "whole"], ["up"]))
        value = "up"
    result = conv(encoded(value) if value != "first" else value, "second")
    nodes.append(helper.make_node("Identity", [result], ["output"]))
    source = save_onnx(tmp_path, form, nodes, [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
                       [helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
                       initializers, opset=17, ir_version=8)
    x = rng.uniform(-1, 1, shape).astype(np.float32)
    options = ort.SessionOptions()
    # Without it, int8 products saturate on x86 CPUs that lack VNNI.
    options.add_session_config_entry("session.x64quantprecision", "1")
    expected = ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    plan = tmp_path / "copies.tgrs"
    compiled = CliRunner().invoke(cli, ["compile", str(source), "-m", "64K", "-o", str(plan)])
    assert compiled.exit_code == 0, compiled.output
    kinds = [op["op_type"] for op in read_binary_plan(plan.read_bytes())["ops"]]
    if form in ("picture", "channels_last"):
        assert kinds == [OP_TYPE_MAP[kind] for kind in ("Conv", "Resize", "Conv")]
    with Session(plan) as session:
        actual = session.run({"input": np.moveaxis(x, 1, -1).copy()})["output"]
    np.testing.assert_allclose(np.moveaxis(actual, -1, 1), expected, atol=0.021 if quantized else 1e-5)


@pytest.mark.parametrize("kind", ["Split", "ReduceMax"])
def test_a_split_and_a_maximum_run_in_a_float_section(tmp_path, kind):
    """Neither needs a scale in float32, and the sizes of a Split are int64."""
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    step, width = {
        "Split": ([helper.make_node("Split", ["f", "sizes"], ["a", "b"], axis=1),
                   helper.make_node("Sub", ["a", "b"], ["r"])], 4),
        "ReduceMax": ([helper.make_node("ReduceMax", ["f"], ["r"], axes=[1], keepdims=1)], 1)}[kind]
    source = save_onnx(
        tmp_path, "section",
        [helper.make_node("QuantizeLinear", ["input", "s", "z"], ["q"]),
         helper.make_node("DequantizeLinear", ["q", "s", "z"], ["x"]),
         helper.make_node("Softmax", ["x"], ["f"], axis=-1), *step,
         helper.make_node("QuantizeLinear", ["r", "s", "z"], ["rq"]),
         helper.make_node("DequantizeLinear", ["rq", "s", "z"], ["output"])],
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 8, 6])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, width, 6])],
        [numpy_helper.from_array(np.float32(0.02), "s"), numpy_helper.from_array(np.int8(0), "z"),
         numpy_helper.from_array(np.array([4, 4], np.int64), "sizes")], opset=17, ir_version=8)
    x = np.random.default_rng(8).uniform(-2, 2, (1, 8, 6)).astype(np.float32)
    expected = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    plan = tmp_path / "section.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    with Session(plan) as session:
        # The runtime stores rank-3 activations channels-last.
        actual = session.run({"input": x.transpose(0, 2, 1).copy()})["output"]
    np.testing.assert_allclose(actual.transpose(0, 2, 1), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kind", ["Add", "MatMul", "Mul", "Sigmoid"])
def test_an_operator_with_one_unencoded_operand_runs_in_float(tmp_path, kind):
    """The quantizer left an operand without a scale: the other is dequantized,
    the operator runs in float32 and its result is quantized."""
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    source = save_onnx(
        tmp_path, "mixed",
        [helper.make_node("QuantizeLinear", ["input", "s", "z"], ["q"]),
         helper.make_node("DequantizeLinear", ["q", "s", "z"], ["x"]),
         (helper.make_node("Add", ["x", "x"], ["unencoded"]) if kind == "Sigmoid" else
          helper.make_node("Softmax", ["x"], ["unencoded"], axis=-1)),
         helper.make_node(kind, ["unencoded"] if kind == "Sigmoid" else ["unencoded", "x"], ["f"]),
         helper.make_node("QuantizeLinear", ["f", "t", "z"], ["fq"]),
         helper.make_node("DequantizeLinear", ["fq", "t", "z"], ["output"])],
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [8, 8])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [8, 8])],
        [numpy_helper.from_array(np.float32(0.02), "s"), numpy_helper.from_array(np.int8(0), "z"),
         numpy_helper.from_array(np.float32(0.025), "t")], opset=17, ir_version=8)
    x = np.random.default_rng(8).uniform(-2, 2, (8, 8)).astype(np.float32)
    expected = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    plan = tmp_path / "mixed.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    with Session(plan) as session:
        np.testing.assert_allclose(session.run({"input": x})["output"], expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("form", ["depthwise", "dilated_depthwise", "multiplier", "no_kernel_shape",
                                  "no_kernel_shape_stride_1"])
def test_one_dimensional_convolutions_match_onnx_runtime(tmp_path, form):
    """A grouped 1D convolution runs as a 2D depthwise over a width of one; a
    1D convolution that leaves kernel_shape to its weight is still 1D."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(5)
    channels, length = 6, 20
    out_channels = 12 if form == "multiplier" else channels
    group = 1 if form.startswith("no_kernel_shape") else channels
    in_per_group = channels if form.startswith("no_kernel_shape") else 1
    weight = rng.normal(size=(out_channels, in_per_group, 3)).astype(np.float32)
    attrs = {"group": group, "pads": [2, 2] if form == "dilated_depthwise" else [1, 1]}
    if form == "dilated_depthwise":
        attrs["dilations"] = [2]
    if not form.startswith("no_kernel_shape"):
        attrs["kernel_shape"] = [3]
    elif form == "no_kernel_shape":
        attrs["strides"] = [2]
    nodes = [helper.make_node("Conv", ["input", "w", "b"], ["conv"], **attrs),
             helper.make_node("Relu", ["conv"], ["output"])]
    initializers = [numpy_helper.from_array(weight, "w"),
                    numpy_helper.from_array(rng.normal(size=out_channels).astype(np.float32), "b")]
    model = helper.make_model(helper.make_graph(
        nodes, "conv1d", [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, channels, length])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, None)], initializers),
        opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model)
    source = tmp_path / "conv1d.onnx"
    onnx.save(model, source)
    plan = tmp_path / "conv1d.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", "8K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    x = rng.uniform(-1, 1, (1, channels, length)).astype(np.float32)
    expected = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    with Session(plan) as session:
        actual = session.run({"input": x.transpose(0, 2, 1)})["output"]
    np.testing.assert_allclose(actual.transpose(0, 2, 1), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("also_output", [False, True])
def test_a_flatten_into_a_product_keeps_the_model_order(tmp_path, also_output):
    """The flatten a Gemm reads may stay in stored order, its weights permuted,
    but not when the model also returns it."""
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(6)
    nodes = [helper.make_node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1]),
             helper.make_node("Flatten", ["c"], ["flat"]),
             helper.make_node("Gemm", ["flat", "fw"], ["y"], transB=1)]
    outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])]
    if also_output:
        outputs.insert(0, helper.make_tensor_value_info("flat", TensorProto.FLOAT, [1, 120]))
    source = save_onnx(tmp_path, "flatten", nodes,
                       [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 6, 4])],
                       outputs,
                       [numpy_helper.from_array(rng.normal(size=(5, 2, 3, 3)).astype(np.float32), "w"),
                        numpy_helper.from_array(rng.normal(size=(3, 120)).astype(np.float32), "fw")],
                       opset=17, ir_version=8)
    plan = tmp_path / "flatten.tgrs"
    assert CliRunner().invoke(cli, ["compile", str(source), "-m", "64K", "-o", str(plan)]).exit_code == 0
    x = rng.uniform(-1, 1, (1, 2, 6, 4)).astype(np.float32)
    session = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
    expected = dict(zip([o.name for o in outputs], session.run(None, {"x": x})))
    with Session(plan) as runtime_session:
        actual = runtime_session.run({"x": x.transpose(0, 2, 3, 1)})
    for name, value in expected.items():
        np.testing.assert_allclose(actual[name].reshape(value.shape), value, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("op_type, auto_pad, stride, size", [
    ("Conv", "SAME_UPPER", 2, 9), ("Conv", "SAME_UPPER", 2, 8), ("Conv", "SAME_LOWER", 2, 9),
    ("Conv", "VALID", 1, 8), ("MaxPool", "SAME_UPPER", 2, 9), ("AveragePool", "SAME_UPPER", 2, 7),
    ("AveragePool", "SAME_LOWER", 1, 6)])
def test_auto_pad_matches_onnx_runtime(tmp_path, op_type, auto_pad, stride, size):
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(8)
    inputs, initializers = ["x"], []
    attrs = {"auto_pad": auto_pad, "strides": [stride, stride], "kernel_shape": [3, 3]}
    if op_type == "Conv":
        inputs.append("w")
        initializers.append(numpy_helper.from_array(rng.normal(size=(4, 3, 3, 3)).astype(np.float32), "w"))
    model = helper.make_model(helper.make_graph(
        [helper.make_node(op_type, inputs, ["y"], **attrs)], "auto_pad",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)], initializers),
        opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model)
    source = tmp_path / "auto_pad.onnx"
    onnx.save(model, source)
    plan = tmp_path / "auto_pad.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    x = rng.uniform(-1, 1, (1, 3, size, size)).astype(np.float32)
    expected = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    with Session(plan) as session:
        actual = session.run({"x": x.transpose(0, 2, 3, 1)})["y"].transpose(0, 3, 1, 2)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("group, out_channels, rank", [(2, 4, 4), (4, 8, 4), (2, 6, 3)])
def test_grouped_convolutions_match_onnx_runtime(tmp_path, group, out_channels, rank):
    """A grouped convolution that is not depthwise runs as one per group."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(9)
    channels = 8
    spatial = [7, 6] if rank == 4 else [11]
    kernel = [3] * (rank - 2)
    weight = rng.normal(size=(out_channels, channels // group, *kernel)).astype(np.float32)
    model = helper.make_model(helper.make_graph(
        [helper.make_node("Conv", ["x", "w", "b"], ["y"], group=group, pads=[1] * (2 * (rank - 2)),
                          strides=[2] * (rank - 2))], "grouped",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, channels, *spatial])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(weight, "w"),
         numpy_helper.from_array(rng.normal(size=out_channels).astype(np.float32), "b")]),
        opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model)
    source = tmp_path / "grouped.onnx"
    onnx.save(model, source)
    plan = tmp_path / "grouped.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    x = rng.uniform(-1, 1, (1, channels, *spatial)).astype(np.float32)
    expected = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    order = (0, *range(2, rank), 1)
    with Session(plan) as session:
        actual = session.run({"x": x.transpose(order)})["y"]
    np.testing.assert_allclose(actual.transpose(np.argsort(order)), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("op_type, size, kernel, stride, pads", [
    ("MaxPool", 7, 3, 2, 0), ("MaxPool", 8, 2, 3, 0), ("AveragePool", 7, 3, 2, 0),
    ("AveragePool", 10, 3, 2, 1), ("MaxPool", 6, 3, 2, 1), ("MaxPool", 5, 2, 3, 1)])
def test_ceil_mode_pools_match_onnx_runtime(tmp_path, op_type, size, kernel, stride, pads):
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    model = helper.make_model(helper.make_graph(
        [helper.make_node(op_type, ["x"], ["y"], kernel_shape=[kernel, kernel], strides=[stride, stride],
                          pads=[pads] * 4, ceil_mode=1)], "ceil",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)]),
        opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    source = tmp_path / "ceil.onnx"
    onnx.save(model, source)
    plan = tmp_path / "ceil.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    x = np.random.default_rng(10).uniform(-1, 1, (1, 3, size, size)).astype(np.float32)
    expected = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    with Session(plan) as session:
        actual = session.run({"x": x.transpose(0, 2, 3, 1)})["y"].transpose(0, 3, 1, 2)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_a_requantization_tiles_and_matches_its_untiled_plan(tmp_path):
    """An activation in two encodings: the int8 Quantize between them tiles as a
    pointwise operator, and the tiled plan's outputs equal the untiled plan's."""
    from onnx import TensorProto, helper, numpy_helper

    from tigris.inspection import inspect_file

    s = lambda name, v: numpy_helper.from_array(np.array(v, dtype=np.float32), name)  # noqa: E731
    z = lambda name: numpy_helper.from_array(np.array(0, dtype=np.int8), name)  # noqa: E731
    nodes = [
        helper.make_node("QuantizeLinear", ["input", "xs", "xz"], ["xq"]),
        helper.make_node("DequantizeLinear", ["xq", "xs", "xz"], ["xd"]),
        helper.make_node("Relu", ["xd"], ["r"]),
        helper.make_node("QuantizeLinear", ["r", "as", "az"], ["rq"]),
        helper.make_node("DequantizeLinear", ["rq", "as", "az"], ["rd"]),
        helper.make_node("QuantizeLinear", ["rd", "as", "az"], ["first_q"]),
        helper.make_node("DequantizeLinear", ["first_q", "as", "az"], ["first"]),
        helper.make_node("QuantizeLinear", ["rd", "bs", "bz"], ["second_q"]),
        helper.make_node("DequantizeLinear", ["second_q", "bs", "bz"], ["second"]),
    ]
    shape = [1, 8, 32, 32]
    source = save_onnx(tmp_path, "two_encodings", nodes,
                       [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
                       [helper.make_tensor_value_info(n, TensorProto.FLOAT, shape) for n in ("first", "second")],
                       [s("xs", 0.05), z("xz"), s("as", 0.02), z("az"), s("bs", 0.07), z("bz")],
                       ir_version=8, filename="two.onnx")
    outputs = {}
    for budget in ("4K", "1M"):
        plan = tmp_path / f"two_{budget}.tgrs"
        result = CliRunner().invoke(cli, ["compile", str(source), "-m", budget, "-m", "1M", "-o", str(plan)])
        assert result.exit_code == 0, result.output
        report = inspect_file(plan)["plan"]
        quantize = next(k for k, op in enumerate(report["ops"]) if op["type"] == "Quantize")
        stage = next(st for st in report["stages"] if quantize in st["ops"])
        tiled = stage["tile_plan_idx"] is not None or (stage["chain_len"] or 0) >= 2
        assert tiled == (budget == "4K")
        x = np.random.default_rng(11).uniform(-1, 6, shape).astype(np.float32)
        with Session(plan) as session:
            outputs[budget] = session.run({"input": x.transpose(0, 2, 3, 1)})
    for name in ("first", "second"):
        np.testing.assert_array_equal(outputs["4K"][name], outputs["1M"][name])


@pytest.mark.parametrize("op_type, constant", [("Div", 6.0), ("Mul", 0.5), ("Add", 3.0), ("Sub", 1.25),
                                              ("Mul", [[[[2.0]], [[2.0]], [[2.0]]]])])
def test_a_uniform_float_constant_of_an_int8_operator_matches_onnx_runtime(tmp_path, op_type, constant):
    """A QDQ export can leave a scalar operand in float, as in x * relu6(x + 3) / 6."""
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    s = lambda name, v: numpy_helper.from_array(np.array(v, dtype=np.float32), name)  # noqa: E731
    z = lambda name: numpy_helper.from_array(np.array(0, dtype=np.int8), name)  # noqa: E731
    nodes = [
        helper.make_node("QuantizeLinear", ["input", "xs", "xz"], ["xq"]),
        helper.make_node("DequantizeLinear", ["xq", "xs", "xz"], ["xd"]),
        helper.make_node(op_type, ["xd", "c"], ["y"]),
        helper.make_node("QuantizeLinear", ["y", "ys", "yz"], ["yq"]),
        helper.make_node("DequantizeLinear", ["yq", "ys", "yz"], ["output"]),
    ]
    source = save_onnx(tmp_path, "constant", nodes,
                       [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 4])],
                       [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 4, 4])],
                       [s("xs", 0.04), z("xz"), s("ys", 0.05), z("yz"), s("c", constant)],
                       ir_version=8)
    plan = tmp_path / "constant.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    x = np.random.default_rng(12).uniform(-3, 3, (1, 3, 4, 4)).astype(np.float32)
    expected = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    with Session(plan) as session:
        actual = session.run({"input": x.transpose(0, 2, 3, 1)})["output"].transpose(0, 3, 1, 2)
    # One output step: the int8 kernels round as TFLite does, ONNX Runtime in float.
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.05 + 1e-6)


def test_a_batch_normalization_no_convolution_absorbs_matches_onnx_runtime(tmp_path):
    """Pre-activation networks normalize the sum of a residual Add."""
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(13)
    channels = 6
    params = [numpy_helper.from_array(v.astype(np.float32), n) for n, v in (
        ("gamma", rng.uniform(0.5, 2, channels)), ("beta", rng.normal(size=channels)),
        ("mean", rng.normal(size=channels)), ("var", rng.uniform(0.2, 3, channels)))]
    source = save_onnx(tmp_path, "preact",
                       [helper.make_node("Add", ["a", "b"], ["sum"]),
                        helper.make_node("BatchNormalization", ["sum", "gamma", "beta", "mean", "var"], ["bn"], epsilon=1e-5),
                        helper.make_node("Relu", ["bn"], ["output"])],
                       [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, channels, 5, 7]) for n in ("a", "b")],
                       [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, channels, 5, 7])],
                       params, opset=15, ir_version=8)
    plan = tmp_path / "preact.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    a, b = (rng.uniform(-2, 2, (1, channels, 5, 7)).astype(np.float32) for _ in range(2))
    expected = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]).run(None, {"a": a, "b": b})[0]
    with Session(plan) as session:
        actual = session.run({"a": a.transpose(0, 2, 3, 1), "b": b.transpose(0, 2, 3, 1)})["output"]
    np.testing.assert_allclose(actual.transpose(0, 3, 1, 2), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("steps", [["Reshape"], ["Transpose"], ["Reshape", "Transpose"]])
def test_a_layout_step_before_the_first_quantize_matches_onnx_runtime(tmp_path, steps):
    """Exporters move a float input into NCHW and quantize the result."""
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(14)
    shape = [1, 60] if steps[0] == "Reshape" else [1, 4, 5, 3]
    target = [1, 4, 5, 3] if len(steps) > 1 else [1, 3, 4, 5]
    nodes, x_name = [], "input"
    for index, step in enumerate(steps):
        out = f"moved{index}"
        if step == "Reshape":
            nodes.append(helper.make_node("Reshape", [x_name, "target"], [out]))
        else:
            nodes.append(helper.make_node("Transpose", [x_name], [out], perm=[0, 3, 1, 2]))
        x_name = out
    nodes += [
        helper.make_node("QuantizeLinear", [x_name, "xs", "xz"], ["xq"]),
        helper.make_node("DequantizeLinear", ["xq", "xs", "xz"], ["xd"]),
        helper.make_node("DequantizeLinear", ["w", "ws", "wz"], ["wd"]),
        helper.make_node("Conv", ["xd", "wd"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("QuantizeLinear", ["y", "ys", "yz"], ["yq"]),
        helper.make_node("DequantizeLinear", ["yq", "ys", "yz"], ["output"]),
    ]
    f = lambda name, v: numpy_helper.from_array(np.array(v, dtype=np.float32), name)  # noqa: E731
    z = lambda name: numpy_helper.from_array(np.array(0, dtype=np.int8), name)  # noqa: E731
    params = [f("xs", 0.03), z("xz"), f("ws", 0.02), z("wz"), f("ys", 0.1), z("yz"),
              # 7-bit weights: ONNX Runtime's u8s8 kernels on x86 without VNNI saturate
              # int16 pair sums of full-range weights, so the reference would depend on the CPU.
              numpy_helper.from_array(rng.integers(-63, 64, (4, 3, 3, 3)).astype(np.int8), "w"),
              numpy_helper.from_array(np.array(target, np.int64), "target")]
    source = save_onnx(tmp_path, "layout", nodes,
                       [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
                       [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 4, 5])],
                       params, ir_version=8)
    plan = tmp_path / "layout.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    x = rng.uniform(-3, 3, shape).astype(np.float32)
    expected = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    with Session(plan) as session:
        feed = x if len(shape) == 2 else x.transpose(0, 2, 3, 1)
        actual = session.run({"input": feed})["output"].transpose(0, 3, 1, 2)
    # One output step: the int8 kernels round as TFLite does, ONNX Runtime in float.
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.1 + 1e-6)


def _fold_case(kind, rng):
    from onnx import TensorProto, helper, numpy_helper

    f = lambda name, v: numpy_helper.from_array(np.asarray(v, dtype=np.float32), name)  # noqa: E731
    node = helper.make_node
    conv = [f("w", rng.normal(size=(4, 3, 3, 3)))]
    if kind == "add_relu":
        return ([node("Add", ["x", "s"], ["y"]), node("Relu", ["y"], ["s_next"])],
                {"x": [1, 8], "s": [1, 8]}, {"y": [1, 8], "s_next": [1, 8]}, [])
    if kind == "conv_relu":
        return ([node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1]), node("Relu", ["c"], ["y"])],
                {"x": [1, 3, 6, 5]}, {"c": [1, 4, 6, 5], "y": [1, 4, 6, 5]}, conv)
    if kind == "conv_bn":
        params = [f(n, v) for n, v in (("g", rng.uniform(0.5, 2, 4)), ("b", rng.normal(size=4)),
                                       ("m", rng.normal(size=4)), ("v", rng.uniform(0.5, 2, 4)))]
        return ([node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1]),
                 node("BatchNormalization", ["c", "g", "b", "m", "v"], ["y"])],
                {"x": [1, 3, 6, 5]}, {"c": [1, 4, 6, 5], "y": [1, 4, 6, 5]}, conv + params)
    if kind == "conv_channel_add":
        return ([node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1]), node("Add", ["c", "bias"], ["y"])],
                {"x": [1, 3, 6, 5]}, {"c": [1, 4, 6, 5], "y": [1, 4, 6, 5]},
                conv + [f("bias", rng.normal(size=(1, 4, 1, 1)))])
    if kind == "pad_conv":
        return ([node("Pad", ["x", "pads"], ["p"]), node("Conv", ["p", "w"], ["y"])],
                {"x": [1, 3, 6, 5]}, {"p": [1, 3, 8, 7], "y": [1, 4, 6, 5]},
                conv + [numpy_helper.from_array(np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int64), "pads")])
    if kind == "matmul_split":
        return ([node("MatMul", ["x", "w"], ["qkv"]), node("Split", ["qkv", "parts"], ["q", "k", "v"], axis=2)],
                {"x": [1, 5, 8]}, {"qkv": [1, 5, 12], "q": [1, 5, 4], "k": [1, 5, 4], "v": [1, 5, 4]},
                [f("w", rng.normal(size=(8, 12))), numpy_helper.from_array(np.array([4, 4, 4], np.int64), "parts")])
    if kind == "split_parts_out":
        return ([node("MatMul", ["x", "w"], ["qkv"]), node("Split", ["qkv", "parts"], ["q", "k", "v"], axis=2)],
                {"x": [1, 5, 8]}, {"q": [1, 5, 4], "k": [1, 5, 4], "v": [1, 5, 4]},
                [f("w", rng.normal(size=(8, 12))), numpy_helper.from_array(np.array([4, 4, 4], np.int64), "parts")])
    if kind == "split_parts_read":
        return ([node("MatMul", ["x", "w"], ["product"]), node("Add", ["product", "b"], ["qkv"]),
                 node("Split", ["qkv", "parts"], ["q", "k", "v"], axis=2),
                 *(node("Relu", [n], [f"r{n}"]) for n in "qkv")],
                {"x": [1, 5, 8]}, {"rq": [1, 5, 4], "rk": [1, 5, 4], "rv": [1, 5, 4]},
                [f("w", rng.normal(size=(8, 12))), f("b", rng.normal(size=12)),
                 numpy_helper.from_array(np.array([4, 4, 4], np.int64), "parts")])
    if kind == "identity_of_output":
        return ([node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1]), node("Identity", ["c"], ["y"])],
                {"x": [1, 3, 6, 5]}, {"c": [1, 4, 6, 5], "y": [1, 4, 6, 5]}, conv)
    if kind == "identity_of_tiled_output":
        return ([node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1]), node("Identity", ["c"], ["y"])],
                {"x": [1, 3, 64, 64]}, {"c": [1, 8, 64, 64], "y": [1, 8, 64, 64]},
                [f("w", rng.normal(size=(8, 3, 3, 3)))])
    head = [node("Relu", ["c"], ["r"]), node("GlobalAveragePool", ["r"], ["gp"]), node("Flatten", ["gp"], ["fl"]),
            node("MatMul", ["fl", "fw"], ["g"])]
    if kind == "identity_of_last_stage_output":
        return ([node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1]), *head, node("Identity", ["g"], ["y"])],
                {"x": [1, 3, 64, 64]}, {"g": [1, 10], "y": [1, 10]},
                [f("w", rng.normal(size=(8, 3, 3, 3))), f("fw", rng.normal(size=(8, 10)))])
    if kind == "identity_of_earlier_stage_output":
        return ([node("Relu", ["x"], ["s"]), node("Conv", ["s", "w"], ["c"], pads=[1, 1, 1, 1]), *head,
                 node("Identity", ["s"], ["y"])],
                {"x": [1, 3, 32, 32]}, {"s": [1, 3, 32, 32], "g": [1, 10], "y": [1, 3, 32, 32]},
                [f("w", rng.normal(size=(32, 3, 3, 3))), f("fw", rng.normal(size=(32, 10)))])
    if kind == "identity_of_input_the_last_stage_reads":
        return ([node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1]), *head, node("Add", ["g", "v"], ["s"]),
                 node("Identity", ["v"], ["y"])],
                {"x": [1, 3, 64, 64], "v": [1, 10]}, {"s": [1, 10], "y": [1, 10]},
                [f("w", rng.normal(size=(8, 3, 3, 3))), f("fw", rng.normal(size=(8, 10)))])
    if kind == "identity_of_input":
        return ([node("Identity", ["x"], ["y"]), node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1])],
                {"x": [1, 3, 6, 5]}, {"y": [1, 3, 6, 5], "c": [1, 4, 6, 5]}, conv)
    if kind == "two_identities":
        return ([node("MatMul", ["x", "w"], ["p"]), node("Identity", ["p"], ["y1"]), node("Dropout", ["p"], ["y2"])],
                {"x": [1, 5, 8]}, {"y1": [1, 5, 8], "y2": [1, 5, 8]}, [f("w", rng.normal(size=(8, 8)))])
    z = lambda name, v: numpy_helper.from_array(np.array(v, dtype=np.int8), name)  # noqa: E731
    nodes = [node("QuantizeLinear", ["x", "xs", "xz"], ["xq"]), node("DequantizeLinear", ["xq", "xs", "xz"], ["xd"]),
             node("Add", ["xd", "bias"], ["summed"]), node("Relu", ["summed"], ["relu"]),
             node("QuantizeLinear", ["relu", "ys", "yz"], ["yq"]), node("DequantizeLinear", ["yq", "ys", "yz"], ["y"])]
    params = [f("xs", 0.05), z("xz", 0), f("ys", 0.1), z("yz", -8), f("bias", rng.normal(size=(1, 16)))]
    if kind == "quantized_add_relu":
        return nodes, {"x": [1, 16]}, {"summed": [1, 16], "y": [1, 16]}, params
    # Both ends of the output's QuantizeLinear and DequantizeLinear pair, in either order.
    outputs = {"yq": (TensorProto.INT8, [1, 16]), "y": [1, 16]}
    return nodes, {"x": [1, 16]}, dict(reversed(outputs.items())) if kind.endswith("dq_q") else outputs, params


def _check_fold_case(tmp_path, kind, without_copy=False):
    import onnxruntime as ort
    from onnx import TensorProto, helper

    rng = np.random.default_rng(15)
    nodes, inputs, outputs, params = _fold_case(kind, rng)
    if without_copy:
        # The same model without its last node, the Identity that writes y.
        nodes, outputs, kind = nodes[:-1], {n: s for n, s in outputs.items() if n != "y"}, f"{kind}_without_copy"
    source = save_onnx(tmp_path, kind, nodes,
                       [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in inputs.items()],
                       [helper.make_tensor_value_info(n, *(s if isinstance(s, tuple) else (TensorProto.FLOAT, s)))
                        for n, s in outputs.items()], params, opset=17, ir_version=8)
    plan = tmp_path / f"{kind}.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", "64K+8M", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    feed = {n: rng.uniform(-1, 1, s).astype(np.float32) for n, s in inputs.items()}
    expected = dict(zip(outputs, ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
                        .run(None, feed)))
    with Session(plan) as session:
        assert [item["name"] for item in session.outputs] == list(outputs)
        actual = session.run({n: v if v.ndim < 3 else np.moveaxis(v, 1, -1) for n, v in feed.items()})
    # One output step for the int8 case: its kernels round as TFLite does.
    atol = 0.1 + 1e-6 if kind.startswith("quantized") else 1e-5
    for name, value in expected.items():
        got = actual[name] if value.ndim < 3 else np.moveaxis(actual[name], -1, 1)
        assert got.dtype == value.dtype, name
        np.testing.assert_allclose(got, value, rtol=1e-5, atol=1 if value.dtype == np.int8 else atol)
    return plan


@pytest.mark.parametrize("kind", ["add_relu", "conv_relu", "conv_bn", "conv_channel_add", "pad_conv",
                                  "matmul_split", "quantized_add_relu"])
def test_a_fused_intermediate_the_model_returns_matches_onnx_runtime(tmp_path, kind):
    """A fold that would absorb the operator writing a model output leaves it in place."""
    _check_fold_case(tmp_path, kind)


@pytest.mark.parametrize("kind", ["split_parts_out", "split_parts_read"])
def test_a_split_folded_into_its_weight_matches_onnx_runtime(tmp_path, kind):
    """Each part of a split read straight off a product is written by its own product."""
    _check_fold_case(tmp_path, kind)


@pytest.mark.parametrize("kind", ["identity_of_output", "identity_of_input", "two_identities",
                                  "quantized_q_dq", "quantized_dq_q"])
def test_every_declared_output_gets_its_own_tensor(tmp_path, kind):
    """An output the model also returns under another name, or passes an input through to, is lowered to a copy."""
    _check_fold_case(tmp_path, kind)


@pytest.mark.parametrize("kind, own_stage, reload", [
    ("identity_of_tiled_output", True, True),
    ("identity_of_last_stage_output", False, False),
    ("identity_of_earlier_stage_output", False, True),
    ("identity_of_input_the_last_stage_reads", False, False),
])
def test_an_output_copy_shares_the_last_stage_when_it_has_room(tmp_path, kind, own_stage, reload):
    """In a plan of several stages the copy has a slow buffer of its own, gets a
    stage of its own only when the last stage cannot take it, and loads its
    source again unless its stage computes it or already reads it."""
    runs = []
    for without_copy in (True, False):
        plan = _check_fold_case(tmp_path, kind, without_copy=without_copy)
        with Session(plan) as session:
            sizes = {item["name"]: int(np.prod(item["shape"])) * 4 for item in session.outputs}
            _, events, counters = session.trace(
                {item["name"]: np.zeros(item["shape"], np.float32) for item in session.inputs})
        runs.append(([event["path"] for event in events if event["kind"] == "stage_begin"], counters))
    (paths, before), (paths_with_copy, after) = runs
    assert paths_with_copy[:len(paths)] == paths
    assert len(paths_with_copy) - len(paths) == own_stage
    assert after["spill_bytes"] - before["spill_bytes"] == sizes["y"]
    assert after["load_bytes"] - before["load_bytes"] == (sizes["y"] if reload else 0)


# Each case: nodes, outputs, the variable's next value, one step (x, s) -> (outputs, next s).
_STATE_CASES = {
    "next_returned": (
        [("Add", ["x", "s"], ["y"]), ("Identity", ["y"], ["s_out"])], ["y", "s_out"], "s_out",
        lambda x, s: ({"y": x + s}, x + s)),
    "next_declared_first": (
        [("Add", ["x", "s"], ["y"]), ("Identity", ["y"], ["s_out"])], ["s_out", "y"], "s_out",
        lambda x, s: ({"y": x + s}, x + s)),
    "old_and_next_returned": (
        [("Identity", ["s"], ["old"]), ("Add", ["x", "s"], ["y"]), ("Identity", ["y"], ["s_out"])],
        ["old", "y", "s_out"], "s_out", lambda x, s: ({"old": s, "y": x + s}, x + s)),
    "next_is_an_input": (
        [("Add", ["x", "s"], ["y"]), ("Identity", ["x"], ["s_out"])], ["y", "s_out"], "s_out",
        lambda x, s: ({"y": x + s}, x)),
    "unchanged": (
        [("Add", ["x", "s"], ["y"]), ("Identity", ["s"], ["s_out"])], ["y", "s_out"], "s_out",
        lambda x, s: ({"y": x + s}, s)),
    "unchanged_by_name": (
        [("Add", ["x", "s"], ["y"])], ["y", "s"], "s", lambda x, s: ({"y": x + s}, s)),
}


@pytest.mark.parametrize("kind", list(_STATE_CASES))
def test_a_variable_the_model_also_returns_keeps_every_output(tmp_path, kind):
    """A variable's next value can be a tensor the model also returns, an
    input, or the variable itself; the variable and every declared output
    still get their values."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes, outputs, following, step = _STATE_CASES[kind]
    info = lambda name: helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 8])  # noqa: E731
    initial = np.linspace(-1, 1, 8, dtype=np.float32).reshape(1, 8)
    model = helper.make_model(helper.make_graph(
        [helper.make_node(*node) for node in nodes], kind, [info("x"), info("s")],
        [info(name) for name in outputs], [numpy_helper.from_array(initial, "s_initial")]),
        opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    helper.set_model_props(model, {"tigris.state": json.dumps(
        [{"input": "s", "output": following, "initial": "s_initial"}])})
    source, plan = tmp_path / f"{kind}.onnx", tmp_path / f"{kind}.tgrs"
    onnx.save(model, source)
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    rng = np.random.default_rng(16)
    state = initial
    with Session(plan) as session:
        assert [item["name"] for item in session.inputs] == ["x"]
        assert [item["name"] for item in session.outputs] == [n for n in outputs if n != following]
        for _ in range(3):
            x = rng.uniform(-1, 1, (1, 8)).astype(np.float32)
            expected, state = step(x, state)
            actual = session.run({"x": x})
            for name, value in expected.items():
                np.testing.assert_array_equal(actual[name], value, err_msg=name)


def _if_reading_enclosing_values(form):
    """A model whose If branches read values and constants of enclosing graphs,
    and the standard ONNX model ONNX Runtime runs for it."""
    from onnx import TensorProto, helper, numpy_helper

    def info(name, kind=TensorProto.FLOAT, dims=(1, 4)):
        return helper.make_tensor_value_info(name, kind, list(dims))

    def const(name, value, dtype=np.float32):
        return numpy_helper.from_array(np.asarray(value, dtype), name)

    def branch(name, nodes, output, constants=(), inputs=()):
        return helper.make_graph(nodes, name, list(inputs), [output], list(constants))

    def qdq(source, scale, zero, result):
        return [helper.make_node("QuantizeLinear", [source, scale, zero], [f"{result}_q"]),
                helper.make_node("DequantizeLinear", [f"{result}_q", scale, zero], [result])]

    k = np.asarray([[0.5, -1.0, 2.0, 0.25]], np.float32)
    inputs, outputs, constants = [info("x"), info("cond", TensorProto.BOOL, (1,))], [info("y")], []
    if form == "values":
        nodes = [helper.make_node("Relu", ["x"], ["a"]), helper.make_node("Mul", ["x", "k"], ["b"]),
                 helper.make_node("If", ["cond"], ["y"], then_branch=branch(
                     "then", [helper.make_node("Add", ["a", "t_one"], ["t_y"])], info("t_y"),
                     [const("t_one", 1.0)]),
                     else_branch=branch("else", [helper.make_node("Sub", ["b", "e_three"], ["e_y"])],
                                        info("e_y"), [const("e_three", 3.0)]))]
        constants = [const("k", 2.5)]
    elif form == "weight":
        nodes = [helper.make_node("Sigmoid", ["x"], ["act"]),
                 helper.make_node("If", ["cond"], ["y"], then_branch=branch(
                     "then", [helper.make_node("MatMul", ["act", "w"], ["t_y"])], info("t_y")),
                     else_branch=branch("else", [helper.make_node("Add", ["act", "k"], ["e_y"])], info("e_y")))]
        constants = [const("w", np.linspace(-1, 1, 16).reshape(4, 4)), const("k", k)]
    elif form == "result_beside_input":
        # A float32 plan: an operator reads the If result with the model input.
        nodes = [helper.make_node("Relu", ["x"], ["act"]),
                 helper.make_node("If", ["cond"], ["chosen"], then_branch=branch(
                     "then", [helper.make_node("Add", ["act", "t_one"], ["t_y"])], info("t_y"),
                     [const("t_one", 1.0)]),
                     else_branch=branch("else", [helper.make_node("Tanh", ["act"], ["e_y"])], info("e_y"))),
                 helper.make_node("Add", ["chosen", "x"], ["y"])]
    elif form == "constant_node":
        nodes = [helper.make_node("Constant", [], ["k"], value=const("k", k)),
                 helper.make_node("Relu", ["x"], ["act"]),
                 helper.make_node("If", ["cond"], ["y"], then_branch=branch(
                     "then", [helper.make_node("Add", ["act", "k"], ["t_y"])], info("t_y")),
                     else_branch=branch("else", [helper.make_node("Tanh", ["act"], ["e_y"])], info("e_y")))]
    elif form == "nested":
        # The inner If reads act and k from the main graph and t_r from the then branch.
        inner = helper.make_node("If", ["t_large"], ["t_y"], then_branch=branch(
            "inner_then", [helper.make_node("Mul", ["act", "k"], ["i_y"])], info("i_y")),
            else_branch=branch("inner_else", [helper.make_node("Sigmoid", ["t_r"], ["j_y"])], info("j_y")))
        nodes = [helper.make_node("Sigmoid", ["x"], ["act"]),
                 helper.make_node("If", ["cond"], ["y"], then_branch=branch("then", [
                     helper.make_node("Relu", ["act"], ["t_r"]),
                     helper.make_node("Reshape", ["t_r", "rows"], ["t_row"]),
                     helper.make_node("ReduceMax", ["t_row"], ["t_max"], axes=[2], keepdims=0),
                     helper.make_node("Greater", ["t_max", "half"], ["t_large"]), inner], info("t_y")),
                     else_branch=branch("else", [helper.make_node("Tanh", ["act"], ["e_y"])], info("e_y")))]
        constants = [const("k", k), const("rows", [1, 1, 4], np.int64), const("half", 0.5)]
    elif form == "beside_operands":
        def model(tigris):
            x_then, x_else = ("t_x", "e_x") if tigris else ("x", "x")
            return [helper.make_node("Sigmoid", ["x"], ["b"]), helper.make_node(
                "If", ["cond", "x"] if tigris else ["cond"], ["y"], **({"domain": "tigris"} if tigris else {}),
                then_branch=branch("then", [helper.make_node("Mul", [x_then, "t_two"], ["t_y"])], info("t_y"),
                                   [const("t_two", 2.0)], [info("t_x")] if tigris else []),
                else_branch=branch("else", [helper.make_node("Add", [x_else, "b"], ["e_y"])], info("e_y"),
                                   (), [info("e_x")] if tigris else []))]
        nodes, reference = model(True), model(False)
    else:
        # int8: the branches requantize a, which a DequantizeLinear in the main graph gives.
        shape = (1, 8)
        nodes = [helper.make_node("DequantizeLinear", ["image", "in_s", "in_z"], ["xd"]),
                 helper.make_node("Sigmoid", ["xd"], ["sg"]), *qdq("sg", "a_s", "a_z", "a"),
                 helper.make_node("If", ["cond"], ["yf"], then_branch=branch(
                     "then", [*qdq("a", "t_s", "t_z", "t_v"), helper.make_node("Relu", ["t_v"], ["t_r"]),
                              *qdq("t_r", "t_s", "t_z", "t_y")], info("t_y", dims=shape)),
                     else_branch=branch("else", qdq("a", "e_s", "e_z", "e_y"), info("e_y", dims=shape))),
                 helper.make_node("QuantizeLinear", ["yf", "out_s", "out_z"], ["y"])]
        inputs = [info("image", TensorProto.INT8, shape), inputs[1]]
        outputs = [info("y", TensorProto.INT8, shape)]
        constants = [const(name, value, np.int8 if name.endswith("_z") else np.float32) for name, value in (
            ("in_s", 0.04), ("in_z", -2), ("out_s", 0.035), ("out_z", -10), ("a_s", 0.03), ("a_z", -5),
            ("t_s", 0.02), ("t_z", 3), ("e_s", 0.05), ("e_z", -7))]

    def built(graph_nodes):
        opsets = [helper.make_opsetid("", 17)] + (
            [helper.make_opsetid("tigris", 1)] if any(n.domain for n in graph_nodes) else [])
        result = helper.make_model(helper.make_graph(graph_nodes, form, inputs, outputs, constants),
                                   opset_imports=opsets)
        result.ir_version = 9
        return result

    compiled = built(nodes)
    return compiled, (built(reference) if form == "beside_operands" else compiled)


@pytest.mark.parametrize("form", ["values", "weight", "constant_node", "nested", "beside_operands",
                                  "result_beside_input", "int8"])
def test_an_if_whose_branches_read_enclosing_values_matches_onnx_runtime(tmp_path, form):
    """ONNX's If reads its inputs from the enclosing graphs; the compiler passes
    them as operands."""
    import onnx
    import onnxruntime as ort

    compiled, reference = _if_reading_enclosing_values(form)
    source = tmp_path / f"{form}.onnx"
    onnx.save(compiled, source)
    plan = tmp_path / f"{form}.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    rng = np.random.default_rng(15)
    if form == "int8":
        feeds = [{"image": rng.integers(-128, 128, (1, 8)).astype(np.int8)} for _ in range(2)]
    else:
        x = rng.uniform(0.1, 2.0, (1, 4)).astype(np.float32)
        # Both signs, so the nested inner condition takes both branches.
        feeds = [{"x": x}, {"x": -x}]
    expected_session = ort.InferenceSession(reference.SerializeToString(), providers=["CPUExecutionProvider"])
    with Session(plan) as session:
        for feed in feeds:
            for take in (True, False):
                inputs = {**feed, "cond": np.asarray([take])}
                expected = expected_session.run(None, inputs)[0]
                actual = session.run(inputs)["y"]
                if form == "int8":
                    # One output step: the int8 kernels round as TFLite does, ONNX Runtime in float.
                    np.testing.assert_allclose(actual.astype(np.int32), expected.astype(np.int32),
                                               rtol=0, atol=1)
                else:
                    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("kind, attributes", [
    ("Relu", {}), ("Clip", {}), ("Identity", {}), ("Abs", {}), ("Elu", {}), ("LeakyRelu", {"alpha": 0.25}),
    ("HardSwish", {}), ("Sigmoid", {}), ("Reshape", {}), ("MaxPool", {"kernel_shape": [1, 1]})])
def test_int8_results_round_ties_to_even_as_onnx_runtime(kind, attributes, tmp_path):
    """Every int8 code, at an output scale that puts half of the results on a tie."""
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    constants = {"scale": np.float32(0.1), "zero": np.int8(-3), "out_scale": np.float32(0.2),
                 "out_zero": np.int8(5)}
    if kind == "Clip":
        constants.update(low=np.float32(0), high=np.float32(6))
    elif kind == "Reshape":
        constants["shape"] = np.array([1, 4, 8, 8])
    operands = ["real", *list(constants)[4:]]
    nodes = [helper.make_node("DequantizeLinear", ["x", "scale", "zero"], ["real"]),
             helper.make_node(kind, operands, ["result"], **attributes),
             helper.make_node("QuantizeLinear", ["result", "out_scale", "out_zero"], ["y"])]
    shape = [1, 4, 8, 8] if kind == "Reshape" else [1, 1, 16, 16]
    source = save_onnx(
        tmp_path, "ties", nodes, [helper.make_tensor_value_info("x", TensorProto.INT8, [1, 1, 16, 16])],
        [helper.make_tensor_value_info("y", TensorProto.INT8, shape)],
        [numpy_helper.from_array(np.asarray(value), name) for name, value in constants.items()],
        opset=14, ir_version=8)
    plan = tmp_path / "ties.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", "16K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    codes = np.arange(-128, 128).astype(np.int8).reshape(1, 1, 16, 16)
    expected = ort.InferenceSession(str(source), options).run(None, {"x": codes})[0]
    with Session(plan) as session:
        actual = session.run({"x": codes.transpose(0, 2, 3, 1)})["y"]
    np.testing.assert_array_equal(actual.transpose(0, 3, 1, 2), expected)


def _runs_as_onnx_runtime(tmp_path, nodes, x, output_shape, initializers, atol):
    """Compile, run on an input of rank 4 and compare; return the plan's operators."""
    import onnxruntime as ort
    from onnx import TensorProto, helper

    source = save_onnx(tmp_path, "model", nodes,
                       [helper.make_tensor_value_info("input", TensorProto.FLOAT, x.shape)],
                       [helper.make_tensor_value_info("output", TensorProto.FLOAT, output_shape)],
                       initializers, opset=17, ir_version=8)
    options = ort.SessionOptions()
    # Without it, int8 products saturate on x86 CPUs that lack VNNI.
    options.add_session_config_entry("session.x64quantprecision", "1")
    expected = ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    plan = tmp_path / "model.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    with Session(plan) as session:
        actual = session.run({"input": x.transpose(0, 2, 3, 1)})["output"]
    if len(output_shape) == 4:
        expected = expected.transpose(0, 2, 3, 1)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=atol)
    return [op.op_type for op in plan_model(source, ["64K"]).ops]


@pytest.mark.parametrize("keepdims", [0, 1])
def test_a_spatial_mean_of_a_channels_last_graph_runs_as_a_global_pool(tmp_path, keepdims):
    """The model turns its maps to [N, H, W, C] and means over axes 1 and 2."""
    from onnx import helper

    nodes = [helper.make_node("Transpose", ["input"], ["turned"], perm=[0, 2, 3, 1]),
             helper.make_node("Relu", ["turned"], ["map"]),
             helper.make_node("ReduceMean", ["map"], ["mean"], axes=[1, 2], keepdims=keepdims),
             helper.make_node("Sigmoid", ["mean"], ["output"])]
    x = np.random.default_rng(4).uniform(-1, 1, (1, 6, 5, 7)).astype(np.float32)
    kinds = _runs_as_onnx_runtime(tmp_path, nodes, x, [1, 1, 1, 6] if keepdims else [1, 6], [], 1e-6)
    assert "GlobalAveragePool" in kinds


def test_a_bilinear_resize_of_a_reshaped_map_reads_its_rows_and_columns(tmp_path):
    from onnx import helper, numpy_helper

    nodes = [helper.make_node("Reshape", ["input", "tokens"], ["t"]),
             helper.make_node("Softmax", ["t"], ["s"], axis=-1),
             helper.make_node("Reshape", ["s", "map"], ["m"]),
             helper.make_node("Resize", ["m", "", "scales"], ["output"], mode="linear",
                              coordinate_transformation_mode="half_pixel")]
    initializers = [numpy_helper.from_array(np.array(v, t), n) for n, v, t in (
        ("tokens", [1, 6, 20], np.int64), ("map", [1, 6, 4, 5], np.int64), ("scales", [1, 1, 2, 2], np.float32))]
    x = np.random.default_rng(5).uniform(-1, 1, (1, 6, 4, 5)).astype(np.float32)
    assert "ResizeLinear" in _runs_as_onnx_runtime(tmp_path, nodes, x, [1, 6, 8, 10], initializers, 1e-6)


def _encoded(nodes, initializers, name, scale, zero, result):
    from onnx import helper, numpy_helper

    initializers += [numpy_helper.from_array(np.float32(scale), f"{result}_s"),
                     numpy_helper.from_array(np.int8(zero), f"{result}_z")]
    nodes += [helper.make_node("QuantizeLinear", [name, f"{result}_s", f"{result}_z"], [f"{result}_q"]),
              helper.make_node("DequantizeLinear", [f"{result}_q", f"{result}_s", f"{result}_z"], [result])]


@pytest.mark.parametrize("read_by", ["output", "Conv"])
@pytest.mark.parametrize("code, scale, zero", [
    (127, 1 / 255, -128), (-128, 1 / 255, -128), (0, 1 / 255, -128), (127, 3 / 255, -128)],
    ids=["one", "zero", "code_0", "beyond_the_input"])
def test_an_int8_pad_writes_the_number_its_coded_fill_stands_for(tmp_path, code, scale, zero, read_by):
    from onnx import helper, numpy_helper

    initializers = [numpy_helper.from_array(np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int64), "pads"),
                    numpy_helper.from_array(np.int8(code), "f"), numpy_helper.from_array(np.float32(scale), "fs"),
                    numpy_helper.from_array(np.int8(zero), "fz")]
    nodes = []
    _encoded(nodes, initializers, "input", 2 / 127, 0, "x")
    nodes += [helper.make_node("DequantizeLinear", ["f", "fs", "fz"], ["fill"]),
              helper.make_node("Pad", ["x", "pads", "fill"], ["padded"])]
    _encoded(nodes, initializers, "padded", 5 / 255, -26, "output" if read_by == "output" else "p")
    shape = [1, 3, 6, 7]
    if read_by == "Conv":
        weight = np.random.default_rng(7).integers(-127, 128, (2, 3, 3, 3)).astype(np.int8)
        initializers += [numpy_helper.from_array(weight, "wq"), numpy_helper.from_array(np.float32(0.01), "ws"),
                         numpy_helper.from_array(np.int8(0), "wz")]
        nodes += [helper.make_node("DequantizeLinear", ["wq", "ws", "wz"], ["w"]),
                  helper.make_node("Conv", ["p", "w"], ["c"])]
        _encoded(nodes, initializers, "c", 0.1, 0, "output")
        shape = [1, 2, 4, 5]
    x = np.random.default_rng(6).uniform(-2, 2, (1, 3, 4, 5)).astype(np.float32)
    _runs_as_onnx_runtime(tmp_path, nodes, x, shape, initializers, 1e-6 if read_by == "output" else 0.101)


def test_an_int8_division_by_zero_saturates_as_onnx_runtime_does(tmp_path):
    from onnx import helper, numpy_helper

    initializers = [numpy_helper.from_array(np.float32(0), "nothing")]
    nodes = []
    _encoded(nodes, initializers, "input", 1 / 32, 3, "x")
    nodes.append(helper.make_node("Relu", ["x"], ["r"]))
    _encoded(nodes, initializers, "r", 1 / 32, -128, "d")
    nodes.append(helper.make_node("Div", ["x", "d"], ["y"]))
    _encoded(nodes, initializers, "y", 1 / 16, 8, "output")
    x = np.float32([-2, -1, 0, 0, 1, 2, 3, -3]).reshape(1, 2, 2, 2)
    assert "Div" in _runs_as_onnx_runtime(tmp_path, nodes, x, [1, 2, 2, 2], initializers, 1e-6)


def test_a_matrix_product_that_broadcasts_its_batches_is_refused_by_name(tmp_path):
    from onnx import TensorProto, helper

    source = save_onnx(tmp_path, "product", [helper.make_node("MatMul", ["a", "b"], ["output"], name="attention")],
                       [helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 4, 6, 8]),
                        helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 1, 8, 5])],
                       [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 6, 5])],
                       [], opset=17, ir_version=8)
    result = CliRunner().invoke(cli, ["compile", str(source), "-m", "64K", "-o", str(tmp_path / "p.tgrs")])
    assert result.exit_code == 1
    assert ("attention (MatMul: both operands need the same batch axes, and "
            "1x4x6x8 by 1x1x8x5 broadcasts them)") in result.output
