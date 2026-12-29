"""Exported PyTorch programs reach the compiler through torch.onnx."""

import importlib
import importlib.abc
import json
import os
import subprocess
import sys
import zipfile

import numpy as np
import pytest
from click.testing import CliRunner

from tigris.cli import cli
from tigris.emitters.binary.defs import (
    FLAG_QUANTIZE_RECIPROCAL,
    HEADER_STRUCT,
    OP_TYPE_MAP,
    TENSOR_FLAG_LINEAR,
)
from tigris.emitters.binary.reader import read_binary_plan
from tigris.frontends import pt2
from tigris.inspection import inspect_file
from tigris.utils import fmt_bytes


def _row(output: str, label: str) -> str:
    """The output line that starts with `label`, its column gaps closed."""
    return next(" ".join(line.split()) for line in output.splitlines()
                if line.strip().startswith(label))


def _require(module: str):
    """Skip without `module`; fail under TIGRIS_REQUIRE_PYTORCH."""
    try:
        return importlib.import_module(module)
    except ImportError:
        if os.environ.get("TIGRIS_REQUIRE_PYTORCH"):
            pytest.fail(f"{module} is not installed")
        pytest.skip(f"{module} is not installed")


def _archive(path, entries):
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return path


def _model(torch):
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.ReLU(),
        torch.nn.Conv2d(8, 8, 3, padding=1), torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(8, 4)).eval()


@pytest.fixture(scope="module")
def float_program(tmp_path_factory):
    torch = _require("torch")
    _require("onnxscript")
    path = tmp_path_factory.mktemp("float") / "net.pt2"
    torch.export.save(torch.export.export(_model(torch), (torch.randn(1, 3, 16, 16),)), path)
    return path


@pytest.fixture(scope="module")
def quantized_program(tmp_path_factory):
    """The guide's recipe: PT2E with ExecuTorch's Cortex-M quantizer on
    channels-last inputs, saved as a PT2 archive and as its ONNX export."""
    torch = _require("torch")
    _require("onnxscript")
    _require("executorch")
    from executorch.backends.cortex_m.quantizer.quantizer import CortexMQuantizer
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    torch.manual_seed(1)
    samples = [torch.randn(1, 3, 16, 16).to(memory_format=torch.channels_last)
               for _ in range(8)]
    example = (samples[0],)
    graph = torch.export.export(_model(torch), example).module(check_guards=False)
    graph = prepare_pt2e(graph, CortexMQuantizer())
    for x in samples:
        graph(x)
    program = torch.export.export(convert_pt2e(graph), example)
    root = tmp_path_factory.mktemp("quantized")
    (root / "pt2").mkdir()
    (root / "onnx").mkdir()
    torch.export.save(program, root / "pt2" / "net.pt2")
    torch.onnx.export(program, example, dynamo=True, verbose=False).save(str(root / "onnx" / "net.onnx"))
    return root / "pt2" / "net.pt2", root / "onnx" / "net.onnx"


def test_without_torch_the_error_names_the_packages(tmp_path, monkeypatch):
    path = _archive(tmp_path / "net.pt2", {"net/archive_format": b"pt2"})
    monkeypatch.setitem(sys.modules, "torch", None)
    result = CliRunner().invoke(cli, ["analyze", str(path)])
    assert result.exit_code == 1
    assert ("Error: reading net.pt2 needs torch and onnxscript: pip install torch onnxscript"
            in result.output)


def test_a_zip_that_is_no_program_is_not_a_model(tmp_path):
    path = _archive(tmp_path / "net.pt2", {"net/archive_format": b"other"})
    assert not pt2.is_pt2(path)
    result = CliRunner().invoke(cli, ["analyze", str(path)])
    assert result.exit_code == 1
    assert ("net.pt2 is not an ONNX model, a TFLite model, an exported PyTorch program "
            "or a plan") in result.output


def test_an_archive_torch_cannot_load_is_refused(tmp_path):
    _require("torch")
    _require("onnxscript")
    path = _archive(tmp_path / "net.pt2", {"net/archive_format": b"pt2"})
    result = CliRunner().invoke(cli, ["analyze", str(path)])
    assert result.exit_code == 1
    assert "Error: cannot read net.pt2: " in result.output


def test_a_quantized_program_compiles_as_its_onnx_export(quantized_program, tmp_path):
    program, exported = quantized_program
    plans = []
    for model in (program, exported):
        out = tmp_path / f"{model.suffix[1:]}.tgrs"
        result = CliRunner().invoke(cli, ["compile", str(model), "-m", "64K", "--int8-io",
                                          "-o", str(out)])
        assert result.exit_code == 0, result.output
        plans.append(out.read_bytes())
    flags = [read_binary_plan(plan)["flags"] for plan in plans]
    # PyTorch scales by the reciprocal of the scale; the ONNX export states a division.
    assert [bool(f & FLAG_QUANTIZE_RECIPROCAL) for f in flags] == [True, False]
    header = HEADER_STRUCT.size
    assert plans[0][:header - 4] == plans[1][:header - 4] and plans[0][header:] == plans[1][header:]


def test_analyze_reports_executorchs_arena(quantized_program):
    program, _ = quantized_program
    result = CliRunner().invoke(cli, ["analyze", str(program), "-m", "64K", "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["model"]["format"] == "pt2"
    assert report["model"]["dtype"] == "int8"
    arena = report["executorch"]
    assert arena["reason"] is None and arena["cpu"] == "cortex-m7"
    # It holds at least the largest activation, the first convolution's int8 output.
    assert arena["arena_bytes"] >= 8 * 16 * 16
    assert arena["arena_bytes"] == pt2.executorch_arena(program)[0]
    text = CliRunner().invoke(cli, ["analyze", str(program), "-m", "64K"]).output
    assert _row(text, "ExecuTorch model memory") == (
        f"ExecuTorch model memory {fmt_bytes(arena['arena_bytes'])} planned buffer of its "
        f"Cortex-M7 lowering: activations and CMSIS-NN scratch")


class _Absent(importlib.abc.MetaPathFinder):
    """Finds no module of the package `top`, as if it were not installed."""

    def __init__(self, top: str):
        self.top = top

    def find_spec(self, fullname, path, target=None):
        if fullname.partition(".")[0] == self.top:
            raise ModuleNotFoundError(f"No module named '{fullname}'", name=fullname)
        return None


def test_without_executorch_the_arena_is_not_measured(float_program, monkeypatch):
    for name in list(sys.modules):
        if name.partition(".")[0] == "executorch":
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_Absent("executorch"), *sys.meta_path])
    assert pt2.executorch_arena(float_program) == (None, "executorch is not installed")
    result = CliRunner().invoke(cli, ["analyze", str(float_program), "-m", "64K"])
    assert result.exit_code == 0, result.output
    assert _row(result.output, "ExecuTorch model memory") == (
        "ExecuTorch model memory not measured: executorch is not installed")


def test_an_executorch_that_fails_to_import_names_the_cause(float_program):
    # A fresh interpreter: ExecuTorch registers its operators with torch once per process.
    script = ("import sys\n"
              "class Absent:\n"
              "    def find_spec(self, name, path, target=None):\n"
              "        if name.partition('.')[0] == 'tosa_serializer':\n"
              "            raise ModuleNotFoundError(f\"No module named '{name}'\", name=name)\n"
              "sys.meta_path.insert(0, Absent())\n"
              "from tigris.frontends import pt2\n"
              "print(pt2.executorch_arena(sys.argv[1])[1])\n")
    run = subprocess.run([sys.executable, "-c", script, str(float_program)], capture_output=True,
                         text=True)
    assert run.returncode == 0, run.stderr
    assert run.stdout.splitlines()[-1] == (
        "executorch cannot be imported: No module named 'tosa_serializer'")


def test_inspect_and_run_know_a_program(float_program, tmp_path):
    report = inspect_file(float_program)
    assert report["format"] == "pt2"
    assert report["operator_counts"]["Conv"] == 2
    out = CliRunner().invoke(cli, ["run", str(float_program), "--input", str(tmp_path / "x.npy"),
                                   "--output", str(tmp_path / "y.npy")])
    assert out.exit_code != 0
    assert out.output.splitlines() == [
        "Error: net.pt2 is an exported PyTorch program; compile it with tigris compile and run "
        "the plan"]


@pytest.mark.usefixtures("require_host_library")
def test_a_transformer_encoder_layer_runs_tiled(tmp_path):
    """Attention selects query, key and value from one stacked projection."""
    torch = _require("torch")
    _require("onnxscript")
    from tigris.runtime import Session

    torch.manual_seed(0)
    layer = torch.nn.TransformerEncoderLayer(d_model=16, nhead=2, dim_feedforward=32,
                                             batch_first=True).eval()
    x = torch.randn(1, 8, 16)
    program = tmp_path / "encoder.pt2"
    torch.export.save(torch.export.export(layer, (x,)), program)
    plan = tmp_path / "encoder.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(program), "-m", "2K+8M", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    assert read_binary_plan(plan.read_bytes())["tile_plans"]
    with Session(plan) as session:
        (item,) = session.inputs
        # The runtime stores a sequence length-major.
        (output,) = session.run({item["name"]: x.numpy().transpose(0, 2, 1).copy()}).values()
    expected = layer(x).detach().numpy()
    np.testing.assert_allclose(output.reshape(1, 16, 8).transpose(0, 2, 1), expected, atol=1e-5)


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("batch_first", [False, True])
def test_a_gru_runs_as_torch_computes_it(tmp_path, batch_first):
    """torch.onnx writes linear_before_reset=1 and reorders the gate weights."""
    torch = _require("torch")
    _require("onnxscript")
    from tigris.runtime import Session

    torch.manual_seed(0)

    class Last(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = torch.nn.GRU(6, 10, batch_first=batch_first)

        def forward(self, x):
            sequence, final = self.gru(x)
            return sequence, final

    model = Last().eval()
    x = torch.randn(1, 5, 6) if batch_first else torch.randn(5, 1, 6)
    program = tmp_path / "gru.pt2"
    torch.export.save(torch.export.export(model, (x,)), program)
    plan = tmp_path / "gru.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(program), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    with Session(plan) as session:
        (item,) = session.inputs
        # The runtime stores a rank-3 input channels-last.
        outputs = session.run({item["name"]: x.numpy().transpose(0, 2, 1).copy()})
    expected = [value.detach().numpy() for value in model(x)]
    stored = {t["name"]: t["flags"] for t in read_binary_plan(plan.read_bytes())["tensors"]}
    for (name, actual), wanted in zip(outputs.items(), expected):
        if not stored[name] & TENSOR_FLAG_LINEAR:
            actual = np.moveaxis(actual, -1, 1)
        np.testing.assert_allclose(actual, wanted, rtol=1e-5, atol=1e-5)


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("batch_first", [False, True])
def test_an_lstm_runs_as_torch_computes_it(tmp_path, batch_first):
    """torch.onnx reorders the gate weights into ONNX's i, o, f, c."""
    torch = _require("torch")
    _require("onnxscript")
    from tigris.runtime import Session

    torch.manual_seed(0)

    class Last(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = torch.nn.LSTM(6, 10, batch_first=batch_first)

        def forward(self, x):
            sequence, (hidden, cell) = self.lstm(x)
            return sequence, hidden, cell

    model = Last().eval()
    x = torch.randn(1, 5, 6) if batch_first else torch.randn(5, 1, 6)
    program = tmp_path / "lstm.pt2"
    torch.export.save(torch.export.export(model, (x,)), program)
    plan = tmp_path / "lstm.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(program), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    with Session(plan) as session:
        (item,) = session.inputs
        # The runtime stores a rank-3 input channels-last.
        outputs = session.run({item["name"]: x.numpy().transpose(0, 2, 1).copy()})
    expected = [value.detach().numpy() for value in model(x)]
    stored = {t["name"]: t["flags"] for t in read_binary_plan(plan.read_bytes())["tensors"]}
    assert len(outputs) == 3
    for (name, actual), wanted in zip(outputs.items(), expected):
        if not stored[name] & TENSOR_FLAG_LINEAR:
            actual = np.moveaxis(actual, -1, 1)
        np.testing.assert_allclose(actual, wanted, rtol=1e-5, atol=1e-5)



@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("kind", ["LSTM", "GRU"])
def test_a_stacked_recurrent_layer_runs_as_torch_computes_it(tmp_path, kind, batch):
    """torch.onnx joins each layer's final state on the outermost axis."""
    torch = _require("torch")
    _require("onnxscript")
    from tigris.runtime import Session

    torch.manual_seed(0)

    class Stacked(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = getattr(torch.nn, kind)(6, 10, num_layers=2, batch_first=True)

        def forward(self, x):
            sequence, state = self.rnn(x)
            return sequence, state[0] if kind == "LSTM" else state

    model = Stacked().eval()
    x = torch.randn(batch, 5, 6)
    program = tmp_path / "stacked.pt2"
    torch.export.save(torch.export.export(model, (x,)), program)
    plan = tmp_path / "stacked.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(program), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    with Session(plan) as session:
        (item,) = session.inputs
        outputs = session.run({item["name"]: x.numpy().transpose(0, 2, 1).copy()})
    expected = [value.detach().numpy() for value in model(x)]
    stored = {t["name"]: t["flags"] for t in read_binary_plan(plan.read_bytes())["tensors"]}
    assert expected[1].shape == (2, batch, 10)
    for (name, actual), wanted in zip(outputs.items(), expected):
        if not stored[name] & TENSOR_FLAG_LINEAR:
            actual = np.moveaxis(actual, -1, 1)
        np.testing.assert_allclose(actual, wanted, rtol=1e-5, atol=1e-5)


def _batch_norm_model(torch):
    """Convolutions and a linear layer each followed by a BatchNorm, whose
    statistics are set so that the fold moves every weight and bias."""
    torch.manual_seed(2)
    nn = torch.nn
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
        nn.Conv2d(8, 8, 3, padding=1, groups=8), nn.BatchNorm2d(8), nn.ReLU(),
        nn.Conv2d(8, 8, 1, bias=False), nn.BatchNorm2d(8),
        # Reduces to one pixel, which Flatten reads in either layout.
        nn.Conv2d(8, 8, 6), nn.Flatten(), nn.Linear(8, 6), nn.BatchNorm1d(6), nn.ReLU(),
        nn.Linear(6, 4)).eval()
    for layer in model:
        if isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d)):
            layer.running_mean.uniform_(-1, 1)
            layer.running_var.uniform_(0.5, 2)
            layer.weight.data.uniform_(0.5, 2)
            layer.bias.data.uniform_(-1, 1)
    return model


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("channels_last", [True, False])
def test_a_program_with_folded_batch_norms_runs_as_executorch_lowers_it(tmp_path, channels_last):
    """The quantizer folds each BatchNorm into the layer before it. On
    channels-last inputs, as the guide quantizes, every layer is int8 with an
    int32 bias; on contiguous inputs it leaves the convolutions out, and the
    plan keeps them in float32 between a Dequantize and a Quantize as
    ExecuTorch's Cortex-M lowering does. The reference is that lowering run on
    its operators' Python implementations; with TIGRIS_PTE_RUNNER, the
    channels-last program also runs on ExecuTorch's runtime and its output
    bytes are the plan's."""
    torch = _require("torch")
    _require("onnxscript")
    _require("executorch")
    from executorch.backends.cortex_m.edge_compile_config import cortex_m_edge_compile_config
    from executorch.backends.cortex_m.passes.cortex_m_pass_manager import CortexMPassManager
    from executorch.backends.cortex_m.quantizer.quantizer import CortexMQuantizer
    from executorch.backends.cortex_m.target_config import CortexM, CortexMTargetConfig
    from executorch.exir import ExecutorchBackendConfig, to_edge
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    from tigris.runtime import Session

    torch.manual_seed(3)
    layout = torch.channels_last if channels_last else torch.contiguous_format
    samples = [torch.randn(1, 3, 6, 6).to(memory_format=layout) for _ in range(8)]
    graph = torch.export.export(_batch_norm_model(torch), (samples[0],)).module(check_guards=False)
    graph = prepare_pt2e(graph, CortexMQuantizer())
    for x in samples:
        graph(x)
    path = tmp_path / "bn.pt2"
    torch.export.save(torch.export.export(convert_pt2e(graph), (samples[0],)), path)
    plan = tmp_path / "bn.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(path), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output

    edge = to_edge(torch.export.load(path), compile_config=cortex_m_edge_compile_config())
    edge._edge_programs["forward"] = CortexMPassManager(
        edge.exported_program(), target_config=CortexMTargetConfig(cpu=CortexM.M7)).transform()
    lowered = edge.exported_program()
    kernels = {str(node.target) for node in lowered.graph.nodes if node.op == "call_function"}
    assert any("aten.convolution" in kernel for kernel in kernels) != channels_last
    ops = [op["op_type"] for op in read_binary_plan(plan.read_bytes())["ops"]]
    assert (OP_TYPE_MAP["Dequantize"] in ops) != channels_last
    inputs = [x.numpy().transpose(0, 2, 3, 1).copy() for x in samples]
    with Session(plan) as session:
        (item,) = session.inputs
        outputs = [next(iter(session.run({item["name"]: x}).values())) for x in inputs]
    for x, actual in zip(samples, outputs):
        np.testing.assert_array_equal(actual, lowered.module()(x).detach().numpy())

    runner = os.environ.get("TIGRIS_PTE_RUNNER")
    if channels_last and runner:
        program = tmp_path / "bn.pte"
        program.write_bytes(edge.to_executorch(ExecutorchBackendConfig()).buffer)
        for k, (x, actual) in enumerate(zip(inputs, outputs)):
            x.tofile(tmp_path / f"{k}.in")
            subprocess.run([runner, str(program), str(tmp_path / f"{k}.in"),
                            str(tmp_path / f"{k}.out")], check=True, capture_output=True)
            assert (tmp_path / f"{k}.out").read_bytes() == actual.tobytes()


@pytest.mark.usefixtures("require_host_library")
def test_inputs_quantize_by_the_reciprocal_of_the_scale_as_executorch_does(tmp_path):
    """ExecuTorch quantizes x * (1 / scale) in float32, rounded half to even.
    The inputs are values where that and x / scale round to different codes."""
    torch = _require("torch")
    _require("onnxscript")
    _require("executorch")
    from executorch.backends.cortex_m.edge_compile_config import cortex_m_edge_compile_config
    from executorch.backends.cortex_m.passes.cortex_m_pass_manager import CortexMPassManager
    from executorch.backends.cortex_m.quantizer.quantizer import CortexMQuantizer
    from executorch.backends.cortex_m.target_config import CortexM, CortexMTargetConfig
    from executorch.exir import to_edge
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    from tigris.runtime import Session

    torch.manual_seed(4)
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1)).eval()
    samples = [torch.randn(1, 3, 6, 6).to(memory_format=torch.channels_last) for _ in range(8)]
    graph = prepare_pt2e(torch.export.export(model, (samples[0],)).module(check_guards=False),
                         CortexMQuantizer())
    for x in samples:
        graph(x)
    path = tmp_path / "conv.pt2"
    torch.export.save(torch.export.export(convert_pt2e(graph), (samples[0],)), path)
    plan = tmp_path / "conv.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(path), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    stored = read_binary_plan(plan.read_bytes())
    assert stored["quantize_reciprocal"]
    tensor = stored["tensors"][stored["model_inputs"][0]]
    scale = np.float32(stored["quant_params"][tensor["quant_param_idx"]]["scale"])

    rng = np.random.default_rng(0)
    split = []
    while len(split) < 108:
        candidates = rng.uniform(-1, 1, 4_000_000).astype(np.float32)
        divided, multiplied = np.rint(candidates / scale), np.rint(candidates * (np.float32(1) / scale))
        split.extend(candidates[(divided != multiplied) & (np.abs(multiplied) < 127)].tolist())
    x = torch.from_numpy(np.array(split[:108], np.float32).reshape(1, 6, 6, 3)).permute(0, 3, 1, 2)

    edge = to_edge(torch.export.load(path), compile_config=cortex_m_edge_compile_config())
    edge._edge_programs["forward"] = CortexMPassManager(
        edge.exported_program(), target_config=CortexMTargetConfig(cpu=CortexM.M7)).transform()
    with Session(plan) as session:
        (item,) = session.inputs
        actual = next(iter(session.run({item["name"]: x.numpy().transpose(0, 2, 3, 1).copy()}).values()))
    expected = edge.exported_program().module()(x).detach().numpy()
    np.testing.assert_array_equal(np.moveaxis(actual, -1, 1), expected)


@pytest.mark.usefixtures("require_host_library")
def test_a_hard_sigmoid_gate_folds_into_its_quantized_convolution(tmp_path):
    """The quantizer encodes a Conv followed by Hardsigmoid, a squeeze-excitation
    gate, at the Hardsigmoid's result only, so its alpha and beta fold into the
    Conv; the plan holds no HardSigmoid and stays within one output step of
    the program's own arithmetic."""
    torch = _require("torch")
    _require("onnxscript")
    _require("executorch")
    from executorch.backends.cortex_m.quantizer.quantizer import CortexMQuantizer
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    from tigris.runtime import Session

    torch.manual_seed(4)
    nn = torch.nn

    class Gate(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.squeeze = nn.Conv2d(8, 4, 1)
            self.excite = nn.Conv2d(4, 8, 1)

        def forward(self, x):
            return nn.functional.hardsigmoid(self.excite(torch.relu(self.squeeze(self.pool(x)))))

    samples = [torch.randn(1, 8, 6, 6) for _ in range(8)]
    graph = torch.export.export(Gate().eval(), (samples[0],)).module(check_guards=False)
    graph = prepare_pt2e(graph, CortexMQuantizer())
    for x in samples:
        graph(x)
    path = tmp_path / "gate.pt2"
    torch.export.save(torch.export.export(convert_pt2e(graph), (samples[0],)), path)
    plan = tmp_path / "gate.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(path), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    contents = read_binary_plan(plan.read_bytes())
    assert OP_TYPE_MAP["HardSigmoid"] not in [op["op_type"] for op in contents["ops"]]
    output = next(t for t in contents["tensors"] if t["flags"] & 4)
    step = contents["quant_params"][output["quant_param_idx"]]["scale"]
    program = torch.export.load(path).module()
    with Session(plan) as session:
        (item,) = session.inputs
        for x in samples:
            (actual,) = session.run({item["name"]: x.numpy().transpose(0, 2, 3, 1).copy()}).values()
            expected = program(x).detach().numpy().transpose(0, 2, 3, 1)
            assert np.abs(actual - expected).max() <= step * 1.001


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("quantizer", ["cortex-m", "xnnpack"])
@pytest.mark.parametrize("cell", ["LSTM", "GRU"])
def test_a_quantized_model_runs_its_recurrent_layer_in_float32(tmp_path, quantizer, cell):
    """Neither quantizer annotates an LSTM or GRU, so it reads the float32 input or
    the values a DequantizeLinear gives and runs in float32 between the int8
    operators. A float32 sum in another order can move the encoded output by
    one step."""
    torch = _require("torch")
    _require("onnxscript")
    from tigris.runtime import Session

    class Tagger(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = getattr(torch.nn, cell)(6, 10, batch_first=True)
            self.fc = torch.nn.Linear(10, 4)

        def forward(self, x):
            return self.fc(self.rnn(x)[0])

    torch.manual_seed(0)
    samples = [torch.randn(1, 5, 6) for _ in range(16)]
    converted = _quantized_program(Tagger().eval(), samples, quantizer)
    path = tmp_path / "tagger.pt2"
    torch.export.save(converted, path)
    plan = tmp_path / "tagger.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(path), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    float_line = next(line for line in result.output.splitlines() if "run in float32" in line)
    assert f"{cell.capitalize()} 1" in float_line
    contents = read_binary_plan(plan.read_bytes())
    output = contents["tensors"][contents["model_outputs"][0]]
    step = contents["quant_params"][output["quant_param_idx"]]["scale"]
    program = converted.module()
    with Session(plan) as session:
        (item,) = session.inputs
        for x in samples:
            (actual,) = session.run({item["name"]: x.numpy().transpose(0, 2, 1).copy()}).values()
            if not output["flags"] & TENSOR_FLAG_LINEAR:
                actual = np.moveaxis(actual, -1, 1)
            assert np.abs(actual - program(x).detach().numpy()).max() <= step * 1.001


def test_the_clamp_before_a_hard_swish_folds_into_its_quantized_convolution(tmp_path):
    """The quantizer writes a Conv followed by Hardswish as Conv, a clamp at -3
    and a quantize, so the Conv result has no encoding of its own; the Conv
    takes the clamp's encoding and the whole plan runs in int8. A Conv code one
    step off the program's float rounding moves the Hardswish result by at most
    the largest step between adjacent entries of its table."""
    torch = _require("torch")
    _require("onnxscript")
    _require("executorch")
    from executorch.backends.cortex_m.quantizer.quantizer import CortexMQuantizer
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    from tigris.runtime import Session

    torch.manual_seed(5)
    nn = torch.nn
    model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.Hardswish()).eval()
    samples = [torch.randn(1, 3, 8, 8).to(memory_format=torch.channels_last) for _ in range(8)]
    graph = torch.export.export(model, (samples[0],)).module(check_guards=False)
    graph = prepare_pt2e(graph, CortexMQuantizer())
    for x in samples:
        graph(x)
    converted = torch.export.export(convert_pt2e(graph), (samples[0],))
    assert any(node.target == torch.ops.aten.clamp.default for node in converted.graph.nodes)
    path = tmp_path / "block.pt2"
    torch.export.save(converted, path)
    plan = tmp_path / "block.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(path), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    contents = read_binary_plan(plan.read_bytes())
    assert all(t["dtype"] == 3 for t in contents["tensors"])
    assert OP_TYPE_MAP["Max"] not in [op["op_type"] for op in contents["ops"]]
    (clamped, swished) = [node.args[1:3] for node in converted.graph.nodes
                          if node.target == torch.ops.quantized_decomposed.quantize_per_tensor.default][1:3]
    codes = torch.arange(-128, 128, dtype=torch.float32)
    table = torch.ops.quantized_decomposed.quantize_per_tensor(
        nn.functional.hardswish((codes - clamped[1]) * clamped[0]), *swished, -128, 127, torch.int8)
    tolerance = int(table.int().diff().abs().max()) * swished[0]
    program = converted.module()
    with Session(plan) as session:
        (item,) = session.inputs
        for x in samples:
            (actual,) = session.run({item["name"]: x.numpy().transpose(0, 2, 3, 1).copy()}).values()
            expected = program(x).detach().numpy().transpose(0, 2, 3, 1)
            assert np.abs(actual - expected).max() <= tolerance * 1.001


def _quantized_program(model, samples, quantizer):
    """``model`` through PT2E with the Cortex-M or the XNNPACK quantizer,
    calibrated on ``samples``."""
    torch = _require("torch")
    _require("executorch")
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    if quantizer == "cortex-m":
        from executorch.backends.cortex_m.quantizer.quantizer import CortexMQuantizer
        chosen = CortexMQuantizer()
    else:
        from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
            XNNPACKQuantizer, get_symmetric_quantization_config)
        chosen = XNNPACKQuantizer().set_global(get_symmetric_quantization_config())
    graph = prepare_pt2e(torch.export.export(model, (samples[0],)).module(check_guards=False),
                         chosen)
    for x in samples:
        graph(x)
    return torch.export.export(convert_pt2e(graph), (samples[0],))


@pytest.mark.usefixtures("require_host_library")
@pytest.mark.parametrize("quantizer", ["cortex-m", "xnnpack"])
def test_a_quantized_linear_over_a_sequence_runs_in_int8(tmp_path, quantizer):
    """torch.onnx writes a Linear on a rank-3 input as MatMul and Add. The
    Cortex-M quantizer gives the Add an int32 bias at the product's scale, the
    XNNPACK quantizer a float32 one; either way the product, its bias and the
    Relu after it are one int8 fully connected layer. The Cortex-M plan's
    output is the bytes of ExecuTorch's Cortex-M lowering; the XNNPACK one is
    within one output step of the program, which rounds in float."""
    torch = _require("torch")
    _require("onnxscript")
    from tigris.runtime import Session

    torch.manual_seed(6)
    nn = torch.nn
    model = nn.Sequential(nn.Linear(6, 10), nn.ReLU(), nn.Linear(10, 4)).eval()
    samples = [torch.randn(2, 5, 6) for _ in range(8)]
    converted = _quantized_program(model, samples, quantizer)
    path = tmp_path / "linear.pt2"
    torch.export.save(converted, path)
    plan = tmp_path / "linear.tgrs"
    result = CliRunner().invoke(cli, ["compile", str(path), "-m", "64K", "-o", str(plan)])
    assert result.exit_code == 0, result.output
    contents = read_binary_plan(plan.read_bytes())
    assert all(t["dtype"] == 3 for t in contents["tensors"])
    output = contents["tensors"][contents["model_outputs"][0]]
    step = contents["quant_params"][output["quant_param_idx"]]["scale"]
    assert OP_TYPE_MAP["Relu"] not in [op["op_type"] for op in contents["ops"]]
    if quantizer == "cortex-m":
        from executorch.backends.cortex_m.edge_compile_config import cortex_m_edge_compile_config
        from executorch.backends.cortex_m.passes.cortex_m_pass_manager import CortexMPassManager
        from executorch.backends.cortex_m.target_config import CortexM, CortexMTargetConfig
        from executorch.exir import to_edge

        edge = to_edge(torch.export.load(path), compile_config=cortex_m_edge_compile_config())
        edge._edge_programs["forward"] = CortexMPassManager(
            edge.exported_program(), target_config=CortexMTargetConfig(cpu=CortexM.M7)).transform()
        program, step = edge.exported_program().module(), 0
    else:
        program = converted.module()
    with Session(plan) as session:
        (item,) = session.inputs
        for x in samples:
            # The runtime stores the rank-3 input and output channels-last.
            (actual,) = session.run({item["name"]: x.numpy().transpose(0, 2, 1).copy()}).values()
            expected = program(x).detach().numpy()
            if not output["flags"] & TENSOR_FLAG_LINEAR:
                actual = np.moveaxis(actual, -1, 1)
            assert np.abs(actual - expected).max() <= step * 1.001
