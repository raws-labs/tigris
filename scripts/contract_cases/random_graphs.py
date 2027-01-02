"""Random graphs: every tiled plan has to give the bytes of the untiled one."""

from __future__ import annotations

import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from tigris import pipeline
from tigris.emitters.binary.defs import TENSOR_FLAG_LINEAR
from tigris.emitters.binary.reader import read_binary_plan
from tigris.emitters.binary.writer import emit_binary_bytes
from tigris.runtime import Session

_ROOMY = 1 << 24


class _Graph:
    """A model under construction. Each tensor is a name, its shape without the batch, [C, H, W] for
    an image or [T, D] for a sequence, and its scale and zero point."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.quantized = bool(self.rng.integers(0, 3))
        self.nodes: list[onnx.NodeProto] = []
        self.initializers: list[onnx.TensorProto] = []
        self.batch = self.pick(2, 5) if self.pick(0, 3) == 0 else 1
        self.sequence = self.pick(0, 3) == 0
        height = 1 if self.pick(0, 6) == 0 else self.pick(6, 40)
        self.input_shape = (self.pick(1, 13), height, self.pick(6, 40))[self.sequence:]
        self.tensors = [("input", self.input_shape, None)]
        if self.quantized:
            self.tensors.clear()
            self.keep("input", self.input_shape)

    def pick(self, low: int, high: int) -> int:
        return int(self.rng.integers(low, high))

    def constant(self, value) -> str:
        name = f"c{len(self.initializers)}"
        self.initializers.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def node(self, kind: str, inputs: list[str], **attributes) -> str:
        output = f"t{len(self.nodes)}"
        self.nodes.append(helper.make_node(kind, inputs, [output], **attributes))
        return output

    def requantize(self, name: str, quant) -> str:
        scale, zero = self.constant(np.float32(quant[0])), self.constant(np.int8(quant[1]))
        return self.node("DequantizeLinear", [self.node("QuantizeLinear", [name, scale, zero]), scale, zero])

    def keep(self, name: str, shape, quant=None) -> str:
        """Offer an operator's output to later operators, quantized as `quant` or at random, and now and
        then at random where the operator keeps its input's encoding."""
        if self.quantized:
            quant = quant if self.pick(0, 6) else None
            quant = quant or (float(self.rng.uniform(0.01, 0.08)), self.pick(-60, 61))
            name = self.requantize(name, quant)
        self.tensors.append((name, tuple(shape), quant))
        return name

    def weights(self, shape, axis: int, fan_in: int, quant, bias: bool = False) -> list[str]:
        """A weight per output channel along `axis`, and a bias."""
        value = self.rng.normal(size=shape) / np.sqrt(fan_in)
        offset = self.rng.normal(size=shape[axis]) * 0.3
        if not self.quantized:
            return [self.constant(part.astype(np.float32)) for part in (value, offset)[:1 + bias]]
        others = tuple(i for i in range(len(shape)) if i != axis)
        scale = (np.abs(value).max(axis=others, keepdims=True) / 127 + 1e-6).astype(np.float32)
        if self.pick(0, 4) == 0:
            scale[:] = scale.max()
        steps = scale.reshape(-1)
        names = [self.node("DequantizeLinear", [
            self.constant(np.clip(np.round(value / scale), -127, 127).astype(np.int8)),
            self.constant(steps), self.constant(np.zeros(len(steps), np.int8))], axis=axis)]
        if bias:
            steps = steps * np.float32(quant[0])
            names.append(self.node("DequantizeLinear", [
                self.constant(np.round(offset / steps).astype(np.int32)),
                self.constant(steps), self.constant(np.zeros(len(steps), np.int32))], axis=0))
        return names


def _convolution(g: _Graph, x: str, shape, quant) -> None:
    c, h, w = shape
    kernel = [min(h, g.pick(1, 6)), min(w, g.pick(1, 6))]
    strides = [g.pick(1, 3), g.pick(1, 3)]
    dilations = [g.pick(1, 3), g.pick(1, 3)] if g.pick(0, 4) == 0 else [1, 1]
    spans = [(k - 1) * d + 1 for k, d in zip(kernel, dilations)]
    pads = [g.pick(0, span) for span in spans * 2]
    sizes = [size + pads[i] + pads[i + 2] - spans[i] for i, size in enumerate((h, w))]
    if min(sizes) < 0:
        return
    groups, out = (c, c * g.pick(1, 3)) if g.pick(0, 3) == 0 else (1, g.pick(1, 17))
    fan_in = c // groups * kernel[0] * kernel[1]
    y = g.node("Conv", [x, *g.weights((out, c // groups, *kernel), 0, fan_in, quant, bias=g.pick(0, 4) > 0)],
               kernel_shape=kernel, pads=pads, strides=strides, dilations=dilations, group=groups)
    if (activation := g.pick(0, 4)) == 0:
        y = g.node("Relu", [y])
    elif activation == 1:
        y = g.node("Clip", [y, g.constant(np.float32(0)), g.constant(np.float32(6))])
    g.keep(y, (out, *(size // stride + 1 for size, stride in zip(sizes, strides))))


def _transposed_convolution(g: _Graph, x: str, shape, quant) -> None:
    c, h, w = shape
    kernel, strides = [g.pick(1, 4), g.pick(1, 4)], [g.pick(1, 3), g.pick(1, 3)]
    pads = [g.pick(0, k) for k in kernel * 2]
    sizes = [(size - 1) * strides[i] + kernel[i] - pads[i] - pads[i + 2] for i, size in enumerate((h, w))]
    if min(sizes) < 1 or sizes[0] * sizes[1] > 6000:
        return
    out = g.pick(1, 9)
    weights = g.weights((c, out, *kernel), 1, c * kernel[0] * kernel[1], quant, bias=g.pick(0, 2) > 0)
    g.keep(g.node("ConvTranspose", [x, *weights], kernel_shape=kernel, strides=strides, pads=pads), (out, *sizes))


def _pool(g: _Graph, x: str, shape, quant) -> None:
    c, h, w = shape
    kernel, strides = [min(h, g.pick(1, 5)), min(w, g.pick(1, 5))], [g.pick(1, 4), g.pick(1, 4)]
    pads = [g.pick(0, (k + 1) // 2) for k in kernel] * 2
    sizes = [(size + 2 * pads[i] - kernel[i]) // strides[i] + 1 for i, size in enumerate((h, w))]
    kind = ("MaxPool", "AveragePool")[g.pick(0, 2)]
    g.keep(g.node(kind, [x], kernel_shape=kernel, strides=strides, pads=pads), (c, *sizes),
           quant if kind == "MaxPool" or g.pick(0, 2) else None)


def _binary(g: _Graph, x: str, shape, quant) -> None:
    same = [name for name, other, _ in g.tensors if other == shape]
    if g.pick(0, 2):
        _combine(g, x, same[g.pick(0, len(same))], shape)
    else:
        _constant_operand(g, x, shape)


def _constant_operand(g: _Graph, x: str, shape) -> None:
    """Combine a tensor with a constant of its rank or a lower one that broadcasts to it."""
    extents = [extent if g.pick(0, 2) else 1 for extent in (g.batch, *shape)]
    rank = g.pick(0, len(extents) + 1) if g.pick(0, 2) else len(extents)
    other = g.constant(np.float32(g.rng.normal(size=extents[len(extents) - rank:])))
    if g.quantized:
        other = g.requantize(other, (0.03, g.pick(-20, 20)))
    _combine(g, x, other, shape)


def _shared_constant(g: _Graph, x: str, shape, quant) -> None:
    """Two operators read one constant, the second behind a product that holds its rows in the model's order."""
    extents = (1, *shape) if g.pick(0, 2) else (1, shape[0], *[1] * (len(shape) - 1))
    other = g.constant(np.float32(g.rng.normal(size=extents)))
    if g.quantized:
        other = g.requantize(other, (0.03, g.pick(-20, 20)))
    _combine(g, x, other, shape)
    x, _, quant = g.tensors[-1]
    if g.pick(0, 2):
        (_matrix_product if len(shape) == 3 else _sequence_product)(g, x, shape, quant, shape[-1])
    _combine(g, g.tensors[-1][0], other, shape)


def _combine(g: _Graph, x: str, other: str, shape) -> None:
    operands = [x, other] if g.pick(0, 2) else [other, x]
    g.keep(g.node(("Add", "Sub", "Mul")[g.pick(0, 3)], operands), shape)


def _channel_gate(g: _Graph, x: str, shape, quant) -> None:
    gate = g.keep(g.node("GlobalAveragePool", [x]), (shape[0], 1, 1))
    g.keep(g.node("Mul", [x, gate]), shape)


def _concat(g: _Graph, x: str, shape, quant) -> None:
    c, h, w = shape
    others = [(name, other) for name, other, _ in g.tensors if other[1:] == (h, w)]
    name, other = others[g.pick(0, len(others))]
    g.keep(g.node("Concat", [x, name], axis=1), (c + other[0], h, w))


def _activation(g: _Graph, x: str, shape, quant) -> None:
    g.keep(g.node(("Relu", "Sigmoid", "Tanh", "HardSwish", "LeakyRelu")[g.pick(0, 5)], [x]), shape)


def _softmax(g: _Graph, x: str, shape, quant) -> None:
    g.keep(g.node("Softmax", [x], axis=-1), shape, (1 / 256, -128))


def _resize(g: _Graph, x: str, shape, quant) -> None:
    c, h, w = shape
    scale = g.pick(2, 4)
    if h * w <= 900:
        g.keep(g.node("Resize", [x, "", g.constant(np.array([1, 1, scale, scale], np.float32))], mode="nearest",
                      coordinate_transformation_mode="asymmetric", nearest_mode="floor"),
               (c, h * scale, w * scale), quant)


def _pad(g: _Graph, x: str, shape, quant) -> None:
    c, h, w = shape
    top, left, bottom, right = (g.pick(0, 4) for _ in range(4))
    pads = g.constant(np.array([0, 0, top, left, 0, 0, bottom, right], np.int64))
    g.keep(g.node("Pad", [x, pads]), (c, h + top + bottom, w + left + right), quant)


def _slice(g: _Graph, x: str, shape, quant) -> None:
    c, h, w = shape
    start = g.pick(0, h)
    end = g.pick(start + 1, h + 1)
    g.keep(g.node("Slice", [x, *(g.constant(np.array([v])) for v in (start, end, 2))]), (c, end - start, w), quant)


def _matrix_product(g: _Graph, x: str, shape, quant, out: int = 0) -> None:
    c, h, w = shape
    out = out or g.pick(1, 24)
    g.keep(g.node("MatMul", [x, *g.weights((w, out), 1, w, quant)]), (c, h, out))


def _reshape(g: _Graph, x: str, shape, quant) -> None:
    c, h, w = shape
    blocks = [n for n in range(1, c * h + 1) if c * h % n == 0]
    block = blocks[g.pick(0, len(blocks))]
    g.keep(g.node("Reshape", [x, g.constant(np.array([g.batch, block, c * h // block, w]))]),
           (block, c * h // block, w), quant)


def _transpose(g: _Graph, x: str, shape, quant) -> None:
    order = ([0, 1, 3, 2], [0, 2, 3, 1], [0, 3, 1, 2], [0, 2, 1, 3])[g.pick(0, 4)]
    g.keep(g.node("Transpose", [x], perm=order), [(1, *shape)[axis] for axis in order[1:]], quant)


def _sequence_product(g: _Graph, x: str, shape, quant, out: int = 0) -> None:
    *leading, width = shape
    out = out or g.pick(1, 5) * g.pick(1, 9)
    g.keep(g.node("MatMul", [x, *g.weights((width, out), 1, width, quant)]), (*leading, out))


def _attention(g: _Graph, x: str, shape, quant) -> None:
    """Scaled products of a sequence with itself, in as many heads as divide its width."""
    steps, width = shape
    heads = [n for n in range(1, width + 1) if width % n == 0]
    heads = heads[g.pick(0, len(heads))]

    def split(name: str, order: list[int]) -> str:
        shape = [steps, heads, width // heads]
        name = g.keep(g.node("Reshape", [name, g.constant(np.array([g.batch, *shape]))]), shape, quant)
        return g.keep(g.node("Transpose", [name], perm=order), [(1, *shape)[axis] for axis in order[1:]], quant)

    scores = g.keep(g.node("MatMul", [split(x, [0, 2, 1, 3]), split(x, [0, 2, 3, 1])]), (heads, steps, steps))
    if g.pick(0, 2):
        _constant_operand(g, scores, (heads, steps, steps))
        scores = g.tensors[-1][0]
    scores = g.keep(g.node("Softmax", [scores], axis=-1), (heads, steps, steps), (1 / 256, -128))
    y = g.keep(g.node("MatMul", [scores, split(x, [0, 2, 1, 3])]), (heads, steps, width // heads))
    y = g.keep(g.node("Transpose", [y], perm=[0, 2, 1, 3]), (steps, heads, width // heads), g.tensors[-1][2])
    g.keep(g.node("Reshape", [y, g.constant(np.array([g.batch, steps, width]))]), shape, g.tensors[-1][2])


def _sequence_convolution(g: _Graph, x: str, shape, quant) -> None:
    c, length = shape
    kernel, stride, dilation = min(length, g.pick(1, 6)), g.pick(1, 3), g.pick(1, 3)
    span = (kernel - 1) * dilation + 1
    pads = [g.pick(0, span), g.pick(0, span)]
    size = length + sum(pads) - span
    if size < 0:
        return
    groups, out = (c, c) if g.pick(0, 3) == 0 else (1, g.pick(1, 17))
    weights = g.weights((out, c // groups, kernel), 0, c // groups * kernel, quant, bias=g.pick(0, 4) > 0)
    g.keep(g.node("Conv", [x, *weights], kernel_shape=[kernel], pads=pads, strides=[stride], dilations=[dilation],
                  group=groups), (out, size // stride + 1))


def _normalization(g: _Graph, x: str, shape, quant) -> None:
    width = shape[-1]
    scale, offset = (g.constant(value.astype(np.float32)) for value in (
        g.rng.uniform(0.5, 1.5, width), g.rng.normal(size=width) * 0.2))
    g.keep(g.node("LayerNormalization", [x, scale, offset], axis=-1), shape)


def _batch_normalization(g: _Graph, x: str, shape, quant) -> None:
    channels = shape[0]
    values = (g.rng.uniform(-1.5, 1.5, channels), g.rng.normal(size=channels) * 0.3,
              g.rng.normal(size=channels) * 0.3, g.rng.uniform(0.5, 2, channels))
    g.keep(g.node("BatchNormalization", [x, *(g.constant(value.astype(np.float32)) for value in values)]), shape)


def _sequence_transpose(g: _Graph, x: str, shape, quant) -> None:
    g.keep(g.node("Transpose", [x], perm=[0, 2, 1]), shape[::-1], quant)


def _sequence_slice(g: _Graph, x: str, shape, quant) -> None:
    axis = g.pick(0, 2)
    start = g.pick(0, shape[axis])
    end = g.pick(start + 1, shape[axis] + 1)
    result = list(shape)
    result[axis] = end - start
    g.keep(g.node("Slice", [x, *(g.constant(np.array([v])) for v in (start, end, axis + 1))]), result, quant)


def _sequence_concat(g: _Graph, x: str, shape, quant) -> None:
    axis = g.pick(0, 2)
    others = [(name, other) for name, other, _ in g.tensors if len(other) == 2 and other[1 - axis] == shape[1 - axis]]
    name, other = others[g.pick(0, len(others))]
    result = list(shape)
    result[axis] += other[axis]
    g.keep(g.node("Concat", [x, name], axis=axis + 1), result)


def _gather(g: _Graph, x: str, shape, quant) -> None:
    axis = g.pick(0, 2)
    result = list(shape)
    result[axis] = g.pick(1, shape[axis] + 1)
    index = g.constant(g.rng.integers(0, shape[axis], result[axis]))
    g.keep(g.node("Gather", [x, index], axis=axis + 1), result, quant)


def _mean(g: _Graph, x: str, shape, quant) -> None:
    axis = g.pick(0, 2)
    result = list(shape)
    result[axis] = 1
    g.keep(g.node("ReduceMean", [x], axes=[axis + 1], keepdims=1), result)


_OPERATORS = (_convolution, _convolution, _convolution, _transposed_convolution, _pool, _pool, _binary, _shared_constant,
              _channel_gate, _concat, _activation, _softmax, _resize, _pad, _slice, _matrix_product, _reshape,
              _transpose, _batch_normalization)
_SEQUENCE_OPERATORS = (_sequence_product, _sequence_product, _attention, _attention, _sequence_convolution,
                       _sequence_convolution, _binary, _shared_constant, _activation, _softmax, _normalization,
                       _sequence_transpose, _sequence_slice, _sequence_concat, _gather, _mean)


def _random_model(seed: int):
    """A model, its operator count and its outputs' output steps, or None when no operator fits."""
    g = _Graph(seed)
    count = 1 if seed % 3 == 0 else g.pick(2, 11)
    for _ in range(count):
        sources = [tensor for tensor in g.tensors if len(tensor[1]) == len(g.input_shape)]
        operators = _SEQUENCE_OPERATORS if g.sequence else _OPERATORS
        operators[g.pick(0, len(operators))](g, *sources[-1 if g.pick(0, 4) else g.pick(0, len(sources))])
    read = {name for node in g.nodes for name in node.input}
    outputs = [tensor for tensor in g.tensors[1:] if tensor[0] not in read]
    if not outputs:
        return None
    model = helper.make_model(helper.make_graph(
        g.nodes, f"random_{seed}",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [g.batch, *g.input_shape])],
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, [g.batch, *shape]) for name, shape, _ in outputs],
        g.initializers), opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    data = (g.rng.normal(size=(g.batch, *g.input_shape)) * 1.5).astype(np.float32)
    # A channel gate and an attention are several operators and carry the rounding of each.
    single = count == 1 and len(g.tensors) == 2
    return model, data, {name: quant and quant[0] for name, _, quant in outputs}, single, g.rng


def _outputs(plan: bytes, data, path: Path) -> dict[str, np.ndarray]:
    """Run a plan on an input in the model's axis order and return its outputs in that order."""
    path.write_bytes(plan)
    linear = {tensor["name"]: tensor["flags"] & TENSOR_FLAG_LINEAR for tensor in read_binary_plan(plan)["tensors"]}
    with Session(path) as session:
        feed = data if linear["input"] else np.ascontiguousarray(np.moveaxis(data, 1, -1))
        return {name: value if linear[name] else np.ascontiguousarray(np.moveaxis(value, -1, 1))
                for name, value in session.run({"input": feed}).items()}


def _is_tiled(graph) -> bool:
    return any(stage.chain_len > 1 or stage.tile_plan is not None and stage.tile_plan.num_tiles > 1
               for stage in graph.stages)


def _check(seed: int) -> tuple[int, int, str | None]:
    """The number of plans compared for a seed's graph, how many of them are tiled, and what went wrong."""
    built = _random_model(seed)
    if built is None:
        return 0, 0, None
    model, data, steps, single, rng = built
    compared = tiled = 0
    with tempfile.TemporaryDirectory(prefix="tigris-random-") as temp:
        path, plan_path = Path(temp) / "model.onnx", Path(temp) / "plan.tgrs"
        onnx.save(model, path)
        try:
            expected = _outputs(emit_binary_bytes(pipeline.Plans(pipeline.load(str(path))).shared(_ROOMY)),
                                data, plan_path)
            options = ort.SessionOptions()
            # Without it, int8 products saturate on x86 CPUs that lack VNNI.
            options.add_session_config_entry("session.x64quantprecision", "1")
            if not single:
                # Its optimized int8 Softmax gives 0 instead of 1 over one element.
                options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
            for name, reference in zip(expected, session.run(list(expected), {"input": data})):
                difference, largest = np.abs(expected[name] - reference), max(1.0, float(np.abs(reference).max()))
                if single:
                    error, limit = float(difference.max()), 1.01 * steps[name] if steps[name] else 1e-5 * largest
                else:
                    # Rounding adds up over the operators; values in a wrong place differ nearly everywhere.
                    error = float(difference.mean())
                    limit = max(1.01 * steps[name], 0.1 * largest) if steps[name] else 1e-4 * largest
                if error > limit:
                    return 0, 0, f"{name} differs from ONNX Runtime by {error:.3g}, more than {limit:.3g}"
            plans = pipeline.Plans(pipeline.load(str(path), overwrite_inputs=seed % 2 == 0))
            fast, slow = plans.smallest()
            budgets = [(fast + slow, None, None), (int((fast + slow) * rng.uniform(1, 2.5)), None, None)]
            if (packed := plans.smallest("lz4")) is not None:
                budgets.append((sum(packed), None, "lz4"))
            # Fast pools in rising order: every one above a pool that has a plan has one too.
            budgets += [(int(plans.peak * scale), _ROOMY, None) for scale in sorted(rng.uniform(0.08, 0.85, 5))]
            fits = fast
            for total, pool, compress in budgets:
                where = f"-m {total}{f'+{pool}' if pool else ''}{' --compress lz4' if compress else ''}"
                graph = (plans.shared(total, compress=compress) if pool is None
                         else plans.pools(total, pool, compress=compress))
                try:
                    plan = emit_binary_bytes(graph, compress=compress)
                except ValueError as error:
                    if pool and total < fits and "infeasible memory plan" in str(error):
                        continue
                    return compared, tiled, f"no plan at {where}, which has room for one: {error}"
                fits = min(fits, total) if pool else fits
                for name, value in _outputs(plan, data, plan_path).items():
                    if value.tobytes() != expected[name].tobytes():
                        return compared, tiled, f"{name} differs from the untiled plan at {where}"
                compared += 1
                tiled += _is_tiled(graph)
        except Exception as error:
            return compared, tiled, f"{type(error).__name__}: {error}"
    return compared, tiled, None


def run_random_graphs(count: int, seed: int) -> None:
    """Check the graphs of `count` seeds from `seed` on, on every CPU."""
    with ProcessPoolExecutor() as pool:
        results = list(zip(range(seed, seed + count), pool.map(_check, range(seed, seed + count), chunksize=4)))
    failures = [f"seed {at}: {failure}" for at, (*_, failure) in results if failure]
    if failures:
        raise AssertionError("random graphs failed, --fuzz 1 --seed N repeats one:\n" + "\n".join(failures))
    compared, tiled = (sum(result[i] for _, result in results) for i in range(2))
    summary = f"{count} graphs, {compared} plans, {tiled} of them tiled"
    # A few graphs may have few plans; many that do check too little.
    if count >= 100 and (compared < 4 * count or 2 * tiled < compared):
        raise AssertionError(f"random graphs compare too few plans: {summary}")
    print(f"PASS random_graphs {summary}")
