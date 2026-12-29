"""ONNX recurrent layers restated as the compiler's own operators."""

import numpy as np

from tigris.graph.ir import AnalyzedGraph, OpNode, TensorInfo
from tigris.loaders.onnx.normalize.common import _fresh_name, _Uses

_FLOAT32 = 1
# Per ONNX layer: its gate count and its default activations.
_GATES = {"GRU": 3, "LSTM": 4}
_ACTIVATIONS = {"GRU": ["Sigmoid", "Tanh"], "LSTM": ["Sigmoid", "Tanh", "Tanh"]}
# ONNX orders the LSTM gates i, o, f, c; Lstm reads them i, f, c, o.
_LSTM_GATES = (0, 2, 3, 1)


def _lower_recurrent(ag: AnalyzedGraph) -> AnalyzedGraph:
    """Restate each ONNX GRU as the compiler's Gru and each LSTM as its Lstm.

    Both read the sequence [steps, batch, features] (layout 0, time major) or
    [batch, steps, features] (layout 1) and constant weights, and start from a
    constant or a computed initial state. ONNX's direction axis is a Reshape on
    each computed state and on each result the model reads. A layer this cannot
    state keeps its ONNX form, and ``recurrent_error`` says why for the operator
    check to report.
    """
    uses = _Uses(ag)
    lowered: list[OpNode] = []
    for op in ag.ops:
        if op.op_type not in _GATES:
            lowered.append(op)
            continue
        _read_dequantized_constants(ag, uses, op)
        reason = _refusal(ag, op)
        if reason:
            op.attrs["recurrent_error"] = reason
            lowered.append(op)
            continue
        lowered.extend((_gru_ops if op.op_type == "GRU" else _lstm_ops)(ag, op, uses))
    ag.ops = lowered
    return ag


def _operand(op: OpNode, position: int) -> str:
    return op.inputs[position] if len(op.inputs) > position else ""


def _read_dequantized_constants(ag: AnalyzedGraph, uses: _Uses, op: OpNode) -> None:
    """Point each operand after the sequence that a DequantizeLinear of
    constants writes at a float32 constant holding its values.

    The layer computes in float32 on the values a quantizer's DequantizeLinear
    gives, as ONNX Runtime does.
    """
    for position, name in enumerate(op.inputs[1:], start=1):
        dq = uses.producer(name) if name else None
        if (dq is None or dq.op_type != "DequantizeLinear" or dq.attrs.get("block_size", 0)
                or not all(n in ag.weight_data for n in dq.inputs if n)):
            continue
        codes = ag.weight_data[dq.inputs[0]]
        scale = ag.weight_data[dq.inputs[1]].astype(np.float32)
        zero = (ag.weight_data[dq.inputs[2]] if len(dq.inputs) > 2 and dq.inputs[2]
                else np.zeros(scale.shape, codes.dtype))
        if scale.size > 1:
            shape = [1] * codes.ndim
            shape[int(dq.attrs.get("axis", 1)) % codes.ndim] = scale.size
            scale, zero = scale.reshape(shape), zero.reshape(shape)
        values = (codes.astype(np.int32) - zero.astype(np.int32)).astype(np.float32) * scale
        op.inputs[position] = _constant(ag, f"{name}_float", values.astype(np.float32))


def _refusal(ag: AnalyzedGraph, op: OpNode) -> str:
    """Why the GRU or LSTM has no Gru or Lstm form, or the empty string."""
    kind, a = op.op_type, op.attrs
    gates = _GATES[kind]
    if ag.opset and ag.opset < 7:
        return f"{kind} before opset 7 is not supported"
    if a.get("direction", "forward") != "forward":
        return f"{kind} runs forward only; reverse and bidirectional are not supported"
    activations = [v.decode() if isinstance(v, bytes) else v for v in a.get("activations", [])]
    if activations and activations != _ACTIVATIONS[kind]:
        names = _ACTIVATIONS[kind]
        return (f"{kind} activations other than {', '.join(names[:-1])} and {names[-1]} "
                "are not supported")
    if "activation_alpha" in a or "activation_beta" in a:
        return f"{kind} activation_alpha and activation_beta are not supported"
    if "clip" in a:
        return (f"{kind} clip is not supported" if kind == "GRU" else
                "LSTM clip is not supported; it bounds the activation inputs, where the "
                "runtime bounds the cell state")
    if int(a.get("layout", 0)) not in (0, 1):
        return f"{kind} layout must be 0 or 1"
    if int(a.get("linear_before_reset", 0)) not in (0, 1):
        return "GRU linear_before_reset must be 0 or 1"
    if int(a.get("input_forget", 0)) != 0:
        return "LSTM input_forget is not supported"
    x = ag.tensors.get(op.inputs[0]) if op.inputs else None
    if x is None or x.is_constant or x.dtype != _FLOAT32 or len(x.shape) != 3:
        return f"{kind} needs a float32 rank-3 sequence"
    weights = [ag.weight_data.get(_operand(op, k)) for k in (1, 2)]
    bias = ag.weight_data.get(_operand(op, 3))
    if (any(w is None or w.dtype != np.float32 for w in weights)
            or (_operand(op, 3) and (bias is None or bias.dtype != np.float32))):
        return f"{kind} weights and biases must be float32 constants"
    time_major = int(a.get("layout", 0)) == 0
    steps, batch = (x.shape[0], x.shape[1]) if time_major else (x.shape[1], x.shape[0])
    features, hidden = x.shape[2], weights[1].shape[-1]
    if (weights[0].shape != (1, gates * hidden, features)
            or weights[1].shape != (1, gates * hidden, hidden)
            or (bias is not None and bias.shape != (1, 2 * gates * hidden))
            or int(a.get("hidden_size", hidden)) != hidden):
        return f"{kind} weight shapes do not agree with its sequence"
    if _operand(op, 4):
        lengths = ag.weight_data.get(_operand(op, 4))
        if lengths is None or lengths.shape != (batch,) or np.any(lengths != steps):
            return f"{kind} sequence_lens must be absent or a constant full length"
    states = [(role, _operand(op, position))
              for position, role in ((5, "initial_h"), (6, "initial_c"))[:gates - 2]]
    if len({name in ag.tensors and name not in ag.weight_data for _, name in states}) > 1:
        return "LSTM initial_h and initial_c must both be computed or both be constant"
    for role, name in states:
        if not name:
            continue
        initial = ag.weight_data.get(name, ag.tensors.get(name))
        if initial is None or int(np.prod(initial.shape)) != batch * hidden:
            return f"{kind} {role} shape does not agree with its sequence"
        if initial.dtype != (np.float32 if name in ag.weight_data else _FLOAT32):
            return f"{kind} {role} must be float32"
    if kind == "LSTM" and _operand(op, 7):
        # A constant all-zero P adds nothing to any gate.
        peepholes = ag.weight_data.get(_operand(op, 7))
        if peepholes is None or np.any(peepholes != 0):
            return "LSTM peepholes are not supported"
    return ""


def _constant(ag: AnalyzedGraph, base: str, value: np.ndarray) -> str:
    name = _fresh_name(ag, base)
    ag.weight_data[name] = value
    ag.tensors[name] = TensorInfo(name=name, shape=tuple(value.shape), dtype=_FLOAT32,
                                  is_constant=True)
    return name


def _activation(ag: AnalyzedGraph, base: str, shape: tuple[int, ...]) -> str:
    name = _fresh_name(ag, base)
    ag.tensors[name] = TensorInfo(name=name, shape=shape, dtype=_FLOAT32)
    return name


def _read_results(ag: AnalyzedGraph, op: OpNode, uses: _Uses) -> list[str]:
    """Per ONNX result, its name when the model reads it, else the empty
    string; the results nothing reads leave the graph."""
    read = [name if name and (uses.reader_count(name) or name in ag.model_outputs) else ""
            for name in op.outputs]
    for name in op.outputs:
        if name and name not in read:
            ag.tensors.pop(name, None)
    return read


def _to_results(op: OpNode, pairs: list[tuple[str, str, str]]) -> list[OpNode]:
    """A Reshape from each (role, own result, ONNX result) the model reads."""
    return [OpNode(name=f"{op.name}_to_{role}", op_type="Reshape", inputs=[own],
                   outputs=[result], step=op.step) for role, own, result in pairs if result]


def _computed_states(ag: AnalyzedGraph, op: OpNode, roles: tuple[str, ...],
                     shape: tuple[int, int]) -> tuple[list[str], list[OpNode]]:
    """The initial states [batch, hidden] the model computes, and the Reshapes
    that take ONNX's direction axis off them; none when they are constant."""
    names = [_operand(op, 5 + k) for k in range(len(roles))]
    if not names[0] or names[0] in ag.weight_data:
        return [], []
    states = [_activation(ag, f"{op.name}_initial_{role}", shape) for role in roles]
    return states, [OpNode(name=f"{op.name}_from_{role}", op_type="Reshape", inputs=[name],
                           outputs=[state], step=op.step)
                    for role, name, state in zip(roles, names, states)]


def _gru_ops(ag: AnalyzedGraph, op: OpNode, uses: _Uses) -> list[OpNode]:
    """The Gru for a GRU _refusal accepts, and the Reshapes to its ONNX results.

    Gru reads the constant weights [3 * hidden, features], recurrent weights
    [3 * hidden, hidden] and biases [6 * hidden] of gates z, r, h, as ONNX
    orders them, then the initial hidden state [batch, hidden], a tensor when the
    model computes it and a constant when it is not zero. It writes the hidden
    sequence when the model reads it, the final hidden state and its working
    memory [batch, 2 * hidden].
    """
    x = ag.tensors[op.inputs[0]]
    time_major = int(op.attrs.get("layout", 0)) == 0
    steps, batch = (x.shape[0], x.shape[1]) if time_major else (x.shape[1], x.shape[0])
    w, r = (ag.weight_data[op.inputs[k]] for k in (1, 2))
    hidden = r.shape[-1]
    bias = (ag.weight_data[op.inputs[3]].reshape(6 * hidden) if _operand(op, 3)
            else np.zeros(6 * hidden, np.float32))
    inputs = [op.inputs[0],
              _constant(ag, f"{op.name}_weights", w.reshape(3 * hidden, -1)),
              _constant(ag, f"{op.name}_recurrent", r.reshape(3 * hidden, hidden)),
              _constant(ag, f"{op.name}_bias", bias)]
    states, reshapes = _computed_states(ag, op, ("hidden",), (batch, hidden))
    inputs += states
    initial = ag.weight_data.get(_operand(op, 5))
    if initial is not None and np.any(initial != 0):
        inputs.append(_constant(ag, f"{op.name}_initial", initial.reshape(batch, hidden)))
    sequence, final = _read_results(ag, op, uses)[:2] + [""] * (2 - min(len(op.outputs), 2))
    outputs = []
    if sequence:
        rows = (steps, batch, hidden) if time_major else (batch, steps, hidden)
        outputs.append(_activation(ag, f"{op.name}_sequence", rows))
    state = _activation(ag, f"{op.name}_state", (batch, hidden))
    outputs += [state, _activation(ag, f"{op.name}_work", (batch, 2 * hidden))]
    gru = OpNode(name=op.name, op_type="Gru", inputs=inputs, outputs=outputs,
                 attrs={"time_major": int(time_major),
                        "linear_before_reset": int(op.attrs.get("linear_before_reset", 0))},
                 step=op.step)
    return [*reshapes, gru, *_to_results(op, [("sequence", outputs[0], sequence), ("state", state, final)])]


def _lstm_ops(ag: AnalyzedGraph, op: OpNode, uses: _Uses) -> list[OpNode]:
    """The Lstm for an LSTM _refusal accepts, and the Reshapes to its ONNX results.

    Lstm reads the constant input weights [hidden, features], recurrent weights
    [hidden, hidden] and biases [hidden] of gates i, f, c, o, each bias the sum
    of ONNX's input and recurrent one, then the initial hidden and cell states
    [batch, hidden], tensors when the model computes them and constants when
    either is not zero. It keeps no state between runs. It writes the hidden
    sequence and the final hidden and cell states.
    """
    x = ag.tensors[op.inputs[0]]
    time_major = int(op.attrs.get("layout", 0)) == 0
    steps, batch = (x.shape[0], x.shape[1]) if time_major else (x.shape[1], x.shape[0])
    w, r = (ag.weight_data[op.inputs[k]][0] for k in (1, 2))
    hidden = r.shape[-1]
    biases = (ag.weight_data[op.inputs[3]].reshape(2, 4 * hidden) if _operand(op, 3)
              else np.zeros((2, 4 * hidden), np.float32))
    bias = biases[0] + biases[1]
    inputs = [op.inputs[0]]
    for role, value in (("weights", w), ("recurrent", r), ("bias", bias)):
        inputs += [_constant(ag, f"{op.name}_{role}_{gate}", value[g * hidden:(g + 1) * hidden])
                   for gate, g in zip("ifco", _LSTM_GATES)]
    states, reshapes = _computed_states(ag, op, ("hidden", "cell"), (batch, hidden))
    inputs += states
    initial = [ag.weight_data.get(_operand(op, k)) for k in (5, 6)]
    if any(v is not None and np.any(v != 0) for v in initial):
        inputs += [_constant(ag, f"{op.name}_initial_{role}",
                             np.zeros((batch, hidden), np.float32) if v is None
                             else v.reshape(batch, hidden))
                   for role, v in zip(("hidden", "cell"), initial)]
    results = _read_results(ag, op, uses) + [""] * (3 - min(len(op.outputs), 3))
    rows = (steps, batch, hidden) if time_major else (batch, steps, hidden)
    outputs = [_activation(ag, f"{op.name}_sequence", rows),
               *(_activation(ag, f"{op.name}_{role}", (batch, hidden)) for role in ("hidden", "cell"))]
    lstm = OpNode(name=op.name, op_type="Lstm", inputs=inputs, outputs=outputs,
                  attrs={"time_major": int(time_major), "cell_clip": 0.0}, step=op.step)
    return [*reshapes, lstm, *_to_results(op, list(zip(("sequence", "hidden", "cell"), outputs, results)))]
