"""Read model and execution-plan metadata without compiling or executing it."""

import math
import re
import struct
from collections import Counter
from pathlib import Path

import onnx
from google.protobuf.message import DecodeError

from tigris.frontends import not_a_model, pt2, tflite
from tigris.frontends.pte_schema import is_pte
from tigris import SCHEMA_VERSION_INTERFACE_DTYPE, SCHEMA_VERSION_TENSOR_LAYOUT
from tigris.emitters.binary import defs
from tigris.emitters.binary.reader import read_binary_plan
from tigris.operator_contract import OP_TYPE_BY_CODE


def _dtype(code: int) -> str:
    try:
        name = onnx.TensorProto.DataType.Name(code).lower()
        return {"float": "float32", "double": "float64"}.get(name, name)
    except ValueError:
        return f"unknown({code})"


def _type(proto) -> dict:
    kind = proto.WhichOneof("value")
    if kind in ("tensor_type", "sparse_tensor_type"):
        tensor = getattr(proto, kind)
        shape = None
        if tensor.HasField("shape"):
            shape = [
                dim.dim_value if dim.HasField("dim_value") else
                dim.dim_param if dim.HasField("dim_param") else None
                for dim in tensor.shape.dim
            ]
        return {"kind": kind, "dtype": _dtype(tensor.elem_type), "shape": shape}
    if kind in ("sequence_type", "optional_type"):
        return {"kind": kind, "element": _type(getattr(proto, kind).elem_type)}
    if kind == "map_type":
        return {"kind": kind, "key": _dtype(proto.map_type.key_type),
                "value": _type(proto.map_type.value_type)}
    return {"kind": kind or "unknown"}


def _tensor(proto) -> dict:
    dtype = _dtype(proto.data_type)
    match = re.match(r"(?:u?int|float|bfloat|complex)(\d+)", dtype)
    bits = int(match[1]) if match else 8 if dtype == "bool" else None
    return {
        "name": proto.name, "dtype": dtype, "shape": list(proto.dims),
        "size_bytes": (math.prod(proto.dims) * bits + 7) // 8 if bits else None,
        "storage": "external" if proto.data_location == onnx.TensorProto.EXTERNAL else "embedded",
        "external_data": {item.key: item.value for item in proto.external_data},
    }


def _sparse_tensor(proto) -> dict:
    return {"name": proto.values.name, "shape": list(proto.dims),
            "values": _tensor(proto.values), "indices": _tensor(proto.indices)}


def _attribute(proto) -> dict:
    kind = onnx.AttributeProto.AttributeType.Name(proto.type)
    result = {"name": proto.name, "type": kind, "reference": proto.ref_attr_name or None}
    fields = {"FLOAT": "f", "INT": "i", "STRING": "s", "TENSOR": "t",
              "GRAPH": "g", "SPARSE_TENSOR": "sparse_tensor", "TYPE_PROTO": "tp",
              "FLOATS": "floats", "INTS": "ints", "STRINGS": "strings",
              "TENSORS": "tensors", "GRAPHS": "graphs",
              "SPARSE_TENSORS": "sparse_tensors", "TYPE_PROTOS": "type_protos"}
    converters = {"TENSOR": _tensor, "GRAPH": _graph, "SPARSE_TENSOR": _sparse_tensor,
                  "TYPE_PROTO": _type, "STRING": lambda value: value.decode("utf-8", "replace")}
    if kind in fields and not proto.ref_attr_name:
        convert = converters.get(kind.rstrip("S"), lambda value: value)
        value = getattr(proto, fields[kind])
        result["value"] = [convert(item) for item in value] if kind.endswith("S") else convert(value)
    return result


def _node(proto) -> dict:
    return {"name": proto.name, "type": proto.op_type, "domain": proto.domain,
            "inputs": list(proto.input), "outputs": list(proto.output),
            "attributes": [_attribute(attr) for attr in proto.attribute]}


def _graph(proto) -> dict:
    def value(info):
        return {"name": info.name, **_type(info.type)}

    return {
        "name": proto.name, "inputs": [value(info) for info in proto.input],
        "outputs": [value(info) for info in proto.output],
        "value_info": [value(info) for info in proto.value_info],
        "initializers": [_tensor(tensor) for tensor in proto.initializer],
        "sparse_initializers": [_sparse_tensor(tensor) for tensor in proto.sparse_initializer],
        "operators": [_node(node) for node in proto.node],
    }


def _plan_attribute(attr: dict) -> dict:
    kind, data = attr["type"], attr["data"]
    name, head, element = defs.OP_ATTR_KINDS.get(kind, (f"unknown({kind})", "", "B"))
    fixed, size = struct.calcsize(f"<{head}"), struct.calcsize(f"<{element}")
    if len(data) < fixed or (len(data) - fixed) % size:
        raise ValueError(f"Invalid {name} attribute size")
    values = list(struct.unpack(f"<{head}{(len(data) - fixed) // size}{element}", data))
    return {"type": name, "values": values}


def _plan(data: bytes) -> dict:
    plan = read_binary_plan(data, decompress_weights=False)

    def reference(index, key, *, optional=False):
        if optional and index == 65535:
            return None
        if index >= len(plan[key]):
            raise ValueError(f"Invalid {key} reference: {index}")
        return index

    for key in ("model_inputs", "model_outputs"):
        for index in plan[key]:
            reference(index, "tensors")
    for tensor in plan["tensors"]:
        tensor["quant_param_idx"] = reference(tensor["quant_param_idx"], "quant_params", optional=True)
        tensor["dtype"] = _dtype(tensor["dtype"])
        tensor["interface_dtype"] = (
            _dtype(tensor["iface_dtype"]) if tensor["iface_dtype"] and
            plan["version"] >= SCHEMA_VERSION_INTERFACE_DTYPE else tensor["dtype"]
        )
        tensor["layout"] = "unspecified"
        if plan["version"] >= SCHEMA_VERSION_TENSOR_LAYOUT:
            tensor["layout"] = (
                "model order" if tensor["flags"] & defs.TENSOR_FLAG_LINEAR else
                {4: "NHWC", 3: "NLC"}.get(tensor["ndim"], "model order")
            )
    for op in plan["ops"]:
        op["type"] = OP_TYPE_BY_CODE.get(op["op_type"], f"unknown({op['op_type']})")
        op["fused_activation"] = {0: "none", 1: "Relu", 2: "Relu6"}.get(
            op["fused_act"], f"unknown({op['fused_act']})")
        for index in op["inputs"] + op["outputs"]:
            reference(index, "tensors")
        for key in ("weight_idx", "bias_idx"):
            op[key] = reference(op[key], "weights", optional=True)
        op["attributes"] = []
    for attr in plan["op_attributes"]:
        index = reference(attr["op_index"], "ops")
        plan["ops"][index]["attributes"].append(_plan_attribute(attr))
    assigned = set()
    for stage_index, stage in enumerate(plan["stages"]):
        for index in stage["ops"]:
            reference(index, "ops")
            if index in assigned:
                raise ValueError(f"Operator {index} belongs to multiple stages")
            assigned.add(index)
        for index in stage["inputs"] + stage["outputs"]:
            reference(index, "tensors")
        stage["tile_plan_idx"] = reference(stage["tile_plan_idx"], "tile_plans", optional=True)
        stage["chain_id"] = reference(stage["chain_id"], "stages", optional=True)
        if stage["chain_id"] is not None and stage["chain_id"] + stage["chain_len"] > len(plan["stages"]):
            raise ValueError("Chain extends beyond stage table")
        if stage["chain_len"]:
            head = stage["chain_id"]
            if head is None or not head <= stage_index < head + stage["chain_len"]:
                raise ValueError("Invalid chain membership")
            if plan["stages"][head]["chain_len"] != stage["chain_len"]:
                raise ValueError("Inconsistent chain length")
    if plan["stages"] and len(assigned) != len(plan["ops"]):
        raise ValueError("Stage table does not cover all operators")
    for block in plan["weight_blocks"]:
        reference(block["stage_idx"], "stages")
        if block["first_weight_idx"] + block["num_weights"] > len(plan["weights"]):
            raise ValueError("Weight block extends beyond weight table")
    for entry in plan["state"]["entries"]:
        reference(entry["input"], "tensors")
        if entry["output"] is not None:
            reference(entry["output"], "tensors")
        # The initial value is reported by its size; the bytes stay in the plan.
        entry["initial"] = len(entry["initial"])
    plan.pop("magic")
    plan.pop("op_attributes")
    return plan


def _finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite(item) for item in value]
    return value


def _model_analysis(report: dict) -> tuple[dict, dict | None]:
    """Weights and multiply-accumulates per operator type, the largest
    activations, and for TFLite how the model is quantized."""
    from tigris.inspection_stats import model_costs, quantization

    graph = report["graph"]
    tensors = {}
    for item in graph.get("activations", []) + graph.get("value_info", []) + graph["inputs"] + graph["outputs"]:
        shape = item.get("shape")
        if isinstance(shape, list) and not all(isinstance(dim, int) for dim in shape):
            shape = None
        tensors[item["name"]] = {"shape": shape, "dtype": item.get("dtype"), "constant": False}
    for item in graph["initializers"]:
        tensors[item["name"]] = {"shape": item["shape"], "dtype": item["dtype"], "constant": True,
                                 "size_bytes": item["size_bytes"]}
    costs = model_costs(graph["operators"], tensors, [item["name"] for item in graph["inputs"]])
    folded = set(costs.pop("constants"))
    quant = None
    if report["format"] == "tflite":
        activations = [item for item in graph["activations"] if item["name"] not in folded]
        quant = quantization(activations, graph["initializers"], graph["operators"],
                             [item["name"] for item in graph["outputs"]], folded)
    return costs, quant


def _plan_requirements(plan: dict) -> dict:
    """What a runtime needs to run the plan: the fast arena, the state it
    keeps between runs, and the build limits the plan asks for. The fast arena
    adds the decompression buffer, sized as the runtime sizes it at the
    memory model's 32-byte alignment."""
    from tigris.analysis.plan_graph import (
        BUILD_LIMIT_DEFAULTS, build_limits_needed, fast_activation_bytes,
        plan_decompression_reserve)

    decompression = plan_decompression_reserve(plan)
    needed = build_limits_needed({**plan, "num_tensors": len(plan["tensors"])})
    return {
        "fast_arena_bytes": fast_activation_bytes(plan) + decompression,
        "decompression_bytes": decompression,
        "state_bytes": plan["state"]["bytes"],
        "build_limits": [{"name": name, "needed": value, "default": default}
                         for (name, default), value in zip(BUILD_LIMIT_DEFAULTS.items(), needed)],
    }


def _program(data: bytes) -> dict:
    """An ExecuTorch program's method forward (or its first method): its
    instructions, the CMSIS-NN classes it was lowered for, its interface and
    the RAM it records for Cortex-M."""
    from tigris.frontends import pte, pte_cortex_m as cm, pte_method as pm
    from tigris.frontends.pte_host import MethodTensor
    from tigris.frontends.pte_schema import SCALAR_TYPES

    try:
        program = pte.read(data, layout=False)
    except ValueError as exc:
        raise ValueError(f"Invalid ExecuTorch program: {exc}") from exc
    plans = program.execution_plan or []
    plan = next((p for p in plans if p.name == "forward"), plans[0] if plans else None)
    if plan is None:
        raise ValueError("Invalid ExecuTorch program: it holds no method")
    for role, indices in (("input", plan.inputs), ("output", plan.outputs)):
        for index in indices or ():
            if not 0 <= index < len(plan.values or []):
                raise ValueError(f"Invalid ExecuTorch program: the method {role} is value "
                                 f"{index}, which does not exist")

    def interface(index):
        value = plan.values[index]
        if not isinstance(value, pte.Tensor):
            return {"kind": type(value).__name__.lower()}
        sizes = tuple(value.sizes or ())
        spec = MethodTensor(value.scalar_type, sizes, tuple(value.dim_order or range(len(sizes))))
        known = SCALAR_TYPES.get(value.scalar_type)
        dtype = spec.dtype or (known[0].lower() if known else f"scalar type {value.scalar_type}")
        return {"kind": "tensor", "dtype": dtype, "shape": list(sizes),
                "dim_order": list(spec.dim_order)}

    try:
        classes = list(cm.infer_class(plan))
    except ValueError:
        classes = None
    try:
        method = pm.method_allocator_bytes(plan)
    except ValueError:
        method = None
    operators = []
    for chain in plan.chains or ():
        for instruction in chain.instructions or ():
            if isinstance(instruction, pte.KernelCall):
                if not 0 <= instruction.op_index < len(plan.operators or []):
                    raise ValueError(f"Invalid ExecuTorch program: a kernel call names operator "
                                     f"{instruction.op_index}, which does not exist")
                domain, _, name = (plan.operators[instruction.op_index].name or "").rpartition("::")
                operators.append({"type": name, "domain": domain})
    return {
        "method": plan.name,
        "instructions": sum(len(chain.instructions or ()) for chain in plan.chains or ()),
        "cmsis_nn_classes": classes,
        "inputs": [interface(i) for i in plan.inputs or ()],
        "outputs": [interface(i) for i in plan.outputs or ()],
        "memory": {"planned_buffer_bytes": sum(plan.non_const_buffer_sizes or ()),
                   "method_allocator_bytes": method},
        "operators": operators,
    }


def inspect_file(path: str | Path) -> dict:
    """Return JSON-safe metadata; never load external ONNX tensor data."""
    data = Path(path).read_bytes()
    report = {"inspection_version": 2, "file_size_bytes": len(data)}
    if data.startswith(defs.MAGIC):
        try:
            plan = _plan(data)
        except (ValueError, KeyError, IndexError, struct.error) as exc:
            raise ValueError(f"Invalid TiGrIS plan: {exc}") from exc
        report.update(format="tgrs", name=plan["model_name"], plan=plan)
        operators = plan["ops"]
    elif is_pte(data):
        report.update(format="pte", program=_program(data))
        operators = report["program"]["operators"]
    elif tflite.is_tflite(data):
        try:
            model = tflite.describe(data)
        except (ValueError, IndexError) as exc:
            raise ValueError(f"Invalid TFLite model: {exc}") from exc
        report.update(format="tflite", **model)
        operators = model["graph"]["operators"]
    else:
        if pt2.is_pt2(path):
            model, source = pt2.to_onnx(path), "pt2"
        else:
            try:
                model, source = onnx.load_model_from_string(data), "onnx"
            except DecodeError as exc:
                raise ValueError(not_a_model(path)) from exc
        if not model.HasField("graph") or model.ir_version <= 0:
            raise ValueError(not_a_model(path))
        graph = _graph(model.graph)
        report.update(
            format=source, name=graph["name"], ir_version=model.ir_version,
            producer=model.producer_name, producer_version=model.producer_version,
            model_version=model.model_version,
            opsets=[{"domain": item.domain, "version": item.version} for item in model.opset_import],
            metadata={item.key: item.value for item in model.metadata_props}, graph=graph,
            functions=[{"name": fn.name, "domain": fn.domain, "inputs": list(fn.input),
                        "outputs": list(fn.output), "operators": [_node(node) for node in fn.node]}
                       for fn in model.functions],
        )
        operators = graph["operators"]
    if report["format"] == "tgrs":
        from tigris.analysis.plan_graph import slow_arena_required

        # Derived from the plan as read, before _plan restates its records.
        slow = slow_arena_required(read_binary_plan(data, decompress_weights=False))
        report["requirements"] = {**_plan_requirements(report["plan"]), "slow_arena_bytes": slow}
    elif report["format"] != "pte":
        report["costs"], report["quantization"] = _model_analysis(report)
    report["operator_counts"] = dict(sorted(Counter(
        f"{op['domain']}::{op['type']}" if op.get("domain") else op["type"]
        for op in operators
    ).items()))
    return _finite(report)
