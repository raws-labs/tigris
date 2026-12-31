"""C code generator: emits a deployment harness from a .tgrs plan.

Backend selection implies the target platform:
- reference  -> POSIX (float reference or s8_ref, selected by plan dtype)
- esp-nn     -> ESP-IDF (ESP-NN int8 with s8_ref fallback; float reference)
- cmsis-nn   -> Cortex-M (CMSIS-NN int8 with s8_ref fallback; float reference)
"""

from __future__ import annotations

import re

from tigris.capabilities import (
    CODEGEN_BACKENDS,
    DTypeMode,
    describe_codegen_route,
    effective_operators,
    resolve_kernel_backend,
)
from tigris.dtypes import check_dtype_signatures
from tigris.emitters.binary.defs import (
    NO_QUANT_PARAM, NO_WEIGHT, OP_ATTR_CONSTANT_OPERAND, OP_C_NAMES,
    OP_TYPE_MAP, TENSOR_FLAG_CONSTANT, TENSOR_FLAG_STATE,
)
from tigris.analysis.memory import TENSOR_ALIGN, align_up
from tigris.analysis.plan_graph import (
    BUILD_LIMIT_DEFAULTS, build_limits_needed, executor_workspace_limits,
    fast_activation_bytes, plan_decompression_reserve, slow_arena_required,
)
from tigris.operator_contract import OP_TYPE_BY_CODE


BACKENDS = CODEGEN_BACKENDS
_CMSIS_TENSOR_ALIGN = 16

# Dispatcher symbol and kernel header of each resolved kernel backend.
_KERNEL_DISPATCH = {
    "reference": ("tigris_dispatch_kernel", "tigris_kernels.h"),
    "s8_ref": ("tigris_dispatch_kernel_s8", "tigris_kernels_s8.h"),
    "esp-nn": ("tigris_dispatch_kernel_esp_nn", "tigris_kernels_esp_nn.h"),
    "cmsis-nn": ("tigris_dispatch_kernel_cmsis_nn", "tigris_kernels_cmsis_nn.h"),
}


# Headers with TIGRIS_RUNTIME_VERSION_MAJOR declare tigris_input_alloc(), which generated code calls.
_RUNTIME_CHECK = (
    "#ifndef TIGRIS_RUNTIME_VERSION_MAJOR\n"
    '#error "these runtime headers predate tigris_input_alloc(), which this generated code '
    'calls; build with the runtime of the same TiGrIS release as the compiler"\n'
    "#endif\n"
)
_STREAM_CHECK = (
    "#ifndef TIGRIS_FLAG_STREAM_INPUT\n"
    '#error "these runtime headers predate tigris_input_stream(), which this generated code '
    'calls; build with the runtime of the same TiGrIS release as the compiler"\n'
    "#endif\n"
)
_SLOW_SCRATCH_CHECK = (
    "#ifndef TIGRIS_SLOW_UNIT\n"
    '#error "these runtime headers predate tigris_cmsis_nn_prepare_with_slow(), which this '
    'generated code calls; build with the runtime of the same TiGrIS release as the compiler"\n'
    "#endif\n"
)
_APP_RUNTIME_INCLUDES = (
    '#include "tigris.h"\n'
    '#include "tigris_iface.h"\n'
    '#include "tigris_loader.h"\n'
    '#include "tigris_mem.h"\n'
    '#include "tigris_executor.h"\n'
    + _RUNTIME_CHECK
)


def _executor_workspace_declaration(plan: dict) -> str:
    args = ", ".join(f"{value}u" for value in executor_workspace_limits(plan))
    return f"""\
#define TIGRIS_GENERATED_EXECUTOR_WORKSPACE_BYTES \\
    TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS( \\
        {args})
static uint8_t executor_workspace[TIGRIS_GENERATED_EXECUTOR_WORKSPACE_BYTES];
"""


def _build_limit_assertions(plan: dict) -> str:
    """Require the build to allow what this plan needs.

    The workspace above is sized from the plan, but the loader refuses a plan
    that asks more than the build it runs in was compiled to carry, and those
    limits are compiled into the runtime rather than this file.
    Defining them here would change only this translation unit and leave the
    loader refusing at run time, so this says what the build must set and
    fails while there is still a compiler to say it to.
    """
    lines = [
        f'#if {name} < {value}u\n'
        f'#error "this plan needs {name} >= {value}; rebuild the runtime with '
        f'-D{name}={value}"\n'
        "#endif"
        for name, value in zip(BUILD_LIMIT_DEFAULTS, build_limits_needed(plan))
        if value > 0
    ]
    return "\n".join(lines) + "\n" if lines else ""


def _plan_dtype(plan: dict) -> DTypeMode:
    """Resolve the graph-wide runtime dtype from serialized tensors."""
    constants = {a["op_index"]: a["data"][0] for a in plan.get("op_attributes", [])
                 if a["type"] == OP_ATTR_CONSTANT_OPERAND and a["data"]}
    operators = []
    for index, op in enumerate(plan.get("ops", [])):
        inputs = list(op["inputs"])
        if index in constants:
            inputs.insert(constants[index], None)
        elif OP_TYPE_BY_CODE.get(op["op_type"]) == "DynamicUpdateSlice" and op["weight_idx"] != NO_WEIGHT:
            inputs.insert(1, None)
        operators.append((OP_TYPE_BY_CODE.get(op["op_type"], ""), inputs, op["outputs"]))
    by_dtype, issues = check_dtype_signatures(
        [(index, tensor["dtype"], bool(tensor.get("flags", 0) & TENSOR_FLAG_CONSTANT),
          tensor.get("quant_param_idx", NO_QUANT_PARAM) != NO_QUANT_PARAM)
         for index, tensor in enumerate(plan.get("tensors", []))],
        operators,
        plan.get("model_inputs", []), plan.get("model_outputs", []),
        [index for index, tensor in enumerate(plan.get("tensors", []))
         if tensor.get("flags", 0) & TENSOR_FLAG_STATE])
    if issues:
        raise ValueError("Plan dtype signature mismatch: " + "; ".join(issues))
    tensor_dtypes = set(by_dtype)
    num_quant_params = plan.get("num_quant_params", 0)

    if tensor_dtypes <= {1} and num_quant_params == 0:
        return "float32"
    if tensor_dtypes == {3} and num_quant_params > 0:
        return "int8"

    labels = {1: "float32", 3: "int8"}
    found = ", ".join(
        labels.get(dtype, f"ONNX dtype {dtype}") for dtype in sorted(tensor_dtypes)
    ) or "none"
    raise ValueError(
        "Plan cannot select one graph-wide runtime dispatcher: activation "
        f"dtypes are {found}, quantization parameter count is {num_quant_params}"
    )


def generate_c(
    plan: dict,
    backend: str,
    output_format: str = "app",
    core_header: str = "tigris_codegen_core.h",
    core_name: str = "tigris_codegen",
) -> str:
    """Generate C deployment code for a plan, as ``read_binary_plan`` returns
    it, and a backend.

    ``app`` is the self-contained example program.  ``core`` is deliberately
    platform-neutral: an application owns flash placement, arena placement,
    input contents, and its entry point, while the generated source owns plan
    loading, backend preparation, and dispatch.  That lets the same backend
    output be embedded in bare-metal, RTOS, and benchmark applications without
    a target-specific codegen mode.
    """
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend: {backend!r}. Choose from: {', '.join(BACKENDS)}")
    if output_format not in {"app", "core"}:
        raise ValueError("Unknown output format: choose from: app, core")
    if output_format == "core":
        _validate_core_name(core_name)

    if not plan["stages"]:
        raise ValueError("Plan has no executable stages; compile it with a memory budget")
    dtype = _plan_dtype(plan)
    kernel_backend = resolve_kernel_backend(backend, dtype)
    supported = effective_operators(kernel_backend)

    unsupported = []
    for op in plan["ops"]:
        opcode = op["op_type"]
        op_type = OP_TYPE_BY_CODE.get(opcode)
        float_op = any(plan["tensors"][i]["dtype"] == 1 for i in op["outputs"])
        op_supported = (effective_operators("reference")
                        if float_op and opcode not in _TYPED_OPERATORS else supported)
        if op_type is None or op_type not in op_supported:
            label = op_type if op_type is not None else f"opcode {opcode}"
            unsupported.append(f"{op['name']} ({label})" if op["name"] else label)

    if unsupported:
        route = describe_codegen_route(backend, dtype)
        raise ValueError(
            f"Backend {backend!r} cannot execute this {dtype} plan. "
            f"Kernel route: {route}. Unsupported operators: "
            + ", ".join(unsupported)
        )

    header_comment = _header_comment(plan, backend, dtype)

    if output_format == "core":
        return header_comment + _generate_core(
            plan, kernel_backend, core_header, core_name
        )
    if backend == "esp-nn":
        app = _generate_esp(plan, kernel_backend)
    elif backend == "cmsis-nn":
        app = _generate_cmsis(plan, kernel_backend)
    else:
        app = _generate_posix(plan, kernel_backend)
    return header_comment + app


def _app_input_rows(plan: dict) -> str:
    """The function that supplies the rows of a streamed model input, for an
    example application; nothing for a plan that takes its inputs whole."""
    if not plan["stream_input"]:
        return ""
    tensor = plan["tensors"][plan["model_inputs"][0]]
    return f"""
{_STREAM_CHECK}
/* Called during the run for the next rows of the model input, in the plan's
 * dtype and layout. Replace the zeros with rows from the camera, decoder or file. */
static int input_rows(void *ctx, int32_t first_row, int32_t rows, void *dst)
{{
    (void)ctx;
    (void)first_row;
    memset(dst, 0, (size_t)rows * {tensor["size_bytes"] // tensor["shape"][1]}u);
    return 0;
}}
"""


def _app_inputs(plan: dict, step: int, on_error: str) -> str:
    """The statements of main that hand over the model inputs; ``on_error`` is
    the platform's block for a failed allocation."""
    if plan["stream_input"]:
        return f"""\
    /* {step}. Name the source of the model input's rows */
    tigris_input_stream(&mem, input_rows, NULL);
"""
    return f"""\
    /* {step}. Allocate and zero-fill model inputs */
    for (uint8_t i = 0; i < plan.header->num_model_inputs; i++) {{
        uint16_t tidx = plan.model_inputs[i];
        tigris_error_t ierr = tigris_input_alloc(&plan, &mem, tidx);
        if (ierr != TIGRIS_OK) {{
{on_error}
        }}
        memset(mem.tensor_ptrs[tidx], 0, plan.tensors[tidx].size_bytes);
    }}
"""


def _app_run(plan: dict, dispatch: str) -> str:
    """The one inference of an example application, written at the indent of
    main's body. A plan that keeps variables gets a static state buffer,
    prepared with the initial values before the run that uses it."""
    size = plan["state"]["bytes"]
    if not size:
        return (
            "tigris_exec_error_t eerr = tigris_run_with_workspace_buffer(\n"
            f"        &plan, &mem, {dispatch}, NULL, &stats,\n"
            "        executor_workspace, sizeof(executor_workspace));")
    return (
        f"static uint8_t generated_state[{size}];\n"
        "    tigris_exec_error_t eerr = tigris_state_init(\n"
        "        &plan, generated_state, sizeof(generated_state));\n"
        "    if (eerr == TIGRIS_EXEC_OK)\n"
        "        eerr = tigris_run_with_state(\n"
        f"            &plan, &mem, {dispatch}, NULL, &stats,\n"
        "            executor_workspace, sizeof(executor_workspace),\n"
        "            generated_state, sizeof(generated_state));")


def _hosted_arena_sizing(plan: dict, on_invalid: str) -> tuple[int, str]:
    """Slow-arena size and the arena sizing statements of the POSIX and ESP
    applications; ``on_invalid`` is the platform's block for an invalid fast
    size, at the indent of an if body in main."""
    budget = plan["budget"] or 65536
    slow_size = slow_arena_required(plan)
    if slow_size > 0xFFFFFFFF:
        raise ValueError("Slow arena exceeds the uint32 runtime size limit")
    return slow_size, f"""\
    uint32_t fast_size = tigris_fast_arena_required(&plan);
    if (fast_size == 0) fast_size = {budget};
    if (fast_size == UINT32_MAX) {{
{on_invalid}
    }}

    uint32_t slow_size = {slow_size}u;
"""


def _validate_core_name(core_name: str) -> None:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", core_name):
        raise ValueError(
            "Core name must be an ASCII C identifier "
            "([A-Za-z_][A-Za-z0-9_]*)"
        )


# Operators the runtime runs as int32 arithmetic when their first input is int32.
_INT32_OPERATORS = frozenset(OP_TYPE_MAP[name] for name in (
    "Add", "Sub", "Mul", "Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual", "Cast"))
# Operators with typed dispatch of their own rather than a float32 kernel.
_TYPED_OPERATORS = frozenset(OP_TYPE_MAP[name] for name in (
    "Quantize", "Dequantize", "If", "While", "DetectionPostProcess"))
_CONTROL_FLOW = frozenset((OP_TYPE_MAP["If"], OP_TYPE_MAP["While"]))


def kernel_macros(plan: dict) -> list[str]:
    """The runtime kernel macros a plan needs, routed as the runtime routes it:
    int32 arithmetic, float32 kernels in a float32 plan and for float32
    operands of an int8 plan, int8 kernels otherwise. Control flow runs in the
    executor and needs none."""
    tensors = plan["tensors"]
    int8_plan = any(t["dtype"] == 3 and not t.get("flags", 0) & TENSOR_FLAG_CONSTANT
                    for t in tensors)
    macros = set()
    for op in plan["ops"]:
        code = op["op_type"]
        if code in _CONTROL_FLOW:
            continue
        inputs = op["inputs"]
        if code in _INT32_OPERATORS and inputs and tensors[inputs[0]]["dtype"] == 6:
            macros.add("TIGRIS_KERNEL_I32")
        elif not int8_plan or (code not in _TYPED_OPERATORS
                               and any(tensors[i]["dtype"] == 1 for i in inputs)):
            macros.add(f"TIGRIS_KERNEL_F32_{OP_C_NAMES[code]}")
        else:
            macros.add(f"TIGRIS_KERNEL_S8_{OP_C_NAMES[code]}")
    return sorted(macros)


def generate_kernel_config(plan: dict, guard: str = "TIGRIS_PLAN_KERNELS_H") -> str:
    """A header that makes the runtime link only the kernels this plan uses."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", guard):
        raise ValueError("Header guard must be an ASCII C identifier")
    lines = "".join(f"#define {macro} 1\n" for macro in kernel_macros(plan))
    return f"""\
/* Operator kernels this plan uses. Build the TiGrIS runtime with
 * TIGRIS_OP_CONFIG set to this file (the CMake cache variable of that name, or
 * -DTIGRIS_OP_CONFIG='"path"') so it links only these; a plan that needs any
 * other kernel then fails to load. */
#ifndef {guard}
#define {guard}

#define TIGRIS_KERNEL_DEFAULT 0
{lines}
#endif
"""


def _core_input_source(plan: dict, core_name: str) -> str:
    """The parameter through which core init and reset take the model inputs."""
    return ("tigris_input_rows_fn input_rows" if plan["stream_input"]
            else f"{core_name}_input_init_fn init_input")


def generate_core_header(plan: dict, core_name: str = "tigris_codegen") -> str:
    """Return the model-specific public header for ``codegen --format core``."""
    _validate_core_name(core_name)
    macro_prefix = core_name.upper()
    guard = f"{macro_prefix}_CORE_H"
    weight_reserve = plan_decompression_reserve(plan)
    fast_arena_required = fast_activation_bytes(plan) + weight_reserve
    slow_arena_bytes = slow_arena_required(plan)
    workspace_limits = executor_workspace_limits(plan)
    workspace_limits_args = ", ".join(f"{value}u" for value in workspace_limits)
    if fast_arena_required > 0xFFFFFFFF:
        raise ValueError("Core fast-arena requirement exceeds uint32")
    if slow_arena_bytes > 0xFFFFFFFF:
        raise ValueError("Core slow-arena requirement exceeds uint32")
    source = _core_input_source(plan, core_name)
    input_type, placement = f"{_STREAM_CHECK}\n", (
        "name the source\n * of the model input's rows, which every run calls; see tigris_input_stream().\n"
        " * Call once before using reset/run.")
    if not plan["stream_input"]:
        input_type = (
            f"typedef void (*{core_name}_input_init_fn)(\n"
            "    void *data, uint32_t size_bytes, uint16_t tensor_index, void *user_ctx);\n\n")
        placement = (
            "place inputs with\n * tigris_input_alloc(). Call once before using reset/run. ``init_input`` may\n"
            " * be NULL.")
    return f"""\
/* Auto-generated-code API.  This header is target-neutral. */
#ifndef {guard}
#define {guard}

#include <stdint.h>

#include "tigris.h"
#include "tigris_executor.h"
#include "tigris_iface.h"
#include "tigris_loader.h"
#include "tigris_mem.h"

/* Model-specific compile-time requirements for static embedding. The plan
 * cost model uses 32-byte allocations, conservatively covering supported
 * runtimes whose TIGRIS_TENSOR_ALIGN is at most this value. Backend-specific
 * scratch/workspace is prepared separately and is not included here. CMSIS-NN
 * takes scratch from slow memory a stage leaves free, unless the generated source
 * is built with {macro_prefix}_EXTERNAL_SLOW_ARENA defined. */
#define {macro_prefix}_TENSOR_CAPACITY {plan['num_tensors']}u
#define {macro_prefix}_PLAN_TENSOR_ALIGNMENT_BYTES {TENSOR_ALIGN}u
#if TIGRIS_TENSOR_ALIGN > {macro_prefix}_PLAN_TENSOR_ALIGNMENT_BYTES
#error "TIGRIS_TENSOR_ALIGN is above the {TENSOR_ALIGN}-byte alignment the arena sizes in this header assume; build with -DTIGRIS_TENSOR_ALIGN={TENSOR_ALIGN} or lower"
#endif
#define {macro_prefix}_PLAN_BUDGET_BYTES {plan['budget']}u
#define {macro_prefix}_WEIGHT_DECOMPRESSION_RESERVE_BYTES {weight_reserve}u
#define {macro_prefix}_CORE_FAST_ARENA_BYTES {fast_arena_required}u
/* Slow memory the plan needs; for 0 pass a NULL slow arena of size 0. */
#define {macro_prefix}_CORE_SLOW_ARENA_BYTES {slow_arena_bytes}u
#define {macro_prefix}_EXECUTOR_WORKSPACE_BYTES \\
    TIGRIS_EXECUTOR_WORKSPACE_BYTES_FOR_LIMITS({workspace_limits_args})
/* Variables the model keeps across runs; 0 when it keeps none. A plan with
 * state runs through {core_name}_run_with_state on a buffer of this size,
 * prepared once with tigris_state_init(), which also resets it. */
#define {macro_prefix}_STATE_BYTES {plan['state']['bytes']}u

{input_type}/* Load and validate the serialized plan supplied by the embedding app. */
tigris_error_t {core_name}_load_plan(
    const uint8_t *plan_data, uint32_t plan_len, tigris_plan_t *out_plan);

/* Set up runtime memory, prepare the selected backend, and {placement} Returns TIGRIS_ERR_TENSOR_SLOTS when tensor_capacity is below the
 * plan's tensor count, and TIGRIS_ERR_MEM when an arena is too small. */
tigris_error_t {core_name}_init(
    const tigris_plan_t *plan, tigris_mem_t *mem,
    void **tensor_ptrs, uint16_t tensor_capacity,
    void *fast_arena, uint32_t fast_arena_size,
    void *slow_arena, uint32_t slow_arena_size,
    {source}, void *user_ctx);

/* Reset activations and inputs for another inference. The backend reservation
 * created by init is retained, so CMSIS-NN scratch cannot alias activations.
 * Read the outputs first: reset drops every tensor, and a plan that reads
 * its inputs in place leaves its outputs in the fast arena, where the next
 * inputs go. */
tigris_error_t {core_name}_reset(
    const tigris_plan_t *plan, tigris_mem_t *mem,
    {source}, void *user_ctx);

/* The backend dispatcher is generated from --backend. */
tigris_kernel_fn {core_name}_dispatch(void);

/* Run using the generated dispatcher and caller-owned executor workspace. */
tigris_exec_error_t {core_name}_run(
    const tigris_plan_t *plan, tigris_mem_t *mem, tigris_exec_stats_t *stats,
    tigris_executor_workspace_t *workspace);

/* Plan-sized alternative: no generic executor limits are reserved. */
tigris_exec_error_t {core_name}_run_with_workspace_buffer(
    const tigris_plan_t *plan, tigris_mem_t *mem, tigris_exec_stats_t *stats,
    void *workspace, size_t workspace_size);

/* Plan-sized run that reads and updates the state buffer; required for a
 * plan with state, valid for any plan. */
tigris_exec_error_t {core_name}_run_with_state(
    const tigris_plan_t *plan, tigris_mem_t *mem, tigris_exec_stats_t *stats,
    void *workspace, size_t workspace_size, void *state, size_t state_size);

#endif
"""


def _generate_core(
    plan: dict, kernel_backend: str, core_header: str, core_name: str,
) -> str:
    """Generate embeddable backend glue with no platform or entry-point policy."""
    dispatch, kernel_header = _KERNEL_DISPATCH[kernel_backend]
    source = _core_input_source(plan, core_name)
    place_inputs = """\
    for (uint8_t i = 0; i < plan->header->num_model_inputs; i++) {
        uint16_t tidx = plan->model_inputs[i];
        tigris_error_t err = tigris_input_alloc(plan, mem, tidx);
        if (err != TIGRIS_OK)
            return err;
        if (init_input)
            init_input(mem->tensor_ptrs[tidx], plan->tensors[tidx].size_bytes, tidx, user_ctx);
    }
"""
    if plan["stream_input"]:
        place_inputs = "    (void)plan;\n    tigris_input_stream(mem, input_rows, user_ctx);\n"
    teardown = prepare = prepare_function = read_borrow = restore_borrow = ""
    if kernel_backend == "cmsis-nn":
        external = f"{core_name.upper()}_EXTERNAL_SLOW_ARENA"
        prepare_function = f"""\

{_SLOW_SCRATCH_CHECK}
/* Reserve what the kernels need beside the activations. Both arenas are taken to share one
 * RAM, so a kernel may take its scratch from slow memory its stage leaves free. Define
 * {external} for a slow arena in external memory,
 * where such scratch would slow the kernels down. */
static tigris_error_t {core_name}_prepare(const tigris_plan_t *plan, tigris_mem_t *mem)
{{
    /* The adapter serves one memory manager, so a plan without scratch leaves it alone. */
    if (tigris_cmsis_nn_scratch_required(plan) == 0u)
        return TIGRIS_OK;
#ifdef {external}
    int err = tigris_cmsis_nn_prepare(plan, mem);
#else
    int err = tigris_cmsis_nn_prepare_with_slow(plan, mem);
#endif
    return err ? TIGRIS_ERR_MEM : TIGRIS_OK;
}}
"""
        read_borrow = "    tigris_borrow_fn borrow = mem->borrow;\n"
        restore_borrow = "    mem->borrow = borrow;  /* set by init, cleared by tigris_mem_init() */\n"
        teardown = """\
    /* CMSIS-NN reserves scratch from the previous fast arena.  Release that
     * reservation before reinitializing the arena so repeated reset() calls
     * cannot make scratch alias live activations.  The first reset has no
     * reservation; deinit intentionally returns -1 and is harmless. */
    (void)tigris_cmsis_nn_deinit(mem);
"""
        prepare = f"""\
#ifdef {external}
    uint32_t cmsis_fast_required = tigris_cmsis_nn_fast_arena_required(plan);
#else
    uint32_t cmsis_fast_required =
        tigris_cmsis_nn_fast_arena_required_with_slow(plan, mem->slow_size);
#endif
    if (cmsis_fast_required == UINT32_MAX ||
        fast_arena_size < cmsis_fast_required)
        return TIGRIS_ERR_MEM;
    if ({core_name}_prepare(plan, mem) != TIGRIS_OK)
        return TIGRIS_ERR_MEM;
"""
    elif kernel_backend == "esp-nn":
        prepare = """\
    if (tigris_esp_nn_prepare(plan, mem) != 0)
        return TIGRIS_ERR_MEM;
"""

    return f'''\
#include <string.h>

#include "{core_header}"
{_RUNTIME_CHECK}#include "{kernel_header}"

static tigris_error_t {core_name}_allocate_inputs(
    const tigris_plan_t *plan, tigris_mem_t *mem,
    {source}, void *user_ctx)
{{
{place_inputs}    return TIGRIS_OK;
}}

/* tigris_mem_init() fails only on a NULL argument or an arena too small to align. */
static tigris_error_t {core_name}_mem_error(tigris_mem_error_t err)
{{
    return err == TIGRIS_MEM_ERR_OOM ? TIGRIS_ERR_MEM : TIGRIS_ERR_NULL;
}}
{prepare_function}
tigris_error_t {core_name}_load_plan(
    const uint8_t *plan_data, uint32_t plan_len, tigris_plan_t *out_plan)
{{
    return tigris_plan_load(plan_data, plan_len, out_plan);
}}

tigris_error_t {core_name}_init(
    const tigris_plan_t *plan, tigris_mem_t *mem,
    void **tensor_ptrs, uint16_t tensor_capacity,
    void *fast_arena, uint32_t fast_arena_size,
    void *slow_arena, uint32_t slow_arena_size,
    {source}, void *user_ctx)
{{
    if (plan->header->num_tensors > tensor_capacity)
        return TIGRIS_ERR_TENSOR_SLOTS;

{teardown}
    memset(tensor_ptrs, 0, (size_t)tensor_capacity * sizeof(*tensor_ptrs));
    tigris_mem_error_t err = tigris_mem_init(
        mem, tensor_ptrs, plan->header->num_tensors,
        fast_arena, fast_arena_size, slow_arena, slow_arena_size);
    if (err != TIGRIS_MEM_OK)
        return {core_name}_mem_error(err);
{prepare}
    return {core_name}_allocate_inputs(plan, mem, {source.split()[-1]}, user_ctx);
}}

tigris_error_t {core_name}_reset(
    const tigris_plan_t *plan, tigris_mem_t *mem,
    {source}, void *user_ctx)
{{
    if (!plan || !plan->header || !mem || !mem->tensor_ptrs ||
        !mem->fast_base || (!mem->slow_base && mem->slow_size))
        return TIGRIS_ERR_NULL;

    /* Preserve the backend's reservation. CMSIS-NN reduces fast_size in init;
     * reinitializing with that reduced size keeps scratch disjoint from fresh
     * activation allocations on every inference. */
{read_borrow}    tigris_mem_error_t err = tigris_mem_init(
        mem, mem->tensor_ptrs, plan->header->num_tensors,
        mem->fast_base, mem->fast_size, mem->slow_base, mem->slow_size);
    if (err != TIGRIS_MEM_OK)
        return {core_name}_mem_error(err);
{restore_borrow}    return {core_name}_allocate_inputs(plan, mem, {source.split()[-1]}, user_ctx);
}}

tigris_kernel_fn {core_name}_dispatch(void)
{{
    return {dispatch};
}}

tigris_exec_error_t {core_name}_run(
    const tigris_plan_t *plan, tigris_mem_t *mem, tigris_exec_stats_t *stats,
    tigris_executor_workspace_t *workspace)
{{
    return tigris_run_with_workspace(
        plan, mem, {dispatch}, NULL, stats, workspace);
}}

tigris_exec_error_t {core_name}_run_with_workspace_buffer(
    const tigris_plan_t *plan, tigris_mem_t *mem, tigris_exec_stats_t *stats,
    void *workspace, size_t workspace_size)
{{
    return tigris_run_with_workspace_buffer(
        plan, mem, {dispatch}, NULL, stats, workspace, workspace_size);
}}

tigris_exec_error_t {core_name}_run_with_state(
    const tigris_plan_t *plan, tigris_mem_t *mem, tigris_exec_stats_t *stats,
    void *workspace, size_t workspace_size, void *state, size_t state_size)
{{
    return tigris_run_with_state(
        plan, mem, {dispatch}, NULL, stats, workspace, workspace_size,
        state, state_size);
}}
'''


def _header_comment(
    plan: dict, backend: str, dtype: DTypeMode
) -> str:
    route = describe_codegen_route(backend, dtype)
    return f"""\
/*
 * Auto-generated by: tigris codegen --backend {backend}
 *
 * Model:   {plan['model_name']}
 * Ops:     {plan['num_ops']}
 * Stages:  {plan['num_stages']}
 * Weights: {plan['num_weights']}
 * Budget:  {plan['budget']} bytes
 * Dtype:   {dtype}
 * Kernels: {route}
 */

"""


def _generate_posix(plan: dict, kernel_backend: str) -> str:
    dispatch, kernel_header = _KERNEL_DISPATCH[kernel_backend]
    slow_size, arena_sizing = _hosted_arena_sizing(plan, """\
        fprintf(stderr, "Invalid core fast-arena requirement\\n");
        free(plan_buf);
        return 1;""")
    workspace_declaration = (
        _build_limit_assertions(plan) + _executor_workspace_declaration(plan) + _app_input_rows(plan)
    )
    slow_buffer = "allocate_aligned(slow_size)" if slow_size else "NULL"
    slow_missing = " || !slow_buf" if slow_size else ""

    inputs = _app_inputs(plan, 4, """\
            fprintf(stderr, "Input allocation failed for tensor %u: %s\\n",
                    tidx, tigris_error_str(ierr));
            free(tensor_ptrs); free(slow_buf); free(fast_buf); free(plan_buf);
            return 1;""")
    return f"""\
#define _POSIX_C_SOURCE 200112L

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

{_APP_RUNTIME_INCLUDES}#include "{kernel_header}"

{workspace_declaration}

static void *allocate_aligned(uint32_t size)
{{
    void *ptr = NULL;
    size_t alignment = TIGRIS_TENSOR_ALIGN;
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    if (size == 0 || posix_memalign(&ptr, alignment, size) != 0)
        return NULL;
    return ptr;
}}

static uint8_t *load_file(const char *path, uint32_t *out_len)
{{
    FILE *f = fopen(path, "rb");
    if (!f) {{ perror(path); return NULL; }}
    if (fseek(f, 0, SEEK_END) != 0) {{ fclose(f); return NULL; }}
    long sz = ftell(f);
    if (sz < 0 || (unsigned long)sz > UINT32_MAX ||
        fseek(f, 0, SEEK_SET) != 0) {{
        fclose(f);
        return NULL;
    }}
    uint8_t *buf = allocate_aligned((uint32_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {{
        free(buf);
        fclose(f);
        return NULL;
    }}
    fclose(f);
    *out_len = (uint32_t)sz;
    return buf;
}}

int main(int argc, char **argv)
{{
    if (argc < 2) {{
        fprintf(stderr, "Usage: %s <plan.tgrs>\\n", argv[0]);
        return 1;
    }}

    /* 1. Load plan from file */
    uint32_t plan_len = 0;
    uint8_t *plan_buf = load_file(argv[1], &plan_len);
    if (!plan_buf) return 1;

    tigris_plan_t plan;
    tigris_error_t err = tigris_plan_load(plan_buf, plan_len, &plan);
    if (err != TIGRIS_OK) {{
        fprintf(stderr, "Plan load failed: %s\\n", tigris_error_str(err));
        free(plan_buf);
        return 1;
    }}

    printf("Model:   %s\\n", tigris_model_name(&plan));
    printf("Ops:     %u  Stages: %u  Budget: %u bytes\\n",
           plan.header->num_ops, plan.header->num_stages, plan.header->budget);

    /* 2. Allocate buffers */
{arena_sizing}
    void *fast_buf = allocate_aligned(fast_size);
    void *slow_buf = {slow_buffer};
    uint16_t num_t = plan.header->num_tensors;
    void **tensor_ptrs = calloc(num_t, sizeof(void *));
    if (!fast_buf{slow_missing} || !tensor_ptrs) {{
        fprintf(stderr, "Allocation failed\\n");
        free(tensor_ptrs); free(slow_buf); free(fast_buf); free(plan_buf);
        return 1;
    }}

    /* 3. Init memory manager */
    tigris_mem_t mem;
    tigris_mem_error_t merr = tigris_mem_init(
        &mem, tensor_ptrs, num_t, fast_buf, fast_size, slow_buf, slow_size);
    if (merr != TIGRIS_MEM_OK) {{
        fprintf(stderr, "Memory init failed: %s\\n", tigris_mem_error_str(merr));
        free(tensor_ptrs); free(slow_buf); free(fast_buf); free(plan_buf);
        return 1;
    }}

{inputs}
    /* 5. Run inference */
    tigris_exec_stats_t stats;
    {_app_run(plan, dispatch)}
    if (eerr != TIGRIS_EXEC_OK) {{
        fprintf(stderr, "Inference failed: %s\\n", tigris_exec_error_str(eerr));
        free(tensor_ptrs); free(slow_buf); free(fast_buf); free(plan_buf);
        return 1;
    }}

    printf("OK  normal=%u tiled=%u chain=%u\\n",
           stats.stages_normal, stats.stages_tiled, stats.stages_chain);

    /* 6. Print outputs in the dtype the model declares, which the runtime
     *    converts to from whatever the plan executes on. */
    for (uint8_t i = 0; i < plan.header->num_model_outputs; i++) {{
        uint16_t tidx = plan.model_outputs[i];
        const tigris_tensor_t *t = &plan.tensors[tidx];
        uint32_t iface_bytes = tigris_iface_bytes(&plan, tidx);
        void *staging;
        if (iface_bytes == 0u) continue;
        staging = malloc(iface_bytes);
        if (!staging) continue;
        if (tigris_output_read(&plan, &mem, tidx, staging, iface_bytes) != TIGRIS_OK) {{
            free(staging);
            continue;
        }}
        printf("Output '%s': %u bytes\\n", tigris_tensor_name(&plan, t), iface_bytes);
        if (t->dtype == 6u) {{
            uint32_t n = t->size_bytes / (uint32_t)sizeof(int32_t);
            for (uint32_t j = 0; j < n && j < 10u; j++) {{
                long long value = t->iface_dtype == 7u
                    ? (long long)((const int64_t *)staging)[j]
                    : (long long)((const int32_t *)staging)[j];
                printf("  [%u] %lld\\n", j, value);
            }}
        }} else if (t->iface_dtype == 0u && t->dtype == 3u) {{
            const int8_t *out = (const int8_t *)staging;
            uint32_t n = iface_bytes;
            uint32_t show = n < 10 ? n : 10;
            for (uint32_t j = 0; j < show; j++)
                printf("  [%u] % d\\n", j, (int)out[j]);
            if (n > show) printf("  ... (%u more)\\n", n - show);
        }} else if (t->iface_dtype == 2u || t->dtype == 9u) {{
            const uint8_t *out = (const uint8_t *)staging;
            for (uint32_t j = 0; j < iface_bytes && j < 10u; j++)
                printf("  [%u] %u\\n", j, (unsigned)out[j]);
        }} else {{
            const float *out = (const float *)staging;
            uint32_t n = iface_bytes / (uint32_t)sizeof(float);
            uint32_t show = n < 10 ? n : 10;
            for (uint32_t j = 0; j < show; j++)
                printf("  [%u] %.6f\\n", j, out[j]);
            if (n > show) printf("  ... (%u more)\\n", n - show);
        }}
        free(staging);
    }}

    free(tensor_ptrs); free(slow_buf); free(fast_buf); free(plan_buf);
    return 0;
}}
"""


def _generate_esp(plan: dict, kernel_backend: str) -> str:
    dispatch, kernel_header = _KERNEL_DISPATCH[kernel_backend]
    slow_size, arena_sizing = _hosted_arena_sizing(plan, """\
        ESP_LOGE(TAG, "invalid core fast-arena requirement");
        esp_partition_munmap(mmap_handle);
        return;""")
    workspace_declaration = (
        _build_limit_assertions(plan) + _executor_workspace_declaration(plan) + _app_input_rows(plan)
    )
    psram_buffer = "heap_caps_malloc(slow_size, MALLOC_CAP_SPIRAM)" if slow_size else "NULL"
    sram_buffer = ("heap_caps_malloc(slow_size,\n        MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)"
                   if slow_size else "NULL")
    slow_missing = " || !slow_buf" if slow_size else ""

    kernel_includes = f'#include "{kernel_header}"'
    prepare_block = ""
    if kernel_backend == "esp-nn":
        kernel_includes += '\n#include "tigris_kernels_s8.h"\n'
        prepare_block = """\

    /* ESP-NN scratch buffer setup */
    if (tigris_esp_nn_prepare(&plan, &mem) != 0) {
        ESP_LOGE(TAG, "ESP-NN preparation failed");
        goto cleanup;
    }
"""

    inputs = _app_inputs(plan, 5, """\
            ESP_LOGE(TAG, "input allocation failed for tensor %u: %s",
                     tidx, tigris_error_str(ierr));
            goto cleanup;""")
    return f"""\
#include <stdio.h>
#include <string.h>
#include <inttypes.h>

#include "esp_partition.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_log.h"

{_APP_RUNTIME_INCLUDES}{kernel_includes}

static const char *TAG = "tigris";
{workspace_declaration}

void app_main(void)
{{
    /* 1. Memory-map the plan partition */
    const esp_partition_t *part = esp_partition_find_first(
        ESP_PARTITION_TYPE_DATA, 0x40, "plan");
    if (!part) {{
        ESP_LOGE(TAG, "partition 'plan' not found");
        return;
    }}

    const void *mapped_ptr = NULL;
    esp_partition_mmap_handle_t mmap_handle;
    esp_err_t err = esp_partition_mmap(
        part, 0, part->size, ESP_PARTITION_MMAP_DATA, &mapped_ptr, &mmap_handle);
    if (err != ESP_OK) {{
        ESP_LOGE(TAG, "mmap failed: %s", esp_err_to_name(err));
        return;
    }}

    /* 2. Load the plan (zero-copy from flash) */
    if (part->size < sizeof(tigris_file_header_t)) {{
        ESP_LOGE(TAG, "plan partition is smaller than the file header");
        esp_partition_munmap(mmap_handle);
        return;
    }}
    const tigris_file_header_t *raw_hdr = (const tigris_file_header_t *)mapped_ptr;
    uint32_t plan_size = raw_hdr->file_size;
    if ((size_t)plan_size > part->size) {{
        ESP_LOGE(TAG, "plan file size exceeds the mapped partition");
        esp_partition_munmap(mmap_handle);
        return;
    }}

    tigris_plan_t plan;
    tigris_error_t perr = tigris_plan_load(
        (const uint8_t *)mapped_ptr, plan_size, &plan);
    if (perr != TIGRIS_OK) {{
        ESP_LOGE(TAG, "plan load failed: %s", tigris_error_str(perr));
        esp_partition_munmap(mmap_handle);
        return;
    }}

    printf("Model: %s  Ops: %u  Stages: %u\\n",
           tigris_model_name(&plan), plan.header->num_ops, plan.header->num_stages);

    /* 3. Allocate buffers */
{arena_sizing}
    void *fast_buf = heap_caps_malloc(fast_size,
        MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
#if CONFIG_SPIRAM
    void *slow_buf = {psram_buffer};
    uint16_t num_t = plan.header->num_tensors;
    void **tensor_ptrs = heap_caps_calloc(num_t, sizeof(void *), MALLOC_CAP_SPIRAM);
#else
    void *slow_buf = {sram_buffer};
    uint16_t num_t = plan.header->num_tensors;
    void **tensor_ptrs = heap_caps_calloc(num_t, sizeof(void *),
        MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
#endif
    if (!fast_buf{slow_missing} || !tensor_ptrs) {{
        ESP_LOGE(TAG, "allocation failed");
        goto cleanup;
    }}

    printf("Fast: %lu  Slow: %lu\\n",
           (unsigned long)fast_size, (unsigned long)slow_size);

    /* 4. Init memory manager */
    tigris_mem_t mem;
    tigris_mem_error_t merr = tigris_mem_init(
        &mem, tensor_ptrs, num_t, fast_buf, fast_size, slow_buf, slow_size);
    if (merr != TIGRIS_MEM_OK) {{
        ESP_LOGE(TAG, "memory init failed: %s", tigris_mem_error_str(merr));
        goto cleanup;
    }}
{prepare_block}
{inputs}
    /* 6. Run inference */
    int64_t t0 = esp_timer_get_time();
    tigris_exec_stats_t stats;
    {_app_run(plan, dispatch)}
    int64_t t1 = esp_timer_get_time();

    if (eerr != TIGRIS_EXEC_OK) {{
        ESP_LOGE(TAG, "inference failed: %s", tigris_exec_error_str(eerr));
        goto cleanup;
    }}

    float elapsed_ms = (float)(t1 - t0) / 1000.0f;
    printf("Inference OK  %.1f ms  normal=%u tiled=%u chain=%u\\n",
           elapsed_ms, stats.stages_normal, stats.stages_tiled, stats.stages_chain);

    /* 7. Print outputs */
    for (uint8_t i = 0; i < plan.header->num_model_outputs; i++) {{
        uint16_t tidx = plan.model_outputs[i];
        const tigris_tensor_t *t = &plan.tensors[tidx];
        void *ptr = mem.tensor_ptrs[tidx];
        if (!ptr) continue;

        printf("Output '%s': %u bytes\\n", tigris_tensor_name(&plan, t), t->size_bytes);
        if (t->dtype == 9u) {{
            const uint8_t *values = (const uint8_t *)ptr;
            for (uint32_t j = 0; j < t->size_bytes && j < 10u; j++)
                printf("  [%u] %u\\n", j, (unsigned)values[j]);
            continue;
        }}
        if (t->dtype == 6u) {{
            const int32_t *indices = (const int32_t *)ptr;
            uint32_t count = t->size_bytes / (uint32_t)sizeof(int32_t);
            for (uint32_t j = 0; j < count && j < 10u; j++)
                printf("  [%u] %ld\\n", j, (long)indices[j]);
            continue;
        }}
        uint32_t n = t->size_bytes / (t->dtype == 1u ? sizeof(float) : 1u);
        uint32_t show = n < 10 ? n : 10;
        for (uint32_t j = 0; j < show; j++) {{
            if (t->dtype == 1u)
                printf("  [%u] %.6f\\n", j, ((const float *)ptr)[j]);
            else
                printf("  [%u] % d\\n", j, (int)((const int8_t *)ptr)[j]);
        }}
        if (n > show) printf("  ... (%u more)\\n", n - show);
    }}

cleanup:
    heap_caps_free(tensor_ptrs);
    heap_caps_free(slow_buf);
    heap_caps_free(fast_buf);
    esp_partition_munmap(mmap_handle);
}}
"""


def _generate_cmsis(plan: dict, kernel_backend: str) -> str:
    dispatch, kernel_header = _KERNEL_DISPATCH[kernel_backend]
    weight_overhead = plan_decompression_reserve(plan, _CMSIS_TENSOR_ALIGN)
    core_fast_arena_size = align_up(
        (fast_activation_bytes(plan) or 65536) + weight_overhead, 16)
    if core_fast_arena_size > 0xFFFFFFFF:
        raise ValueError(
            "CMSIS-NN static fast arena exceeds the uint32 runtime size limit"
        )
    slow_arena_size = slow_arena_required(plan)
    workspace_declaration = (
        _build_limit_assertions(plan) + _executor_workspace_declaration(plan) + _app_input_rows(plan)
    )
    if slow_arena_size > 0xFFFFFFFF:
        raise ValueError(
            "CMSIS-NN static slow arena exceeds the uint32 runtime size limit"
        )
    slow_declaration = (
        f"static uint8_t slow_arena[{slow_arena_size}] __attribute__((aligned(16)));\n"
        if slow_arena_size else "")
    slow_arguments = "slow_arena, sizeof(slow_arena)" if slow_arena_size else "NULL, 0u"

    if kernel_backend == "cmsis-nn":
        scratch_declaration = _SLOW_SCRATCH_CHECK + f"""
/* Override at build time for larger plans. The runtime query below validates
 * this allowance against the linked CMSIS-NN library before initialization. */
#ifndef TIGRIS_CMSIS_NN_SCRATCH_BYTES
#define TIGRIS_CMSIS_NN_SCRATCH_BYTES 4096u
#endif
#if TIGRIS_CMSIS_NN_SCRATCH_BYTES > UINT32_MAX - {core_fast_arena_size}u
#error "CMSIS-NN static fast arena exceeds uint32"
#endif
"""
        fast_arena_expr = (
            f"{core_fast_arena_size}u + TIGRIS_CMSIS_NN_SCRATCH_BYTES"
        )
        prepare_block = """\

    /* Both arenas share one SRAM, so a kernel may take its scratch from slow
     * memory its stage leaves free. */
    uint32_t cmsis_fast_required = tigris_cmsis_nn_fast_arena_required_with_slow(
        &plan, mem.slow_size);
    if (cmsis_fast_required == UINT32_MAX) {
        printf("CMSIS-NN fast arena requirement is invalid or unrepresentable.\\n");
        return 1;
    }
    if (cmsis_fast_required > sizeof(fast_arena)) {
        printf("CMSIS-NN fast arena needs %lu bytes; generated capacity is %lu. "
               "Increase TIGRIS_CMSIS_NN_SCRATCH_BYTES.\\n",
               (unsigned long)cmsis_fast_required,
               (unsigned long)sizeof(fast_arena));
        return 1;
    }
    if (tigris_cmsis_nn_prepare_with_slow(&plan, &mem) != 0) {
        printf("CMSIS-NN preparation failed\\n");
        return 1;
    }
"""
    else:
        scratch_declaration = ""
        fast_arena_expr = f"{core_fast_arena_size}u"
        prepare_block = ""

    inputs = _app_inputs(plan, 3, """\
            printf("Input allocation failed for tensor %u: %s\\n",
                   tidx, tigris_error_str(ierr));
            return 1;""")
    return f"""\
/*
 * Cortex-M deployment harness.
 *
 * The .tgrs plan must be linked into flash. Use your linker script or
 * objcopy to place it at a known address, then reference it here:
 *
 *   extern const uint8_t _binary_model_tgrs_start[];
 *   extern const uint8_t _binary_model_tgrs_end[];
 */

#include <stdio.h>
#include <string.h>

{_APP_RUNTIME_INCLUDES}#include "{kernel_header}"

{scratch_declaration}

/* Plan binary linked into flash: symbol provided by linker */
extern const uint8_t _binary_model_tgrs_start[];
extern const uint8_t _binary_model_tgrs_end[];

/* Static buffers. Fast memory preserves the full core arena below CMSIS scratch. */
static uint8_t fast_arena[{fast_arena_expr}] __attribute__((aligned(16)));
{slow_declaration}static void *tensor_ptrs[{plan['num_tensors']}];
{workspace_declaration}

int main(void)
{{
    /* 1. Load plan from flash */
    uint32_t plan_len = (uint32_t)(_binary_model_tgrs_end - _binary_model_tgrs_start);

    tigris_plan_t plan;
    tigris_error_t err = tigris_plan_load(_binary_model_tgrs_start, plan_len, &plan);
    if (err != TIGRIS_OK) {{
        printf("Plan load failed: %s\\n", tigris_error_str(err));
        return 1;
    }}

    printf("Model: %s  Ops: %u  Stages: %u\\n",
           tigris_model_name(&plan), plan.header->num_ops, plan.header->num_stages);

    /* 2. Validate the generated static compressed-weight reservation. */
    uint32_t weight_overhead = tigris_weight_decompression_overhead(&plan);
    if (weight_overhead > {weight_overhead}u) {{
        printf("Compressed-weight arena requirement exceeds generated reserve\\n");
        return 1;
    }}

    tigris_mem_t mem;
    memset(tensor_ptrs, 0, sizeof(tensor_ptrs));
    tigris_mem_error_t merr = tigris_mem_init(
        &mem, tensor_ptrs, {plan['num_tensors']},
        fast_arena, sizeof(fast_arena), {slow_arguments});
    if (merr != TIGRIS_MEM_OK) {{
        printf("Memory init failed: %s\\n", tigris_mem_error_str(merr));
        return 1;
    }}
{prepare_block}

{inputs}
    /* 4. Run inference */
    tigris_exec_stats_t stats;
    {_app_run(plan, dispatch)}
    if (eerr != TIGRIS_EXEC_OK) {{
        printf("Inference failed: %s\\n", tigris_exec_error_str(eerr));
        return 1;
    }}

    printf("OK  normal=%u tiled=%u chain=%u\\n",
           stats.stages_normal, stats.stages_tiled, stats.stages_chain);

    return 0;
}}
"""
