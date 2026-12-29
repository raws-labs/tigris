"""``tigris analyze``: does a model fit a budget, and if not, why."""

import copy
import json
from dataclasses import replace
from pathlib import Path

import click

from tigris import TILE_AXIS_HW
from tigris.analysis.memory import TENSOR_ALIGN, align_up
from tigris.cli import (
    _int8_io_option, _memory_sizes, _parse_input_shape, _planned, _stream_input_option, cli, text)
from tigris.cli.export import cpu_option, macs_option, overwrite_option, refuse_options
from tigris.graph.subgraphs import all_graphs
from tigris.frontends.pt2 import EXECUTORCH_CPU
from tigris.pipeline import parse_size
from tigris.utils import describe_interface, fmt_bytes, plural, source_shape


def _report(ag, findings, budget: int, source: str, tflm_arena: int | None, smallest: dict | None,
            traffic, tflm_export=None, executorch=None, plan_error: str | None = None) -> dict:
    """The analysis as versioned JSON; byte counts are integers. `plan_error`
    is why the writer or the loader refuses a plan the gate passes."""
    from tigris.cli.export import export_report
    f = findings
    return {
        "report": "tigris-analysis",
        "version": 2,
        "model": {
            "name": ag.model_name,
            "format": source,
            "dtype": "int8" if f.is_quantized else "float32" if f.is_float32 else None,
            "operators": len(ag.ops),
            "tensors": len(ag.tensors),
            "activations": len(ag.lifetimes),
            "unscheduled_peak_bytes": ag.peak_memory_bytes,
            "largest_tensor": {"shape": f.largest_tensor_shape, "bytes": f.largest_tensor_bytes},
            # Shapes in the caller's axis order, as the interface takes them.
            "inputs": [{"name": n, "shape": list(source_shape(ag, ag.tensors[n].shape))}
                       for n in ag.model_inputs],
            "outputs": [{"name": n, "shape": list(source_shape(ag, ag.tensors[n].shape))}
                        for n in ag.model_outputs],
            "unsupported_operators": list(f.unsupported_operators),
            "output_errors": list(f.output_errors),
            "dtype_errors": list(f.dtype_errors),
            "float32_operators": dict(f.float_operators),
        },
        "tflite_micro": None if tflm_arena is None else {
            "tensor_arena_bytes": tflm_arena,
            "excludes": ["kernel scratch buffers other than those of MEAN, SUM, REDUCE_MAX, "
                         "REDUCE_MIN and REDUCE_ALL", "persistent allocations"],
            "export": None if tflm_export is None else export_report(tflm_export),
        },
        "executorch": None if executorch is None else {
            "arena_bytes": executorch[0],
            "cpu": EXECUTORCH_CPU,
            "includes": ["CMSIS-NN scratch"],
            "reason": executorch[1],
        },
        "fast": {
            "budget_bytes": ag.budget.fast + ag.budget.fast_reserve if budget and ag.budget.shared else budget,
            "verdict": f.verdict or None,
            # The fast budget the plan figures are for: the one given, or without one, the
            # budget the smallest budget search planned last.
            "plan_budget_bytes": (0 if ag.budget.shared else budget) or ag.mem_budget or None,
            "plan_error": plan_error,
            "scheduled_peak_bytes": f.scheduled_peak_bytes,
            "stages": f.total_stages,
            "stages_needing_tiling": f.stages_needing_tiling,
            "stages_tileable": f.stages_tileable,
            "stages_untileable": f.stages_untileable,
            "untileable_operators": list(f.untileable_op_types),
            "minimum_for_partition_bytes": f.min_fast_for_partition,
            "blocking_stages": [{"stage": b.stage_id, "required_bytes": b.required_bytes,
                                 "reason": b.reason} for b in f.blocking_stages],
            "infeasible": list(f.feasibility_errors),
        },
        # The one RAM both arenas share; null when each has its own.
        "shared": None if not ag.budget.shared else {
            "budget_bytes": ag.budget.shared,
            "peak_bytes": f.gate.budget.total_bytes,
            "fits": f.gate.budget.shared_fits,
        },
        "slow": {
            "budget_bytes": ag.budget.slow,
            "peak_bytes": f.slow_peak_bytes,
            "fits": f.slow_fits,
            "overflow_stages": list(f.slow_overflow_stages),
            # Measured on the host runtime; null when not measured.
            "traffic": traffic if isinstance(traffic, dict) else None,
        },
        "flash": {
            "budget_bytes": ag.budget.flash,
            "weight_bytes": f.total_weight_bytes,
            "plan_bytes": f.plan_size_bytes or None,
            "plan_fits": f.plan_fits_flash if ag.budget.flash and f.plan_size_bytes else None,
            "estimates": {"int8_plan_bytes": f.int8_plan_size_bytes or None,
                          "lz4_plan_bytes": f.lz4_plan_size_bytes or None},
        },
        # Runtime build limits the plan needs above their defaults.
        "runtime_build": list(f.build_limits),
        "smallest_fit": smallest,
        # Runs of stages no chain fits; the tensors between them pass through slow memory.
        "unchained": [{"subgraph": position, "stages": run.stages, "slow_bytes": run.slow_bytes,
                       "smallest_chain_bytes": run.smallest_chain_bytes}
                      for position, graph in enumerate(all_graphs(ag)) for run in graph.unchained],
        "stages": [{
            "stage": s.stage_id,
            "operators": len(s.op_indices),
            "peak_bytes": s.peak_bytes,
            "inputs": len(s.input_tensors),
            "outputs": len(s.output_tensors),
            "needs_tiling": bool(s.warnings),
            "tiles": (None if s.tile_plan is None or not s.tile_plan.tileable else {
                "axis": s.tile_plan.axis, "tile": s.tile_plan.tile_height,
                "count": s.tile_plan.num_tiles, "halo": s.tile_plan.halo,
                "tiled_peak_bytes": s.tile_plan.tiled_peak_bytes}),
        } for s in ag.stages],
    }


def smallest_fit(model: str, fitting_budget: int, slow: int, flash: int, peak: int, input_shape,
                 int8_io: bool, overwrite_inputs: bool = False,
                 stream_input: bool = False) -> tuple[dict | None, object]:
    """The smallest fast budget at which compile writes a plan with the slow
    budget `slow` (0: unbounded) and the flash budget `flash` (0: none), as
    the report's smallest_fit. Candidates are the multiples of TENSOR_ALIGN
    up to one compiled and found to fit: `fitting_budget`, a budget known to
    fit, rounded down to a multiple, or else `peak`, the largest unscheduled
    peak of any graph, aligned up. Bisection compiles both ends it reports
    and assumes nothing between them. Without a budget, the reason is what
    stops the plan at the largest candidate tried: "memory", "flash" or
    "loader". None when the writer refuses the plan there: the model does
    not compile at any budget the search tries. Second, the graph planned at
    the budget found, or at the candidate the reason is about; None when
    planning refused it or the budget found is `fitting_budget` itself."""
    from tigris import pipeline
    from tigris.analysis.validation import plan_gate

    # Planning changes the graph it is given, so each candidate plans a copy.
    loaded = pipeline.load(model, input_shape, int8_io=int8_io, overwrite_inputs=overwrite_inputs,
                           stream_input=stream_input)

    def refusal(multiple: int):
        """What stops compile writing a plan at this candidate (None: it
        writes), and the graph planned there (None: planning refused it)."""
        candidate = multiple * TENSOR_ALIGN
        mem = (str(candidate), str(slow)) if slow else (str(candidate),)
        try:
            graph = pipeline.plan(copy.deepcopy(loaded), mem)
        except ValueError:
            return "memory", None
        graph.budget = replace(graph.budget, flash=flash)
        refused = _refusal(graph, plan_gate(graph))
        step = None if refused is None else refused.step
        return ("memory" if step == "gate" else step), graph

    found = {"budget_bytes": None, "below_bytes": None, "slow_budget_bytes": slow or None,
             "reason": None}
    top, graph = fitting_budget // TENSOR_ALIGN, None
    if top and top * TENSOR_ALIGN != fitting_budget:
        step, graph = refusal(top)
        if step is not None:
            top = 0
    if not top:
        top = max(1, align_up(peak) // TENSOR_ALIGN)
        found["reason"], graph = refusal(top)
        if found["reason"] == "writer":
            return None, graph
        if found["reason"] is not None:
            return found, graph
    # Fits at high * TENSOR_ALIGN, fails at low * TENSOR_ALIGN (0: none below).
    low, high = 0, top
    while high - low > 1:
        middle = (low + high) // 2
        step, planned = refusal(middle)
        if step is None:
            high, graph = middle, planned
        else:
            low = middle
    found["budget_bytes"] = high * TENSOR_ALIGN
    found["below_bytes"] = low * TENSOR_ALIGN or None
    return found, graph


def smallest_shared(model: str, flash: int, input_shape, int8_io: bool, overwrite_inputs: bool,
                    stream_input: bool) -> tuple[dict | None, object]:
    """As smallest_fit, for one RAM that holds both arenas: the smallest total found at
    which compile writes a plan. Only a flash budget can refuse the smallest plan and
    take a larger one, of fewer stages; bisection finds it."""
    from tigris import pipeline
    from tigris.analysis.validation import plan_gate

    ram = pipeline.SharedRam(pipeline.load(model, input_shape, int8_io=int8_io,
                                           overwrite_inputs=overwrite_inputs, stream_input=stream_input))

    def refusal(total: int):
        graph = ram.plan(total)
        graph.budget = replace(graph.budget, flash=flash)
        refused = _refusal(graph, plan_gate(graph))
        step = None if refused is None else refused.step
        return ("memory" if step == "gate" else step), graph

    found = {"budget_bytes": None, "below_bytes": None, "slow_budget_bytes": None, "reason": None}
    least = ram.smallest()
    low = high = align_up(sum(least)) if least else ram.peak
    step, graph = refusal(high)
    if step == "flash" and high < ram.peak:
        high = ram.peak
        step, graph = refusal(high)
        while step is None and high - low > TENSOR_ALIGN:
            middle = (low + high) // 2 // TENSOR_ALIGN * TENSOR_ALIGN
            refused, planned = refusal(middle)
            if refused is None:
                high, graph = middle, planned
            else:
                low = middle
    if step == "writer":
        return None, graph
    if step is None:
        found["budget_bytes"] = high
    found["reason"] = step
    return found, graph


def smallest_row(smallest: dict, flash: int) -> list[str] | None:
    """The memory row for smallest_fit with the flash budget `flash`: the
    budget, then what does not fit. Without a budget, the reason; None when
    memory stops the plan without a slow budget, which an unbounded slow
    pool and the model's peak are not expected to give."""
    slow, below = smallest["slow_budget_bytes"], smallest["below_bytes"]
    pool = [f"with {fmt_bytes(slow)} slow memory"] if slow else []
    if smallest["budget_bytes"] is None:
        detail = {"memory": f"no fast budget fits {pool[0]}" if slow else None,
                  "flash": f"no plan fits the {fmt_bytes(flash)} flash budget",
                  "loader": "the runtime loader refuses the plan at every fast budget",
                  }.get(smallest["reason"])
        return ["smallest budget", "none", text.dim(detail)] if detail else None
    failed = [f"{fmt_bytes(below)} does not fit"] if below is not None else []
    return ["smallest budget", fmt_bytes(smallest["budget_bytes"]), text.dim("; ".join(pool + failed))]


def unchained_row(runs, subgraph: int, compressed: bool) -> list[str]:
    """The memory row for one graph's runs no chain fits; `subgraph` is 0
    for the main graph. A compressed plan leaves out what a chain needs, which
    would leave out the decompressed weights the chain holds."""
    stages = sum(len(run.stages) for run in runs)
    detail = f"between {plural(stages, 'stage')} in {plural(len(runs), 'run')}, through slow memory"
    if not compressed:
        detail += f": a chain of two needs {fmt_bytes(min(run.smallest_chain_bytes for run in runs))}"
    label = f"unchained in subgraph {subgraph}" if subgraph else "unchained"
    return [label, fmt_bytes(sum(run.slow_bytes for run in runs)), text.dim(detail)]


def ram_total_row(fast: int, slow: int, unscheduled: int) -> list[str]:
    """The fast plus slow row: the RAM one SRAM holding both arenas needs,
    flagged when it is not below the unscheduled peak."""
    total = fast + slow
    if total < unscheduled:
        return ["fast + slow", fmt_bytes(total), text.dim("RAM when one SRAM holds both arenas")]
    return ["fast + slow", text.warn(fmt_bytes(total)),
            text.dim(f"{fmt_bytes(total - unscheduled)} above unscheduled: "
                     "on one SRAM this plan saves no RAM")]


def _refusal(ag, gate, measured: bytes = b""):
    """The NoPlan that stops compile writing a plan for the planned graph
    `ag` with the gate `gate`; None when compile writes one. `measured` is
    the plan findings serialized, when there is one."""
    from tigris.cli.compile import NoPlan, plan_to_write

    try:
        plan_to_write(ag, gate, measured)
    except NoPlan as exc:
        return exc
    return None


def _lz4_compiles(model: str, mem: tuple[str, ...], input_shape, int8_io: bool,
                  overwrite_inputs: bool, stream_input: bool) -> bool:
    """Whether compile -c lz4 writes a plan at these budgets: the fast arena
    also holds each stage's decompressed weights, which can leave too little."""
    from tigris import pipeline
    from tigris.analysis.validation import plan_gate

    try:
        graph = pipeline.load(model, input_shape, int8_io=int8_io, overwrite_inputs=overwrite_inputs,
                              stream_input=stream_input)
        if len(mem) == 1:
            total = parse_size(mem[0])
            graph = pipeline.SharedRam(graph, total, compress="lz4").plan(total, fallback=False)
        else:
            graph = pipeline.plan(graph, mem, compress="lz4")
    except ValueError:
        return False
    return graph is not None and plan_gate(graph).passes


def interface_rows(ag) -> list[list[str]]:
    """One row per input and output: label, name, then shape and dtype."""
    rows = []
    for label, value in describe_interface(ag):
        name, _, rest = value.partition(" ")
        rows.append([label.lower(), name, rest] if label != "State" else [label.lower(), value, ""])
    return rows


def runs_tiled(stage) -> bool:
    """A stage that executes in tiles: over the budget with a usable tile
    plan, or a place in a chain."""
    return ((bool(stage.warnings) and stage.tile_plan is not None and stage.tile_plan.tileable)
            or stage.chain_id != 0xFFFF)


def _stage_count(n: int) -> str:
    return plural(n, "stage")


def verdict_lines(findings, budget: int, ag, refusal=None) -> list[str]:
    """The verdict, then one line per cause, worst first. `refusal` is the
    NoPlan that stops compile writing a plan; None when it writes one."""
    f = findings
    if f.unsupported_operators:
        count = len(f.unsupported_operators)
        lines = [text.bad("cannot compile") +
                 f": {plural(count, 'unsupported operator')}"]
        lines += text.columns([[issue] for issue in f.unsupported_operators[:text.CAUSES_SHOWN]])
        if count > text.CAUSES_SHOWN:
            lines.append(text.dim(f"  and {count - text.CAUSES_SHOWN} more; --json lists all"))
        return lines
    if f.output_errors or f.dtype_errors:
        return [text.bad("cannot compile") + f": {(f.output_errors + f.dtype_errors)[0]}"]
    if refusal is not None and refusal.step in ("writer", "loader"):
        return [text.bad("cannot compile") + f": {refusal.cause}"]
    shared = f.gate.budget if ag.budget.shared else None
    if budget <= 0:
        if shared:
            return [text.dim("no budget given; figures for the smallest plan found")]
        if ag.mem_budget > 0:
            return [text.dim(f"no budget given; figures for the plan at {fmt_bytes(ag.mem_budget)} "
                             "fast memory")]
        return [text.dim("no budget given; memory figures only")]
    tiled = sum(runs_tiled(s) for s in ag.stages)
    if shared and not shared.shared_fits and not f.blocking_stages:
        pair = next((f"{budget // unit}{suffix}" for unit, suffix in ((1 << 20, "M"), (1 << 10, "K"))
                     if budget % unit == 0), str(budget))
        return [text.bad("does not fit") + f" {fmt_bytes(budget)}: the smallest plan found needs "
                f"{fmt_bytes(shared.total_bytes)}",
                text.dim(f"  if the board also has a slower memory, give both sizes, e.g. -m {pair}+8M")]
    pool = "" if shared else " fast memory"
    if f.blocking_stages:
        count = len(f.blocking_stages)
        lines = [text.bad("does not fit") + f" {fmt_bytes(budget)}{pool}: "
                 f"{_stage_count(count)} exceed{'s' if count == 1 else ''} it"]
        causes = sorted(f.blocking_stages, key=lambda b: (-b.required_bytes, b.stage_id))
        rows = [[f"stage {b.stage_id}", text.bad(fmt_bytes(b.required_bytes)), b.reason]
                for b in causes[:text.CAUSES_SHOWN]]
        lines += text.columns(rows, "<>")
        if count > text.CAUSES_SHOWN:
            lines.append(text.dim(f"  and {count - text.CAUSES_SHOWN} more; --json lists all"))
        return lines
    fit = f" {fmt_bytes(budget)}{pool}, {_stage_count(f.total_stages)}"
    if tiled:
        fit += f", {tiled} tiled"
    short = []
    if not f.slow_fits:
        short.append(f"slow memory {fmt_bytes(f.slow_peak_bytes)} needed, "
                     f"{fmt_bytes(ag.budget.slow)} given")
    if refusal is not None and refusal.step == "flash":
        short.append(refusal.cause)
    if short:
        return [text.warn("; ".join([f"fits{fit}", *short]))]
    return [text.good("fits") + fit]


def summary(model: str, ag, findings, budget: int, tflm_arena: int | None,
            smallest: dict | None = None, traffic=None, lz4_tried: bool = False,
            tflm_export=None, executorch=None, refusal=None) -> None:
    """The header, verdict, memory and flash, shared by analyze and compile.
    `smallest` is what smallest_fit found; None leaves its row out. `traffic`
    is what trace.traffic measured; None leaves the row out. The LZ4 row needs
    `lz4_tried`: the estimate stands only where -c lz4 compiles. `tflm_export`
    is what tflite_export.export found; None leaves its row out. `executorch`
    is what pt2.executorch_arena found; None leaves its row out. `refusal`
    is the NoPlan that stops compile writing a plan; None when it writes one."""
    f = findings
    dtype = "int8" if f.is_quantized else "float32" if f.is_float32 else "mixed"
    graphs = len(getattr(ag, "subgraphs", []) or [])
    title = f"{dtype}, {plural(len(ag.ops), 'operator')}" + (
        f", {plural(graphs, 'subgraph')}" if graphs else "")
    text.gap()
    text.echo(text.bold(Path(model).name) + "   " + title)
    for line in text.columns(interface_rows(ag)):
        text.echo(line)
    for line in verdict_lines(f, budget, ag, refusal):
        text.echo(line)
    if f.float_operators:
        count = sum(f.float_operators.values())
        text.echo(text.warn(f"{plural(count, 'operator')} run{'s' if count == 1 else ''} in float32") + ": "
                  + ", ".join(f"{kind} {n}" for kind, n in f.float_operators.items()))

    memory = []
    if tflm_arena is not None:
        memory.append(["TFLite Micro arena", fmt_bytes(tflm_arena),
                       text.dim("its planner and reduction scratch; persistent allocations and "
                                "other kernel scratch excluded")])
    if tflm_export is not None:
        from tigris.cli.export import export_line
        memory.append(export_line(tflm_export))
    if executorch is not None:
        arena, reason = executorch
        memory.append(["ExecuTorch model memory", "", text.dim(f"not measured: {reason}")]
                      if arena is None else
                      ["ExecuTorch model memory", fmt_bytes(arena),
                       text.dim("planned buffer of its Cortex-M7 lowering: activations and "
                                "CMSIS-NN scratch")])
    memory.append(["unscheduled", fmt_bytes(ag.peak_memory_bytes), ""])
    if f.largest_tensor_bytes:
        memory.append(["largest tensor", fmt_bytes(f.largest_tensor_bytes),
                       text.dim(f.largest_tensor_shape)])
    planned = (budget > 0 or ag.budget.shared) and f.gate.usable and f.scheduled_peak_bytes > 0 and not f.blocking_stages
    # The plan's fast arena: activations plus the decompression buffer of a compressed plan.
    fast = f.scheduled_peak_bytes + ag.budget.fast_reserve
    if planned and ag.budget.shared:
        memory.append(["this plan", fmt_bytes(fast + f.slow_peak_bytes), text.dim(
            (f"{fmt_bytes(budget - fast - f.slow_peak_bytes)} headroom, " if budget and f.gate.passes else "")
            + "without the runtime's own data")])
        if f.slow_peak_bytes > 0:
            memory += [["fast arena", fmt_bytes(fast), ""], ["slow arena", fmt_bytes(f.slow_peak_bytes), ""]]
    elif planned:
        memory.append(["this plan", fmt_bytes(fast), text.dim(f"{fmt_bytes(budget - fast)} headroom")])
    if f.slow_peak_bytes > 0 and not ag.budget.shared:
        memory.append(["slow memory", fmt_bytes(f.slow_peak_bytes),
                       text.dim(f"budget {fmt_bytes(ag.budget.slow)}") if ag.budget.slow else ""])
        if planned:
            memory.append(ram_total_row(fast, f.slow_peak_bytes, ag.peak_memory_bytes))
    if isinstance(traffic, dict):
        memory.append(["slow traffic", fmt_bytes(traffic["written"] + traffic["read"]),
                       text.dim(f"per inference: {fmt_bytes(traffic['written'])} written, "
                                f"{fmt_bytes(traffic['read'])} read")])
    elif traffic is not None:
        memory.append(["slow traffic", "", text.dim(f"not measured: {traffic}")])
    for position, graph in enumerate(all_graphs(ag)):
        if graph.unchained:
            memory.append(unchained_row(graph.unchained, position, ag.budget.fast_reserve > 0))
    row = smallest_row(smallest, ag.budget.flash) if smallest is not None else None
    if row is not None:
        memory.append(row)
    text.section("memory", memory, "<>")

    if f.total_weight_bytes > 0 or f.plan_size_bytes > 0:
        flash = []
        if not f.plan_size_bytes:
            flash.append(["plan", "", text.dim("none at this budget")])
        else:
            flash.append(["plan", fmt_bytes(f.plan_size_bytes),
                          text.dim(f"weights {fmt_bytes(f.total_weight_bytes)}, "
                                   f"overhead {fmt_bytes(f.plan_overhead_bytes)}")])
            if lz4_tried and 0 < f.lz4_plan_size_bytes < f.plan_size_bytes * 95 // 100:
                flash.append(["with -c lz4", fmt_bytes(f.lz4_plan_size_bytes), text.dim("estimate")])
            if f.is_float32 and not f.is_quantized and f.int8_plan_size_bytes:
                flash.append(["as int8", fmt_bytes(f.int8_plan_size_bytes), text.dim("estimate")])
            if ag.budget.flash > 0:
                over = f.plan_size_bytes - ag.budget.flash
                flash.append(["flash budget", fmt_bytes(ag.budget.flash),
                              text.good("fits") if over <= 0 else
                              text.bad(f"exceeds it by {fmt_bytes(over)}")])
        text.section("flash", flash, "<>")
    if f.build_limits:
        # As inspect states it: the -D options a runtime build needs for this plan.
        text.block([["runtime build", ", ".join(f"-D{limit['name']}={limit['needed']}"
                                                for limit in f.build_limits)]])


def _stages(ag) -> None:
    """One row per stage of the planned graph: its operators, untiled peak, input and
    output tensor counts, and how it is tiled or chained."""
    rows = [[text.dim(cell) for cell in ("stage", "ops", "untiled peak", "in", "out", "tiling")]]
    for s in ag.stages:
        tp = s.tile_plan
        tiling = "untiled"
        if runs_tiled(s) and tp is not None and tp.tileable:
            tiling = (f"{tp.num_tiles} tiles of {tp.tile_height} x {tp.tile_width}, halo {tp.halo}"
                      if tp.axis == TILE_AXIS_HW else f"{tp.num_tiles} tiles, axis {tp.axis}, halo {tp.halo}")
        if s.chain_id != 0xFFFF:
            tiling = (f"chain of {s.chain_len}, tile height {s.chain_tile_h}"
                      if s.chain_id == s.stage_id else f"in chain {s.chain_id}")
        first, last = s.op_indices[0], s.op_indices[-1]
        rows.append([str(s.stage_id), str(first) if first == last else f"{first}-{last}",
                     fmt_bytes(s.peak_bytes), str(len(s.input_tensors)),
                     str(len(s.output_tensors)), tiling])
    text.section("stages", rows, ">>>>>")


# Options of models tigris compiles, which an ExecuTorch program does not take.
_COMPILED_OPTIONS = {"mem": "-m", "flash": "-f", "verbose": "--verbose",
                     "input_shape": "--input-shape", "trace": "--trace", "input_files": "--input",
                     "int8_io": "--int8-io", "stream_input": "--stream-input"}
_PTE_OPTIONS = {"cpu": "--cpu", "allow_input_overwrite": "--allow-input-overwrite",
                "max_extra_macs": "--max-extra-macs"}


def _analyze_pte(path: Path, cpu: str | None, allow_input_overwrite: bool,
                 max_extra_macs: float | None, as_json: bool) -> None:
    """What tigris export would make of an ExecuTorch program; nothing is written."""
    from tigris.cli.export import (pte_change, pte_percent, pte_pools, pte_reason, pte_report,
                                   pte_title, pte_warnings)
    from tigris.frontends.pte_export import export

    data = path.read_bytes()
    result = export(data, cpu=cpu, allow_input_overwrite=allow_input_overwrite,
                    max_extra_macs=max_extra_macs)
    pte_warnings(result)
    if result.refused:
        raise click.ClickException(f"{path.name} {result.reason}")
    reason = pte_reason(result, None, None, max_extra_macs)
    if as_json:
        click.echo(json.dumps({"report": "tigris-analysis", "version": 2,
                               "model": {"name": path.name, "format": "pte"},
                               "executorch_export": pte_report(result, cpu, data, reason)},
                              indent=2, ensure_ascii=True, allow_nan=False))
        return
    text.echo(pte_title(path.name, result, cpu))
    rows = [["as lowered", fmt_bytes(result.total_before),
             text.dim(pte_pools(sum(result.planned_before), result.method_before,
                                result.temp_before))]]
    if result.written:
        rows.append(["after tigris export", fmt_bytes(result.total_after),
                     text.dim(f"{pte_change(result.total_before, result.total_after)}; "
                              + pte_pools(sum(result.planned_after), result.method_after,
                                          result.temp_after)
                              + f"; {pte_percent(result.extra_macs, result.macs)} MACs")])
    else:
        rows.append(["after tigris export", fmt_bytes(result.total_before),
                     text.dim(reason)])
    text.section("ExecuTorch RAM on Cortex-M, from the program", rows, "<>")
    text.echo(text.dim("  plus the runner's own input and output buffers, stack and statics"))


@cli.command()
@click.argument("model", type=click.Path(exists=True))
@click.option("--mem", "-m", multiple=True, callback=_memory_sizes,
              help="RAM for the model, e.g. -m 256K; -m 256K+8M for a fast and a slow memory")
@click.option("--flash", "-f", default=None, callback=_memory_sizes,
              help="Flash size for plan fit check (e.g. 4M)")
@click.option("--verbose", "-v", is_flag=True, help="Add the per-stage table")
@click.option("--input-shape", "input_shape", multiple=True,
              callback=_parse_input_shape,
              help="Shape to compile an input for (e.g. --input-shape input:1x3x224x224)")
@click.option("--json", "as_json", is_flag=True, help="Emit the analysis as versioned JSON")
@click.option("--trace", is_flag=True,
              help="Run the plan on the host runtime and print what it did instead")
@click.option("--input", "input_files", multiple=True,
              help="Input for --trace as .bin or .npy; NAME=FILE for several (default: zeros)")
@_int8_io_option
@_stream_input_option
@cpu_option
@overwrite_option
@macs_option
def analyze(model: str, mem: tuple[str, ...], flash: str | None, verbose: bool,
            input_shape: dict[str, tuple[int, ...]], as_json: bool, trace: bool,
            input_files: tuple[str, ...], int8_io: bool, stream_input: bool, cpu: str | None,
            allow_input_overwrite: bool, max_extra_macs: float | None):
    """Check whether a model fits a memory budget, and why not."""
    from tigris.analysis.findings import compute_findings
    from tigris.frontends import pt2
    from tigris.frontends.pte_schema import is_pte
    from tigris.frontends.tflite import is_tflite
    from tigris.frontends.tflite_export import export, tflm_tensor_arena

    ctx = click.get_current_context()
    path = Path(model)
    if path.is_file():
        with path.open("rb") as stream:
            head = stream.read(8)
        if is_pte(head):
            refuse_options(ctx, _COMPILED_OPTIONS, "ONNX, TFLite and .pt2 models")
            _analyze_pte(path, cpu, allow_input_overwrite, max_extra_macs, as_json)
            return
    refuse_options(ctx, {name: option for name, option in _PTE_OPTIONS.items()
                         if name != "allow_input_overwrite"}, "ExecuTorch programs")

    if as_json and trace:
        raise click.UsageError("--json and --trace are two different outputs; choose one")
    if input_files and not trace:
        raise click.UsageError("--input is for --trace")
    mem_pools = [parse_size(m) for m in mem]
    flash_budget = parse_size(flash) if flash else 0
    budget = mem_pools[0] if mem_pools else 0
    slow_budget = mem_pools[1] if len(mem_pools) > 1 else 0
    ag = _planned(model, mem, input_shapes=input_shape, report_bindings=not as_json,
                  int8_io=int8_io, overwrite_inputs=allow_input_overwrite,
                  stream_input=stream_input)
    ag.budget = replace(ag.budget, flash=flash_budget)
    if trace:
        from tigris.cli.trace import trace_model
        trace_model(model, ag, input_files, verbose)
        return

    data = Path(model).read_bytes()
    tflm_arena = tflm_tensor_arena(data)
    executorch = pt2.executorch_arena(model) if pt2.is_pt2(model) else None
    findings = compute_findings(ag)
    supported = findings.gate.usable
    # The bound covers every subgraph, which can need more than the main graph.
    peak = max(graph.peak_memory_bytes for graph in all_graphs(ag))
    # As compile decides at this budget; without one, at the smallest budget.
    refusal = _refusal(ag, findings.gate, findings.plan) if supported and budget > 0 else None
    writes = supported and budget > 0 and refusal is None
    if not supported:
        smallest, judged = None, None
    elif slow_budget:
        smallest, judged = smallest_fit(model, budget if writes else 0, slow_budget, flash_budget,
                                        peak, input_shape, int8_io, allow_input_overwrite, stream_input)
    else:
        smallest, judged = smallest_shared(model, flash_budget, input_shape, int8_io,
                                           allow_input_overwrite, stream_input)
    if budget <= 0:
        writes = smallest is not None and smallest["budget_bytes"] is not None
        if judged is not None:
            # No budget: the figures describe the plan compile writes at the
            # smallest budget, or the one the search stopped at. The verdict
            # judges a given budget, so there is none.
            ag, findings = judged, replace(compute_findings(judged), verdict="")
            refusal = _refusal(ag, findings.gate, findings.plan)
    # The writer and the loader refuse what the gate let through.
    unwritable = refusal is not None and refusal.step in ("writer", "loader")
    if unwritable and findings.verdict:
        findings.verdict = "needs_work"
    plan_mem = mem or ((str(ag.budget.shared),) if ag.budget.shared else ())
    if findings.lz4_plan_size_bytes and not (
            supported and not findings.blocking_stages
            and _lz4_compiles(model, plan_mem, input_shape, int8_io, allow_input_overwrite,
                              stream_input)):
        findings.lz4_plan_size_bytes = 0
    from tigris.cli.trace import traffic as measure_traffic
    traffic = measure_traffic(ag) if supported and not unwritable else None
    tflm_export = None if tflm_arena is None else export(data)
    if as_json:
        source = "tflite" if is_tflite(data) else "pt2" if executorch is not None else "onnx"
        click.echo(json.dumps(_report(ag, findings, budget, source, tflm_arena, smallest, traffic,
                                      tflm_export, executorch,
                                      refusal.cause if unwritable else None),
                              indent=2, ensure_ascii=True, allow_nan=False))
    else:
        summary(model, ag, findings, budget, tflm_arena, smallest, traffic, lz4_tried=True,
                tflm_export=tflm_export, executorch=executorch, refusal=refusal)
        if verbose and ag.stages:
            _stages(ag)
    if not writes:
        click.get_current_context().exit(1)
