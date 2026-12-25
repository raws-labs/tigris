"""Planning a model for a memory budget, as ``tigris compile`` plans it.

``plan_model`` loads a model, partitions it into stages and tiles for a fast
budget, and with ``compress="lz4"`` reserves fast memory for the stages'
decompressed weights. Errors are raised as ``ValueError``.
"""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

# A budget is a sequence of pool sizes, fast first then slow, each a byte
# count or text such as "256K".
Budgets = Sequence[int | str]

_UINT32_MAX = 0xFFFFFFFF


def parse_size(s: str) -> int:
    """Bytes in ``s``: a byte count, or a number with a K, KB, M or MB suffix."""
    text = s.strip().upper()
    multipliers = {"K": 1024, "KB": 1024, "M": 1024**2, "MB": 1024**2}
    try:
        for suffix, mult in sorted(multipliers.items(), key=lambda x: -len(x[0])):
            if text.endswith(suffix):
                size = int(float(text[: -len(suffix)]) * mult)
                break
        else:
            size = int(text)
    except (ValueError, OverflowError):
        raise ValueError(
            f"invalid memory size {s!r}: expected bytes or a number with a K, KB, M "
            "or MB suffix, for example 256K"
        ) from None
    if size <= 0:
        raise ValueError(f"invalid memory size {s!r}: must be greater than zero")
    return size


def _pools(mem: Budgets) -> tuple[int, int]:
    """The fast and slow budgets in bytes; 0 for a pool not given."""
    pools = [parse_size(str(size)) for size in mem]
    return (pools[0] if pools else 0), (pools[1] if len(pools) > 1 else 0)


def load(model: str | Path, input_shapes: dict[str, tuple[int, ...]] | None = None,
         *, int8_io: bool = False, overwrite_inputs: bool = False, stream_input: bool = False):
    """Load a model and compute its tensor lifetimes and unscheduled memory.

    With ``int8_io`` every model input and output stored as quantized int8 is
    handed over and read back in that encoding, whatever dtype the model
    declares there. With ``overwrite_inputs`` a stage may write its output over
    inputs nothing reads again, model inputs included. With ``stream_input`` the
    application supplies the one model input row by row during the run.
    """
    from tigris.analysis.lifetime import compute_lifetimes
    from tigris.analysis.memory import compute_memory_timeline
    from tigris.loaders import load_model

    ag = load_model(Path(model), input_shapes)
    # A subgraph can run more than once, so a plan with one keeps every tensor apart.
    ag.overwrite_inputs = overwrite_inputs and not ag.subgraphs
    ag.stream_input = stream_input
    if int8_io:
        _declare_int8_interface(ag)
    return compute_memory_timeline(compute_lifetimes(ag))


_INT8 = 3


def _declare_int8_interface(ag) -> None:
    """Declare int8 each model input and output stored as quantized int8.

    Variables kept across runs and boundaries stored in another dtype keep the
    dtype the model declares. Raises when no declaration changes.
    """
    state = ({("in", port.input) for port in ag.state_ports}
             | {("out", port.output) for port in ag.state_ports if port.output is not None})
    quantized = changed = 0
    for side, names, dtypes in (("in", ag.model_inputs, ag.model_input_dtypes),
                                ("out", ag.model_outputs, ag.model_output_dtypes)):
        for index, name in enumerate(names[:len(dtypes)]):
            info = ag.tensors.get(name)
            if (side, index) in state or info is None or info.dtype != _INT8 or info.quant is None:
                continue
            quantized += 1
            if dtypes[index] != _INT8:
                dtypes[index] = _INT8
                changed += 1
    if not quantized:
        raise ValueError(
            "int8 interface changes nothing: no model input or output is stored as quantized int8")
    if not changed:
        raise ValueError(
            "int8 interface changes nothing: every quantized model input and output "
            "is already declared int8")


def plan(ag, mem: Budgets = (), *, chains: bool = True):
    """Cut a loaded graph into stages for the fast budget ``mem[0]`` and the
    slow budget ``mem[1]``. Without a fast budget the graph stays as it is.
    ``chains=False`` leaves out the chains, so tiled stages stay apart."""
    total, slow = _pools(mem)
    planner = _planner(ag, total, slow, chains)
    if total > 0:
        planner.apply(planner.solve(total), total)
    return _with_pools(ag, slow, 0)


def _planner(ag, total: int, slow: int, chains: bool):
    from tigris.analysis.lifetime import compute_lifetimes
    from tigris.analysis.memory import compute_memory_timeline
    from tigris.analysis.planner import Planner
    from tigris.graph.subgraphs import all_graphs

    if not 0 <= ag.peak_memory_bytes <= _UINT32_MAX:
        raise ValueError("Peak activation memory exceeds the uint32 plan-format limit")
    if total > _UINT32_MAX:
        raise ValueError("Fast-memory budget exceeds the uint32 plan-format limit")
    for graph in all_graphs(ag)[1:]:
        compute_memory_timeline(compute_lifetimes(graph))
    return Planner(ag, total, slow, chains=chains)


def _with_pools(ag, slow: int, reserve: int):
    """Record the slow budget and the fast memory held for weights in every graph."""
    from tigris.graph.subgraphs import all_graphs

    for graph in all_graphs(ag):
        graph.budget = replace(graph.budget, slow=slow, fast_reserve=reserve)
    return ag


def _solve_compressed(planner, total: int):
    """The best plan over every size the decompressed weights can take, and that size.

    A size leaves the rest of the pool to the activations and admits the units whose
    weights fit in it. Solving with the activations' share at the low end of a range of
    sizes and the weights' share at its high end bounds every size between, so a range
    whose bound is no better than the best plan found is left out.
    """
    sizes = sorted(planner.reserves())
    _check_reserve(sizes[0], total)
    sizes = [size for size in sizes if size < total]
    best, ranges = None, [(0, len(sizes) - 1)]
    while ranges:
        low, high = ranges.pop()
        solution = planner.solve(total - sizes[low], sizes[high])
        if best is not None and solution.value >= best[0].value:
            continue
        if low == high:
            best = solution, sizes[low]
        else:
            middle = (low + high) // 2
            ranges += [(middle + 1, high), (low, middle)]
    return best


def _check_reserve(reserve: int, total: int) -> None:
    """Refuse a weight reservation that leaves no fast memory for activations."""
    if reserve <= 0 or reserve < total:
        return
    from tigris.utils import fmt_bytes
    if reserve == total:
        # An activation budget of 0 would read as no budget, and nothing would be planned.
        raise ValueError(
            f"no plan written: decompressed weights need all {fmt_bytes(total)} "
            "of fast memory, none is left for activations"
        )
    raise ValueError(
        f"no plan written: decompressed weights need {fmt_bytes(reserve)} "
        f"of fast memory, the budget is {fmt_bytes(total)}"
    )


def _weight_reserve(ag) -> int:
    from tigris.emitters.binary.writer import compressed_weight_reserve_bytes

    try:
        return compressed_weight_reserve_bytes(ag)
    except ValueError as exc:
        raise ValueError(f"Cannot compress the plan: {exc}") from exc


def plan_model(
    model: str | Path,
    mem: Budgets = (),
    *,
    compress: str | None = None,
    input_shapes: dict[str, tuple[int, ...]] | None = None,
    chains: bool = True,
    int8_io: bool = False,
    overwrite_inputs: bool = False,
    stream_input: bool = False,
):
    """Load and plan a model the way ``tigris compile`` does.

    ``mem`` holds the fast pool, then optionally the slow pool; ``int8_io``,
    ``overwrite_inputs`` and ``stream_input`` are as for ``load``. With ``compress="lz4"`` each
    stage's weights are decompressed into fast memory, beside the activations of the stage that
    reads them, and the graph's ``fast_memory_reserve_bytes`` is what they take.
    """
    if compress not in (None, "lz4"):
        raise ValueError(f"unknown weight compression {compress!r}: expected None or 'lz4'")
    ag = load(model, input_shapes, int8_io=int8_io, overwrite_inputs=overwrite_inputs,
              stream_input=stream_input)
    total, slow = _pools(mem)
    if compress is None or total <= 0:
        return plan(ag, mem, chains=chains)
    planner = _planner(ag, total, slow, chains)
    solution, reserve = _solve_compressed(planner, total)
    planner.apply(solution, total - reserve)
    return _with_pools(ag, slow, _weight_reserve(ag))


def reserve_weights(ag) -> None:
    """Reserve fast memory for the decompressed weights of ``ag``'s stages,
    out of its fast budget, for a graph planned without compression whose
    stages were replaced afterwards."""
    if ag.fast_memory_reserve_bytes:
        raise ValueError("the graph already reserves fast memory for its weights")
    reserve = _weight_reserve(ag)
    _check_reserve(reserve, ag.mem_budget)
    ag.budget = replace(ag.budget, fast=ag.mem_budget - reserve, fast_reserve=reserve)
