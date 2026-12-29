"""Planning a model for a memory budget, as ``tigris compile`` plans it.

``plan_model`` loads a model, partitions it into stages and tiles for a fast
budget, and with ``compress="lz4"`` reserves fast memory for the stages'
decompressed weights. Errors are raised as ``ValueError``.
"""

import copy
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


def plan(ag, mem: Budgets = (), *, compress: str | None = None, chains: bool = True):
    """Cut a loaded graph into stages for the fast budget ``mem[0]`` and the
    slow budget ``mem[1]``, unbounded when not given. Without a fast budget the
    graph stays as it is. ``chains=False`` leaves out the chains, so tiled stages
    stay apart; ``compress`` is as for ``plan_model``."""
    total, slow = _pools(mem)
    planner = _planner(ag, total, slow, chains)
    if compress and total > 0:
        solution, reserve = _solve_compressed(planner, total)
        planner.apply(solution, total - reserve)
        return _with_pools(ag, slow, _weight_reserve(ag))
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


def _with_pools(ag, slow: int, reserve: int, shared: int = 0):
    """Record the slow budget, the fast memory held for weights and the RAM both arenas
    share in every graph."""
    from tigris.graph.subgraphs import all_graphs

    for graph in all_graphs(ag):
        graph.budget = replace(graph.budget, slow=slow, fast_reserve=reserve, shared=shared)
    return ag


class SharedRam:
    """Plans of a loaded graph whose fast and slow arena share one RAM.

    `solve` takes any split of up to `total` bytes, or of the unscheduled peak when
    that is more; every graph planned by `plan` starts from a copy of `ag`.
    """

    # Splits a plan is chosen from. Against 128 splits of 14 models, the best of 16 costs
    # up to 1.1 % of the model's multiply-accumulates more, and 0.06 % on average.
    SPLITS = 16

    def __init__(self, ag, total: int = 0, *, compress: str | None = None, chains: bool = True):
        from tigris.analysis.memory import TENSOR_ALIGN, align_up
        from tigris.graph.subgraphs import all_graphs

        self.ag, self.compress, self.align = ag, compress, TENSOR_ALIGN
        planner = _planner(ag, total, 1, chains)
        peak = max(align_up(graph.peak_memory_bytes) for graph in all_graphs(ag))
        self.planner = planner if total >= peak else _planner(ag, peak, 1, chains)
        self.peak = max(peak, TENSOR_ALIGN)

    def _solve(self, fast: int, slow: int):
        """The best plan for this split and the fast bytes its decompressed weights take;
        None when some operator or the weights do not fit."""
        self.planner.limit_slow(max(slow, 1))
        try:
            solution, reserve = (_solve_compressed(self.planner, fast) if self.compress
                                 else (self.planner.solve(fast), 0))
        except ValueError:
            return None
        return None if solution.value[0] else (solution, reserve)

    def _slow_needed(self, fast: int) -> int | None:
        """The least slow memory a plan needs beside `fast`."""
        solved = self._solve(fast, 1)
        return None if solved is None else solved[0].value[1] and solved[0].value[1] + 1

    def smallest(self) -> tuple[int, int] | None:
        """The fast and slow bytes of the smallest total found. More fast memory is taken
        to need no more slow memory, which rules out most splits unsolved."""
        top = self.peak // self.align
        best, ranges = None, [(1, top, self._slow_needed(top * self.align))]
        while ranges:
            low, high, slow = ranges.pop()
            if slow is None:
                continue
            if best is None or high * self.align + slow < sum(best):
                best = high * self.align, slow
            if low < high and low * self.align + slow < sum(best):
                middle = (low + high) // 2
                ranges += [(middle + 1, high, slow), (low, middle, self._slow_needed(middle * self.align))]
        return best

    def plan(self, total: int, *, fallback: bool = True):
        """A copy of the graph planned for `total` bytes: of the splits that fit, the one
        that runs in the least estimated time. When none does, the smallest plan found, or
        None without `fallback`."""
        top = total // self.align * self.align
        needed = self._slow_needed(top) if top else None
        splits = {top}
        if (needed != 0 or self.compress
                or self._solve(top, 1)[0].value[2] > self._solve(self.peak, 1)[0].value[2]):
            room = top - (needed or 0)
            splits |= {room * i // self.SPLITS // self.align * self.align for i in range(1, self.SPLITS + 1)}
        fitting = [(solved[0].value, fast) for fast in splits
                   if fast > 0 and (solved := self._solve(fast, total - fast)) and not solved[0].value[1]]
        if fitting:
            fast = min(fitting)[1]
            slow = total - fast
        elif not fallback:
            return None
        elif (least := self.smallest()) is not None:
            fast, slow = least
            slow = max(slow, total - fast)
        else:
            fast, slow = max(top, self.align), 0
        return self._planned(fast, slow, total)

    def _planned(self, fast: int, slow: int, total: int):
        ag = copy.deepcopy(self.ag)
        planner = _planner(ag, fast, max(slow, 1), self.planner.with_chains)
        solution, reserve = _solve_compressed(planner, fast) if self.compress else (planner.solve(fast), 0)
        planner.apply(solution, fast - reserve)
        return _with_pools(ag, slow, _weight_reserve(ag) if self.compress else 0, total)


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
    """Load and plan a model the way ``tigris compile`` does for a fast and a slow pool.

    ``mem`` holds the fast pool, then optionally the slow pool, unbounded when not
    given; ``SharedRam`` plans for one RAM that holds both. ``int8_io``,
    ``overwrite_inputs`` and ``stream_input`` are as for ``load``. With ``compress="lz4"`` each
    stage's weights are decompressed into fast memory, beside the activations of the stage that
    reads them, and the graph's ``fast_memory_reserve_bytes`` is what they take.
    """
    if compress not in (None, "lz4"):
        raise ValueError(f"unknown weight compression {compress!r}: expected None or 'lz4'")
    ag = load(model, input_shapes, int8_io=int8_io, overwrite_inputs=overwrite_inputs,
              stream_input=stream_input)
    return plan(ag, mem, compress=compress, chains=chains)


def reserve_weights(ag) -> None:
    """Reserve fast memory for the decompressed weights of ``ag``'s stages,
    out of its fast budget, for a graph planned without compression whose
    stages were replaced afterwards."""
    if ag.fast_memory_reserve_bytes:
        raise ValueError("the graph already reserves fast memory for its weights")
    reserve = _weight_reserve(ag)
    _check_reserve(reserve, ag.mem_budget)
    ag.budget = replace(ag.budget, fast=ag.mem_budget - reserve, fast_reserve=reserve)
