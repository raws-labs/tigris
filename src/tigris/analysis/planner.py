"""Planning: cut a graph into the stages and chains that run in the least estimated time.

Every way to run a span of consecutive operators as one unit is an edge of a graph
whose nodes are the positions between operators: a stage that runs whole, one operator
in tiles, or a chain of stages that streams tiles. A plan is a path from the first
position to the last, and the shortest path is the plan. An edge exists only where its
unit fits the fast budget. An operator that fits in no form keeps an edge that counts
as missed, so there is always a plan to report on, and a unit that holds more slow
memory than the slow budget counts its excess.
"""

from copy import copy
from dataclasses import dataclass, field, replace
from functools import cache, partial
from itertools import accumulate, repeat, takewhile
import math
from typing import NamedTuple

import numpy as np

from tigris.analysis.lifetime import RESHAPE_OPS, last_reads, pure_reinterpretations
from tigris.analysis.memory import TENSOR_ALIGN, align_up
from tigris.analysis.partition_spatial import (
    ChainTiles,
    TileCategory,
    _ag_weight_shapes,
    _band_rows_bytes,
    _get_stage_spatial_params,
    _is_stage_tileable,
    _window,
    op_category,
    solve_tile_plan,
)
from tigris.analysis.plan_graph import BUILD_LIMIT_DEFAULTS, _HEIGHT_SPATIAL_OPS
from tigris.analysis.validation import (
    io_in_fast, operator_overwrites, overwrite_leads, overwriting_bands, overwriting_bytes, overwritten_bytes,
    runs_whole, streamed_input, untiled_stage_spill, whole_stage_overwrite, written_in_place,
)
from tigris.graph.ir import AnalyzedGraph, Layout, Stage, TilePlan, UnchainedRun
from tigris.graph.subgraphs import CONTROL_FLOW

# Estimated run time in thousandths of the time one multiply-accumulate takes: for one of
# them, for a byte moved between the pools, for a kernel call, and for a byte of the weights
# that call reads. Fitted to the boards the benchmarks run on, the last to weights in external
# flash behind a cache.
_WORK, _BYTE, _CALL, _WEIGHT = 1_000, 312, 1_000_000, 1_000

_MAX_IO = BUILD_LIMIT_DEFAULTS["TIGRIS_MAX_STAGE_INPUTS"], BUILD_LIMIT_DEFAULTS["TIGRIS_MAX_STAGE_OUTPUTS"]
_MAX_CHAIN = BUILD_LIMIT_DEFAULTS["TIGRIS_MAX_CHAIN_STAGES"]
_MAX_SPATIAL = BUILD_LIMIT_DEFAULTS["TIGRIS_MAX_SPATIAL_OPS_PER_STAGE"]

_Span = tuple[int, int]     # first and last operator of a stage


class _Unit(NamedTuple):
    """An edge: the operators up to `end` run as one unit."""

    end: int
    stages: tuple[_Span, ...]
    cost: int
    slow_bytes: int = 0             # held while the unit runs; 0 without a slow budget
    tile_plan: TilePlan | None = None
    chain_rows: int = 0             # output rows of a chain's tile
    missed: bool = False            # needs more fast memory than there is
    banded: tuple[tuple[int, int, int], ...] = ()   # the operators that may write over an input that
                                    # ends with them: each, what it holds without, what that saves


@dataclass
class Solution:
    """The shortest path of a graph and of the subgraphs its control flow runs."""

    value: tuple[int, int, int, int]    # missed operators, slow bytes over budget, cost, units
    units: list[_Unit]
    subgraphs: list["Solution"] = field(default_factory=list)

    @property
    def slow_peak(self) -> int:
        return max((unit.slow_bytes for unit in self.units), default=0)


class Planner:
    """The edges of one graph, and of its subgraphs, for any fast budget up to `total`."""

    def __init__(self, ag: AnalyzedGraph, total: int, slow: int = 0, *, chains: bool = True,
                 body: bool = False):
        self.ag, self.total, self.slow = ag, total, slow
        self.with_chains, self.body = chains, body
        self.ops = range(len(ag.ops))
        self.birth = {name: lt.birth_step for name, lt in ag.lifetimes.items()}
        self.death = {name: step for name, step in last_reads(ag).items() if name in self.birth}
        self.weight_shapes = _ag_weight_shapes(ag)
        self.alias = pure_reinterpretations(ag)
        self.overwrites = [operator_overwrites(ag, i) for i in self.ops]
        self.leads = cache(partial(overwrite_leads, ag))
        self.band_cost = cache(self._band_cost)
        self.control = {i for i in self.ops if ag.ops[i].op_type in CONTROL_FLOW}
        # A reshape that moves no byte runs no kernel in a stage.
        self.kernel = [not (op.op_type in RESHAPE_OPS and op.outputs[0] in self.alias) for op in ag.ops]
        # A call of its kernel, which goes through the operator's weights once.
        self.call = [runs * (_CALL + _WEIGHT * sum(ag.tensors[name].size_bytes for name in op.inputs
                                                   if name in ag.tensors and ag.tensors[name].is_constant))
                     for runs, op in zip(self.kernel, ag.ops)]
        self.spatial = [op_category(op) in (TileCategory.CONV, TileCategory.POOL) for op in ag.ops]
        self.size = {name: ag.tensors[name].size_bytes for name in self.birth}
        self.spans = np.array([(birth, self.death[name], align_up(self.size[name]))
                               for name, birth in self.birth.items()], np.int64).reshape(-1, 3).T
        # Operators before each position whose rows a stage keeps state for.
        self.rows_before = [0, *accumulate(op.op_type in _HEIGHT_SPATIAL_OPS for op in ag.ops)]
        # Operators before each position that stride past rows they do not read.
        windows = (_window(op, 0, self.weight_shapes) if spatial else (1, 1)
                   for op, spatial in zip(ag.ops, self.spatial))
        self.skips_before = [0, *accumulate(kernel < stride for kernel, stride in windows)]
        self.stage = cache(self._stage)
        self.whole = cache(self._whole)
        self.streams = cache(self._streams)
        self.held = cache(self._held)
        self.held_from = cache(self._held_from)
        self.chains = cache(self._chains)
        self.tiles = cache(self._tiles)
        self.work = cache(self._work)
        self.row_work = cache(self._row_work)
        self.chain_cost = cache(self._chain_cost)
        self.chain_units = cache(self._chain_units)
        self.tiled = cache(self._tiled)
        self.whole_blocks = cache(lambda first: [self.block(unit.stages) for _, unit in self.whole(first)])
        self.chain_blocks = cache(lambda first: [self.block(stages) for stages in self.chains(first)])
        self.block = cache(self._block)
        self.weights = cache(self._weights)
        self.reserves = cache(self._reserves)
        self.subgraphs = [Planner(sub, total, slow, chains=chains, body=True) for sub in ag.subgraphs]
        self.limit_slow(slow)

    def limit_slow(self, slow: int) -> None:
        """Solve for another slow budget; one of 0 cannot follow another, nor the reverse."""
        self.slow = slow
        runs_in = {self.ag.ops[i].attrs[key]: i for i in self.control
                   for key in CONTROL_FLOW[self.ag.ops[i].op_type]}
        for index, sub in enumerate(self.subgraphs):
            # A body shares the slow pool with the tensors its operator holds.
            sub.limit_slow(max(slow - self.held(runs_in[index], runs_in[index]), 1) if slow else 0)

    # Stages

    def _stage(self, first: int, last: int) -> Stage:
        """The stage over a span, without a peak; read, never changed."""
        return _build_stage(self.ag, 0, first, last, self.death, 0, 0)

    def _held(self, first: int, last: int) -> int:
        """Slow bytes held while the span runs as one unit: every tensor alive in it that
        something outside it writes or reads."""
        total = self.held_from(first)[last - first]
        if first in self.control:       # writes every result there, read later or not
            total += sum(align_up(self.size[name]) for name in self.ag.ops[first].outputs
                         if self.death.get(name) == first)
        if first == 0 and not self.body:
            read = {name for op in self.ag.ops for name in op.inputs}
            total += sum(align_up(self.size[name]) for name in self.ag.model_inputs
                         if name in self.birth and name not in read)
        return total

    def _held_from(self, first: int) -> list[int]:
        """By the last operator of a span from `first`, the bytes of the tensors alive in the
        span and outside it."""
        birth, death, size = self.spans
        count = len(self.ops) - first
        inside = (birth >= first) & (death > birth) & (birth < len(self.ops))
        # A tensor written in the span counts until the span holds its last read.
        change = np.bincount(birth[inside] - first, size[inside], count + 1)[:count]
        change -= np.bincount(np.minimum(death[inside] - first, count), size[inside], count + 1)[:count]
        entering = int(size[(birth < first) & (death >= first)].sum())
        return (entering + np.cumsum(change).astype(np.int64)).tolist()

    def _whole(self, first: int) -> list[tuple[int, _Unit]]:
        """The stages from `first` that some budget runs whole, by the fast bytes they need."""
        ag, cost, found = self.ag, _StageCost(self.ag, first, self.overwrites), []
        shared = _SharedCost(self, first) if self.slow and self.alias else None
        loaded: set[str] = set()
        stored: dict[str, int] = {}
        ending: dict[int, list[str]] = {}
        moved = calls = 0
        for last in self.ops[first:]:
            op, peak, tight = ag.ops[last], 0, 0
            if last in self.control:
                if last > first:
                    break
            else:
                peak, tight = cost.extend(last), cost.overwritten_peak()
                if tight > self.total:
                    break
            calls += self.call[last]
            # Only a reshape's shared buffer makes a stage hold more than its peak counts.
            needed = shared.extend(last) if shared else 0
            for name in op.inputs:
                if self.birth.get(name, first) < first and name not in loaded:
                    loaded.add(name)
                    moved += self.size[name]
            for name in op.outputs:
                if self.death.get(name, last) > last:
                    stored[name] = self.size[name]
                    moved += self.size[name]
                    ending.setdefault(self.death[name], []).append(name)
            for name in ending.pop(last, ()):
                moved -= stored.pop(name)
            if last > first and (len(loaded) > _MAX_IO[0] or len(stored) > _MAX_IO[1]):
                continue
            in_place = first == 0 and last == self.ops[-1] and not self.body and self._runs_in_place()
            for held in dict.fromkeys((peak, tight)):
                if held <= self.total:
                    spilled = shared.spilled(last, held, in_place) if needed > held else 0
                    slow = self._whole_slow(first, last, spilled, in_place) if self.slow else 0
                    found.append((held, _Unit(
                        last, ((first, last),), calls + (0 if in_place else moved * _BYTE), slow,
                        banded=cost.above(held))))
            if last in self.control:
                break
        return found

    def _overwritten(self, step: int, saved: int) -> str:
        return next(name for name, less in self.overwrites[step].items() if less == saved)

    def _bands(self, step: int, held: int, saved: int, budget: int) -> tuple[int, int]:
        """How often an operator of a stage that runs whole is called, and the fast bytes that
        takes: once where the `held` bytes fit, else in bands over the input that saves `saved`."""
        if held <= budget:
            return 1, held
        ag = self.ag
        name = self._overwritten(step, saved)
        lead = self.leads(step)[name]
        size, out = (align_up(ag.tensors[n].size_bytes) for n in (name, ag.ops[step].outputs[0]))
        bands, rows = overwriting_bands(ag, step, name, lead, budget - held + out)
        return bands, held - size - out + overwriting_bytes(ag, step, name, lead, rows)

    def _banded(self, unit: _Unit, budget: int) -> tuple[_Unit]:
        """A stage whose operators write over their inputs, with what their bands cost."""
        over = takewhile(lambda each: each[1] > budget, unit.banded)
        return (unit._replace(cost=unit.cost + sum(self.band_cost(each, budget) for each in over)),)

    def _band_cost(self, operator: tuple[int, int, int], budget: int) -> int:
        """The cost of the calls a banded operator takes beyond one, and of moving the input
        above its output."""
        step, held, saved = operator
        moved = self.size[self._overwritten(step, saved)]
        return (self._bands(step, held, saved, budget)[0] - 1) * self.call[step] + moved * _BYTE

    def _whole_slow(self, first: int, last: int, spilled: int, in_place: bool) -> int:
        """Slow bytes held while a stage runs whole and its operators spill `spilled`."""
        if in_place:
            return spilled
        slow = self.held(first, last) + spilled
        if self.ag.overwrite_inputs:      # whole_stage_overwrite over the span
            birth, death, size = self.spans
            ended = size[(birth < first) & (death >= first) & (death <= last)].sum()
            stored = size[(birth >= first) & (birth <= last) & (death > last)].sum()
            slow -= min(int(ended), int(stored) + spilled)
        return slow

    def _runs_in_place(self) -> bool:
        """Whether one stage over the graph keeps the model inputs and outputs in fast memory."""
        return io_in_fast(replace(self.ag, stages=[self.stage(0, self.ops[-1])]))

    def _tiled(self, first: int, budget: int, *, whole_rows: bool = False) -> _Unit:
        """One operator in tiles."""
        ag, stage = self.ag, self.stage(first, first)
        moved = sum(self.size[name] for name in (*stage.input_tensors, *stage.output_tensors))
        plan = solve_tile_plan(ag, stage, budget, whole_rows=whole_rows)
        runs = plan is not None and plan.tileable and 0 < plan.tiled_peak_bytes <= budget
        tiled = replace(stage, tile_plan=plan)
        pair = written_in_place(ag, tiled, budget) if runs and self.slow else None
        # The runtime runs an operator whose inputs and outputs fit together in one pass.
        whole = runs and runs_whole(ag, tiled, budget)
        slow = self.held(first, first) if self.slow else 0
        if pair is not None:
            slow -= align_up(self.size[pair[1]])
        elif whole and self.slow:
            spilled = untiled_stage_spill(ag, tiled, budget, overwrites=self.overwrites)
            slow += spilled - whole_stage_overwrite(ag, tiled, self.death, spilled)
        elif runs and self.slow:
            slow -= self._saved([tiled], budget)
        tiles, again = (plan.num_tiles, plan.overhead_bytes) if runs and not whole else (1, 0)
        return _Unit(first, ((first, first),),
                     self.call[first] * tiles + (moved + again) * _BYTE,
                     slow, plan, missed=not runs)

    # Chains

    def _streams(self, first: int, last: int) -> bool:
        """Whether a stage over the span can be a member of a chain."""
        stage = self.stage(first, last)
        # A tile loads the same rows of every input, so one that joins behind a
        # window with another height cannot stream.
        heights = {self.ag.tensors[name].shape[2:3] for name in stage.input_tensors}
        return (len(stage.input_tensors) <= _MAX_IO[0] and len(stage.output_tensors) <= _MAX_IO[1]
                and len(heights) == 1 and _is_stage_tileable(self.ag, stage))

    def _chains(self, first: int, end: int | None = None) -> list[tuple[_Span, ...]]:
        """The chains that start at `first`, one per operator one can end at: those that some
        budget fits, or with `end` all up to that operator.

        A chain is cut wherever a single tensor crosses. More stages never compute more: a
        stage recomputes its shared rows on a tile that reaches the edge of any of its
        inputs. Only the first stage loads from slow memory, and only the last stage's
        outputs are stored there, so nothing else may enter or leave. A chain of more stages
        than the runtime takes merges the two with the least work.
        """
        ag, found = self.ag, []
        if any(ag.tensors[name].layout is not Layout.SPATIAL or len(ag.tensors[name].shape) != 4
               for name in self.stage(first, first).input_tensors):
            return found
        done: list[_Span] = []
        start, live = first, {}         # of the stage being grown; tensors by the operator that writes them
        for last in self.ops[first:end + 1 if end is not None else None]:
            op = ag.ops[last]
            if op_category(op) in (TileCategory.UNTILEABLE, TileCategory.UPSAMPLE):
                break
            if any(self.birth.get(name, first) < first for name in op.inputs):
                done, start = [], first     # the first stage has to reach this operator
            if not self._keeps_rows(start, last):
                break
            live.update((name, last) for name in op.outputs if name in self.birth)
            live = {name: born for name, born in live.items() if self.death[name] > last}
            # The last stage stores every tensor read later, so it starts early enough to write them all.
            oldest = min(live.values(), default=last)
            before = [span for span in done if span[1] < oldest]
            begin = before[-1][1] + 1 if before else first if done and done[0][1] >= oldest else start
            if not self._keeps_rows(begin, last) or not self.streams(begin, last):
                continue
            if before:
                found.append((*before, (begin, last)))
                # A longer chain holds every buffer of a shorter one.
                if end is None and self.tiles(found[-1]).fast_bytes(1) > self.total:
                    break
            if begin == start and len(live) == 1 and not live.keys() & set(ag.model_outputs):
                done.append((start, last))
                start = last + 1
                if len(done) == _MAX_CHAIN and not self._merge(done):
                    break
        return found

    def _keeps_rows(self, first: int, last: int) -> bool:
        """Whether a chain's stage may hold the span's operators under the default build limits."""
        return self.rows_before[last + 1] - self.rows_before[first] <= _MAX_SPATIAL

    def _merge(self, stages: list[_Span]) -> bool:
        """Merge the neighbors with the least work; False when no two make one stage."""
        pairs = [i for i in range(len(stages) - 1)
                 if self._keeps_rows(stages[i][0], stages[i + 1][1])
                 and self.streams(stages[i][0], stages[i + 1][1])]
        if not pairs:
            return False
        i = min(pairs, key=lambda i: min(self.work(stages[i]), self.work(stages[i + 1])))
        stages[i:i + 2] = [(stages[i][0], stages[i + 1][1])]
        return True

    def _work(self, span: _Span) -> int:
        return sum(self.row_work(i) * int(self.ag.tensors[self.ag.ops[i].outputs[0]].shape[2])
                   for i in self.ops[span[0]:span[1] + 1])

    def _row_work(self, index: int) -> int:
        """Multiply-accumulates in one output row of a chained operator."""
        op, ag = self.ag.ops[index], self.ag
        batch, channels, _, width = ag.tensors[op.outputs[0]].shape
        category = op_category(op)
        each = 1
        if category is TileCategory.CONV:
            each = math.prod(self.weight_shapes[op.inputs[1]]) // channels
        elif category is TileCategory.POOL:
            each = math.prod(op.attrs.get("kernel_shape", (1,)))
        return batch * channels * width * each

    def _chain_cost(self, stages: tuple[_Span, ...], rows: int) -> int:
        """Cost of a chain in tiles of `rows` output rows, less the work every plan does."""
        ag = self.ag
        ends = self.stage(*stages[-1]).output_tensors
        height = int(ag.tensors[ends[0]].shape[2])
        low = np.arange(0, height, rows)
        high = np.minimum(low + rows, height)
        buffered = any(kernel > stride for kernel, stride in (
            _get_stage_spatial_params(ag, self.stage(*span), self.weight_shapes) for span in stages))
        work = calls = 0
        for span in reversed(stages):
            whole = np.full(len(low), not buffered)     # tiles that compute every row they need
            computed = []
            for i in reversed(self.ops[span[0]:span[1] + 1]):
                op, out = ag.ops[i], ag.tensors[ag.ops[i].outputs[0]]
                # The rows the last tile left in the line buffer.
                kept = np.zeros_like(low)
                kept[1:] = np.clip(high[:-1] - low[1:], 0, np.minimum(high - low, np.roll(high - low, 1))[1:])
                if len(op.outputs) > 1 or out.shape[0] != 1:
                    kept[:] = 0
                computed.append((self.row_work(i), self.call[i], int(out.shape[2]), high - low, kept))
                if op.op_type == "Concat":
                    whole[:] = True
                if self.spatial[i]:
                    kernel, stride = _window(op, 0, self.weight_shapes)
                    pad = int((op.attrs.get("pads") or (0,))[0])
                    extent = int(ag.tensors[op.inputs[0]].shape[2])
                    low, high = low * stride - pad, (high - 1) * stride - pad + kernel
                    whole |= (low < 0) | (high > extent)
                    low, high = np.maximum(low, 0), np.minimum(high, extent)
            for unit, call, full, needed, kept in computed:
                needed = np.where(whole, needed, needed - kept)
                work += unit * (int(needed.sum()) - full)
                calls += int(np.count_nonzero(needed)) * call
        moved = sum(_band_rows_bytes(ag.tensors[name], int(n)) for n in high - low
                    for name in self.stage(*stages[0]).input_tensors)
        moved += sum(ag.tensors[name].size_bytes for name in ends)
        return work * _WORK + moved * _BYTE + calls

    def _tiles(self, stages: tuple[_Span, ...]) -> ChainTiles:
        return ChainTiles(self.ag, [self.stage(*span) for span in stages])

    def _skips_rows(self, first: int, last: int) -> bool:
        """Whether an operator of the span strides past rows it does not read."""
        return self.skips_before[last + 1] > self.skips_before[first]

    # Compressed weights

    def _weights(self) -> list[tuple[int, int, int]]:
        """Per operator, the bytes of its weights in a decompressed block, and the first and
        last operator that read one of them."""
        from tigris.emitters.binary.writer import NO_WEIGHT, WEIGHT_ALIGN, _operator_weights, \
            _serialized_weights, _StringTable

        index, stored = _serialized_weights(self.ag, _StringTable())
        tensors = {name for name, info in self.ag.tensors.items() if not info.is_constant}
        readers: dict[int, list[int]] = {}
        for i, op in enumerate(self.ag.ops):
            weight, bias, constants = _operator_weights(op, index, tensors)
            for read in {weight, bias, *(constants or ())} - {NO_WEIGHT}:
                readers.setdefault(read, []).append(i)
        table = [(0, i, i) for i in self.ops]
        for read, by in readers.items():
            size = align_up(len(stored[read][0]), WEIGHT_ALIGN)
            for i in by:        # counted once, at its first reader
                held, low, high = table[i]
                table[i] = held + (size if i == by[0] else 0), min(low, by[0]), max(high, by[-1])
        return table

    def _block(self, stages: tuple[_Span, ...]) -> float:
        """The bytes of the decompressed weights of a unit's stages; no size when a stage
        reads one that another reads too."""
        total = 0
        for first, last in stages:
            table = self.weights()[first:last + 1]
            if min(low for _, low, _ in table) < first or max(high for _, _, high in table) > last:
                return math.inf
            total += align_up(sum(held for held, _, _ in table))
        return total

    def _reserves(self) -> set[int]:
        """The sizes the decompressed weights of a unit can take in a plan."""
        least = max((size for i in self.ops if (size := self.block(((i, i),))) < math.inf), default=0)
        sizes = {least}
        for first in self.ops:
            sizes.update(self.block(unit.stages) for peak, unit in self.whole(first)
                         if peak <= self.total - least)
            if self.with_chains:
                sizes.update(map(self.block, self.chains(first)))
        for sub in self.subgraphs:
            needed = sub.reserves()
            sizes |= needed
            least = max(least, min(needed))
        return {size for size in sizes if least <= size < math.inf}

    # The shortest path

    def _saved(self, group: list[Stage], budget: int) -> int:
        """Slow bytes a unit that runs in bands does without: its streamed input,
        or what its output shares with its input."""
        name = streamed_input(self.ag, group, self.death, budget)
        return align_up(self.size[name]) if name else overwritten_bytes(self.ag, group, self.death)

    def _below_whole(self, first: int, budget: int) -> int:
        """The budget, or less where the operator's inputs and outputs would fit it together."""
        stage = self.stage(first, first)
        whole = sum(align_up(self.size[name]) for name in {*stage.input_tensors, *stage.output_tensors})
        return min(budget, whole - TENSOR_ALIGN)

    def _streams_input(self, unit: _Unit, budget: int) -> bool:
        stages = [replace(self.stage(*span), tile_plan=unit.tile_plan) for span in unit.stages]
        return not unit.missed and streamed_input(self.ag, stages, self.death, budget) is not None

    def _units(self, first: int, budget: int, reserve: int | None):
        """The edges that start at `first`; those that stream the model input, where it is
        to be streamed and any does."""
        if first == 0 and self.ag.stream_input and not self.body:
            streaming = [(unit, exact) for unit, exact in self._edges(first, budget, reserve, banded=True)
                         if self._streams_input(unit, budget)]
            if streaming:
                return streaming
        return self._edges(first, budget, reserve)

    def _edges(self, first: int, budget: int, reserve: int | None, *, banded: bool = False):
        """The edges that start at `first`, without the stages that run whole if `banded`;
        with `reserve`, those whose weights fit in it. Each is a unit and None, or a unit that
        costs and holds no more than any unit of the function beside it returns."""
        whole = {}      # the slow bytes of the stages that run whole, by their last operator
        if not banded:
            for (peak, unit), block in zip(self.whole(first), self.whole_blocks(first) if reserve is not None
                                           else repeat(0)):
                if peak <= budget and (reserve is None or block <= reserve or unit.end == first):
                    if unit.banded and unit.banded[0][1] <= budget:
                        continue        # as the stage that overwrites nothing
                    whole[unit.end] = unit.slow_bytes
                    if unit.banded:
                        least = unit._replace(cost=unit.cost + self.band_cost(unit.banded[0], budget))
                        yield least, partial(self._banded, unit, budget)
                    else:
                        yield unit, None
        chains = self.chains(first) if self.with_chains else ()
        for stages, block in zip(chains, self.chain_blocks(first) if reserve is not None else repeat(0)):
            if reserve is not None and block > reserve or not (rows := self.tiles(stages).largest(budget)):
                continue
            end = stages[-1][1]
            slow = (self.held(first, end) - self._saved([self.stage(*span) for span in stages], budget)
                    if self.slow else 0)
            # A chain does no less than a stage that runs whole, unless a stride skips rows.
            if whole.get(end, slow + 1) > slow or self._skips_rows(first, end):
                # Tiles read, compute and call no less than one of the whole height.
                height = self.tiles(stages).output_height
                yield (_Unit(end, stages, self.chain_cost(stages, height)
                             + (-(-height // rows) - 1) * max(self.call[end], _CALL),
                             slow), partial(self.chain_units, stages, rows, slow))
        if banded:
            yield self.tiled(first, self._below_whole(first, budget), whole_rows=True), None
        elif not whole:
            stage = self.stage(first, first)
            sizes = [self.size[name] for name in (*stage.input_tensors, *stage.output_tensors)]
            slow = max(self.held(first, first) - sum(map(align_up, sizes)), 0) if self.slow else 0
            yield (_Unit(first, ((first, first),), self.call[first] + sum(sizes) * _BYTE, slow),
                   lambda: (self.tiled(first, budget),))

    def _chain_units(self, stages: tuple[_Span, ...], rows: int, slow: int) -> list[_Unit]:
        """A chain in tiles of up to `rows` output rows, at each height worth trying."""
        # Shorter tiles only help where a stride skips rows: those between two tiles stay uncomputed.
        first, end = stages[0][0], stages[-1][1]
        return [_Unit(end, stages, self.chain_cost(stages, each), slow, chain_rows=each)
                for each in range(rows, 0, -1 if self._skips_rows(first, end) else -rows)]

    def solve(self, budget: int, reserve: int | None = None) -> Solution:
        """The shortest path with `budget` fast bytes for activations and, with compressed
        weights, `reserve` more for each unit's weights."""
        subgraphs = [sub.solve(budget, reserve) for sub in self.subgraphs]
        count = len(self.ops)
        best = [(0, 0, 0, 0)] * (count + 1)
        choice: list[_Unit | None] = [None] * count
        for first in reversed(self.ops):
            value = None
            op = self.ag.ops[first]
            inner = max((subgraphs[op.attrs[key]].slow_peak for key in CONTROL_FLOW.get(op.op_type, ())),
                        default=0)
            for unit, exact in self._units(first, budget, reserve):
                missed, over, cost, units = best[unit.end + 1]

                def after(unit):
                    held = unit.slow_bytes + inner - self.slow if self.slow else 0
                    return missed + unit.missed, max(over, held), cost + unit.cost, units + 1

                candidate = after(unit)
                if value is not None and candidate >= value:
                    continue
                for each in exact() if exact else (unit,):
                    candidate = after(each) if exact else candidate
                    if value is None or candidate < value:
                        value, choice[first] = candidate, each._replace(slow_bytes=each.slow_bytes + inner)
            best[first] = value
        path, first = [], 0
        while first < count:
            path.append(choice[first])
            first = path[-1].end + 1
        missed, over, cost, units = best[0]
        return Solution((missed + sum(sub.value[0] for sub in subgraphs), over,
                         cost + sum(sub.value[2] for sub in subgraphs),
                         units + sum(sub.value[3] for sub in subgraphs)), path, subgraphs)

    def apply(self, solution: Solution, budget: int, ag: AnalyzedGraph | None = None) -> None:
        """Write a solution's stages, tiles and chains to the graph, or to `ag`, a copy of it."""
        ag = ag or self.ag
        ag.budget = replace(ag.budget, fast=budget)
        ag.stages, ag.unchained = [], []
        for unit in solution.units:
            head = len(ag.stages)
            for first, last in unit.stages:
                cost = _StageCost(ag, first, self.overwrites)
                peak = max(cost.extend(step) for step in self.ops[first:last + 1])
                if unit.banded:
                    # The runtime gives a stage its peak, so it holds what the widest bands take.
                    peak = max(cost.overwritten_peak(), *(self._bands(*each, budget)[1] for each in unit.banded))
                stage = _build_stage(ag, len(ag.stages), first, last, self.death, budget, peak)
                # A refusal names its stage, which has its number only now.
                stage.tile_plan = solve_tile_plan(ag, stage, budget) if unit.missed else copy(unit.tile_plan)
                if unit.chain_rows:
                    stage.chain_id, stage.chain_len = head, len(unit.stages)
                ag.stages.append(stage)
                for step in stage.op_indices:
                    ag.ops[step].stage = stage.stage_id
            if unit.chain_rows:
                ag.stages[head].chain_tile_h = unit.chain_rows
                # Keep the rows two tiles share instead of computing them twice.
                ag.stages[head].line_buffered = any(kernel > stride for kernel, stride in (
                    _get_stage_spatial_params(ag, stage, self.weight_shapes) for stage in ag.stages[head:]))
        if self.with_chains:
            self._report_unchained(ag, budget)
        for sub, plan, graph in zip(self.subgraphs, solution.subgraphs, ag.subgraphs):
            sub.apply(plan, budget, graph)

    def _report_unchained(self, ag: AnalyzedGraph, budget: int) -> None:
        """Name the neighboring stages that only a larger fast budget would chain."""
        for a, b in zip(ag.stages, ag.stages[1:]):
            if a.chain_len or b.chain_len:
                continue
            end = b.op_indices[-1]
            chain = next((c for c in self._chains(a.op_indices[0], end) if c[-1][1] == end), None)
            if chain is None or (needed := self.tiles(chain).fast_bytes(1)) <= budget:
                continue
            passed = sum(ag.tensors[name].size_bytes for name in a.output_tensors)
            if ag.unchained and ag.unchained[-1].stages[-1] == a.stage_id:
                run = ag.unchained[-1]
                ag.unchained[-1] = UnchainedRun([*run.stages, b.stage_id], run.slow_bytes + passed,
                                                min(run.smallest_chain_bytes, needed))
            else:
                ag.unchained.append(UnchainedRun([a.stage_id, b.stage_id], passed, needed))


class _StageCost:
    """The fast bytes a candidate stage holds, grown one op at a time.

    Mirrors the executor's stage loop, which loads the stage inputs from the
    slow pool, allocates each op output as it runs, frees a tensor after its
    last read inside the stage, spills the stage outputs and then resets the
    fast arena. Nothing survives that reset, so a tensor produced before the
    stage and consumed after it costs the stage nothing: it sits in the slow
    pool throughout. Summing the graph-wide live set instead charges the stage
    for those bytes and cuts long before it has to.

    A tensor produced inside the stage is held from its own step until its
    last read, or until the end of the stage when something later reads it. A
    stage input is held from the start of the stage until its last read.

    `overwrites` holds, for each operator, the bytes it saves by writing over
    each input that could end with it.
    """

    def __init__(self, ag: AnalyzedGraph, start: int, overwrites: list[dict[str, int]]) -> None:
        self._ag = ag
        self._overwrites = overwrites
        self._saving: dict[int, dict[str, int]] = {}
        self._start = start
        self._bytes_at = np.zeros(len(ag.ops) - start, np.int64)
        self._saved_at = np.zeros_like(self._bytes_at)
        self._produced_open = 0
        self._dying: dict[int, int] = {}
        self._input_covered: dict[str, int] = {}
        self._storage: dict[str, str] = {}
        self.peak = 0

    def _size(self, name: str) -> int | None:
        lt = self._ag.lifetimes.get(name)
        if lt is None:
            return None
        # A boundary reload materializes even a graph-wide reshape alias.
        size = lt.size_bytes
        if size == 0 and lt.birth_step < self._start:
            size = self._ag.tensors[name].size_bytes
        return align_up(size)

    def _charge(self, first: int, last: int, size: int) -> None:
        steps = self._bytes_at[first - self._start:last - self._start + 1]
        steps += size
        self.peak = max(self.peak, int(steps.max()))

    def extend(self, step: int) -> int:
        """Add one op and return the candidate stage's peak."""
        op = self._ag.ops[step]

        # Tensors produced earlier in the stage stop costing once nothing
        # reads them again; the rest are held to the end of the stage.
        self._produced_open -= self._dying.pop(step - 1, 0)
        for name in op.outputs:
            size = self._size(name)
            if size is None:
                continue
            if size == 0 and op.op_type in RESHAPE_OPS:
                source = next(n for n in op.inputs if n in self._ag.lifetimes)
                self._storage[name] = self._storage.get(source, source)
            self._produced_open += size
            death = self._ag.lifetimes[name].death_step
            self._dying[death] = self._dying.get(death, 0) + size
        self._charge(step, step, self._produced_open)

        # A stage input is loaded at the start of the stage, so a later read
        # widens what it has already cost, back to the first op.
        for name in op.inputs:
            name = self._storage.get(name, name)
            size = self._size(name)
            if size is None:
                continue
            if self._ag.lifetimes[name].birth_step >= self._start:
                continue
            covered = self._input_covered.get(name)
            if covered is not None and covered < step:
                self._save(covered, name, 0)     # read again, so it did not end there
            first = self._start if covered is None else covered + 1
            if first <= step:
                self._charge(first, step, size)
            self._input_covered[name] = step

        for name, saved in self._overwrites[step].items():
            name = self._storage.get(name, name)
            lt = self._ag.lifetimes.get(name)
            if lt is not None and (lt.birth_step < self._start or lt.death_step == step):
                self._save(step, name, saved)
        return self.peak

    def _save(self, step: int, name: str, saved: int) -> None:
        by_name = self._saving.setdefault(step, {})
        by_name[name] = saved
        self._saved_at[step - self._start] = max(by_name.values())

    def overwritten_peak(self) -> int:
        """The peak when every operator writes over an input that ends with it."""
        return int((self._bytes_at - self._saved_at).max())

    def above(self, held: int) -> tuple[tuple[int, int, int], ...]:
        """The operators that hold more than `held` bytes beside their inputs, with those bytes
        and what writing over an input saves, the largest first."""
        return () if held >= self.peak else tuple(sorted(
            ((self._start + int(at), int(self._bytes_at[at]), int(self._saved_at[at]))
             for at in np.flatnonzero(self._bytes_at > held)), key=lambda each: -each[1]))


class _SharedCost:
    """The most a stage that runs whole holds when nothing spills and operators
    write over inputs that end with them, counted as untiled_stage_spill does: a
    reshape that moves no byte shares its source's buffer. Grown one operator at a time.
    With less fast memory than that, `spilled` tells what lands in slow memory."""

    def __init__(self, planner: Planner, start: int) -> None:
        self._planner, self._start = planner, start
        self._bytes_at = np.zeros(len(planner.ops) - start, np.int64)
        self._saved_at = np.zeros_like(self._bytes_at)
        self._savings: dict[int, dict[str, int]] = {}
        self._until: dict[str, int] = {}   # buffer -> first position it no longer holds
        self._loaded: dict[str, int] = {}
        self._runs: dict[int, tuple] = {}  # fast bytes -> how far a run is, what it holds and spilled

    def _hold(self, name: str, begin: int, end: int, at: int) -> None:
        begin = max(begin, self._until.get(name, 0))
        if begin < end:
            if begin < at or name in self._until and begin == at:
                self._runs.clear()      # held where the runs had let it go
            self._bytes_at[begin:end] += align_up(self._planner.size[name])
            self._until[name] = end
            if name in self._savings.get(begin - 1, ()):    # held on, so it did not end there
                self._save(begin - 1, name, 0)

    def _save(self, at: int, name: str, saved: int) -> None:
        by_name = self._savings.setdefault(at, {})
        by_name[name] = saved
        self._saved_at[at] = max(by_name.values())

    def extend(self, step: int) -> int:
        planner, at = self._planner, step - self._start
        op = planner.ag.ops[step]
        for name in (*op.inputs, *op.outputs):
            if name not in planner.birth:
                continue
            root, end = planner.alias.get(name, name), at + 1
            if planner.birth[name] < self._start and name not in self._loaded:
                self._loaded[name] = align_up(planner.size[name])
                self._runs.clear()
            if planner.birth[name] >= self._start:
                end = planner.death[name] - self._start + 1
            elif root != name:
                self._hold(name, 0, len(self._bytes_at), at)    # loaded on its own, held to the end
                if root not in self._until:
                    continue
            self._hold(root, max(planner.birth[root] - self._start, 0), end, at)
        for name, saved in planner.overwrites[step].items():
            root = planner.alias.get(name, name)
            if self._until.get(root) == at + 1:
                self._save(at, root, saved)
        return int((self._bytes_at - self._saved_at)[:at + 1].max())

    def spilled(self, last: int, held: int, outputs: bool) -> int:
        """untiled_stage_spill of the stage up to `last` with `held` fast bytes, its outputs
        counted if `outputs`. Goes on from the last call unless the stage now holds more
        where that one has been."""
        planner = self._planner
        begin, live, used, spills = self._runs.get(held) or (
            self._start, dict(self._loaded), sum(self._loaded.values()), [])
        for step in range(begin, last + 1):
            op, end = planner.ag.ops[step], step - self._start + 1
            for name in op.outputs:
                if name not in planner.birth or name in planner.alias:
                    continue
                size = align_up(planner.size[name])
                over = used + size - held
                if over > 0:
                    roots = ((planner.alias.get(source, source), saved)
                             for source, saved in planner.overwrites[step].items())
                    over -= max((saved for root, saved in roots
                                 if root in live and self._until[root] == end), default=0)
                if over > 0:
                    spills.append((planner.death[name], size))
                else:
                    live[name] = size
                    used += size
            for name in (*op.inputs, *op.outputs):
                root = planner.alias.get(name, name)
                if self._until.get(root) == end:
                    used -= live.pop(root, 0)
        self._runs[held] = last + 1, live, used, spills
        return sum(size for death, size in spills if outputs or death <= last)


def _build_stage(
    ag: AnalyzedGraph,
    stage_id: int,
    start: int,
    end: int,
    tensor_death: dict[str, int],
    budget: int,
    peak: int,
) -> Stage:
    """Build a Stage object with input/output tensor accounting."""
    op_indices = list(range(start, end + 1))

    # Tensors produced inside this stage
    produced_in_stage: set[str] = set()
    for step in op_indices:
        for out in ag.ops[step].outputs:
            if out and out in ag.lifetimes:
                produced_in_stage.add(out)

    # Tensors consumed inside this stage
    consumed_in_stage: set[str] = set()
    for step in op_indices:
        for inp in ag.ops[step].inputs:
            if inp and inp in ag.lifetimes:
                consumed_in_stage.add(inp)

    # Stage inputs: consumed but not produced here (must be loaded from slow mem)
    input_tensors = sorted(consumed_in_stage - produced_in_stage)

    # Stage outputs: produced here but consumed after this stage ends (must be spilled)
    output_tensors: list[str] = []
    for name in sorted(produced_in_stage):
        death = tensor_death.get(name, -1)
        if death > end:
            output_tensors.append(name)

    warnings: list[str] = []
    if peak > budget:
        warnings.append(
            f"Stage {stage_id} peak ({peak:,} bytes) exceeds budget "
            f"({budget:,} bytes). Needs tiled streaming."
        )

    return Stage(
        stage_id=stage_id,
        op_indices=op_indices,
        input_tensors=input_tensors,
        output_tensors=output_tensors,
        peak_bytes=peak,
        warnings=warnings,
    )
