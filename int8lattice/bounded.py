"""Compile-time bounded scheduling for calibrated INT8 residual graphs.

The planner promises, without seeing any runtime sample, either a reusable
schedule whose activation workspace peak and per-sample operator execution
count stay inside explicit device limits, or a clear rejection.

Only integer activation codes occupy workspace: every INT8 code counts as one
byte. Weights, quantization scales and single-element scalar accumulators are
exempt. A schedule step charges all of its operands and its complete output
alongside every intermediate, output or extra activation copy still in use.
"""

from dataclasses import dataclass

from .compiler import compile_graph
from .topology import dependencies

MAX_REACHABLE_OPERATORS = 12


class BudgetExceeded(ValueError):
    """Raised at compile time when no schedule fits the two device limits."""


@dataclass(frozen=True)
class WorkspaceEvent:
    """One deterministic workspace allocation or release, independently re-runnable."""

    kind: str
    name: str
    offset: int
    size: int


@dataclass(frozen=True)
class SlotStep:
    name: str
    sources: tuple
    kernel: object
    source_slots: tuple
    output_slot: int


@dataclass(frozen=True)
class BoundedAudit:
    workspace_peak_bytes: int
    arena_bytes: int
    activation_byte_budget: int
    workspace_within_budget: bool
    execution_count: int
    operator_budget: int
    executions_within_budget: bool
    operator_executions: object
    events_match_steps: bool


@dataclass(frozen=True)
class BoundedPlan:
    plan: object
    events: tuple
    steps: tuple
    workspace_peak_bytes: int
    arena_bytes: int
    execution_count: int
    operator_executions: object
    activation_byte_budget: int
    operator_budget: int

    @property
    def graph(self):
        return self.plan.graph

    @property
    def input_params(self):
        return self.plan.input_params

    def audit(self):
        """Independently re-derive every public bound from the recorded events."""
        replayed_peak = live_byte_peak(self.events)
        replayed_arena = simulate_allocation(self.events)
        counts = {}
        for step in self.steps:
            counts[step.name] = counts.get(step.name, 0) + 1
        return BoundedAudit(
            workspace_peak_bytes=replayed_peak,
            arena_bytes=replayed_arena,
            activation_byte_budget=self.activation_byte_budget,
            workspace_within_budget=replayed_peak <= self.activation_byte_budget,
            execution_count=len(self.steps),
            operator_budget=self.operator_budget,
            executions_within_budget=len(self.steps) <= self.operator_budget,
            operator_executions=dict(counts),
            events_match_steps=dict(counts) == dict(self.operator_executions),
        )

    def predict(self, sample):
        from .bounded_run import run_bounded
        return run_bounded(self, sample)


class _FreeList:
    """Deterministic compact best-fit allocator over a contiguous byte arena.

    Allocation reuses the smallest freed region that fits and only extends the
    arena when none fits. Releasing coalesces adjacent free regions. This keeps
    the physical arena capacity at the high-water mark of simultaneously live
    activation bytes (the budgeted quantity), rather than summing per-width
    peaks that never coexist in time.
    """

    def __init__(self, free=None, peak=0):
        self.free = [] if free is None else [tuple(segment) for segment in free]
        self.peak = peak

    @property
    def layout(self):
        return tuple(self.free)

    def allocate(self, size):
        chosen = None
        for index, (offset, length) in enumerate(self.free):
            if length >= size and (chosen is None or (length, offset) < (chosen[1], chosen[0])):
                chosen = (offset, length, index)
        if chosen is None:
            offset = self.peak
            self.peak += size
            return offset
        offset, length, index = chosen
        del self.free[index]
        if length > size:
            self._insert((offset + size, length - size))
        return offset

    def release(self, offset, size):
        self._insert((offset, size))
        merged = []
        for segment in self.free:
            if merged and merged[-1][0] + merged[-1][1] == segment[0]:
                previous = merged.pop()
                segment = (previous[0], previous[1] + segment[1])
            merged.append(segment)
        self.free = merged

    def _insert(self, segment):
        self.free.append(segment)
        self.free.sort()


def simulate_allocation(events):
    """Replay concrete workspace events and return the physical arena size.

    Independently verifies that every allocation lands in a non-overlapping
    byte range and every release matches a currently held allocation.
    """
    held = {}
    high_water = 0
    for event in events:
        interval = (event.offset, event.offset + event.size)
        if event.kind == 'alloc':
            for other_offset, other_end in held.values():
                if event.offset < other_end and other_offset < event.offset + event.size:
                    raise AssertionError('workspace allocations overlap')
            held[(event.name, event.offset)] = interval
            high_water = max(high_water, interval[1])
        else:
            if held.pop((event.name, event.offset), None) != interval:
                raise AssertionError('workspace release does not match a live allocation')
    return high_water


def live_byte_peak(events):
    """Maximum sum of bytes held by simultaneously live activation tensors."""
    return max(event_totals(events))


def event_totals(events):
    """Running total of live activation bytes after each public workspace event."""
    totals = []
    live = {}
    total = 0
    for event in events:
        key = (event.name, event.offset)
        if event.kind == 'alloc':
            live[key] = event.size
            total += event.size
        else:
            total -= live.pop(key)
        totals.append(total)
    return tuple(totals)


def _search_actions(names, sizes, sources, output, byte_budget, step_budget):
    """Exact breadth-first search over live tensors and the real allocator.

    Each frontier state records the live set, free-list layout, physical arena
    high-water mark, live-activation byte peak (the budgeted quantity: every
    live intermediate, output and extra copy at one byte per integer code),
    executed-step count and a parent pointer. Execute edges run an operator
    whose sources are all live and place the complete output through the
    deterministic free-list allocator; release edges return one tensor's slot
    at no execution cost. For identical (live set, allocator) layouts only
    Pareto-optimal arrivals on step count and live peak survive. Breadth-first
    order makes the first output arrival the fewest-execution feasible
    schedule. At most twelve reachable operators keep the search bounded.
    """
    order = {name: index for index, name in enumerate(names)}

    root_allocator = _FreeList()
    input_offset = root_allocator.allocate(sizes['input'])
    if sizes['input'] > byte_budget:
        return None
    root = _SearchState(frozenset({'input'}), root_allocator.layout, root_allocator.peak,
                        sizes['input'], sizes['input'], 0,
                        {'input': input_offset}, None)
    frontier = [root]
    pareto = {root.identity(): [(0, root.live_peak)]}
    visited = {root.key(): root}

    while frontier:
        next_frontier = []
        for state in frontier:
            if output in state.live:
                return _reconstruct(state, visited)
            live = set(state.live)
            live_total = sum(sizes[node] for node in live)

            candidates = [name for name in names
                          if name not in live and all(source in live for source in sources[name])]
            candidates.sort(key=lambda name: (sizes[name], order[name]))
            for name in candidates:
                if state.steps >= step_budget:
                    break
                next_live_peak = max(state.live_peak, live_total + sizes[name])
                if next_live_peak > byte_budget:
                    continue
                trial = _FreeList(state.free_layout, state.arena_peak)
                offset = trial.allocate(sizes[name])
                child = _SearchState(frozenset(live | {name}), trial.layout, trial.peak,
                                     live_total + sizes[name], next_live_peak,
                                     state.steps + 1, {**state.slots, name: offset},
                                     (state.key(), ('execute', name)))
                if _admit(pareto, child):
                    visited[child.key()] = child
                    next_frontier.append(child)

            for node in sorted((node for node in live if node != output),
                               key=lambda node: (-sizes[node], order.get(node, -1))):
                trial = _FreeList(state.free_layout, state.arena_peak)
                trial.release(state.slots[node], sizes[node])
                child_slots = dict(state.slots)
                del child_slots[node]
                child = _SearchState(frozenset(live - {node}), trial.layout, trial.peak,
                                     live_total - sizes[node], state.live_peak,
                                     state.steps, child_slots,
                                     (state.key(), ('release', node)))
                if _admit(pareto, child):
                    visited[child.key()] = child
                    next_frontier.append(child)
        frontier = next_frontier
    return None


def _admit(pareto, child):
    key = child.identity()
    record = (child.steps, child.live_peak)
    kept = pareto.get(key, ())
    for old_steps, old_peak in kept:
        if old_steps <= record[0] and old_peak <= record[1]:
            return False
    pruned = [(old_steps, old_peak) for old_steps, old_peak in kept
              if not (record[0] <= old_steps and record[1] <= old_peak)]
    pruned.append(record)
    pareto[key] = pruned
    return True


def _reconstruct(state, visited):
    actions = []
    while state.parent is not None:
        parent_key, action = state.parent
        actions.append(action)
        state = visited[parent_key]
    return tuple(reversed(actions))


class _SearchState:
    __slots__ = ('live', 'free_layout', 'arena_peak', 'live_total', 'live_peak',
                 'steps', 'slots', 'parent', '_key')

    def __init__(self, live, free_layout, arena_peak, live_total, live_peak, steps, slots, parent):
        self.live = live
        self.free_layout = free_layout
        self.arena_peak = arena_peak
        self.live_total = live_total
        self.live_peak = live_peak
        self.steps = steps
        self.slots = slots
        self.parent = parent
        self._key = (live, free_layout, arena_peak, live_peak)

    def key(self):
        return self._key

    def identity(self):
        """State parts that determine every feasible future transition."""
        return self.live, self.free_layout, self.arena_peak


def _build_layout(actions, sizes, sources, output, kernels):
    """Replay the chosen schedule through the compact allocator into events."""
    allocator = _FreeList()
    slots = {}
    events = []
    steps = []
    counts = {}

    input_offset = allocator.allocate(sizes['input'])
    slots['input'] = input_offset
    events.append(WorkspaceEvent('alloc', 'input', input_offset, sizes['input']))

    for kind, name in actions:
        width = sizes[name]
        if kind == 'release':
            if name not in slots:
                raise BudgetExceeded('scheduler released a tensor that was not live')
            offset = slots.pop(name)
            allocator.release(offset, width)
            events.append(WorkspaceEvent('release', name, offset, width))
            continue
        if not all(source in slots for source in sources[name]):
            raise BudgetExceeded('scheduler executed an operator without all operands live')
        operand_offsets = tuple(slots[source] for source in sources[name])
        offset = allocator.allocate(width)
        slots[name] = offset
        events.append(WorkspaceEvent('alloc', name, offset, width))
        steps.append(SlotStep(name, tuple(sources[name]), kernels[name], operand_offsets, offset))
        counts[name] = counts.get(name, 0) + 1

    if output not in slots:
        raise BudgetExceeded('scheduler lost the graph output before delivery')
    return tuple(events), tuple(steps), allocator.peak, counts


def compile_bounded(graph, calibration, *, activation_byte_budget, operator_budget, weight_bits=None):
    """Compile a reusable bounded plan or reject explicitly without any sample."""
    if type(activation_byte_budget) is not int or activation_byte_budget < 1:
        raise ValueError('activation byte budget must be a positive integer')
    if type(operator_budget) is not int or operator_budget < 1:
        raise ValueError('operator budget must be a positive integer')
    if len(graph.active) > MAX_REACHABLE_OPERATORS:
        raise ValueError(f'bounded scheduling supports at most {MAX_REACHABLE_OPERATORS} reachable operators')
    if operator_budget < len(graph.active):
        raise BudgetExceeded(
            f'each of the {len(graph.active)} reachable operators must run at least once; '
            f'budget {operator_budget} is unreachable')

    plan = compile_graph(graph, calibration, weight_bits=weight_bits)
    sizes = {name: graph.widths[name] for name, _ in graph.active}
    sizes['input'] = graph.input_width
    names = tuple(name for name, _ in graph.active)
    sources = {name: dependencies(op) for name, op in graph.active}

    actions = _search_actions(names, sizes, sources, graph.output,
                              activation_byte_budget, operator_budget)
    if actions is None:
        raise BudgetExceeded(
            f'no schedule of {len(graph.active)} reachable operators fits '
            f'{activation_byte_budget} activation bytes and {operator_budget} operator executions')

    kernels = {instruction.name: instruction.kernel for instruction in plan.instructions}
    events, steps, arena_peak, counts = _build_layout(actions, sizes, sources, graph.output, kernels)
    peak = live_byte_peak(events)
    if peak > activation_byte_budget:
        raise BudgetExceeded(
            f'activation peak {peak} exceeds byte budget {activation_byte_budget}')
    if simulate_allocation(events) != arena_peak:
        raise BudgetExceeded('workspace accounting is not independently reproducible')
    if len(steps) > operator_budget:
        raise BudgetExceeded(f'execution count {len(steps)} exceeds operator budget {operator_budget}')

    return BoundedPlan(plan, events, steps, peak, arena_peak, len(steps), dict(counts),
                       activation_byte_budget, operator_budget)
