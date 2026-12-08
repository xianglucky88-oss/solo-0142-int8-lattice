"""Window-level routing for multiple fully-connected experts.

A window holds ``N`` input rows and ``E`` experts.  Every row must be routed to
two *distinct* experts, represented canonically as the ordered pair
``(a, b)`` with ``a < b`` (ordered by expert number).  Expert ``e`` may receive
at most ``capacities[e]`` seats in the window.

The legal assignment maximises the sum of the gate integer codes attached to
the selected seats.  Ties are resolved by the lexicographically smallest
sequence of ordered expert pairs in original input order.

The dynamic program processes rows in order and keeps, for every reachable
per-expert seat-usage vector, the best prefix under the combined key
``(-score, pair-sequence)``.  A prefix with a lower score can never be repaired
by a suffix (the continuations available from a usage vector are independent
of the prefix), and for equal scores the lexicographically smaller prefix
stays smaller under every common suffix.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExpertAssignment:
    """The unique optimal assignment for one whole window."""

    pairs: tuple[tuple[int, int], ...]
    """Ordered canonical expert pair ``(low, high)`` for every input row."""

    score: int
    """Sum of gate integer codes over all selected seats."""

    counts: tuple[int, ...]
    """Number of selected seats per expert (the actual usage)."""

    capacities: tuple[int, ...]
    """Normalised per-expert window capacities used for the assignment."""

    def expert_rows(self, expert):
        """Input indices routed to ``expert``, in original order."""
        return tuple(index for index, pair in enumerate(self.pairs)
                     if expert in pair)

    @property
    def expert_computations(self):
        """Every feasible row consumes exactly two expert computations."""
        return 2 * len(self.pairs)

    def __iter__(self):
        """Convenience unpacking as ``(pairs, score)``."""
        return iter((self.pairs, self.score))


class ExpertAllocationError(ValueError):
    """Raised when an entire window has no legal two-expert assignment."""

    def __init__(self, message, *, window_size=0, expert_count=0):
        super().__init__(message)
        self.window_size = window_size
        self.expert_count = expert_count
        # Rejection happens before any expert kernel runs, so metering is zero.
        self.expert_computations = 0


def normalize_gate_codes(gate_codes):
    rows = tuple(tuple(row) for row in gate_codes)
    if not rows:
        raise ValueError('expert window requires at least one input row')
    expert_count = len(rows[0])
    if expert_count < 2:
        raise ValueError('at least two distinct experts are required')
    for index, row in enumerate(rows):
        if len(row) != expert_count:
            raise ValueError('gate code matrix must be rectangular')
        for code in row:
            if type(code) is not int:
                raise ValueError('gate codes must be integer codes')
    return rows, expert_count


def normalize_capacities(capacities, expert_count):
    if type(capacities) is int:
        caps = (capacities,) * expert_count
    else:
        caps = tuple(capacities)
    if len(caps) != expert_count:
        raise ValueError('capacity vector must provide one capacity per expert')
    for capacity in caps:
        if type(capacity) is not int or capacity < 0:
            raise ValueError('expert capacities must be nonnegative integers')
    return caps


def assign_experts(gate_codes, capacities):
    """Return the optimal :class:`ExpertAssignment` for the whole window.

    Raises :class:`ExpertAllocationError` when no legal assignment exists; the
    whole window is then rejected and no expert computation is performed.
    """
    rows, expert_count = normalize_gate_codes(gate_codes)
    caps = normalize_capacities(capacities, expert_count)
    window_size = len(rows)

    # state -> (best prefix score, best prefix pair sequence)
    states = {(0,) * expert_count: (0, ())}
    for codes in rows:
        next_states = {}
        for used, (score, pairs) in states.items():
            for first in range(expert_count):
                if used[first] >= caps[first]:
                    continue
                for second in range(first + 1, expert_count):
                    if used[second] >= caps[second]:
                        continue
                    usage = list(used)
                    usage[first] += 1
                    usage[second] += 1
                    usage = tuple(usage)
                    candidate = (score + codes[first] + codes[second],
                                 pairs + ((first, second),))
                    incumbent = next_states.get(usage)
                    if (incumbent is None or candidate[0] > incumbent[0]
                            or (candidate[0] == incumbent[0]
                                and candidate[1] < incumbent[1])):
                        next_states[usage] = candidate
        states = next_states
        if not states:
            raise ExpertAllocationError(
                f'no legal assignment for {window_size}-row window with '
                f'capacities {caps}',
                window_size=window_size, expert_count=expert_count)

    usage, (score, pairs) = min(states.items(),
                                key=lambda item: (-item[1][0], item[1][1]))
    return ExpertAssignment(pairs=pairs, score=score, counts=usage,
                            capacities=caps)


def enumerate_assignments(gate_codes, capacities):
    """Independent exhaustive oracle: every legal pair sequence.

    Primarily used by the bounded workflow checks to cross-validate the
    dynamic program on small windows.  Yields ``(pairs, score, counts)``.
    """
    from itertools import combinations, product

    rows, expert_count = normalize_gate_codes(gate_codes)
    caps = normalize_capacities(capacities, expert_count)
    choices = [tuple(combinations(range(expert_count), 2)) for _ in rows]
    for pairs in product(*choices):
        counts = [0] * expert_count
        score = 0
        legal = True
        for codes, (first, second) in zip(rows, pairs, strict=True):
            counts[first] += 1
            counts[second] += 1
            score += codes[first] + codes[second]
        if all(counts[e] <= caps[e] for e in range(expert_count)):
            yield tuple(pairs), score, tuple(counts)


def best_assignment_bruteforce(gate_codes, capacities):
    """Return the optimal assignment via exhaustive enumeration."""
    rows, expert_count = normalize_gate_codes(gate_codes)
    caps = normalize_capacities(capacities, expert_count)
    best_key = None
    best_value = None
    for pairs, score, counts in enumerate_assignments(rows, caps):
        key = (-score, pairs)
        if best_key is None or key < best_key:
            best_key = key
            best_value = (pairs, score, counts)
    if best_value is None:
        raise ExpertAllocationError(
            'no legal assignment (exhaustive search found none)')
    pairs, score, counts = best_value
    return ExpertAssignment(pairs=pairs, score=score, counts=counts,
                            capacities=caps)


# Vocabulary aliases for callers that name the operation allocation/routing.
allocate_expert_window = assign_experts
route_experts = assign_experts
solve_expert_assignment = assign_experts
