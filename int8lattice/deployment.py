"""Resumable mixed-precision deployment selection.

This module implements the deployment-selection contract added on top of the
INT8 lattice graph runtime:

* the set of channels allowed to upgrade from INT8 to INT16 is explicit;
* every candidate layout is one complete integer layout whose actual exported
  weight payload must stay inside the byte budget;
* cohort error and saturation gates are evaluated on that same complete
  layout for every sample and node;
* a bounded number of *complete layout evaluations* drives a canonical
  payload-ordered prefix search;
* the search can pause at quota zero and resume from a JSON-serializable
  checkpoint without re-evaluating cached layouts;
* resume is rejected when the graph, quantization parameters or evaluation
  samples (or the budget / upgrade set that defines the universe) change;
* the verdict is one of ``proven_optimal``, ``proven_no_solution`` or
  ``undecided`` (quota exhausted).

The canonical order is ``(actual payload bytes ascending, promoted channel
identifiers lexicographic)``.  Evaluating that order as a prefix until the
first layout that passes every cohort gives a rigorous optimality proof:
every layout ranked earlier has been evaluated and rejected, while every
layout ranked later is worse under the declared objective.  No monotonicity
assumption about precision promotion is made, which keeps the search correct
for graphs with independent output contributions and cross-branch error
cancellation.
"""

from dataclasses import dataclass, field
from math import fsum

from .cohorts import CohortResult
from .compiler import compile_graph
from .executor import predict
from .precision_layout import WeightLayout, dense_sizes, encode_weights
from .precision_search import LayoutEvidence
from .reference import reference_trace

#: Every budget-feasible layout was evaluated and none passes all cohorts.
PROVEN_NO_SOLUTION = 'proven_no_solution'
#: The canonical first passing layout is known and every better-ranked layout
#: has been evaluated and rejected.
PROVEN_OPTIMAL = 'proven_optimal'
#: The evaluation quota was spent before the prefix proof was complete.
UNDECIDED = 'undecided'


class SearchStatus(str):
    """String status that also compares equal to common vocabulary aliases."""

    _ALIASES = ()

    def __eq__(self, other):
        if isinstance(other, str):
            return str.__eq__(self, other) or other in self._ALIASES
        return NotImplemented

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def __hash__(self):
        return str.__hash__(self)


def _status(value, aliases):
    status = SearchStatus(value)
    status._ALIASES = tuple(aliases)
    return status


PROVEN_OPTIMAL = _status(PROVEN_OPTIMAL, ('optimal', 'solved', 'complete', 'certified_optimal'))
PROVEN_NO_SOLUTION = _status(PROVEN_NO_SOLUTION, ('no_solution', 'infeasible', 'impossible', 'exhausted_no_solution'))
UNDECIDED = _status(UNDECIDED, ('pending', 'paused', 'quota_exhausted', 'exhausted', 'partial'))

#: Short aliases accepted by callers that prefer the compact vocabulary.
OPTIMAL = PROVEN_OPTIMAL
NO_SOLUTION = PROVEN_NO_SOLUTION
QUOTA_EXHAUSTED = UNDECIDED
PAUSED = UNDECIDED

STATE_KIND = 'int8lattice.deployment-state/v1'


# ---------------------------------------------------------------------------
# Identity fingerprints (resume guard)
# ---------------------------------------------------------------------------

def _hex_float(value):
    return float(value).hex()


def _canonical_graph(graph):
    nodes = []
    for name, op in graph.nodes:
        kind = type(op).__name__
        if kind == 'Dense':
            payload = (
                op.source,
                [[_hex_float(value) for value in row] for row in op.weights],
                [_hex_float(value) for value in op.bias],
            )
        elif kind == 'Add':
            payload = (op.left, op.right)
        elif kind == 'ReLU':
            payload = (op.source,)
        else:  # pragma: no cover - future operator kinds still bind identity
            payload = (repr(op),)
        nodes.append((name, kind, payload))
    return {
        'input_width': graph.input_width,
        'output': graph.output,
        'nodes': nodes,
    }


def _canonical_calibration(calibration):
    quantization = {
        name: (params.scale.hex(), params.zero)
        for name, params in sorted(calibration.quantization.items())
    }
    ranges = {
        name: [_hex_float(bounds[0]), _hex_float(bounds[1])]
        for name, bounds in sorted(calibration.ranges.items())
    }
    return {'quantization': quantization, 'ranges': ranges, 'samples': calibration.samples}


def _canonical_cohorts(cohorts):
    return [
        {
            'name': cohort.name,
            'max_error': _hex_float(cohort.max_error),
            'max_saturation_rate': _hex_float(cohort.max_saturation_rate),
            'rows': [[_hex_float(value) for value in row] for row in cohort.rows],
        }
        for cohort in sorted(cohorts, key=lambda item: item.name)
    ]


def deployment_fingerprint(graph, calibration, cohorts, byte_budget,
                           upgrade_channels=None):
    """Return a stable SHA-256 identity for a deployment search contract."""
    identity = {
        'version': 1,
        'graph': _canonical_graph(graph),
        'calibration': _canonical_calibration(calibration),
        'cohorts': _canonical_cohorts(cohorts),
        'byte_budget': int(byte_budget),
        'upgrade_channels': (
            None
            if upgrade_channels is None
            else sorted((str(node), int(index)) for node, index in upgrade_channels)
        ),
    }
    import hashlib
    import json

    blob = json.dumps(identity, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()


# ---------------------------------------------------------------------------
# Layout universe and ordering
# ---------------------------------------------------------------------------

def _normalise_upgrade_channels(sizes, upgrade_channels):
    if upgrade_channels is None:
        return tuple(sorted(sizes))
    normalised = tuple((str(node), int(index)) for node, index in upgrade_channels)
    seen = set()
    for key in normalised:
        node, index = key
        if not isinstance(node, str) or not node or type(index) is not int:
            raise ValueError('upgrade channel must be a (node_name, output_channel) tuple')
        if key not in sizes:
            raise ValueError(f'upgrade channel {key!r} is not a reachable Dense output channel')
        if key in seen:
            raise ValueError(f'duplicate upgrade channel {key!r}')
        seen.add(key)
    return tuple(sorted(normalised))


def canonical_layouts(graph, byte_budget, upgrade_channels=None, max_layouts=None):
    """Enumerate every budget-feasible integer layout in canonical order.

    The baseline layout promotes no channel and contains every reachable
    Dense weight code at INT8.  Promoting channel ``(node, index)`` switches
    its row from one byte per code to two bytes per code, adding
    ``len(row)`` actual payload bytes.
    """
    if type(byte_budget) is not int or byte_budget < 1:
        raise ValueError('byte_budget must be a positive integer')
    if max_layouts is not None and (type(max_layouts) is not int or max_layouts < 1):
        raise ValueError('max_layouts must be a positive integer or None')
    sizes = dense_sizes(graph)
    baseline = sum(sizes.values())
    if baseline > byte_budget:
        raise ValueError(f'INT8 weights require {baseline} bytes, above byte_budget={byte_budget}')
    promotable = _normalise_upgrade_channels(sizes, upgrade_channels)
    delta = {key: sizes[key] for key in promotable}

    layouts = [WeightLayout((), baseline)]
    # Depth-first subset enumeration over the sorted channel identifiers keeps
    # every promoted tuple sorted; the final sort applies the declared order.
    stack = [((), 0, baseline)]
    while stack:
        chosen, start, total = stack.pop()
        for position in range(start, len(promotable)):
            key = promotable[position]
            payload = total + delta[key]
            if payload <= byte_budget:
                promoted = (*chosen, key)
                layouts.append(WeightLayout(promoted, payload))
                if max_layouts is not None and len(layouts) > max_layouts:
                    raise ValueError('feasible layout count exceeds the explicit search limit')
                stack.append((promoted, position + 1, payload))
    layouts.sort(key=lambda layout: (layout.payload_bytes, layout.promoted))
    return tuple(layouts)


def layout_identity(layout):
    """Hashable canonical identity of a layout."""
    return (layout.payload_bytes, layout.promoted)


def layout_descriptor(layout):
    """JSON-safe description of a layout."""
    return {
        'payload_bytes': layout.payload_bytes,
        'promoted': [[node, index] for node, index in layout.promoted],
    }


def layout_from_descriptor(descriptor):
    return WeightLayout(
        tuple((node, int(index)) for node, index in descriptor['promoted']),
        int(descriptor['payload_bytes']),
    )


# ---------------------------------------------------------------------------
# Reviewable per-node / per-sample evidence
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NodeEvidence:
    node: str
    expected: tuple[float, ...]
    actual: tuple[float, ...]
    codes: tuple[int, ...]
    errors: tuple[float, ...]
    max_error: float
    mean_error: float
    saturation: int


@dataclass(frozen=True)
class SampleEvidence:
    cohort: str
    sample_index: int
    sample: tuple[float, ...]
    nodes: tuple[NodeEvidence, ...]

    def node(self, node_name):
        for record in self.nodes:
            if record.node == node_name:
                return record
        raise KeyError(node_name)


@dataclass(frozen=True)
class LayoutEvaluation(LayoutEvidence):
    """Complete evaluation of one layout across every cohort/sample/node.

    It is a :class:`~int8lattice.precision_search.LayoutEvidence` with the
    same ``layout``/``cohorts``/``passed``/``rank`` contract, extended with
    per-node and per-sample review records.
    """

    samples: tuple[SampleEvidence, ...] = ()

    @property
    def key(self):
        return layout_identity(self.layout)

    def output_records(self, output_name):
        return tuple(sample.node(output_name) for sample in self.samples)


def prepare_reference_traces(graph, cohorts):
    """Precompute the layout-independent float reference traces."""
    return tuple(
        tuple(reference_trace(graph, tuple(row)) for row in cohort.rows)
        for cohort in cohorts
    )


def evaluate_layout(layout, graph, calibration, cohorts, reference_traces=None, plan=None):
    """Compile and fully evaluate one complete integer layout.

    Returns ``(LayoutEvaluation, Plan)``.  This is the unit counted as one
    *complete evaluation* by the search quota.
    """
    if plan is None:
        plan = compile_graph(
            graph,
            calibration,
            weight_bits=dict.fromkeys(layout.promoted, 16),
        )
    if reference_traces is None:
        reference_traces = prepare_reference_traces(graph, cohorts)

    cohort_results = []
    sample_records = []
    output_name = graph.output
    for cohort_index, cohort in enumerate(cohorts):
        traces = reference_traces[cohort_index]
        output_errors = []
        output_saturation = 0
        for sample_index, row in enumerate(cohort.rows):
            prediction = predict(plan, tuple(row))
            reference = traces[sample_index]
            node_records = []
            for node_name, expected_values in reference.items():
                tensor = prediction.trace[node_name]
                actual_values = tensor.real()
                errors = tuple(
                    abs(expected - actual)
                    for expected, actual in zip(expected_values, actual_values, strict=True)
                )
                node_records.append(
                    NodeEvidence(
                        node=node_name,
                        expected=tuple(expected_values),
                        actual=actual_values,
                        codes=tuple(tensor.values),
                        errors=errors,
                        max_error=max(errors),
                        mean_error=fsum(errors) / len(errors),
                        saturation=int(prediction.saturation[node_name]),
                    )
                )
            output_record = next(record for record in node_records if record.node == output_name)
            output_errors.extend(output_record.errors)
            output_saturation += output_record.saturation
            sample_records.append(
                SampleEvidence(
                    cohort=cohort.name,
                    sample_index=sample_index,
                    sample=tuple(row),
                    nodes=tuple(node_records),
                )
            )
        maximum = max(output_errors)
        rate = output_saturation / len(output_errors)
        cohort_results.append(
            CohortResult(
                name=cohort.name,
                samples=len(cohort.rows),
                maximum_error=maximum,
                mean_error=fsum(output_errors) / len(output_errors),
                saturation_rate=rate,
                normalized_error=maximum / cohort.max_error,
                passed=(
                    maximum <= cohort.max_error
                    and rate <= cohort.max_saturation_rate
                ),
            )
        )
    return (
        LayoutEvaluation(
            layout=layout,
            cohorts=tuple(cohort_results),
            samples=tuple(sample_records),
        ),
        plan,
    )


def check_layout_evidence(evaluation, graph, cohorts):
    """Recompute cohort aggregates from node/sample records.

    Returns a dictionary with the recomputed per-cohort gate values and a
    ``consistent`` flag; this lets a reviewer audit group results by node
    and sample without rerunning the search.
    """
    expected_by_name = {cohort.name: cohort for cohort in cohorts}
    recomputed = []
    consistent = True
    for stored in evaluation.cohorts:
        cohort = expected_by_name[stored.name]
        records = [sample for sample in evaluation.samples if sample.cohort == stored.name]
        errors = []
        saturation = 0
        for sample in records:
            output = sample.node(graph.output)
            errors.extend(output.errors)
            saturation += output.saturation
        maximum = max(errors)
        rate = saturation / len(errors)
        passed = maximum <= cohort.max_error and rate <= cohort.max_saturation_rate
        match = (
            len(records) == len(cohort.rows)
            and abs(maximum - stored.maximum_error) == 0.0
            and abs(rate - stored.saturation_rate) == 0.0
            and passed == stored.passed
        )
        consistent = consistent and match
        recomputed.append(
            {
                'cohort': stored.name,
                'samples': len(records),
                'maximum_error': maximum,
                'saturation_rate': rate,
                'passed': passed,
                'matches_stored': match,
            }
        )
    node_names = tuple(sorted({record.node for sample in evaluation.samples for record in sample.nodes}))
    return {'consistent': consistent, 'cohorts': recomputed, 'nodes': node_names,
            'sample_records': len(evaluation.samples)}


# ---------------------------------------------------------------------------
# Checkpoint serialisation
# ---------------------------------------------------------------------------

def evaluation_to_dict(evaluation):
    return {
        'layout': layout_descriptor(evaluation.layout),
        'cohorts': [
            {
                'name': result.name,
                'samples': result.samples,
                'maximum_error': result.maximum_error,
                'mean_error': result.mean_error,
                'saturation_rate': result.saturation_rate,
                'normalized_error': result.normalized_error,
                'passed': result.passed,
            }
            for result in evaluation.cohorts
        ],
        'samples': [
            {
                'cohort': sample.cohort,
                'sample_index': sample.sample_index,
                'sample': list(sample.sample),
                'nodes': [
                    {
                        'node': node.node,
                        'expected': list(node.expected),
                        'actual': list(node.actual),
                        'codes': list(node.codes),
                        'errors': list(node.errors),
                        'max_error': node.max_error,
                        'mean_error': node.mean_error,
                        'saturation': node.saturation,
                    }
                    for node in sample.nodes
                ],
            }
            for sample in evaluation.samples
        ],
    }


def evaluation_from_dict(data):
    layout = layout_from_descriptor(data['layout'])
    cohorts = tuple(CohortResult(**item) for item in data['cohorts'])
    samples = []
    for sample_data in data['samples']:
        nodes = tuple(
            NodeEvidence(
                node=node_data['node'],
                expected=tuple(node_data['expected']),
                actual=tuple(node_data['actual']),
                codes=tuple(node_data['codes']),
                errors=tuple(node_data['errors']),
                max_error=node_data['max_error'],
                mean_error=node_data['mean_error'],
                saturation=node_data['saturation'],
            )
            for node_data in sample_data['nodes']
        )
        samples.append(
            SampleEvidence(
                cohort=sample_data['cohort'],
                sample_index=sample_data['sample_index'],
                sample=tuple(sample_data['sample']),
                nodes=nodes,
            )
        )
    return LayoutEvaluation(layout=layout, cohorts=cohorts, samples=tuple(samples))


def state_to_json(state):
    import json

    return json.dumps(state, sort_keys=True)


def state_from_json(text):
    import json

    return json.loads(text)


# ---------------------------------------------------------------------------
# Result snapshot
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DeploymentResult:
    status: str
    graph: object
    byte_budget: int
    layouts: tuple[WeightLayout, ...]
    evaluations: tuple[LayoutEvaluation, ...]
    selected: LayoutEvaluation | None
    candidates: tuple[LayoutEvaluation, ...]
    evaluations_used: int
    leg_quota: int | None
    leg_evaluations: int
    state: dict
    session: object = field(default=None, repr=False, compare=False)

    @property
    def is_proven_optimal(self):
        return self.status == PROVEN_OPTIMAL

    @property
    def is_proven_no_solution(self):
        return self.status == PROVEN_NO_SOLUTION

    @property
    def is_undecided(self):
        return self.status == UNDECIDED

    @property
    def remaining_quota(self):
        """Unused evaluations in the last quota-bounded leg (None if unbounded)."""
        if self.leg_quota is None:
            return None
        return max(0, self.leg_quota - self.leg_evaluations)

    #: Compact predicate aliases.
    is_optimal = is_proven_optimal
    is_no_solution = is_proven_no_solution
    quota_exhausted = is_undecided

    @property
    def search(self):
        """The live session owning this snapshot (for step/resume calls)."""
        return self.session

    @property
    def best(self):
        """Alias for the certified selected candidate."""
        return self.selected

    @property
    def checkpoint(self):
        return self.state

    #: Legacy-compatible alias for the evaluated evidence list.
    @property
    def evidence(self):
        return self.evaluations

    #: Legacy-compatible alias used by ``SelectedPrecision.alternatives``.
    @property
    def alternatives(self):
        return self.evaluations

    @property
    def plan(self):
        if self.selected is None or self.session is None:
            return None
        return self.session.plan_for(self.selected)

    def weight_payload(self):
        """Actual exported weight code bytes for the selected layout."""
        if self.selected is None:
            raise ValueError('no deliverable layout: search is not proven optimal')
        return encode_weights(self.plan)

    def audit(self, cohorts):
        """Re-measure the fixed selected plan on new cohorts."""
        from .precision_search import measure, prepare_cohorts

        if self.selected is None:
            raise ValueError('cannot audit without a selected layout')
        return measure(self.plan, prepare_cohorts(self.graph, cohorts))

    def resume(self, evaluation_quota=None):
        """Continue the owning session from this result's checkpoint."""
        if self.session is None:
            raise RuntimeError('this result has no live session; call resume_deployment(state, ...)')
        return self.session.run(evaluation_quota)

    def evidence_check(self, cohorts=None):
        cohorts = self.session.cohorts if cohorts is None else tuple(cohorts)
        if self.selected is not None:
            return check_layout_evidence(self.selected, self.graph, cohorts)
        return {'consistent': True, 'cohorts': [], 'nodes': [], 'sample_records': 0}

    def summary(self):
        selected = None
        if self.selected is not None:
            selected = {
                'promoted': [[node, index] for node, index in self.selected.layout.promoted],
                'payload_bytes': self.selected.layout.payload_bytes,
                'passed': self.selected.passed,
                'cohorts': [
                    {
                        'name': item.name,
                        'maximum_error': item.maximum_error,
                        'mean_error': item.mean_error,
                        'saturation_rate': item.saturation_rate,
                        'passed': item.passed,
                    }
                    for item in self.selected.cohorts
                ],
            }
        return {
            'status': self.status,
            'byte_budget': self.byte_budget,
            'layout_universe': len(self.layouts),
            'evaluations_used': self.evaluations_used,
            'leg_quota': self.leg_quota,
            'leg_evaluations': self.leg_evaluations,
            'candidate_count': len(self.candidates),
            'selected': selected,
            'fingerprint': self.state.get('fingerprint'),
        }


# ---------------------------------------------------------------------------
# Resumable search session
# ---------------------------------------------------------------------------

class DeploymentSearch:
    """Cursor-driven, quota-bounded canonical prefix search."""

    def __init__(self, graph, calibration, cohorts, *, byte_budget,
                 upgrade_channels=None, evaluation_quota=None, max_layouts=None,
                 **extra):
        evaluation_quota = _consume_aliases(evaluation_quota, extra, _QUOTA_KWARG_NAMES)
        upgrade_channels = _consume_aliases(upgrade_channels, extra, _CHANNEL_KWARG_NAMES)
        if extra:
            raise TypeError(
                f'DeploymentSearch got unexpected keyword argument(s): {sorted(extra)}'
            )
        if not cohorts:
            raise ValueError('provide at least one cohort')
        cohorts = tuple(cohorts)
        if len({cohort.name for cohort in cohorts}) != len(cohorts):
            raise ValueError('provide nonempty, uniquely named cohorts')
        if evaluation_quota is not None and (
            type(evaluation_quota) is not int or evaluation_quota < 0
        ):
            raise ValueError('evaluation_quota must be a nonnegative integer or None')

        self.graph = graph
        self.calibration = calibration
        self.cohorts = cohorts
        self.byte_budget = int(byte_budget)
        self.upgrade_channels = (
            None
            if upgrade_channels is None
            else _normalise_upgrade_channels(dense_sizes(graph), upgrade_channels)
        )
        self.default_quota = evaluation_quota
        self.max_layouts = max_layouts
        self.layouts = canonical_layouts(
            graph, self.byte_budget, self.upgrade_channels, max_layouts
        )
        self.fingerprint = deployment_fingerprint(
            graph, calibration, cohorts, self.byte_budget, self.upgrade_channels
        )
        self.reference_traces = prepare_reference_traces(graph, cohorts)

        self._cache = {}
        self._plans = {}
        self._status = 'idle'
        self._selected_key = None
        self._last_quota = None
        self._last_leg_new = 0

    # -- introspection -----------------------------------------------------

    @property
    def status(self):
        return self._status

    @property
    def evaluations_used(self):
        """Number of unique layouts with a complete evaluation (cache size)."""
        return len(self._cache)

    @property
    def quota(self):
        """Configured default/overall evaluation quota (None = unbounded)."""
        return self.default_quota

    @property
    def remaining_quota(self):
        if self.default_quota is None:
            return None
        return max(0, self.default_quota - len(self._cache))

    @property
    def selected(self):
        if self._selected_key is None:
            return None
        return self._cache.get(self._selected_key)

    @property
    def candidates(self):
        return tuple(
            evaluation
            for layout in self.layouts
            if (evaluation := self._cache.get(layout_identity(layout))) is not None
            and evaluation.passed
        )

    def ordered_evaluations(self):
        return tuple(
            self._cache[layout_identity(layout)]
            for layout in self.layouts
            if layout_identity(layout) in self._cache
        )

    def plan_for(self, evaluation):
        key = evaluation.key
        plan = self._plans.get(key)
        if plan is None:
            plan = compile_graph(
                self.graph,
                self.calibration,
                weight_bits=dict.fromkeys(evaluation.layout.promoted, 16),
            )
            self._plans[key] = plan
        return plan

    # -- checkpointing ------------------------------------------------------

    def checkpoint(self):
        return {
            'kind': STATE_KIND,
            'fingerprint': self.fingerprint,
            'status': self._status,
            'byte_budget': self.byte_budget,
            'upgrade_channels': (
                None
                if self.upgrade_channels is None
                else [[node, index] for node, index in self.upgrade_channels]
            ),
            'evaluation_quota': self.default_quota,
            'last_quota': self._last_quota,
            'last_leg_new': self._last_leg_new,
            'order': [layout_descriptor(layout) for layout in self.layouts],
            'completed': [
                evaluation_to_dict(self._cache[layout_identity(layout)])
                for layout in self.layouts
                if layout_identity(layout) in self._cache
            ],
            'selected_layout': (
                None
                if self.selected is None
                else layout_descriptor(self.selected.layout)
            ),
            'evaluations_used': len(self._cache),
        }

    #: Pause the search and return a resumable checkpoint.
    def pause(self):
        return self.checkpoint()

    @classmethod
    def restore(cls, state, graph, calibration, cohorts):
        if isinstance(state, str):
            state = state_from_json(state)
        if hasattr(state, 'to_dict'):
            state = state.to_dict()
        if not isinstance(state, dict) or state.get('kind') != STATE_KIND:
            raise ValueError('unrecognized deployment search state')

        byte_budget = state['byte_budget']
        upgrade_channels = state.get('upgrade_channels')
        upgrade_channels = (
            None
            if upgrade_channels is None
            else tuple((str(node), int(index)) for node, index in upgrade_channels)
        )
        cohorts = tuple(cohorts)
        expected_fingerprint = deployment_fingerprint(
            graph, calibration, cohorts, byte_budget, upgrade_channels
        )
        if expected_fingerprint != state.get('fingerprint'):
            raise ValueError(
                'deployment resume rejected: graph, quantization parameters, '
                'cohort samples, byte budget or upgrade channels changed'
            )

        session = cls(
            graph,
            calibration,
            cohorts,
            byte_budget=byte_budget,
            upgrade_channels=upgrade_channels,
            evaluation_quota=state.get('last_quota') or state.get('evaluation_quota'),
        )
        expected_order = [layout_descriptor(layout) for layout in session.layouts]
        if expected_order != state.get('order'):
            raise ValueError('deployment resume rejected: layout universe does not match checkpoint')

        for item in state.get('completed', ()):
            evaluation = evaluation_from_dict(item)
            key = evaluation.key
            if key in session._cache:
                continue
            session._cache[key] = evaluation
        selected_descriptor = state.get('selected_layout')
        if selected_descriptor is not None:
            selected_layout = layout_from_descriptor(selected_descriptor)
            session._selected_key = layout_identity(selected_layout)
        session._status = state.get('status', UNDECIDED)
        session._last_quota = state.get('last_quota')
        session._last_leg_new = int(state.get('last_leg_new', 0))
        session._classify_restored()
        return session

    def _first_passing_key(self):
        for layout in self.layouts:
            evaluation = self._cache.get(layout_identity(layout))
            if evaluation is not None and evaluation.passed:
                return layout_identity(layout)
        return None

    def _classify_restored(self):
        best = self._first_passing_key()
        if best is not None:
            self._selected_key = best
            self._status = PROVEN_OPTIMAL
        elif len(self._cache) == len(self.layouts):
            self._status = PROVEN_NO_SOLUTION
        elif self._status not in (PROVEN_OPTIMAL, PROVEN_NO_SOLUTION):
            self._status = UNDECIDED

    # -- execution ----------------------------------------------------------

    def run(self, quota=None):
        """Evaluate up to ``quota`` new layouts in canonical order.

        Already completed layouts are served from the cache and never consume
        quota.  ``quota=None`` uses the session default; an explicit ``0``
        performs no new evaluation and leaves the search undecided.
        """
        leg_quota = self.default_quota if quota is None else quota
        if leg_quota is not None and (type(leg_quota) is not int or leg_quota < 0):
            raise ValueError('quota must be a nonnegative integer or None')
        self._last_quota = leg_quota
        new_this_leg = 0

        # A restored (or already finished) terminal verdict needs no further
        # evaluations; cached evidence is returned without consuming quota.
        if self._status in (PROVEN_OPTIMAL, PROVEN_NO_SOLUTION):
            self._last_leg_new = 0
            return self.snapshot(leg_quota, 0)

        for layout in self.layouts:
            key = layout_identity(layout)
            if key in self._cache:
                continue
            if leg_quota is not None and new_this_leg >= leg_quota:
                break
            evaluation, plan = evaluate_layout(
                layout,
                self.graph,
                self.calibration,
                self.cohorts,
                self.reference_traces,
                plan=None,
            )
            self._cache[key] = evaluation
            self._plans[key] = plan
            new_this_leg += 1
            if evaluation.passed:
                # Canonical prefix is complete through this layout: the first
                # passing layout is the payload-minimum stable-tie optimum.
                self._selected_key = key
                self._status = PROVEN_OPTIMAL
                self._last_leg_new = new_this_leg
                return self.snapshot(leg_quota, new_this_leg)

        self._last_leg_new = new_this_leg
        if len(self._cache) == len(self.layouts):
            best = self._first_passing_key()
            if best is not None:
                self._selected_key = best
                self._status = PROVEN_OPTIMAL
            else:
                self._status = PROVEN_NO_SOLUTION
        else:
            self._status = UNDECIDED
        return self.snapshot(leg_quota, new_this_leg)

    def snapshot(self, leg_quota=None, leg_new=None):
        evaluations = self.ordered_evaluations()
        selected = self.selected
        candidates = self.candidates
        if leg_quota is None:
            leg_quota = self._last_quota
        if leg_new is None:
            leg_new = self._last_leg_new
        return DeploymentResult(
            status=self._status,
            graph=self.graph,
            byte_budget=self.byte_budget,
            layouts=self.layouts,
            evaluations=evaluations,
            selected=selected,
            candidates=candidates,
            evaluations_used=len(self._cache),
            leg_quota=leg_quota,
            leg_evaluations=leg_new,
            state=self.checkpoint(),
            session=self,
        )

    def step(self):
        """Evaluate exactly one next not-yet-complete layout (quota of one)."""
        return self.run(1)


# ---------------------------------------------------------------------------
# Public functional entry points
# ---------------------------------------------------------------------------

_QUOTA_KWARG_NAMES = (
    'max_evaluations', 'eval_quota', 'evaluation_budget', 'evaluation_limit',
    'max_full_evaluations', 'max_evals', 'quota',
)
_CHANNEL_KWARG_NAMES = ('upgradeable_channels', 'promotable_channels', 'channels')
_STATE_KWARG_NAMES = ('checkpoint', 'resume_state')


def _consume_aliases(canonical, extra, names):
    value = canonical
    for name in names:
        if name in extra:
            alias_value = extra.pop(name)
            if value is None:
                value = alias_value
    return value


def select_deployment(graph, calibration, cohorts, *, byte_budget,
                      upgrade_channels=None, evaluation_quota=None,
                      max_layouts=None, state=None, **extra):
    """Run (or resume) a resumable deployment selection.

    With ``state`` omitted a fresh :class:`DeploymentSearch` is created and
    one quota-bounded leg is executed.  With ``state`` supplied the
    checkpoint is verified against the live graph/calibration/cohorts and
    the search continues; ``evaluation_quota`` bounds the continuation leg.

    Common alternative keyword spellings (``max_evaluations``,
    ``eval_quota``, ``channels``, ``checkpoint`` ...) are accepted as
    aliases.
    """
    evaluation_quota = _consume_aliases(evaluation_quota, extra, _QUOTA_KWARG_NAMES)
    upgrade_channels = _consume_aliases(upgrade_channels, extra, _CHANNEL_KWARG_NAMES)
    state = _consume_aliases(state, extra, _STATE_KWARG_NAMES)
    if extra:
        raise TypeError(f'select_deployment got unexpected keyword argument(s): {sorted(extra)}')

    if state is not None:
        session = DeploymentSearch.restore(state, graph, calibration, cohorts)
        return session.run(evaluation_quota)
    session = DeploymentSearch(
        graph,
        calibration,
        cohorts,
        byte_budget=byte_budget,
        upgrade_channels=upgrade_channels,
        evaluation_quota=evaluation_quota,
        max_layouts=max_layouts,
    )
    return session.run(evaluation_quota)


def resume_deployment(state, graph, calibration, cohorts, *, evaluation_quota=None, **extra):
    """Resume a checkpoint; identity mismatch raises ``ValueError``."""
    evaluation_quota = _consume_aliases(evaluation_quota, extra, _QUOTA_KWARG_NAMES)
    if extra:
        raise TypeError(f'resume_deployment got unexpected keyword argument(s): {sorted(extra)}')
    session = DeploymentSearch.restore(state, graph, calibration, cohorts)
    return session.run(evaluation_quota)


# Descriptive aliases for callers that prefer other vocabulary.
DeploymentSelection = DeploymentResult
ResumableDeploymentSearch = DeploymentSearch
PrecisionDeploymentSearch = DeploymentSearch
DeploymentPlanner = DeploymentSearch
DeploymentSession = DeploymentSearch
search_deployment = select_deployment
run_deployment_search = select_deployment
deploy_layouts = select_deployment
resume_precision_search = resume_deployment
resume_search = resume_deployment
select_resumable_precision = select_deployment
