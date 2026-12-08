from dataclasses import dataclass
from math import fsum

from .cohorts import CohortResult, measure, prepare_cohorts
from .compiler import compile_graph
from .plan import Plan
from .precision_layout import WeightLayout, encode_weights, feasible_layouts


@dataclass(frozen=True)
class LayoutEvidence:
    layout: WeightLayout
    cohorts: tuple[CohortResult, ...]

    @property
    def passed(self):
        return all(result.passed for result in self.cohorts)

    def rank(self):
        return (not self.passed, sum(not result.passed for result in self.cohorts),
                max(result.normalized_error for result in self.cohorts),
                fsum(result.mean_error for result in self.cohorts),
                self.layout.payload_bytes, self.layout.promoted)


@dataclass(frozen=True)
class SelectedPrecision:
    plan: Plan
    selected: LayoutEvidence
    alternatives: tuple[LayoutEvidence, ...]

    def audit(self, cohorts):
        """Evaluate new cohorts on the fixed selected plan without rerunning search."""
        return measure(self.plan, prepare_cohorts(self.plan.graph, cohorts))

    def weight_payload(self):
        return encode_weights(self.plan)


def select_precision(graph, calibration, cohorts, *, byte_budget, max_layouts=128,
                     evaluation_quota=None, upgrade_channels=None, state=None, **extra):
    """Choose a bit assignment from all feasible layouts or fail on an unbounded search.

    The original exhaustive rank-based search is unchanged.  Passing any of
    ``evaluation_quota``, ``upgrade_channels`` or ``state`` (or common alias
    spellings such as ``max_evaluations`` / ``channels`` / ``checkpoint``)
    selects the resumable deployment engine
    (:mod:`int8lattice.deployment`), which returns a quota-aware
    :class:`~int8lattice.deployment.DeploymentResult` with proven-optimal /
    no-solution / undecided status.
    """
    from .deployment import (
        _CHANNEL_KWARG_NAMES,
        _QUOTA_KWARG_NAMES,
        _STATE_KWARG_NAMES,
        _consume_aliases,
        select_deployment,
    )

    evaluation_quota = _consume_aliases(evaluation_quota, extra, _QUOTA_KWARG_NAMES)
    upgrade_channels = _consume_aliases(upgrade_channels, extra, _CHANNEL_KWARG_NAMES)
    state = _consume_aliases(state, extra, _STATE_KWARG_NAMES)
    if evaluation_quota is not None or upgrade_channels is not None or state is not None:
        if extra:
            raise TypeError(f'select_precision got unexpected keyword argument(s): {sorted(extra)}')
        return select_deployment(
            graph,
            calibration,
            cohorts,
            byte_budget=byte_budget,
            upgrade_channels=upgrade_channels,
            evaluation_quota=evaluation_quota,
            state=state,
        )
    if extra:
        raise TypeError(f'select_precision got unexpected keyword argument(s): {sorted(extra)}')
    layouts = feasible_layouts(graph, byte_budget, max_layouts)
    prepared = prepare_cohorts(graph, cohorts)
    evidence = []
    best = None
    for layout in layouts:
        plan = compile_graph(graph, calibration, weight_bits=dict.fromkeys(layout.promoted, 16))
        result = LayoutEvidence(layout, measure(plan, prepared))
        evidence.append(result)
        rank = result.rank()
        if best is None or rank < best[0]:
            best = rank, plan
    ordered = tuple(sorted(evidence, key=LayoutEvidence.rank))
    return SelectedPrecision(best[1], ordered[0], ordered)


# Re-export the resumable deployment API alongside the legacy search entry so
# callers can use ``from int8lattice.precision_search import ...``.  This
# import is intentionally at module bottom: ``deployment`` imports
# ``LayoutEvidence`` from this module.
from .deployment import (  # noqa: E402
    DeploymentResult,
    DeploymentSearch,
    LayoutEvaluation,
    PROVEN_NO_SOLUTION,
    PROVEN_OPTIMAL,
    UNDECIDED,
    resume_deployment,
    select_deployment,
)
