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


def select_precision(graph, calibration, cohorts, *, byte_budget, max_layouts=128):
    """Choose a bit assignment from all feasible layouts or fail on an unbounded search."""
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
