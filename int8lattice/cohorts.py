from dataclasses import dataclass
from math import fsum, isfinite

from .executor import predict
from .reference import reference_trace


@dataclass(frozen=True)
class Cohort:
    name: str
    rows: tuple
    max_error: float
    max_saturation_rate: float = 1.0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('cohort requires a name')
        if not isfinite(self.max_error) or self.max_error <= 0 or not 0 <= self.max_saturation_rate <= 1:
            raise ValueError('cohort requires positive finite error and a saturation limit in [0, 1]')
        rows = tuple(tuple(row) for row in self.rows)
        if not rows:
            raise ValueError('cohort requires at least one row')
        object.__setattr__(self, 'rows', rows)


@dataclass(frozen=True)
class CohortResult:
    name: str
    samples: int
    maximum_error: float
    mean_error: float
    saturation_rate: float
    normalized_error: float
    passed: bool


def prepare_cohorts(graph, cohorts):
    entries = tuple(cohorts)
    if not entries or len({entry.name for entry in entries}) != len(entries):
        raise ValueError('provide nonempty, uniquely named cohorts')
    return tuple((cohort, tuple(reference_trace(graph, row)[graph.output] for row in cohort.rows))
                 for cohort in entries)


def measure(plan, prepared):
    reports = []
    for cohort, references in prepared:
        errors, saturation = [], 0
        for sample, expected in zip(cohort.rows, references, strict=True):
            actual = predict(plan, sample)
            saturation += actual.saturation[plan.graph.output]
            errors.extend(abs(reference - value) for reference, value in zip(expected, actual.output.real(), strict=True))
        maximum = max(errors)
        rate = saturation / len(errors)
        reports.append(CohortResult(cohort.name, len(cohort.rows), maximum, fsum(errors) / len(errors), rate,
                                    maximum / cohort.max_error,
                                    maximum <= cohort.max_error and rate <= cohort.max_saturation_rate))
    return tuple(reports)
