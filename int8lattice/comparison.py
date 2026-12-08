from collections import defaultdict
from .executor import predict
from .error_report import summarize
from .reference import reference_trace


def compare(plan, samples):
    errors, clipped = defaultdict(list), defaultdict(int)
    for sample in samples:
        sample = tuple(sample)
        expected = reference_trace(plan.graph, sample)
        actual = predict(plan, sample)
        for name, vector in expected.items():
            errors[name].extend(abs(a - b) for a, b in zip(vector, actual.trace[name].real(), strict=True))
            clipped[name] += actual.saturation[name]
    if not errors:
        raise ValueError('evaluation set is empty')
    return {name: summarize(values, clipped[name]) for name, values in errors.items()}
