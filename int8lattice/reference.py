from .finite import vector
from .float_ops import apply_float


def reference_trace(graph, sample):
    values = {'input': vector(sample, graph.input_width)}
    for name, op in graph.active:
        values[name] = apply_float(op, values)
    return values
