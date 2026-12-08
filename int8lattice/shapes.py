from .node import Add, Dense
from .topology import dependencies


def infer_width(op, known):
    try:
        widths = tuple(known[source] for source in dependencies(op))
    except (KeyError, TypeError) as exc:
        raise ValueError('graph sources must be declared in topological order') from exc
    if isinstance(op, Dense):
        if any(len(row) != widths[0] for row in op.weights):
            raise ValueError('dense weight shape differs from its input')
        return len(op.weights)
    if isinstance(op, Add) and widths[0] != widths[1]:
        raise ValueError('add requires two equal-width inputs')
    return widths[0]
