from .node import Add, Dense, ReLU


def dependencies(op):
    if isinstance(op, (Dense, ReLU)):
        return (op.source,)
    if isinstance(op, Add):
        return (op.left, op.right)
    raise ValueError('unsupported graph operator')


def reachable(nodes, output):
    needed = {output}
    selected = []
    for name, op in reversed(nodes):
        if name in needed:
            selected.append((name, op))
            needed.update(dependencies(op))
    return tuple(reversed(selected))
