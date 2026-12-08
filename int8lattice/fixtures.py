from .graph import Graph
from .node import Add, Dense, ReLU


def residual_graph():
    return Graph(2, (
        ('main', Dense('input', ((0.6, -0.4), (0.04, 0.1)), (0.03, 0.01))),
        ('gate', ReLU('main')),
        ('skip', Dense('input', ((0.1, 0.35), (0.5, -0.2)), (0.0, 0.02))),
        ('output', Add('gate', 'skip')),
    ), 'output')


def representative_rows():
    return ((-2, 1), (1, -2), (1.5, 1), (-1, -1), (0, 0), (0.5, -0.3), (0.5, 1.3))
