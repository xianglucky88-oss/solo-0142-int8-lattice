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


def weak_signal_graph():
    """Four features on disparate scales feeding a two-branch residual Dense chain.

    Features 0 and 1 are strong (order ~10); features 2 and 3 carry the weak signal (order 0.1).
    Output channel 1 isolates the weak signal, so per-feature activation scales preserve its
    resolution instead of sharing the strong features' coarse per-tensor scale.
    """
    return Graph(4, (
        ('main', Dense(
            'input',
            ((0.05, -0.04, 0.2, 0.1),
             (0.0, 0.0, 0.8, -0.6)),
            (0.05, 0.02))),
        ('gate', ReLU('main')),
        ('skip', Dense(
            'input',
            ((0.01, 0.02, 0.05, 0.0),
             (0.0, 0.0, 0.2, 0.4)),
            (0.0, 0.01))),
        ('output', Add('gate', 'skip')),
    ), 'output')


def weak_signal_rows():
    return (
        (9.0, -8.0, 0.10, -0.08),
        (-7.0, 9.0, -0.06, 0.09),
        (8.0, 7.0, 0.04, 0.05),
        (-9.0, -7.0, -0.09, -0.04),
        (0.0, 0.0, 0.0, 0.0),
        (6.5, -6.5, 0.07, -0.07),
        (-8.5, 8.5, -0.03, 0.06),
    )
