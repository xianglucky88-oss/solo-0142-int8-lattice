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


def expert_bank():
    """Three FC experts sharing the residual graph's input/skip shapes.

    Expert 0 is the original ``main`` dense branch; experts 1 and 2 are
    additional independently quantized fully-connected experts.
    """
    from .experts import ExpertBank

    return ExpertBank(2, (
        Dense('input', ((0.6, -0.4), (0.04, 0.1)), (0.03, 0.01)),
        Dense('input', ((-0.5, 0.3), (0.2, -0.05)), (-0.02, 0.02)),
        Dense('input', ((0.25, 0.55), (-0.15, 0.35)), (0.0, 0.0)),
    ), Dense('input', ((0.1, 0.35), (0.5, -0.2)), (0.0, 0.02)))


def expert_gate():
    """Shared gate projection 2 -> 3 whose INT8 codes route the window."""
    return Dense('input', (
        (0.9, -0.6),
        (-0.4, 0.8),
        (0.2, 0.3),
    ), (0.05, -0.1, 0.02))


def expert_calibration_capacities():
    """Capacity vector for the seven representative calibration rows.

    ``(5, 5, 4)`` sums to ``2 * 7`` seats, so a legal assignment must fill
    every expert; each expert therefore receives calibration rows and the
    artifact can be published.
    """
    return (5, 5, 4)


def expert_window_rows():
    return ((-0.4, 0.6), (0.8, -0.3), (1.25, 0.35), (-0.7, 0.15))


def expert_window_capacities():
    # Four rows -> eight seats; (3, 3, 2) is exactly the total seat count.
    return (3, 3, 2)


def expert_gate_codes(rows=None):
    """Deterministic INT8 gate code matrix for the bundled expert fixture.

    The gate quantization range is calibrated from the supplied rows (default:
    the representative calibration rows).  The returned matrix feeds
    :func:`int8lattice.experts.predict_expert_window` and
    :func:`int8lattice.experts.calibrate_experts`.
    """
    from .calibration import calibrate
    from .experts import gate_code_matrix

    if rows is None:
        rows = representative_rows()
    gate_graph = Graph(2, (('gate', expert_gate()),), 'gate')
    gate_params = calibrate(gate_graph, rows).quantization['gate']
    codes, _ = gate_code_matrix(expert_gate(), rows, gate_params)
    return codes
