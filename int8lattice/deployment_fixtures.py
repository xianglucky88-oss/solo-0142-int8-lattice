"""Deterministic large deployment fixtures for resumable search verification.

The headline scenario is a two-branch deployment graph with independent
output contributions and cross-branch cancellation:

* ``branch_a`` is a 2-input, 6-output Dense followed by ReLU;
* ``branch_b`` is a second 2-input, 6-output Dense whose weights are
  negatively correlated with ``branch_a`` (cancellation at ``mix`` Add);
* ``mix`` adds the two branches coordinate by coordinate.

There are 12 upgradeable output channels (each promotion adds two actual
weight bytes because every channel row has two weights).  At
``byte_budget=30`` the universe contains 299 budget-feasible layouts
(``1 + 12 + 66 + 220`` subsets of at most three promotions).

The frozen cohort threshold makes the all-INT8 baseline fail while the
canonical prefix first reaches a passing layout at the twelfth evaluated
layout (the single promotion ``('branch_b', 4)`` at payload 26 bytes), so a
complete-evaluation quota of 16 delivers the certified optimum with margin.
"""

from .calibration import calibrate
from .cohorts import Cohort
from .graph import Graph
from .node import Add, Dense, ReLU

SCALED_BYTE_BUDGET = 30
SCALED_EVALUATION_QUOTA = 16
SCALED_MAX_ERROR = 0.022
SCALED_SATURATION_LIMIT = 1.0

#: Nine finite calibration rows covering the activation ranges.
SCALED_CALIBRATION_ROWS = (
    (-2.0, 1.0),
    (1.0, -2.0),
    (1.5, 1.0),
    (-1.0, -1.0),
    (0.0, 0.0),
    (0.5, -0.3),
    (0.5, 1.3),
    (-0.4, 0.6),
    (0.8, -0.3),
)

#: Eight held-out evaluation samples (frozen from the deterministic builder).
SCALED_EVALUATION_ROWS = (
    (-0.52, 0.453),
    (-0.648, 0.468),
    (-0.89, 0.701),
    (0.63, 1.1),
    (-0.381, -1.146),
    (-0.463, 1.055),
    (-1.491, 1.529),
    (0.994, 1.174),
)

BRANCH_A_WEIGHTS = (
    (0.66468, -0.98952),
    (-0.83497, -0.36748),
    (0.42179, 0.66884),
    (0.70476, 0.36981),
    (-0.68558, 0.8216),
    (-0.93904, 0.79837),
)
BRANCH_A_BIAS = (0.07459, 0.08409, -0.02365, 0.04248, 0.08384, 0.08409)

BRANCH_B_WEIGHTS = (
    (-0.53227, 0.78559),
    (0.70123, 0.31329),
    (-0.34275, -0.52422),
    (-0.55573, -0.27448),
    (0.57303, -0.67001),
    (0.7704, -0.67837),
)
BRANCH_B_BIAS = (-0.06514, -0.07879, 0.00479, -0.05071, -0.05643, -0.08472)

#: Certified canonical optimum for SCALED_MAX_ERROR.
SCALED_OPTIMAL_PROMOTED = (('branch_b', 4),)
SCALED_OPTIMAL_PAYLOAD = 26


def scaled_deployment_graph():
    """Build the 12-channel two-branch cancellation deployment graph."""
    return Graph(
        2,
        (
            ('branch_a', Dense('input', BRANCH_A_WEIGHTS, BRANCH_A_BIAS)),
            ('act_a', ReLU('branch_a')),
            ('branch_b', Dense('input', BRANCH_B_WEIGHTS, BRANCH_B_BIAS)),
            ('mix', Add('act_a', 'branch_b')),
        ),
        'mix',
    )


def scaled_deployment_calibration(graph=None):
    graph = graph or scaled_deployment_graph()
    return calibrate(graph, SCALED_CALIBRATION_ROWS)


def scaled_deployment_cohorts(*, max_error=SCALED_MAX_ERROR,
                              max_saturation_rate=SCALED_SATURATION_LIMIT):
    return (Cohort('deploy', SCALED_EVALUATION_ROWS, max_error, max_saturation_rate),)


def scaled_deployment_scenario():
    """Return ``(graph, calibration, cohorts, budget, quota)`` for the headline check."""
    graph = scaled_deployment_graph()
    calibration = calibrate(graph, SCALED_CALIBRATION_ROWS)
    cohorts = scaled_deployment_cohorts()
    return graph, calibration, cohorts, SCALED_BYTE_BUDGET, SCALED_EVALUATION_QUOTA
