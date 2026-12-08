"""Mixture-of-experts facade for the INT8 lattice expert-window feature.

Re-exports the expert bank model, calibration, publication and window runtime
from :mod:`int8lattice.experts` together with the routing primitives from
:mod:`int8lattice.expert_routing`.
"""

from .expert_routing import (
    ExpertAllocationError,
    ExpertAssignment,
    assign_experts,
    best_assignment_bruteforce,
)
from .experts import (
    Assignment,
    Expert,
    ExpertArtifact,
    ExpertBank,
    ExpertCalibration,
    ExpertMeter,
    ExpertPlan,
    ExpertWindowPrediction,
    calibrate_expert_bank,
    calibrate_experts,
    compile_expert_plan,
    compile_experts,
    execute_expert_window,
    gate_code_matrix,
    predict_expert_window,
    predict_window,
    publish_expert_artifact,
    publish_experts,
)

__all__ = [
    'Assignment', 'Expert', 'ExpertAllocationError', 'ExpertArtifact',
    'ExpertAssignment', 'ExpertBank', 'ExpertCalibration', 'ExpertMeter',
    'ExpertPlan', 'ExpertWindowPrediction', 'assign_experts',
    'best_assignment_bruteforce', 'calibrate_expert_bank',
    'calibrate_experts', 'compile_expert_plan', 'compile_experts',
    'execute_expert_window', 'gate_code_matrix',
    'predict_expert_window', 'predict_window', 'publish_expert_artifact',
    'publish_experts',
]
