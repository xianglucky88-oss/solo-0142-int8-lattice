"""Allocation facade for the multi-expert window solver.

The implementation lives in :mod:`int8lattice.expert_routing`; this module is a
stable, vocabulary-oriented entry point for callers/tests that think in terms
of window allocation.
"""

from .expert_routing import (
    ExpertAllocationError,
    ExpertAssignment,
    assign_experts,
    best_assignment_bruteforce,
    enumerate_assignments,
    allocate_expert_window,
    route_experts,
)

__all__ = [
    'ExpertAllocationError', 'ExpertAssignment', 'assign_experts',
    'best_assignment_bruteforce', 'enumerate_assignments',
    'allocate_expert_window', 'route_experts',
]
