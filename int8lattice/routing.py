"""Routing-only entry point for the multi-expert window allocator.

Thin compatibility facade over :mod:`int8lattice.expert_routing`.
"""

from .expert_routing import (
    ExpertAllocationError,
    ExpertAssignment,
    assign_experts,
    best_assignment_bruteforce,
    enumerate_assignments,
    normalize_capacities,
    normalize_gate_codes,
    allocate_expert_window,
    route_experts,
    solve_expert_assignment,
)

__all__ = [
    'ExpertAllocationError', 'ExpertAssignment', 'assign_experts',
    'best_assignment_bruteforce', 'enumerate_assignments',
    'normalize_capacities', 'normalize_gate_codes',
    'allocate_expert_window', 'route_experts', 'solve_expert_assignment',
]
