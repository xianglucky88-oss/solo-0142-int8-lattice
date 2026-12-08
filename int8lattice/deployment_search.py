"""Compatibility module path for the resumable deployment search.

The implementation lives in :mod:`int8lattice.deployment`; this module
re-exports its public surface for callers that prefer the
``deployment_search`` module name alongside ``precision_search``.
"""

from .deployment import (
    STATE_KIND,
    UNDECIDED,
    DeploymentResult,
    DeploymentSearch,
    LayoutEvaluation,
    NodeEvidence,
    PROVEN_NO_SOLUTION,
    PROVEN_OPTIMAL,
    SampleEvidence,
    canonical_layouts,
    check_layout_evidence,
    deployment_fingerprint,
    evaluate_layout,
    resume_deployment,
    select_deployment,
    state_from_json,
    state_to_json,
)

__all__ = [
    'STATE_KIND', 'UNDECIDED', 'DeploymentResult', 'DeploymentSearch',
    'LayoutEvaluation', 'NodeEvidence', 'PROVEN_NO_SOLUTION', 'PROVEN_OPTIMAL',
    'SampleEvidence', 'canonical_layouts', 'check_layout_evidence',
    'deployment_fingerprint', 'evaluate_layout', 'resume_deployment',
    'select_deployment', 'state_from_json', 'state_to_json',
]
