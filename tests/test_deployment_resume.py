"""Behavioral tests for the resumable deployment selection contract.

Runs under plain ``python3 tests/test_deployment_resume.py`` (no pytest
dependency) and under pytest.  Every assertion mirrors the deployment
requirements: canonical payload ordering, tri-state verdicts, quota
accounting, zero-quota pause/resume, identity guards, node/sample evidence,
byte-budget export and the 16-evaluation proof on a 12-channel / 299-layout
two-branch cancellation graph.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import int8lattice.deployment as deployment
from int8lattice import (
    Cohort,
    DeploymentSearch,
    Dense,
    Graph,
    PROVEN_NO_SOLUTION,
    PROVEN_OPTIMAL,
    UNDECIDED,
    calibrate,
    compile_graph,
    predict,
    resume_deployment,
    select_deployment,
    select_precision,
    state_from_json,
    state_to_json,
)
from int8lattice.deployment_fixtures import (
    SCALED_BYTE_BUDGET,
    SCALED_EVALUATION_QUOTA,
    SCALED_EVALUATION_ROWS,
    SCALED_OPTIMAL_PAYLOAD,
    SCALED_OPTIMAL_PROMOTED,
    SCALED_MAX_ERROR,
    scaled_deployment_calibration,
    scaled_deployment_cohorts,
    scaled_deployment_graph,
    scaled_deployment_scenario,
)
from int8lattice.fixtures import representative_rows, residual_graph
from int8lattice.precision_layout import dense_sizes
from int8lattice.precision_search import measure, prepare_cohorts
from int8lattice.reference import reference_trace


def raises(value_error_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except value_error_type:
        return
    raise AssertionError(f'expected {value_error_type.__name__} to be raised')


def counting_evaluator():
    original = deployment.evaluate_layout
    state = {'calls': 0}

    def wrapper(*args, **kwargs):
        state['calls'] += 1
        return original(*args, **kwargs)

    deployment.evaluate_layout = wrapper
    return state, original


def restore_evaluator(original):
    deployment.evaluate_layout = original


# ---------------------------------------------------------------------------
# Headline scenario
# ---------------------------------------------------------------------------

def test_scaled_headline_delivers_optimal_within_16_evaluations():
    graph, calibration, cohorts, budget, quota = scaled_deployment_scenario()
    assert len(dense_sizes(graph)) >= 12
    layouts = deployment.canonical_layouts(graph, budget)
    assert len(layouts) >= 100
    assert quota == 16

    result = select_deployment(
        graph, calibration, cohorts, byte_budget=budget, evaluation_quota=quota
    )
    assert result.status == PROVEN_OPTIMAL, result.status
    assert result.evaluations_used <= quota
    assert result.selected.layout.promoted == SCALED_OPTIMAL_PROMOTED
    assert result.selected.layout.payload_bytes == SCALED_OPTIMAL_PAYLOAD <= budget
    assert result.selected.passed

    payload = result.weight_payload()
    assert len(payload) == result.selected.layout.payload_bytes
    assert len(payload) <= budget
    assert payload == deployment.encode_weights(result.plan)

    check = result.evidence_check()
    assert check['consistent'] is True
    assert 'mix' in check['nodes'] and 'branch_a' in check['nodes']
    assert check['sample_records'] == len(SCALED_EVALUATION_ROWS) * 1


def test_engine_aggregates_match_legacy_measure():
    graph, calibration, cohorts, budget, _ = scaled_deployment_scenario()
    result = select_deployment(
        graph, calibration, cohorts, byte_budget=budget, evaluation_quota=16
    )
    prepared = prepare_cohorts(graph, cohorts)
    legacy = measure(result.plan, prepared)
    stored = result.selected.cohorts
    assert len(legacy) == len(stored)
    for old, new in zip(legacy, stored, strict=True):
        assert old.name == new.name
        assert old.samples == new.samples
        assert old.maximum_error == new.maximum_error
        assert old.mean_error == new.mean_error
        assert old.saturation_rate == new.saturation_rate
        assert old.passed == new.passed


def test_oracle_prefix_matches_engine_across_thresholds():
    graph = scaled_deployment_graph()
    calibration = scaled_deployment_calibration(graph)
    cohorts = scaled_deployment_cohorts(max_error=1e9)
    layouts = deployment.canonical_layouts(graph, SCALED_BYTE_BUDGET)
    prepared = prepare_cohorts(graph, cohorts)
    maxima = []
    for layout in layouts:
        plan = compile_graph(
            graph, calibration, weight_bits=dict.fromkeys(layout.promoted, 16)
        )
        maxima.append(measure(plan, prepared)[0].maximum_error)

    for threshold in (0.01, 0.019227391960784268, SCALED_MAX_ERROR, 0.025, 0.05, 100.0):
        gate = (Cohort('deploy', SCALED_EVALUATION_ROWS, threshold),)
        first = next((i for i, value in enumerate(maxima) if value <= threshold), None)
        result = select_deployment(
            graph, calibration, gate,
            byte_budget=SCALED_BYTE_BUDGET, evaluation_quota=16,
        )
        if first is not None and first + 1 <= 16:
            assert result.status == PROVEN_OPTIMAL, (threshold, result.status)
            assert result.selected.layout == layouts[first]
            assert result.evaluations_used == first + 1
        else:
            assert result.status == UNDECIDED, (threshold, result.status)
            assert result.selected is None
            assert result.evaluations_used == 16


# ---------------------------------------------------------------------------
# Pause / resume / quota
# ---------------------------------------------------------------------------

def test_pause_resume_across_zero_quota_does_not_repeat():
    graph, calibration, cohorts, budget, _ = scaled_deployment_scenario()
    spy, original = counting_evaluator()
    try:
        session = DeploymentSearch(
            graph, calibration, cohorts, byte_budget=budget, evaluation_quota=16
        )
        first = session.run(4)
        assert first.status == UNDECIDED
        assert session.evaluations_used == 4
        assert spy['calls'] == 4
        state = state_from_json(state_to_json(first.state))
        assert isinstance(state, dict) and state['kind'] == deployment.STATE_KIND

        zero = resume_deployment(state, graph, calibration, cohorts, evaluation_quota=0)
        assert zero.status == UNDECIDED
        assert zero.evaluations_used == 4
        assert zero.leg_evaluations == 0
        assert spy['calls'] == 4

        continued = resume_deployment(
            zero.state, graph, calibration, cohorts, evaluation_quota=16
        )
        assert continued.status == PROVEN_OPTIMAL
        assert continued.selected.layout.promoted == SCALED_OPTIMAL_PROMOTED
        assert continued.evaluations_used == 12
        assert spy['calls'] == 12
        keys = [item['layout'] for item in continued.state['completed']]
        assert len(keys) == len({json.dumps(k, sort_keys=True) for k in keys})
    finally:
        restore_evaluator(original)


def test_resuming_terminal_checkpoint_costs_zero_evaluations():
    graph, calibration, cohorts, budget, _ = scaled_deployment_scenario()
    finished = select_deployment(
        graph, calibration, cohorts, byte_budget=budget, evaluation_quota=16
    )
    assert finished.status == PROVEN_OPTIMAL
    spy, original = counting_evaluator()
    try:
        again = resume_deployment(
            finished.state, graph, calibration, cohorts, evaluation_quota=16
        )
        assert again.status == PROVEN_OPTIMAL
        assert again.evaluations_used == finished.evaluations_used
        assert spy['calls'] == 0
    finally:
        restore_evaluator(original)


def test_zero_quota_fresh_session_is_undecided():
    graph, calibration, cohorts, budget, _ = scaled_deployment_scenario()
    session = DeploymentSearch(
        graph, calibration, cohorts, byte_budget=budget, evaluation_quota=0
    )
    result = session.run()
    assert result.status == UNDECIDED
    assert result.evaluations_used == 0
    assert result.candidates == ()


def test_undecided_prefix_then_exhaustive_no_solution():
    graph, calibration, _cohorts, budget, _ = scaled_deployment_scenario()
    impossible = (Cohort('impossible', SCALED_EVALUATION_ROWS, max_error=1e-9),)
    session = DeploymentSearch(
        graph, calibration, impossible, byte_budget=budget, evaluation_quota=16
    )
    first = session.run()
    assert first.status == UNDECIDED
    assert first.evaluations_used == 16
    assert first.candidates == ()

    done = session.run(10 ** 6)
    assert done.status == PROVEN_NO_SOLUTION
    assert done.selected is None
    assert done.candidates == ()
    assert done.evaluations_used == len(session.layouts) == 299


def test_resume_rejects_changed_graph():
    graph, calibration, cohorts, budget, _ = scaled_deployment_scenario()
    state = select_deployment(
        graph, calibration, cohorts, byte_budget=budget, evaluation_quota=4
    ).state
    other_graph = residual_graph()
    raises(ValueError, resume_deployment, state, other_graph, calibration, cohorts)


def test_resume_rejects_changed_quantization_parameters():
    graph, calibration, cohorts, budget, _ = scaled_deployment_scenario()
    state = select_deployment(
        graph, calibration, cohorts, byte_budget=budget, evaluation_quota=4
    ).state
    shifted_calibration = calibrate(
        graph, SCALED_EVALUATION_ROWS + ((9.0, -9.0), (-8.0, 8.0))
    )
    assert shifted_calibration.quantization['mix'] != calibration.quantization['mix']
    raises(
        ValueError, resume_deployment, state, graph, shifted_calibration, cohorts
    )


def test_resume_rejects_changed_samples():
    graph, calibration, cohorts, budget, _ = scaled_deployment_scenario()
    state = select_deployment(
        graph, calibration, cohorts, byte_budget=budget, evaluation_quota=4
    ).state
    changed_cohorts = (
        Cohort('deploy', SCALED_EVALUATION_ROWS[:-1] + ((0.0, 0.0),), SCALED_MAX_ERROR),
    )
    raises(ValueError, resume_deployment, state, graph, calibration, changed_cohorts)


def test_resume_rejects_tampered_fingerprint():
    graph, calibration, cohorts, budget, _ = scaled_deployment_scenario()
    state = select_deployment(
        graph, calibration, cohorts, byte_budget=budget, evaluation_quota=4
    ).state
    state['fingerprint'] = '0' * 64
    raises(ValueError, resume_deployment, state, graph, calibration, cohorts)


# ---------------------------------------------------------------------------
# API compatibility, channels, budget, evidence, ordering, saturation
# ---------------------------------------------------------------------------

def test_small_residual_new_entry_and_legacy_path():
    graph = residual_graph()
    calibration = calibrate(graph, representative_rows())
    cohorts = (
        Cohort('nominal', ((0.5, -0.3), (1.0, -2.0)), 0.1),
        Cohort('shift', ((-1.3, -1.9),), 0.0066),
    )
    result = select_precision(
        graph, calibration, cohorts, byte_budget=12, evaluation_quota=16
    )
    assert result.status == PROVEN_OPTIMAL
    assert result.selected.layout.promoted == (('main', 0),)
    assert result.evaluations_used == 2
    assert len(result.weight_payload()) == result.selected.layout.payload_bytes == 10

    legacy = select_precision(graph, calibration, cohorts, byte_budget=12)
    assert len(legacy.alternatives) == 11
    assert legacy.selected.layout.promoted == (('main', 0),)
    raises(
        ValueError, select_precision,
        graph, calibration, cohorts, byte_budget=16, max_layouts=3,
    )
    raises(
        ValueError, select_precision,
        graph, calibration, (cohorts[0], cohorts[0]), byte_budget=8,
    )


def test_explicit_upgrade_channels_and_validation():
    graph, calibration, cohorts, budget, _ = scaled_deployment_scenario()
    result = select_deployment(
        graph, calibration, cohorts, byte_budget=budget,
        upgrade_channels=[('branch_a', 0), ('branch_b', 4)],
        evaluation_quota=16,
    )
    assert len(result.layouts) == 4
    assert result.status == PROVEN_OPTIMAL
    assert result.selected.layout.promoted == (('branch_b', 4),)
    assert result.evaluations_used == 3

    raises(ValueError, select_deployment, graph, calibration, cohorts,
           byte_budget=budget, upgrade_channels=[('unknown', 0)])
    raises(ValueError, select_deployment, graph, calibration, cohorts,
           byte_budget=budget, upgrade_channels=[('branch_b', 99)])
    raises(ValueError, select_deployment, graph, calibration, cohorts,
           byte_budget=budget,
           upgrade_channels=[('branch_b', 4), ('branch_b', 4)])
    raises(ValueError, select_deployment, graph, calibration, cohorts,
           byte_budget=23)


def test_evidence_matches_direct_node_sample_execution():
    graph, calibration, cohorts, budget, _ = scaled_deployment_scenario()
    result = select_deployment(
        graph, calibration, cohorts, byte_budget=budget, evaluation_quota=16
    )
    sample_index = 6
    row = SCALED_EVALUATION_ROWS[sample_index]
    record = result.selected.samples[sample_index]
    assert record.cohort == 'deploy'
    assert record.sample_index == sample_index
    assert record.sample == row

    node = record.node('mix')
    expected = reference_trace(graph, row)['mix']
    prediction = predict(result.plan, row)
    assert node.expected == tuple(expected)
    assert node.actual == prediction.output.real()
    assert node.codes == prediction.output.values
    assert node.saturation == prediction.saturation['mix']
    direct_errors = tuple(abs(a - b) for a, b in zip(expected, prediction.output.real(), strict=True))
    assert node.errors == direct_errors
    assert node.max_error == max(direct_errors)
    assert node.mean_error == sum(direct_errors) / len(direct_errors)


def test_candidate_ordering_payload_then_channel_identifiers():
    graph = scaled_deployment_graph()
    layouts = deployment.canonical_layouts(graph, SCALED_BYTE_BUDGET)
    keys = [(layout.payload_bytes, layout.promoted) for layout in layouts]
    assert keys == sorted(keys)
    # Baseline first; every layout's payload equals baseline plus row bytes.
    assert layouts[0].promoted == () and layouts[0].payload_bytes == 24

    # Asymmetric channel widths create an exact byte tie between the three
    # wide-node channels (3 * 2 = 6) and the two head channels (2 * 3 = 6).
    mixed = Graph(
        2,
        (
            ('wide', Dense(
                'input', ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0)), (0.0, 0.0, 0.0))),
            ('head', Dense(
                'wide', ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), (0.0, 0.0))),
        ),
        'head',
    )
    mixed_layouts = deployment.canonical_layouts(mixed, 24)
    tied = [
        layout for layout in mixed_layouts
        if layout.payload_bytes == 18
        and set(layout.promoted) in (
            {('wide', 0), ('wide', 1), ('wide', 2)},
            {('head', 0), ('head', 1)},
        )
    ]
    assert len(tied) == 2
    assert tied[0].promoted == (('head', 0), ('head', 1))
    assert tied[1].promoted == (('wide', 0), ('wide', 1), ('wide', 2))


def test_saturation_gate_is_evaluated_on_same_layout():
    # The residual ``main`` Dense saturates one of its two output codes on
    # the (20, -20) sample; making it the graph output puts that count in the
    # cohort saturation gate (rate = 1 / 2 = 0.5).
    graph = Graph(
        2,
        (('main', Dense('input', ((0.6, -0.4), (0.04, 0.1)), (0.03, 0.01))),),
        'main',
    )
    calibration = calibrate(graph, representative_rows())
    sample = (20.0, -20.0)
    sat_row = (sample,)
    assert predict(compile_graph(graph, calibration), sample).saturation['main'] == 1

    strict = Cohort('sat', sat_row, max_error=100.0, max_saturation_rate=0.0)
    strict_result = select_deployment(
        graph, calibration, (strict,), byte_budget=4, evaluation_quota=None
    )
    baseline = strict_result.evaluations[0]
    output_record = baseline.samples[0].node('main')
    assert output_record.saturation == 1
    assert baseline.cohorts[0].saturation_rate == 0.5
    assert baseline.cohorts[0].passed is False
    assert strict_result.status == PROVEN_NO_SOLUTION

    boundary = Cohort('sat', sat_row, max_error=100.0, max_saturation_rate=0.5)
    boundary_result = select_deployment(
        graph, calibration, (boundary,), byte_budget=4, evaluation_quota=16
    )
    assert boundary_result.status == PROVEN_OPTIMAL
    assert boundary_result.selected.layout.promoted == ()
    assert boundary_result.selected.cohorts[0].passed is True


def test_state_is_json_serializable_and_summary_is_clean():
    graph, calibration, cohorts, budget, _ = scaled_deployment_scenario()
    result = select_deployment(
        graph, calibration, cohorts, byte_budget=budget, evaluation_quota=16
    )
    text = state_to_json(result.state)
    restored = state_from_json(text)
    assert restored['fingerprint'] == result.state['fingerprint']
    assert restored['completed'] == result.state['completed']
    summary = result.summary()
    json.dumps(summary)  # must not raise
    assert summary['status'] == PROVEN_OPTIMAL
    assert summary['layout_universe'] == 299


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _run_all():
    tests = sorted(
        (name, obj)
        for name, obj in sorted(globals().items())
        if name.startswith('test_') and callable(obj)
    )
    failures = []
    for name, fn in tests:
        try:
            fn()
            print(f'PASS {name}')
        except Exception as exc:  # noqa: BLE001 - report all failures
            import traceback
            failures.append((name, traceback.format_exc()))
            print(f'FAIL {name}: {exc!r}')
    print(f'\n{len(tests) - len(failures)}/{len(tests)} tests passed')
    if failures:
        for name, tb in failures:
            print('\n' + '=' * 70 + f'\n{name}\n' + '=' * 70)
            print(tb)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(_run_all())
