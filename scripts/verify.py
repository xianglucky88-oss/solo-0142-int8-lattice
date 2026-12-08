import argparse
import json
import platform
from unittest import TestCase

from dataclasses import asdict, replace
from int8lattice import Add, Dense, Graph, Tensor, calibrate, compare, compile_graph, predict
from int8lattice.fixtures import representative_rows, residual_graph
from int8lattice.qparams import Quantization
from int8lattice.requant import Multiplier, apply
from int8lattice.tensor import quantize


def ready():
    graph = residual_graph()
    rows = representative_rows()
    return graph, rows, compile_graph(graph, calibrate(graph, rows))


def calibration():
    graph, rows, _ = ready()
    first, second = calibrate(graph, rows), calibrate(graph, reversed(rows))
    assert first.quantization == second.quantization
    assert all(lo <= 0 <= hi for lo, hi in first.ranges.values())
    with TestCase().assertRaises(ValueError):
        calibrate(graph, [(float('nan'), 0)])
    with TestCase().assertRaises(ValueError):
        calibrate(graph, [])
    return {'ranges': dict(first.ranges), 'samples': first.samples, 'order_invariant': True}


def compile_plan():
    graph, rows, plan = ready()
    channels = plan.instructions[0].kernel.channels
    assert channels[0].scale > channels[1].scale
    with TestCase().assertRaises(ValueError):
        Graph(2, (('bad', Dense('input', ((1,),), (0,))),), 'bad')
    with TestCase().assertRaises(ValueError):
        Graph(2, (('bad', Add('input', 'later')),), 'bad')
    calibration = calibrate(graph, rows)
    bad = replace(calibration, quantization={'input': plan.input_params})
    with TestCase().assertRaises(ValueError):
        compile_graph(graph, bad)
    return {'instructions': [step.name for step in plan.instructions], 'weight_channel_scales': [c.scale for c in channels], 'invalid_plans_rejected': 3}


def execute():
    _, _, plan = ready()
    inputs, _ = quantize((0.5, -0.3), plan.input_params)
    result = predict(plan, inputs)
    assert result.output == predict(plan, (0.5, -0.3)).output
    assert result.output.values == (53, 46), result.output.values
    assert all(-128 <= code <= 127 for value in result.trace.values() for code in value.values)
    with TestCase().assertRaises(ValueError):
        predict(plan, Tensor((0, 0), Quantization(1, 0)))
    with TestCase().assertRaises(ValueError):
        predict(plan, [1])
    return {'integer_output': list(result.output.values), 'decoded_output': result.output.real(), 'checked_operator_count': len(plan.instructions)}


def comparison():
    _, _, plan = ready()
    rows = ((-0.4, 0.6), (0.8, -0.3), (1.25, 0.35), (-0.7, 0.15))
    report = compare(plan, rows)
    assert report['output'].max_absolute < 0.025 and report['output'].values == 8
    with TestCase().assertRaises(ValueError):
        compare(plan, [])
    return {name: asdict(error) for name, error in report.items()}


def saturate():
    _, _, plan = ready()
    result = predict(plan, (20, -20))
    half = Multiplier.from_ratio(0.5)
    assert [apply(((value, half),)) for value in (-3, -1, 1, 3)] == [-2, -1, 1, 2]
    assert apply(((1, half), (-1, half))) == 0
    assert result.trace['input'].values == (127, -128) and result.saturation['input'] == 2
    assert result.saturation['main'] == 1
    return {'saturated_per_node': dict(result.saturation), 'half_ties': [-2, -1, 1, 2], 'signed_rails': list(result.trace['input'].values)}


def precision_fixture():
    from int8lattice import Cohort

    graph = residual_graph()
    calibration = calibrate(graph, representative_rows())
    cohorts = (Cohort('nominal', ((0.5, -0.3), (1., -2.)), 0.1),
               Cohort('shift', ((-1.3, -1.9),), 0.0066))
    return graph, calibration, cohorts


def deployment_budget():
    from int8lattice import select_precision

    graph, calibration, cohorts = precision_fixture()
    smallest = select_precision(graph, calibration, cohorts, byte_budget=8)
    choices = select_precision(graph, calibration, cohorts, byte_budget=10)
    assert smallest.selected.layout.promoted == () and len(smallest.alternatives) == 1
    assert len(choices.alternatives) == 5
    assert len(choices.weight_payload()) == choices.selected.layout.payload_bytes <= 10
    with TestCase().assertRaises(ValueError):
        select_precision(graph, calibration, cohorts, byte_budget=7)
    return {'payload_bytes': len(choices.weight_payload()), 'candidates': len(choices.alternatives)}


def precision_lowering():
    graph, calibration, _ = precision_fixture()
    mixed = compile_graph(graph, calibration, weight_bits={('main', 0): 16})
    ordinary = compile_graph(graph, calibration)
    from int8lattice.precision_layout import encode_weights

    assert len(encode_weights(mixed)) == len(encode_weights(ordinary)) + 2
    from int8lattice.reference import reference_trace

    sample = (-1.3, -1.9)
    expected = reference_trace(graph, sample)[graph.output]
    error = [max(abs(a-b) for a, b in zip(predict(plan, sample).output.real(), expected, strict=True))
             for plan in (ordinary, mixed)]
    assert error[1] < error[0]
    return {'int8_error': error[0], 'mixed_error': error[1], 'extra_payload_bytes': 2}



def cohort_ranking():
    from int8lattice import select_precision

    graph, calibration, cohorts = precision_fixture()
    selection = select_precision(graph, calibration, cohorts, byte_budget=12)
    assert len(selection.alternatives) == 11
    assert selection.selected.passed and selection.selected.layout.promoted
    assert selection.selected == min(selection.alternatives, key=lambda item: item.rank())
    assert selection.audit(tuple(reversed(cohorts))) == tuple(reversed(selection.selected.cohorts))
    return {'selected_channels': selection.selected.layout.promoted,
            'competing_worst_errors': sorted({max(x.maximum_error for x in item.cohorts) for item in selection.alternatives})}


def frozen_drift():
    from int8lattice import Cohort, select_precision

    graph, calibration, cohorts = precision_fixture()
    selection = select_precision(graph, calibration, cohorts, byte_budget=10)
    payload = selection.weight_payload()
    shifted = selection.audit([Cohort('unseen', ((120., -90.),), .01, 0.0)])
    assert not shifted[0].passed and selection.weight_payload() == payload
    return {'shift_error': shifted[0].maximum_error, 'payload_unchanged': True}


def search_limit():
    from int8lattice import select_precision

    graph, calibration, cohorts = precision_fixture()
    with TestCase().assertRaises(ValueError):
        select_precision(graph, calibration, cohorts, byte_budget=16, max_layouts=3)
    with TestCase().assertRaises(ValueError):
        select_precision(graph, calibration, (cohorts[0], cohorts[0]), byte_budget=8)
    return {'unbounded_search_rejected': True, 'duplicate_cohort_rejected': True}


def deployment_resume():
    from int8lattice import (
        Cohort,
        DeploymentSearch,
        resume_deployment,
        select_deployment,
        select_precision,
        state_from_json,
        state_to_json,
    )
    from int8lattice.deployment import (
        PROVEN_NO_SOLUTION,
        PROVEN_OPTIMAL,
        UNDECIDED,
        canonical_layouts,
    )
    from int8lattice.deployment_fixtures import (
        SCALED_BYTE_BUDGET,
        SCALED_EVALUATION_QUOTA,
        SCALED_EVALUATION_ROWS,
        SCALED_MAX_ERROR,
        SCALED_OPTIMAL_PAYLOAD,
        SCALED_OPTIMAL_PROMOTED,
        scaled_deployment_scenario,
    )
    from int8lattice.precision_layout import dense_sizes

    graph, calibration, cohorts, budget, quota = scaled_deployment_scenario()
    channel_count = len(dense_sizes(graph))
    layout_count = len(canonical_layouts(graph, budget))
    assert channel_count >= 12 and layout_count >= 100 and quota == 16

    # 1) One quota-16 leg must deliver the certified optimum.
    headline = select_deployment(graph, calibration, cohorts,
                                  byte_budget=budget, evaluation_quota=quota)
    assert headline.status == PROVEN_OPTIMAL, headline.status
    assert headline.evaluations_used <= quota
    assert headline.selected.layout.promoted == SCALED_OPTIMAL_PROMOTED
    assert headline.selected.layout.payload_bytes == SCALED_OPTIMAL_PAYLOAD <= budget
    payload = headline.weight_payload()
    assert len(payload) == headline.selected.layout.payload_bytes <= budget
    evidence = headline.evidence_check()
    assert evidence['consistent']
    assert evidence['sample_records'] == len(SCALED_EVALUATION_ROWS)
    for cohort_report in evidence['cohorts']:
        assert cohort_report['matches_stored']

    # 2) Pause after four evaluations, cross a zero-quota leg, resume; cached
    #    layouts are never evaluated (or counted) again.
    session = DeploymentSearch(graph, calibration, cohorts,
                               byte_budget=budget, evaluation_quota=quota)
    first_leg = session.run(4)
    assert first_leg.status == UNDECIDED and first_leg.evaluations_used == 4
    checkpoint = state_from_json(state_to_json(first_leg.state))
    zero_leg = resume_deployment(checkpoint, graph, calibration, cohorts,
                                 evaluation_quota=0)
    assert zero_leg.status == UNDECIDED
    assert zero_leg.evaluations_used == 4 and zero_leg.leg_evaluations == 0
    continued = resume_deployment(zero_leg.state, graph, calibration, cohorts,
                                  evaluation_quota=quota)
    assert continued.status == PROVEN_OPTIMAL
    assert continued.selected.layout.promoted == SCALED_OPTIMAL_PROMOTED
    assert continued.evaluations_used == headline.evaluations_used == 12
    completed_keys = [json.dumps(item['layout'], sort_keys=True)
                      for item in continued.state['completed']]
    assert len(completed_keys) == len(set(completed_keys))

    # 3) Resume is refused when graph, quantization parameters or samples change.
    tampered = []
    other_graph = residual_graph()
    with TestCase().assertRaises(ValueError):
        resume_deployment(checkpoint, other_graph, calibration, cohorts)
    tampered.append('graph')
    shifted_calibration = calibrate(graph, SCALED_EVALUATION_ROWS + ((9.0, -9.0),))
    with TestCase().assertRaises(ValueError):
        resume_deployment(checkpoint, graph, shifted_calibration, cohorts)
    tampered.append('quantization')
    changed_cohorts = (Cohort('deploy', SCALED_EVALUATION_ROWS[:-1] + ((0.0, 0.0),),
                              SCALED_MAX_ERROR),)
    with TestCase().assertRaises(ValueError):
        resume_deployment(checkpoint, graph, calibration, changed_cohorts)
    tampered.append('samples')
    forged = dict(checkpoint)
    forged['fingerprint'] = '0' * 64
    with TestCase().assertRaises(ValueError):
        resume_deployment(forged, graph, calibration, cohorts)
    tampered.append('fingerprint')

    # 4) Quota exhaustion is an explicit undecided verdict; exhausting the
    #    universe with an impossible gate yields proven_no_solution.
    impossible = (Cohort('impossible', SCALED_EVALUATION_ROWS, max_error=1e-9),)
    no_solution_session = DeploymentSearch(graph, calibration, impossible,
                                           byte_budget=budget, evaluation_quota=16)
    bounded = no_solution_session.run()
    assert bounded.status == UNDECIDED and bounded.evaluations_used == 16
    exhausted = no_solution_session.run(10 ** 6)
    assert exhausted.status == PROVEN_NO_SOLUTION
    assert exhausted.evaluations_used == layout_count

    # 5) The extended legacy entry point shares the resumable engine while the
    #    original exhaustive behaviour and its candidate-cap error stay intact.
    small_graph, small_calibration, small_cohorts = precision_fixture()
    legacy_resume = select_precision(small_graph, small_calibration, small_cohorts,
                                     byte_budget=12, evaluation_quota=16)
    assert legacy_resume.status == PROVEN_OPTIMAL
    assert legacy_resume.selected.layout.promoted == (('main', 0),)
    assert legacy_resume.evaluations_used == 2

    return {
        'scenario': {
            'topology': 'two Dense branches with ReLU and cross-branch Add cancellation',
            'upgradeable_channels': channel_count,
            'byte_budget': budget,
            'budget_feasible_layouts': layout_count,
            'complete_evaluation_quota': quota,
        },
        'headline': {
            'status': headline.status,
            'evaluations_used': headline.evaluations_used,
            'quota_remaining': quota - headline.evaluations_used,
            'selected_promoted': [[node, index] for node, index
                                  in headline.selected.layout.promoted],
            'payload_bytes': len(payload),
            'budget_limit': budget,
            'evidence_consistent': evidence['consistent'],
            'evidence_nodes': evidence['nodes'],
            'node_sample_records': evidence['sample_records'],
            'cohort_gates': [
                {'name': item.name, 'maximum_error': item.maximum_error,
                 'saturation_rate': item.saturation_rate, 'passed': item.passed}
                for item in headline.selected.cohorts
            ],
        },
        'pause_resume': {
            'first_leg_evaluations': first_leg.evaluations_used,
            'zero_quota_leg_new_evaluations': zero_leg.leg_evaluations,
            'resumed_status': continued.status,
            'total_unique_evaluations': continued.evaluations_used,
            'cached_layouts_not_repeated': True,
        },
        'resume_identity_rejections': tampered,
        'tri_state': {
            'quota16_status': bounded.status,
            'quota16_evaluations': bounded.evaluations_used,
            'exhausted_status': exhausted.status,
            'exhausted_evaluations': exhausted.evaluations_used,
        },
        'legacy_entry': {
            'status': legacy_resume.status,
            'selected_promoted': [[node, index] for node, index
                                  in legacy_resume.selected.layout.promoted],
            'evaluations_used': legacy_resume.evaluations_used,
        },
    }


WORKFLOWS = {'calibrate': calibration, 'compile': compile_plan, 'execute': execute, 'compare': comparison, 'saturate': saturate}
WORKFLOWS.update(budget=deployment_budget, lowering=precision_lowering, ranking=cohort_ranking,
                 drift=frozen_drift, search=search_limit, deployment=deployment_resume)


def verification_report(workflow):
    environment = dict(python=platform.python_version(), system=platform.system(), machine=platform.machine())
    if workflow != 'all':
        return dict(environment, workflows={workflow: WORKFLOWS[workflow]()})
    return dict(environment, workflows={label: case() for label, case in WORKFLOWS.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate numerical evidence for compiled quantization plans')
    parser.add_argument('workflow', nargs='?', default='all', choices=['all', *WORKFLOWS])
    parser.add_argument('--output', type=argparse.FileType('w'), help='write deployment verification as JSON')
    cli = parser.parse_args()
    evidence = json.dumps(verification_report(cli.workflow), indent=2)
    if cli.output is None:
        print(evidence)
    else:
        with cli.output:
            cli.output.write(evidence + '\n')
