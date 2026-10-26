"""Analytic boundary tests for the joint detector-state model."""
import math
import numpy as np

from test_inference import run_artifact, assert_answer
from independent import expected


def test_zero_brightness_detector_recovery_boundary():
    # With state-independent emission and no molecular jumps, molecular posterior is fixed,
    # but hidden detector recovery still changes the live probabilities and likelihood.
    model = {
        'id': 'flat-a',
        'transition_rates': [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        'brightness': [[18., 7.], [18., 7.], [18., 7.]],
        'background': [1.2, 0.8],
    }
    trace = {
        'id': 't0', 'duration': 0.18, 'trigger_deadline': 0.04,
        'recovery_rate': [45., 60.],
        'laser': [
            {'start': 0., 'end': 0.09, 'gain': [1., 0.45]},
            {'start': 0.09, 'end': 0.18, 'gain': [0.5, 1.1]},
        ],
        'photons': [
            {'time': 0.012, 'channel': 0},
            {'time': 0.073, 'channel': 1},
            {'time': 0.141, 'channel': 0},
        ],
    }
    case = {
        'case_id': 'analytic-flat', 'initial_state': [0.2, 0.7, 0.1],
        'models': [model, {**model, 'id': 'flat-b'}], 'scale_grid': [1.4, 0.7],
        'traces': [trace],
        'queries': [{'trace_id': 't0', 'time': t} for t in [0., 0.03, 0.1, 0.18]],
    }
    truth = expected(case)
    # Molecular state remains exactly at the prior because all states have equal optics and no transitions.
    assert np.max(np.abs(np.asarray(truth['smoothed_states']) - np.asarray(case['initial_state']))) < 1e-10
    response = run_artifact(case)
    assert_answer(response, truth, case)
