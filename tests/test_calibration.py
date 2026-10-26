"""Verifier calibration checks.

These checks do not grade the submitted artifact. They pin the numerical separation
used by the verifier so that accepted tolerances remain wider than normal numerical
variation but narrower than known incomplete implementations.
"""
import math
import numpy as np
import pytest

from fixtures import make_case, make_stress_case
from independent import conditional_loglike, expected, selection_probability, transition_matrix
from test_inference import RATE_SCORE_TOL, SWITCH_TOL


CASES = [make_case(3101), make_case(3137), make_stress_case()]


def _chosen(case):
    ans = expected(case)
    model = next(m for m in case['models'] if m['id'] == ans['model_id'])
    return ans, model, float(ans['kinetic_scale'])


def _conditional_sum(case, model, scale):
    q = transition_matrix(model, scale)
    pi = np.asarray(case['initial_state'], dtype=float)
    return sum(conditional_loglike(t, model, q, pi) for t in case['traces'])


def _unconditional_sum(case, model, scale):
    q = transition_matrix(model, scale)
    pi = np.asarray(case['initial_state'], dtype=float)
    total = 0.0
    for trace in case['traces']:
        total += conditional_loglike(trace, model, q, pi)
        total += np.log(selection_probability(trace, model, q, pi))
    return total


@pytest.mark.parametrize('case', CASES, ids=['seed-3101', 'seed-3137', 'stress'])
def test_rate_score_correct_finite_difference_agrees(case):
    truth, model, scale = _chosen(case)
    h = 1e-5
    fd = float(np.real(
        _conditional_sum(case, model, scale * math.exp(h))
        - _conditional_sum(case, model, scale * math.exp(-h))
    ) / (2.0 * h))
    # A conventional symmetric finite difference is an independent correct route
    # from the verifier's complex-step derivative and agrees far inside the bound.
    assert abs(fd - truth['rate_score']) < 2e-6


@pytest.mark.parametrize('case', CASES, ids=['seed-3101', 'seed-3137', 'stress'])
def test_rate_score_omitting_selection_derivative_is_rejected(case):
    truth, model, scale = _chosen(case)
    h = 1e-5
    defective = float(np.real(
        _unconditional_sum(case, model, scale * math.exp(h))
        - _unconditional_sum(case, model, scale * math.exp(-h))
    ) / (2.0 * h))
    # This is the natural defect of differentiating the observed trace density but
    # forgetting d/dlog(scale) log P(selection).  The chosen cases separate it
    # from the accepted score by at least several verifier tolerances.
    assert abs(defective - truth['rate_score']) > 7 * RATE_SCORE_TOL


@pytest.mark.parametrize('case', CASES, ids=['seed-3101', 'seed-3137', 'stress'])
def test_switch_count_dwell_times_rate_ablation_is_rejected(case):
    truth, model, scale = _chosen(case)
    q = transition_matrix(model, scale)
    dwell = np.asarray(truth['dwell_seconds'], dtype=float)
    naive = np.zeros((3, 3))
    for src, dst in ((0, 1), (1, 0), (0, 2), (1, 2)):
        naive[src, dst] = dwell[src] * q[src, dst]
    err = float(np.max(np.abs(naive - np.asarray(truth['expected_switches']))))
    # Posterior jump counts cannot be replaced by dwell*time-rate products after
    # conditioning on the observed photons.  The ablation is far outside 0.018.
    assert err > 10 * SWITCH_TOL
