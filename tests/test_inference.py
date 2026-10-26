"""Artifact-only evaluation on unseen stochastic detector-recovery sessions."""
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from fixtures import make_case, make_stress_case, SEEDS
from independent import expected

TARGET = Path('/app/recover.py')
RATE_SCORE_TOL = 5e-4
SWITCH_TOL = 0.018
EXPECTED = {
    'case_id', 'model_id', 'kinetic_scale', 'conditional_nll',
    'selection_probabilities', 'smoothed_states', 'detector_live_probabilities',
    'dwell_seconds', 'detector_blocked_seconds', 'expected_switches', 'rate_score',
}


def _finite_scalar(x):
    return isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x)


def _unique_pairs(items):
    out = {}
    for k, v in items:
        if k in out:
            raise ValueError('duplicate output key')
        out[k] = v
    return out


def _limit_and_drop():
    resource.setrlimit(resource.RLIMIT_CPU, (70, 72))
    resource.setrlimit(resource.RLIMIT_FSIZE, (2 * 1024 * 1024, 2 * 1024 * 1024))
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)


def run_artifact(case):
    assert TARGET.is_file() and not TARGET.is_symlink(), 'missing or indirect artifact'
    try:
        TARGET.chmod(0o444)
    except PermissionError:
        pass
    assert TARGET.stat().st_size <= 2 * 1024 * 1024
    with tempfile.TemporaryDirectory(prefix='stoch-photon-') as tmp:
        folder = Path(tmp)
        os.chown(folder, 65534, 65534)
        folder.chmod(0o700)
        inp, out = folder / 'input.json', folder / 'output.json'
        inp.write_text(json.dumps(case, separators=(',', ':')))
        inp.chmod(0o444)
        env = {
            'PATH': '/usr/local/bin:/usr/bin:/bin',
            'HOME': '/tmp', 'PYTHONDONTWRITEBYTECODE': '1',
            'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
            'OMP_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1',
        }
        with tempfile.TemporaryFile() as err:
            p = subprocess.run([sys.executable, '-I', str(TARGET), str(inp), str(out)],
                               cwd=folder, env=env, stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=err, timeout=90,
                               preexec_fn=_limit_and_drop)
            err.seek(0)
            msg = err.read(1600)
        assert p.returncode == 0, f'candidate exit {p.returncode}: {msg!r}'
        assert out.is_file() and out.stat().st_size < 2 * 1024 * 1024
        return json.loads(out.read_text(), object_pairs_hook=_unique_pairs,
                          parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite JSON')))


def assert_answer(actual, correct, case):
    assert type(actual) is dict and set(actual) == EXPECTED
    assert actual['case_id'] == case['case_id']
    assert actual['model_id'] == correct['model_id'], 'wrong model'
    assert _finite_scalar(actual['kinetic_scale']) and actual['kinetic_scale'] == correct['kinetic_scale']
    for key, tol in (('conditional_nll', 0.003), ('rate_score', RATE_SCORE_TOL)):
        assert _finite_scalar(actual[key])
        assert abs(actual[key] - correct[key]) <= tol, key
    shaped = (
        ('selection_probabilities', (len(case['traces']),), 0.0015),
        ('smoothed_states', (len(case['queries']), 3), 0.0025),
        ('detector_live_probabilities', (len(case['queries']), 2), 0.0025),
        ('dwell_seconds', (3,), 0.003),
        ('detector_blocked_seconds', (2,), 0.003),
        ('expected_switches', (3, 3), SWITCH_TOL),
    )
    for key, shape, tol in shaped:
        arr = np.asarray(actual[key])
        assert arr.shape == shape, f'{key} shape'
        assert all(_finite_scalar(v) for v in arr.flat), f'{key} nonfinite'
        assert float(np.max(np.abs(arr - np.asarray(correct[key])))) <= tol, key

    sel = np.asarray(actual['selection_probabilities'])
    assert np.all((sel > 0) & (sel <= 1))
    sm = np.asarray(actual['smoothed_states'])
    assert np.all(sm >= -1e-5) and np.all(sm <= 1.00001)
    assert np.all(np.abs(sm.sum(axis=1) - 1) < 1e-5)
    live = np.asarray(actual['detector_live_probabilities'])
    assert np.all(live >= -1e-5) and np.all(live <= 1.00001)
    dwell = np.asarray(actual['dwell_seconds'])
    total_duration = sum(t['duration'] for t in case['traces'])
    assert np.all(dwell >= -1e-5) and abs(float(np.sum(dwell)) - total_duration) < 2e-4
    blocked = np.asarray(actual['detector_blocked_seconds'])
    assert np.all(blocked >= -1e-5) and np.all(blocked <= total_duration + 1e-5)
    jumps = np.asarray(actual['expected_switches'])
    assert np.all(jumps >= -1e-5)
    assert np.all(np.abs(np.diag(jumps)) < 1e-5)
    assert np.all(np.abs(jumps[2, :]) < 1e-5)


@pytest.mark.parametrize('seed', SEEDS)
def test_seeded_joint_sessions(seed):
    case = make_case(seed)
    truth = expected(case)
    response = run_artifact(case)
    assert_answer(response, truth, case)


def test_near_limit_joint_session():
    case = make_stress_case()
    assert len(case['models']) == 4
    assert len(case['scale_grid']) == 7
    assert len(case['traces']) == 5
    assert all(len(t['laser']) == 5 for t in case['traces'])
    assert len(case['queries']) == 30
    truth = expected(case)
    response = run_artifact(case)
    assert_answer(response, truth, case)
