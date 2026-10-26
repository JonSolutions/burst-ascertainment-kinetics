#!/usr/bin/env python3
"""Reference solver for selection-conditioned Markov-modulated photon kinetics
with hidden stochastic two-channel detector recovery.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import expm, expm_frechet

NM = 3
ND = 4  # bit c == 1 means detector channel c is blocked
N = NM * ND
ONES = np.ones(N)


def idx(z, d):
    return 4 * z + d


def molecular_generator(model, scale):
    raw = np.asarray(model['transition_rates'], dtype=float)
    q = np.zeros((NM, NM), dtype=float)
    q[0, 1] = float(scale) * raw[0, 1]
    q[1, 0] = float(scale) * raw[1, 0]
    q[0, 2] = raw[0, 2]
    q[1, 2] = raw[1, 2]
    for z in range(NM):
        q[z, z] = -sum(q[z, j] for j in range(NM) if j != z)
    dq = np.zeros_like(q)
    for z, j in ((0, 1), (1, 0)):
        dq[z, j] = q[z, j]
        dq[z, z] -= q[z, j]
    return q, dq


def gain_at(trace, t):
    for row in trace['laser']:
        if row['start'] <= t < row['end']:
            return np.asarray(row['gain'], dtype=float)
    if abs(t - trace['duration']) < 1e-12:
        return np.asarray(trace['laser'][-1]['gain'], dtype=float)
    raise ValueError('laser schedule does not cover trace')


def intensity(model, gain):
    return np.asarray(model['background'], dtype=float) + np.asarray(model['brightness'], dtype=float) * gain


def no_event_generator(model, q, dq, recovery, gain):
    lam = intensity(model, gain)
    a = np.zeros((N, N), dtype=float)
    da = np.zeros((N, N), dtype=float)
    for z in range(NM):
        for d in range(ND):
            i = idx(z, d)
            hidden_out = 0.0
            for zp in range(NM):
                if zp == z or q[z, zp] == 0:
                    continue
                r = q[z, zp]
                a[i, idx(zp, d)] += r
                hidden_out += r
                if dq[z, zp] != 0:
                    da[i, idx(zp, d)] += dq[z, zp]
            for c in (0, 1):
                if d & (1 << c):
                    r = recovery[c]
                    d2 = d & ~(1 << c)
                    a[i, idx(z, d2)] += r
                    hidden_out += r
            live_hazard = 0.0
            for c in (0, 1):
                if not (d & (1 << c)):
                    live_hazard += lam[z, c]
            a[i, i] = -hidden_out - live_hazard
            da[i, i] = dq[z, z]
    return a, da


def photon_matrix(model, gain, channel):
    lam = intensity(model, gain)
    b = np.zeros((N, N), dtype=float)
    c = int(channel)
    for z in range(NM):
        for d in range(ND):
            if d & (1 << c):
                continue
            b[idx(z, d), idx(z, 3)] = lam[z, c]
    return b


def initial_joint(pi):
    row = np.zeros(N, dtype=float)
    for z in range(NM):
        row[idx(z, 0)] = pi[z]
    return row


def build_ops(trace, model, q, dq, query_times):
    event_map = {float(p['time']): int(p['channel']) for p in trace['photons']}
    cuts = {0.0, float(trace['duration'])}
    for row in trace['laser']:
        cuts.add(float(row['start']))
        cuts.add(float(row['end']))
    cuts.update(event_map)
    cuts.update(float(t) for t in query_times)
    points = sorted(cuts)
    ops = []
    query_at = {}
    recovery = np.asarray(trace['recovery_rate'], dtype=float)
    for j, t in enumerate(points):
        if t in event_map:
            c = event_map[t]
            ops.append((photon_matrix(model, gain_at(trace, t), c), None, None, None))
        query_at[t] = len(ops)
        if j + 1 == len(points):
            continue
        hi = points[j + 1]
        dt = hi - t
        if dt <= 0:
            continue
        gain = gain_at(trace, (t + hi) / 2.0)
        a, da = no_event_generator(model, q, dq, recovery, gain)
        ops.append((expm(a * dt), a, da, dt))
    return ops, query_at


def trigger_probability(trace, model, q, dq, pi):
    """Probability that the second recorded photon occurs before the deadline.

    Before selection there are two count stages: no recorded photons yet, and
    exactly one recorded photon. A photon from the second stage exits the
    transient system into the accepted set.
    """
    deadline = float(trace['trigger_deadline'])
    cuts = {0.0, deadline}
    for row in trace['laser']:
        for x in (float(row['start']), float(row['end'])):
            if 0.0 < x < deadline:
                cuts.add(x)
    points = sorted(cuts)
    alpha = np.zeros(2 * N, dtype=float)
    alpha[:N] = initial_joint(pi)
    dalpha = np.zeros(2 * N, dtype=float)
    recovery = np.asarray(trace['recovery_rate'], dtype=float)
    for lo, hi in zip(points, points[1:]):
        gain = gain_at(trace, (lo + hi) / 2.0)
        a, da = no_event_generator(model, q, dq, recovery, gain)
        bsum = photon_matrix(model, gain, 0) + photon_matrix(model, gain, 1)
        h = np.zeros((2 * N, 2 * N), dtype=float)
        dh = np.zeros_like(h)
        h[:N, :N] = a
        h[:N, N:] = bsum
        h[N:, N:] = a
        dh[:N, :N] = da
        dh[N:, N:] = da
        dt = hi - lo
        m = expm(h * dt)
        dm = expm_frechet(h * dt, dh * dt, compute_expm=False)
        dalpha = dalpha @ m + alpha @ dm
        alpha = alpha @ m
    survive = float(alpha @ np.ones(2 * N))
    p = 1.0 - survive
    dp = -float(dalpha @ np.ones(2 * N))
    if not (p > 0.0 and math.isfinite(p)):
        raise ValueError('invalid trigger probability')
    return p, dp


def direction_dwell(state):
    e = np.zeros((N, N), dtype=float)
    for d in range(ND):
        e[idx(state, d), idx(state, d)] = 1.0
    return e


def direction_blocked(channel):
    e = np.zeros((N, N), dtype=float)
    for z in range(NM):
        for d in range(ND):
            if d & (1 << channel):
                e[idx(z, d), idx(z, d)] = 1.0
    return e


def direction_switch(q, src, dst):
    e = np.zeros((N, N), dtype=float)
    if q[src, dst] == 0:
        return e
    for d in range(ND):
        e[idx(src, d), idx(dst, d)] = q[src, dst]
    return e


def trace_info(trace, model, q, dq, pi, query_times, extended):
    ops, query_at = build_ops(trace, model, q, dq, query_times)
    fwd = [initial_joint(pi)]
    scales = []
    loglike = 0.0
    for m, _a, _da, _dt in ops:
        row = fwd[-1] @ m
        s = float(row @ ONES)
        if not (s > 0 and math.isfinite(s)):
            raise ValueError('impossible observation sequence')
        fwd.append(row / s)
        scales.append(s)
        loglike += math.log(s)
    psel, dpsel = trigger_probability(trace, model, q, dq, pi)
    conditional = loglike - math.log(psel)
    if not extended:
        return conditional, psel, None

    bwd = [None] * (len(ops) + 1)
    bwd[-1] = ONES.copy()
    for k in range(len(ops) - 1, -1, -1):
        bwd[k] = ops[k][0] @ bwd[k + 1] / scales[k]

    state_post = {}
    detector_post = {}
    for t in query_times:
        k = query_at[float(t)]
        w = fwd[k] * bwd[k]
        w = w / np.sum(w)
        mol = np.zeros(NM)
        live = np.zeros(2)
        for z in range(NM):
            for d in range(ND):
                v = w[idx(z, d)]
                mol[z] += v
                for c in (0, 1):
                    if not (d & (1 << c)):
                        live[c] += v
        state_post[float(t)] = mol.tolist()
        detector_post[float(t)] = live.tolist()

    dwell = np.zeros(NM)
    blocked = np.zeros(2)
    switches = np.zeros((NM, NM))
    dlog = 0.0
    dwell_dirs = [direction_dwell(z) for z in range(NM)]
    block_dirs = [direction_blocked(c) for c in (0, 1)]
    switch_dirs = {(i, j): direction_switch(q, i, j) for i, j in ((0, 1), (1, 0), (0, 2), (1, 2))}

    for k, (_m, a, da, dt) in enumerate(ops):
        if a is None:
            continue
        left, right = fwd[k], bwd[k + 1]
        inv = 1.0 / scales[k]
        dm = expm_frechet(a * dt, da * dt, compute_expm=False)
        dlog += float(left @ dm @ right) * inv
        for z, e in enumerate(dwell_dirs):
            x = expm_frechet(a * dt, e * dt, compute_expm=False)
            dwell[z] += float(left @ x @ right) * inv
        for c, e in enumerate(block_dirs):
            x = expm_frechet(a * dt, e * dt, compute_expm=False)
            blocked[c] += float(left @ x @ right) * inv
        for (i, j), e in switch_dirs.items():
            x = expm_frechet(a * dt, e * dt, compute_expm=False)
            switches[i, j] += float(left @ x @ right) * inv

    score = dlog - dpsel / psel
    return conditional, psel, (state_post, detector_post, dwell, blocked, switches, score)


def solve(case):
    pi = np.asarray(case['initial_state'], dtype=float)
    grid = sorted(float(v) for v in case['scale_grid'])
    queries_by_trace = {}
    for q in case['queries']:
        queries_by_trace.setdefault(q['trace_id'], []).append(float(q['time']))

    candidates = []
    for mid, model in enumerate(case['models']):
        for scale in grid:
            q, dq = molecular_generator(model, scale)
            total = 0.0
            try:
                for trace in case['traces']:
                    ll, _p, _ = trace_info(trace, model, q, dq, pi, [], False)
                    total -= ll
            except (ValueError, OverflowError, FloatingPointError):
                total = math.inf
            candidates.append((total, mid, scale))
    objective, mid, scale = min(candidates)
    model = case['models'][mid]
    q, dq = molecular_generator(model, scale)

    selection = []
    state_map = {}
    detector_map = {}
    dwell = np.zeros(NM)
    blocked = np.zeros(2)
    switches = np.zeros((NM, NM))
    rate_score = 0.0
    full = 0.0
    for trace in case['traces']:
        wanted = queries_by_trace.get(trace['id'], [])
        ll, p, extra = trace_info(trace, model, q, dq, pi, wanted, True)
        full -= ll
        selection.append(float(p))
        states, detectors, tdwell, tblocked, tjumps, grad = extra
        for t, v in states.items():
            state_map[(trace['id'], t)] = v
        for t, v in detectors.items():
            detector_map[(trace['id'], t)] = v
        dwell += tdwell
        blocked += tblocked
        switches += tjumps
        rate_score += grad

    return {
        'case_id': case['case_id'],
        'model_id': model['id'],
        'kinetic_scale': float(scale),
        'conditional_nll': float(full),
        'selection_probabilities': selection,
        'smoothed_states': [state_map[(qv['trace_id'], float(qv['time']))] for qv in case['queries']],
        'detector_live_probabilities': [detector_map[(qv['trace_id'], float(qv['time']))] for qv in case['queries']],
        'dwell_seconds': dwell.tolist(),
        'detector_blocked_seconds': blocked.tolist(),
        'expected_switches': switches.tolist(),
        'rate_score': float(rate_score),
    }


def main():
    if len(sys.argv) != 3:
        raise SystemExit('usage: recover.py INPUT.json OUTPUT.json')
    case = json.loads(Path(sys.argv[1]).read_text())
    ans = solve(case)
    out = Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ans, separators=(',', ':'), allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
