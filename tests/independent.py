"""Independent sealed oracle for joint molecule-detector inference.

This implementation constructs the hidden joint generator directly and uses block
matrix exponentials for posterior path statistics. It does not import the task's
reference solution.
"""
import numpy as np
from scipy.linalg import expm

NM, ND, N = 3, 4, 12
ONE = np.ones(N)


def ix(z, d):
    return z * 4 + d


def transition_matrix(model, scale):
    dtype = complex if np.iscomplexobj(scale) else float
    r = np.asarray(model['transition_rates'], dtype=dtype)
    q = np.zeros((3, 3), dtype=dtype)
    q[0, 1] = scale * r[0, 1]
    q[1, 0] = scale * r[1, 0]
    q[0, 2] = r[0, 2]
    q[1, 2] = r[1, 2]
    for i in range(3):
        q[i, i] = -sum(q[i, j] for j in range(3) if j != i)
    return q


def light(trace, t):
    for row in trace['laser']:
        if row['start'] <= t < row['end']:
            return np.asarray(row['gain'], dtype=float)
    if abs(t - trace['duration']) < 1e-12:
        return np.asarray(trace['laser'][-1]['gain'], dtype=float)
    raise ValueError('schedule gap')


def emission(model, gain):
    return np.asarray(model['background']) + np.asarray(model['brightness']) * gain


def interval_generator(trace, model, q, gain):
    lam = emission(model, gain)
    dtype = complex if np.iscomplexobj(q) else float
    a = np.zeros((N, N), dtype=dtype)
    rec = trace['recovery_rate']
    for z in range(3):
        for d in range(4):
            i = ix(z, d)
            out = 0.0
            for zp in range(3):
                if zp != z and q[z, zp] != 0:
                    a[i, ix(zp, d)] += q[z, zp]
                    out += q[z, zp]
            for c in (0, 1):
                if d & (1 << c):
                    rr = rec[c]
                    a[i, ix(z, d & ~(1 << c))] += rr
                    out += rr
            hazard = sum(lam[z, c] for c in (0, 1) if not (d & (1 << c)))
            a[i, i] = -out - hazard
    return a


def event_matrix(model, gain, c):
    lam = emission(model, gain)
    b = np.zeros((N, N), dtype=float)
    for z in range(3):
        for d in range(4):
            if not (d & (1 << c)):
                b[ix(z, d), ix(z, 3)] = lam[z, c]
    return b


def init_joint(pi):
    a = np.zeros(N)
    for z in range(3):
        a[ix(z, 0)] = pi[z]
    return a


def chain(trace, model, q, wanted=()):
    events = {float(p['time']): int(p['channel']) for p in trace['photons']}
    knots = {0.0, float(trace['duration'])}
    knots.update(events)
    knots.update(float(t) for t in wanted)
    for row in trace['laser']:
        knots.add(float(row['start']))
        knots.add(float(row['end']))
    knots = sorted(knots)
    ops, query_at = [], {}
    for j, lo in enumerate(knots):
        if lo in events:
            ops.append((event_matrix(model, light(trace, lo), events[lo]), None, 0.0))
        query_at[lo] = len(ops)
        if j + 1 == len(knots):
            continue
        hi = knots[j + 1]
        dt = hi - lo
        a = interval_generator(trace, model, q, light(trace, (lo + hi) / 2.0))
        ops.append((expm(a * dt), a, dt))
    return ops, query_at


def selection_probability(trace, model, q, pi):
    """Probability that at least two recorded photons arrive before deadline."""
    deadline = float(trace['trigger_deadline'])
    cuts = {0.0, deadline}
    for row in trace['laser']:
        for v in (row['start'], row['end']):
            if 0.0 < v < deadline:
                cuts.add(float(v))
    dtype = complex if np.iscomplexobj(q) else float
    alpha = np.zeros(2 * N, dtype=dtype)
    alpha[:N] = init_joint(pi)
    cuts = sorted(cuts)
    for lo, hi in zip(cuts, cuts[1:]):
        gain = light(trace, (lo + hi) / 2.0)
        a = interval_generator(trace, model, q, gain)
        b = event_matrix(model, gain, 0) + event_matrix(model, gain, 1)
        h = np.zeros((2 * N, 2 * N), dtype=dtype)
        h[:N, :N] = a
        h[:N, N:] = b
        h[N:, N:] = a
        alpha = alpha @ expm(h * (hi - lo))
    return 1.0 - alpha @ np.ones(2 * N)


def conditional_loglike(trace, model, q, pi):
    ops, _ = chain(trace, model, q, ())
    dtype = complex if np.iscomplexobj(q) else float
    alpha = init_joint(pi).astype(dtype)
    logp = 0.0 + 0.0j if dtype is complex else 0.0
    for m, _a, _dt in ops:
        v = alpha @ m
        s = np.sum(v)
        logp += np.log(s)
        alpha = v / s
    return logp - np.log(selection_probability(trace, model, q, pi))


def block_insert(a, dt, e):
    """Integral exp(A(t-s)) E exp(As) ds via a 24x24 exponential."""
    dtype = complex if np.iscomplexobj(a) else float
    b = np.zeros((2 * N, 2 * N), dtype=dtype)
    b[:N, :N] = a
    b[:N, N:] = e
    b[N:, N:] = a
    return expm(b * dt)[:N, N:]


def posterior(trace, model, q, pi, wanted):
    ops, query_at = chain(trace, model, q, wanted)
    fwd = [init_joint(pi)]
    scales = []
    for m, _a, _dt in ops:
        v = fwd[-1] @ m
        s = float(np.sum(v))
        fwd.append(v / s)
        scales.append(s)
    bwd = [None] * (len(ops) + 1)
    bwd[-1] = ONE.copy()
    for k in range(len(ops) - 1, -1, -1):
        bwd[k] = ops[k][0] @ bwd[k + 1] / scales[k]

    mol = {}
    live = {}
    for t in wanted:
        k = query_at[float(t)]
        w = fwd[k] * bwd[k]
        w /= np.sum(w)
        mp = np.zeros(3)
        lp = np.zeros(2)
        for z in range(3):
            for d in range(4):
                p = w[ix(z, d)]
                mp[z] += p
                for c in (0, 1):
                    if not (d & (1 << c)):
                        lp[c] += p
        mol[float(t)] = mp.tolist()
        live[float(t)] = lp.tolist()

    dwell = np.zeros(3)
    blocked = np.zeros(2)
    switches = np.zeros((3, 3))
    for k, (_m, a, dt) in enumerate(ops):
        if a is None:
            continue
        left, right = fwd[k], bwd[k + 1]
        den = scales[k]
        for z in range(3):
            e = np.zeros((N, N))
            for d in range(4):
                e[ix(z, d), ix(z, d)] = 1.0
            dwell[z] += float(left @ block_insert(a, dt, e) @ right) / den
        for c in (0, 1):
            e = np.zeros((N, N))
            for z in range(3):
                for d in range(4):
                    if d & (1 << c):
                        e[ix(z, d), ix(z, d)] = 1.0
            blocked[c] += float(left @ block_insert(a, dt, e) @ right) / den
        for src, dst in ((0, 1), (1, 0), (0, 2), (1, 2)):
            e = np.zeros((N, N))
            for d in range(4):
                e[ix(src, d), ix(dst, d)] = q[src, dst]
            switches[src, dst] += float(left @ block_insert(a, dt, e) @ right) / den
    return mol, live, dwell, blocked, switches


def expected(case):
    pi = np.asarray(case['initial_state'], dtype=float)
    candidates = []
    for mi, model in enumerate(case['models']):
        for scale in sorted(case['scale_grid']):
            q = transition_matrix(model, float(scale))
            nll = -sum(float(np.real(conditional_loglike(t, model, q, pi))) for t in case['traces'])
            candidates.append((nll, mi, float(scale)))
    nll, mi, scale = min(candidates)
    model = case['models'][mi]
    q = transition_matrix(model, scale)

    query_by_trace = {}
    for row in case['queries']:
        query_by_trace.setdefault(row['trace_id'], []).append(float(row['time']))
    state_map, live_map = {}, {}
    dwell = np.zeros(3)
    blocked = np.zeros(2)
    switches = np.zeros((3, 3))
    selected = []
    for trace in case['traces']:
        selected.append(float(np.real(selection_probability(trace, model, q, pi))))
        s, l, d, b, j = posterior(trace, model, q, pi, query_by_trace.get(trace['id'], []))
        for t, v in s.items():
            state_map[(trace['id'], t)] = v
        for t, v in l.items():
            live_map[(trace['id'], t)] = v
        dwell += d
        blocked += b
        switches += j

    eps = 1e-22
    qc = transition_matrix(model, scale * np.exp(1j * eps))
    score = float(np.imag(sum(conditional_loglike(t, model, qc, pi) for t in case['traces'])) / eps)
    return {
        'case_id': case['case_id'],
        'model_id': model['id'],
        'kinetic_scale': scale,
        'conditional_nll': nll,
        'selection_probabilities': selected,
        'smoothed_states': [state_map[(r['trace_id'], float(r['time']))] for r in case['queries']],
        'detector_live_probabilities': [live_map[(r['trace_id'], float(r['time']))] for r in case['queries']],
        'dwell_seconds': dwell.tolist(),
        'detector_blocked_seconds': blocked.tolist(),
        'expected_switches': switches.tolist(),
        'rate_score': score,
    }
