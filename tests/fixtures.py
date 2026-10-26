"""Seeded simulation for the sealed stochastic-recovery photon benchmark."""
import math
import numpy as np


def _q(model, scale):
    raw = np.asarray(model['transition_rates'], dtype=float)
    q = np.zeros((3, 3))
    q[0, 1] = scale * raw[0, 1]
    q[1, 0] = scale * raw[1, 0]
    q[0, 2] = raw[0, 2]
    q[1, 2] = raw[1, 2]
    for z in range(3):
        q[z, z] = -sum(q[z, j] for j in range(3) if j != z)
    return q


def _simulate_once(rng, model, scale, pi, spec):
    q = _q(model, scale)
    bright = np.asarray(model['brightness'], dtype=float)
    bg = np.asarray(model['background'], dtype=float)
    state = int(rng.choice(3, p=pi))
    mask = 0
    photons = []
    t = 0.0
    for row in spec['laser']:
        t = max(t, row['start'])
        finish = row['end']
        gain = np.asarray(row['gain'], dtype=float)
        while t < finish - 1e-15:
            events = []
            total = 0.0
            # Hidden molecular jumps.
            for dst in range(3):
                if dst != state and q[state, dst] > 0:
                    r = q[state, dst]
                    events.append(('mol', dst, r))
                    total += r
            # Hidden detector recovery jumps.
            for c in (0, 1):
                if mask & (1 << c):
                    r = spec['recovery_rate'][c]
                    events.append(('rec', c, r))
                    total += r
            # Only live-channel photons can be recorded and hence matter as events.
            lam = bg + bright[state] * gain
            for c in (0, 1):
                if not (mask & (1 << c)) and lam[c] > 0:
                    r = float(lam[c])
                    events.append(('ph', c, r))
                    total += r
            if total <= 0:
                t = finish
                break
            dt = rng.exponential(1.0 / total)
            if t + dt >= finish:
                t = finish
                break
            t += dt
            u = rng.random() * total
            acc = 0.0
            choice = events[-1]
            for item in events:
                acc += item[2]
                if u <= acc:
                    choice = item
                    break
            kind, val, _ = choice
            if kind == 'mol':
                state = int(val)
            elif kind == 'rec':
                mask &= ~(1 << int(val))
            else:
                photons.append({'time': float(t), 'channel': int(val)})
                mask = 3  # every recorded avalanche cross-blocks both channels
    if len(photons) >= 2 and photons[1]['time'] < spec['trigger_deadline']:
        return photons
    return None


def _random_models(rng, count):
    out = []
    for k in range(count):
        rates = [[0.0, 0.0, 0.0] for _ in range(3)]
        rates[0][1] = float(rng.uniform(1.8, 6.8))
        rates[1][0] = float(rng.uniform(1.6, 5.8))
        rates[0][2] = float(rng.uniform(0.35, 1.6))
        rates[1][2] = float(rng.uniform(0.3, 1.5))
        out.append({
            'id': f'kin-{k}',
            'transition_rates': rates,
            'brightness': [
                [float(rng.uniform(45, 78)), float(rng.uniform(4, 15))],
                [float(rng.uniform(5, 16)), float(rng.uniform(42, 76))],
                [0.0, 0.0],
            ],
            'background': [float(rng.uniform(0.4, 2.0)), float(rng.uniform(0.4, 2.0))],
        })
    return out


def _laser_schedule(rng, duration, n=4):
    cuts = np.linspace(0.0, duration, n + 1)
    rows = []
    for j in range(n):
        # Alternate emphasis while keeping both channels illuminated.
        if j % 2 == 0:
            g = [float(rng.uniform(0.85, 1.55)), float(rng.uniform(0.2, 0.8))]
        else:
            g = [float(rng.uniform(0.2, 0.8)), float(rng.uniform(0.85, 1.55))]
        rows.append({'start': float(cuts[j]), 'end': float(cuts[j + 1]), 'gain': g})
    return rows


def make_case(seed, public=False):
    rng = np.random.default_rng(seed)
    pi = [0.5, 0.44, 0.06]
    models = _random_models(rng, 2 if public else 3)
    scale_grid = [0.62, 0.82, 1.0, 1.23, 1.5, 1.82]
    truth = models[int(rng.integers(0, len(models)))]
    truth_scale = float(scale_grid[int(rng.integers(0, len(scale_grid)))])
    ntraces = 2 if public else 4
    traces, queries = [], []
    for n in range(ntraces):
        duration = float(0.26 + 0.025 * (n % 3) + 0.006 * (seed % 5))
        laser = _laser_schedule(rng, duration, 4)
        spec = {
            'id': f'trace-{n}',
            'duration': duration,
            'trigger_deadline': float(0.085 + 0.008 * ((seed + n) % 4)),
            'recovery_rate': [float(rng.uniform(34, 70)), float(rng.uniform(38, 82))],
            'laser': laser,
        }
        photons = None
        for _ in range(4000):
            photons = _simulate_once(rng, truth, truth_scale, pi, spec)
            if photons is not None and len(photons) >= 2:
                break
        if photons is None:
            raise RuntimeError('could not create selected trace')
        trace = {**spec, 'photons': photons}
        traces.append(trace)
        # Queries sample detector recovery and molecular posterior away from event times.
        candidates = [0.0, duration * 0.19, duration * 0.47, duration * 0.73, duration]
        used = {p['time'] for p in photons}
        for j, t in enumerate(candidates[:(3 if public else 4)]):
            while any(abs(t - e) < 1e-10 for e in used):
                t += 1e-7
            queries.append({'trace_id': trace['id'], 'time': float(t)})
    return {
        'case_id': f'stoch-recovery-{seed}',
        'initial_state': pi,
        'models': models,
        'scale_grid': scale_grid,
        'traces': traces,
        'queries': queries,
    }


def make_stress_case():
    seed = 99017
    rng = np.random.default_rng(seed)
    pi = [0.48, 0.47, 0.05]
    models = _random_models(rng, 4)
    scale_grid = [0.55, 0.72, 0.91, 1.08, 1.31, 1.62, 2.05]
    truth, truth_scale = models[2], 1.31
    traces, queries = [], []
    for n in range(5):
        duration = 0.34 + 0.018 * n
        spec = {
            'id': f'stress-{n}',
            'duration': float(duration),
            'trigger_deadline': float(0.095 + 0.005 * n),
            'recovery_rate': [float(42 + 4 * n), float(50 + 3 * n)],
            'laser': _laser_schedule(rng, duration, 5),
        }
        photons = None
        for _ in range(6000):
            photons = _simulate_once(rng, truth, truth_scale, pi, spec)
            if photons is not None and len(photons) >= 5:
                break
        if photons is None:
            raise RuntimeError('stress generation failed')
        traces.append({**spec, 'photons': photons})
        for frac in (0.0, 0.21, 0.43, 0.66, 0.84, 1.0):
            t = duration * frac
            if any(abs(t - p['time']) < 1e-10 for p in photons):
                t += 2e-7
            queries.append({'trace_id': spec['id'], 'time': float(t)})
    return {
        'case_id': 'stochastic-recovery-stress',
        'initial_state': pi,
        'models': models,
        'scale_grid': scale_grid,
        'traces': traces,
        'queries': queries,
    }


SEEDS = [3101, 3119, 3137, 3163, 3181, 3203]
