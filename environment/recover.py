#!/usr/bin/env python3
"""Legacy diagnostic: summarizes observed marks but does not infer latent recovery."""
import json
import sys
from pathlib import Path


def summarize(case):
    rows = []
    for trace in case['traces']:
        rows.append({
            'id': trace['id'],
            'photons': len(trace['photons']),
            'channels': [sum(p['channel'] == c for p in trace['photons']) for c in (0, 1)],
        })
    return rows


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('usage: recover.py INPUT.json OUTPUT.json')
    case = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'case_id': case['case_id'], 'diagnostic': summarize(case)}))
