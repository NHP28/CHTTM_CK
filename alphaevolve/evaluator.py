"""Evaluation cascade: static screen -> quick smoke run -> full run -> independent verification.

Mirrors section 2.4 of the paper at small scale: a candidate reaches the expensive
stage only after it has passed the cheap ones. The score is the verified sum of radii
of the construction the program returned (0 for anything invalid).
"""
from __future__ import annotations

from . import sandbox
from .circle_packing import validate

SMOKE_BUDGET = 1.0


def _failed(stage, error, seconds=0.0):
    return {'valid': False, 'score': 0.0, 'sum_radii': 0.0, 'stage': stage, 'error': error,
            'seconds': seconds, 'construction': None, 'radius_std': 0.0}


def evaluate(code, n=26, time_budget=10.0, smoke=True):
    try:
        sandbox.screen(code)
    except ValueError as exc:
        return _failed('screen', str(exc))

    seconds = 0.0
    if smoke:
        quick = sandbox.run_program(code, n, SMOKE_BUDGET)
        seconds += quick['seconds']
        if not quick['ok']:
            return _failed('smoke', f'with time_budget={SMOKE_BUDGET:g}s: ' + quick['error'], seconds)
        check = validate(quick['centers'], quick['radii'], n)
        if not check['valid']:
            return _failed('smoke', f'with time_budget={SMOKE_BUDGET:g}s: ' + check['reason'], seconds)

    full = sandbox.run_program(code, n, time_budget)
    seconds += full['seconds']
    if not full['ok']:
        return _failed('full', full['error'], seconds)
    check = validate(full['centers'], full['radii'], n)
    if not check['valid']:
        return _failed('full', check['reason'], seconds)
    return {'valid': True, 'score': check['sum_radii'], 'sum_radii': check['sum_radii'], 'stage': 'full',
            'error': '', 'seconds': seconds, 'run_seconds': full['seconds'],
            'construction': {'centers': full['centers'], 'radii': full['radii']},
            'radius_std': check['radius_std'], 'min_pair_gap': check['min_pair_gap'],
            'min_boundary_margin': check['min_boundary_margin'], 'stdout_tail': full.get('stdout_tail', '')}
