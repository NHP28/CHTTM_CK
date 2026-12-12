"""Run LLM-written candidate programs in a separate, time-limited Python process.

Two layers, both deliberately simple:
1. screen(): a static check of the source (allowed imports, no file/process access).
2. run_program(): a child process started with `python -I` and killed on timeout.

This is hygiene for a course experiment, not a security boundary. Generated code is
still code: run the experiments on a machine you are willing to run that code on.
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

RUNNER = Path(__file__).with_name('_runner.py')
ALLOWED_IMPORTS = {'numpy', 'scipy', 'math', 'random', 'itertools', 'functools', 'collections',
                   'time', 'heapq', 'bisect', 'dataclasses', 'typing'}
FORBIDDEN_NAMES = {'open', 'exec', 'eval', 'compile', '__import__', 'input', 'breakpoint',
                   'globals', 'locals', 'vars', 'getattr', 'setattr', 'delattr', 'exit', 'quit'}
FORBIDDEN_ATTRIBUTES = {'load', 'save', 'savez', 'savez_compressed', 'savetxt', 'loadtxt', 'genfromtxt',
                        'fromfile', 'tofile', 'memmap', 'dump', 'DataSource', 'system', 'popen',
                        'ctypeslib', 'f2py', 'testing'}


def screen(code):
    """Raise ValueError when the source uses something outside the allowed subset."""
    if len(code) > 60000:
        raise ValueError('program is longer than 60000 characters')
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f'syntax error: {exc.msg} (line {exc.lineno})') from None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise ValueError('relative imports are not allowed')
            modules = [node.module or '']
        else:
            modules = []
        for module in modules:
            if module.split('.')[0] not in ALLOWED_IMPORTS:
                raise ValueError(f'import of "{module}" is not allowed')
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise ValueError(f'use of "{node.id}" is not allowed')
        if isinstance(node, ast.Attribute) and (node.attr.startswith('__') or node.attr in FORBIDDEN_ATTRIBUTES):
            raise ValueError(f'attribute ".{node.attr}" is not allowed')
    if not any(isinstance(node, ast.FunctionDef) and node.name == 'run_packing' for node in tree.body):
        raise ValueError('program must define run_packing(n, time_budget) at top level')


GRACE = 10.0  # seconds a program may overrun its time budget before it is killed


def run_program(code, n, time_budget, grace=None):
    """Execute run_packing(n, time_budget) and return the raw output or the failure reason."""
    grace = GRACE if grace is None else grace
    environment = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='alphaevolve_') as directory:
        candidate = Path(directory) / 'candidate.py'
        output = Path(directory) / 'out.json'
        candidate.write_text(code, encoding='utf-8')
        command = [sys.executable, '-I', '-X', 'utf8', str(RUNNER), str(candidate), str(output), str(n), str(time_budget)]
        try:
            process = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace',
                                     timeout=time_budget + grace, cwd=directory, env=environment)
        except subprocess.TimeoutExpired:
            return {'ok': False, 'error': f'timeout: no result after {time_budget + grace:.0f}s '
                                          f'(time_budget was {time_budget:g}s)', 'seconds': time.perf_counter() - started}
        seconds = time.perf_counter() - started
        if process.returncode != 0 or not output.exists():
            lines = (process.stderr or '').strip().splitlines()
            return {'ok': False, 'error': 'runtime error: ' + ' | '.join(lines[-3:])[-600:], 'seconds': seconds}
        try:
            payload = json.loads(output.read_text(encoding='utf-8'))
        except ValueError:
            return {'ok': False, 'error': 'program output could not be read', 'seconds': seconds}
    return {'ok': True, 'centers': payload['centers'], 'radii': payload['radii'], 'seconds': seconds,
            'stdout_tail': (process.stdout or '')[-400:]}
