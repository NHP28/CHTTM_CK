"""The evolutionary loop: sample -> prompt -> LLM edit -> evaluate -> store (paper figure 2).

One iteration = one LLM sample. Every prompt, response, program and score is written
to the run folder, and a stopped run (for example on a rate limit) can be resumed.

Modes (the ablations of paper section 4 that fit this scale):
  full          evolution + expert context in the prompt
  no_evolution  every prompt edits the initial program; no prior programs are shown
  no_context    evolution, but the human-written expert context is removed
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from . import diffs, evaluator, prompts
from .circle_packing import PAPER_RESULTS
from .database import Program, ProgramDatabase

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / 'artifacts' / 'alphaevolve'
SEED_PROGRAM = Path(__file__).parent / 'seeds' / 'circle_packing.py'
MODES = {'full': {'evolution': True, 'context': True},
         'no_evolution': {'evolution': False, 'context': True},
         'no_context': {'evolution': True, 'context': False}}


@dataclass
class RunConfig:
    mode: str = 'full'
    seed: int = 0
    n: int = 26
    iterations: int = 60
    time_budget: float = 10.0
    islands: int = 3
    migration_interval: int = 10
    strong_probability: float = 0.0
    temperature: float = 0.8

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f'unknown mode {self.mode!r}')
        if not (1 <= self.n <= 200 and 1 <= self.iterations <= 5000 and 1 <= self.time_budget <= 3600
                and 1 <= self.islands <= 16 and self.migration_interval >= 1):
            raise ValueError('run configuration out of range')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def source_hash():
    digest = hashlib.sha256()
    # Only files that can change what a search does; analysis.py is deliberately left out.
    names = ('circle_packing', 'sandbox', '_runner', 'evaluator', 'diffs', 'database', 'prompts', 'llm', 'controller')
    for path in [Path(__file__).with_name(name + '.py') for name in names] + [SEED_PROGRAM]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _program_from(result, code, identifier, parent_id, island, iteration, extra=None):
    return Program(id=identifier, code=code, parent_id=parent_id, island=island, iteration=iteration,
                   valid=result['valid'], score=result['score'],
                   block_size=len(diffs.evolve_block(code)) if code else 0,
                   radius_std=result.get('radius_std', 0.0), error=result.get('error', ''),
                   meta={'stage': result.get('stage'), 'stdout_tail': result.get('stdout_tail', ''), **(extra or {})})


def _history_line(program, best, seconds, usage=None):
    return {'iteration': program.iteration, 'id': program.id, 'parent': program.parent_id, 'island': program.island,
            'valid': program.valid, 'score': program.score, 'best_so_far': best, 'block_size': program.block_size,
            'radius_std': program.radius_std, 'error': program.error, 'meta': program.meta,
            'seconds': seconds, 'usage': usage or {}}


def _save_program(run_dir, program, result):
    (run_dir / 'programs').mkdir(parents=True, exist_ok=True)
    if program.code:
        (run_dir / 'programs' / f'{program.id:04d}.py').write_text(program.code, encoding='utf-8')
    write_json(run_dir / 'programs' / f'{program.id:04d}.json',
               {'id': program.id, 'parent': program.parent_id, 'valid': program.valid, 'score': program.score,
                'error': program.error, 'construction': result.get('construction')})


def _restore(run_dir, database, config):
    """Rebuild the database from history.jsonl; return the lines already recorded."""
    lines = [json.loads(line) for line in (run_dir / 'history.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    for line in lines:
        path = run_dir / 'programs' / f"{line['id']:04d}.py"
        program = Program(id=line['id'], code=path.read_text(encoding='utf-8') if path.exists() else '',
                          parent_id=line['parent'], island=line['island'], iteration=line['iteration'],
                          valid=line['valid'], score=line['score'], block_size=line['block_size'],
                          radius_std=line['radius_std'], error=line['error'], meta=line['meta'])
        database.add(program, all_islands=program.id == 0)
        if MODES[config.mode]['evolution'] and program.id and program.iteration % config.migration_interval == 0:
            database.migrate()
    return lines


def run(config, run_dir, llm, progress=print, seed_code=None):
    """Run (or resume) one search and return its summary."""
    run_dir = Path(run_dir)
    settings = MODES[config.mode]
    meta = {'configuration': asdict(config), 'llm': llm.describe(), 'source_sha256': source_hash(),
            'problem': 'B.12 circle packing in the unit square, maximise the sum of radii'}
    config_path = run_dir / 'config.json'
    if config_path.exists():
        saved = json.loads(config_path.read_text(encoding='utf-8'))
        # A run may be extended with more iterations; everything else has to match.
        same = {**saved['configuration'], 'iterations': config.iterations} == meta['configuration']
        if not same or saved['source_sha256'] != meta['source_sha256']:
            raise ValueError(f'{run_dir} holds a run with a different configuration or source; use a new folder')
        if saved['configuration']['iterations'] > config.iterations:
            raise ValueError(f'{run_dir} already has more iterations than requested')
        write_json(config_path, {**saved, 'configuration': meta['configuration']})
    else:
        write_json(config_path, {**meta, 'created_at_utc': datetime.now(timezone.utc).isoformat()})

    database = ProgramDatabase(islands=config.islands)
    history_path = run_dir / 'history.jsonl'
    started = time.perf_counter()
    if history_path.exists():
        lines = _restore(run_dir, database, config)
        progress(f'Tiếp tục từ vòng {len(lines)}/{config.iterations}')
    else:
        code = seed_code or SEED_PROGRAM.read_text(encoding='utf-8')
        result = evaluator.evaluate(code, config.n, config.time_budget)
        if not result['valid']:
            raise ValueError('initial program is invalid: ' + result['error'])
        initial = _program_from(result, code, 0, None, 0, 0, {'origin': 'seed'})
        database.add(initial, all_islands=True)
        _save_program(run_dir, initial, result)
        lines = [_history_line(initial, initial.score, result['seconds'])]
        history_path.write_text(json.dumps(lines[0], ensure_ascii=False) + '\n', encoding='utf-8')
        progress(f'Chương trình khởi đầu: {initial.score:.6f}')
    initial = database.programs[0]

    for iteration in range(len(lines), config.iterations + 1):
        tick = time.perf_counter()
        rng = np.random.default_rng([config.seed, iteration])
        island = (iteration - 1) % config.islands
        if settings['evolution']:
            parent, inspirations = database.sample(island, rng)
        else:
            parent, inspirations = initial, []
        messages = prompts.build(parent, inspirations, config.n, config.time_budget, settings['context'])
        write_json(run_dir / 'prompts' / f'{iteration:04d}.json',
                   {'parent': parent.id, 'inspirations': [p.id for p in inspirations], 'messages': messages})
        reply = llm.complete(messages, rng)  # LLMUnavailable stops the run; history so far is kept
        write_json(run_dir / 'responses' / f'{iteration:04d}.json', reply)
        extra = {'model': reply.get('model'), 'finish_reason': reply.get('finish_reason')}
        try:
            code, extra['edit'] = diffs.apply_response(parent.code, reply['text'])
            result = evaluator.evaluate(code, config.n, config.time_budget)
        except ValueError as exc:
            code, result = '', {'valid': False, 'score': 0.0, 'stage': 'edit', 'error': str(exc)[:500]}
        program = _program_from(result, code, iteration, parent.id, island, iteration, extra)
        database.add(program)
        _save_program(run_dir, program, result)
        best = database.best().score
        line = _history_line(program, best, time.perf_counter() - tick, reply.get('usage'))
        with history_path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(line, ensure_ascii=False) + '\n')
        lines.append(line)
        if settings['evolution'] and iteration % config.migration_interval == 0:
            database.migrate()
        status = f'{program.score:.6f}' if program.valid else f'lỗi ({program.meta["stage"]})'
        progress(f'[{config.mode} seed {config.seed}] vòng {iteration}/{config.iterations}: {status} | tốt nhất {best:.6f}')

    return summarise(run_dir, config, lines, database, time.perf_counter() - started)


def summarise(run_dir, config, lines, database, seconds):
    best = database.best()
    proposals = lines[1:]
    stages = {}
    for line in proposals:
        key = 'valid' if line['valid'] else 'failed_' + str(line['meta'].get('stage'))
        stages[key] = stages.get(key, 0) + 1
    paper = PAPER_RESULTS.get(config.n)
    construction = json.loads((run_dir / 'programs' / f'{best.id:04d}.json').read_text(encoding='utf-8'))['construction']
    summary = {'configuration': asdict(config), 'status': 'complete', 'llm_samples': len(proposals),
               'initial_score': lines[0]['score'], 'best_score': best.score, 'best_program': best.id,
               'best_found_at_iteration': best.iteration, 'curve': [line['best_so_far'] for line in lines],
               'outcomes': stages, 'valid_fraction': stages.get('valid', 0) / max(1, len(proposals)),
               'improved_over_parent': sum(1 for line in proposals if line['valid'] and line['parent'] is not None
                                           and line['score'] > database.programs[line['parent']].score),
               'tokens': {key: sum(int(line['usage'].get(key) or 0) for line in proposals)
                          for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')},
               'evaluation_seconds_this_session': seconds, 'paper': paper,
               'gap_to_paper': (paper['alphaevolve'] - best.score) if paper else None,
               'completed_at_utc': datetime.now(timezone.utc).isoformat()}
    write_json(run_dir / 'summary.json', summary)
    write_json(run_dir / 'best_construction.json', construction)
    (run_dir / 'best_program.py').write_text(best.code, encoding='utf-8')
    return summary


def study(name, modes, seeds, llm, progress=print, **options):
    """Run every (seed, mode) pair of an ablation study; finished runs are skipped."""
    summaries = []
    for seed in seeds:
        for mode in modes:
            run_dir = ARTIFACTS / name / f'{mode}_s{seed}'
            if (run_dir / 'summary.json').exists():
                saved = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))
                if saved['llm_samples'] >= options.get('iterations', RunConfig.iterations):
                    progress(f'Đã có kết quả: {run_dir.name}')
                    summaries.append(saved)
                    continue
            summaries.append(run(RunConfig(mode=mode, seed=seed, **options), run_dir, llm, progress))
    return summaries
