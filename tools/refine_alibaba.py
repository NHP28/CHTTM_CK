"""Select from saved DeepSeek proposals and local variants, then evaluate on later windows."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datacenter import engine, public_data

STUDY = 'e3982091da6c96b6'
RESULTS = ROOT / 'results/datacenter/alibaba_refinement'
CFG = {'dataset': 'alibaba2018', 'count': 2000, 'machines': 4,
       'max_wait': 30, 'arrival_speedup': 1000.}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def candidate_pool(study):
    candidates = {}

    def add(expression, origin):
        candidates.setdefault(engine.expression_key(expression),
                              {'expression': expression, 'origin': origin})

    for name, expression in engine.BASELINES.items():
        if expression is not None:
            add(expression, {'baseline': name})
    for run in study['runs']:
        summary = read_json(engine.STORE / run['run_id'] / 'summary.json')
        for entry in summary['history'][1:]:
            if entry['valid']:
                add(entry['expression'], {'provider': 'deepseek-flash', 'run_id': run['run_id'],
                                          'proposal_id': entry['id']})
    for w in (.02, .05, .1, .2, .5, 2, 5, 10):
        add(f'-(u + v + {w} * (u/v + v/u))', {'family': 'paper_weight', 'weight': w})
        add(f'-(u + v + {w} * abs(u-v))', {'family': 'absolute_gap', 'weight': w})
        add(f'-(u + v + {w} * (a+b))', {'family': 'residual_sum', 'weight': w})
        add(f'-(u + v + {w} * abs(u-v)/(u+v+0.000001))',
            {'family': 'relative_gap', 'weight': w})
    return list(candidates.values())


def score_candidate(task):
    candidate, traces = task
    scores = engine.evaluate(candidate['expression'], traces, CFG)
    return {**candidate, **{key: scores[key] for key in ('score', 'accepted_rate', 'mean_wait')}}


def rank(candidates, traces, executor):
    entries = list(executor.map(score_candidate, ((entry, traces) for entry in candidates)))
    return sorted(entries, key=lambda row: (row['score'], -len(row['expression'])), reverse=True)


def used_test_jobs():
    """Account for preserved runs and demos even if the window size changed."""
    used = set()
    for path in engine.STORE.glob('*/config.json'):
        if read_json(path)['configuration']['dataset'] != CFG['dataset']:
            continue
        for label in ('dataset.json', 'ood_dataset.json'):
            data_path = path.parent / label
            if not data_path.exists():
                continue
            stored = read_json(data_path)
            traces = stored['test'] if label == 'dataset.json' else stored
            used.update(job['source_job_id'] for trace in traces for job in trace['jobs'])
    for path in engine.RESULTS.glob('comparison_*.json'):
        trace = read_json(path)['trace']
        if trace['source'] == CFG['dataset']:
            used.update(job['source_job_id'] for job in trace['jobs'])
    return used


def run():
    study = read_json(engine.RESULTS / 'studies' / STUDY / 'benchmark.json')
    paper_expression = engine.BASELINES['paper']
    windows = public_data.workloads(CFG['count'], CFG['dataset'], CFG['arrival_speedup'])
    train = windows['train'][2::5][:12]
    validation = windows['validation'][::2]
    used = used_test_jobs()
    test = [trace for trace in windows['test'] if all(job['source_job_id'] not in used for job in trace['jobs'])]
    if len(test) < 3:
        raise ValueError('Need at least three test windows disjoint from saved runs and demos')
    manifest, _ = public_data.source_records(CFG['dataset'])
    plan = {'original_study': STUDY, 'configuration': CFG, 'source_sha256': engine.code_hash(),
            'refinement_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'data_sha256': {split: entry['sha256'] for split, entry in manifest['files'].items()},
            'workloads': {split: [{'window': trace['window'], 'sha256': trace['sha256'], 'tasks': trace['count']}
                                  for trace in traces] for split, traces in
                          [('train', train), ('validation', validation), ('test', test)]},
            'candidates': candidate_pool(study), 'eligibility': 'positive validation gain in both acceptance and utility versus paper',
            'selection': 'top 16 by train utility plus paper; rank by validation utility and then shorter expression',
            'holdout_scope': 'Remaining Alibaba windows disjoint by source job ID from recorded test and demos.'}
    plan_path = RESULTS / 'plan.json'
    result_path = RESULTS / 'result.json'
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError('Existing refinement plan differs. Preserve it before preparing a new study.')
    if result_path.exists():
        print(json.dumps(read_json(result_path)['summary']), flush=True)
        return
    engine.write_json(plan_path, plan)
    print(f"Screening {len(plan['candidates'])} expressions on {len(train)} train windows", flush=True)
    with ProcessPoolExecutor(max_workers=4) as executor:
        screened = rank(plan['candidates'], train, executor)
        engine.write_json(RESULTS / 'train_scores.json', screened)
        finalists = screened[:16]
        if not any(row['expression'] == paper_expression for row in finalists):
            finalists.append(next(row for row in screened if row['expression'] == paper_expression))
        print(f'Validating {len(finalists)} finalists on {len(validation)} validation windows', flush=True)
        validated = rank(finalists, validation, executor)
    engine.write_json(RESULTS / 'validation_scores.json', validated)
    paper = next(row for row in validated if row['expression'] == paper_expression)
    winner = next((row for row in validated if row['accepted_rate'] > paper['accepted_rate']
                   and row['score'] > paper['score']), None)
    selection = {'selected': winner, 'validation_paper': paper}
    selection_path = RESULTS / 'selection.json'
    if selection_path.exists() and read_json(selection_path) != selection:
        raise ValueError('Selected expression changed since freezing the selection')
    engine.write_json(selection_path, selection)
    if winner is None:
        summary = {'status': 'no_validation_improvement', 'test_evaluated': False}
        engine.write_json(result_path, {'summary': summary})
    else:
        print(f'Frozen candidate. Evaluating {len(test)} later Alibaba test windows', flush=True)
        comparisons = {name: engine.evaluate_with_audit(expression, test, CFG) for name, expression in
                       [*engine.BASELINES.items(), ('selected', winner['expression'])]}
        selected, baseline = comparisons['selected'], comparisons['paper']
        summary = {'status': 'complete', 'test_evaluated': True, 'selected': winner['expression'],
                   'acceptance_delta_pp': 100 * (selected['accepted_rate'] - baseline['accepted_rate']),
                   'wait_delta_seconds': selected['mean_wait'] - baseline['mean_wait'],
                   'jobs': sum(entry['jobs'] for entry in baseline['per_trace']),
                   'audit_count': sum(len(row['audits']) for row in comparisons.values())}
        engine.write_json(result_path, {'summary': summary, 'comparisons': comparisons})
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    run()
