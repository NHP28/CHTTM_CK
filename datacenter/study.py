"""Paired, resumable study from a common Best Fit seed program.

Provider outputs are kept separate. A completed offline run is never relabelled
as API evidence. The plan is persisted before any candidate is requested.
"""
import hashlib
import json
from datetime import datetime,timezone

import numpy as np

from . import engine,providers,public_data


def aggregate(rows):
    """Describe seed variation; fixed Google windows are not IID replications."""
    policies=[]
    for mode in ('evolution','no_evolution'):
        members=[row for row in rows if row['mode']==mode]
        for policy in engine.LABELS:
            values=[next(c for c in r['comparisons'] if c['id']==policy) for r in members]
            rates=[v['accepted_rate'] for v in values]
            policies.append({'mode':mode,'policy':policy,'name':engine.LABELS[policy],
                'n_search_seeds':len(values),'accepted_rate':float(np.mean(rates)),
                'seed_sd':float(np.std(rates,ddof=1)) if len(rates)>1 else 0.,
                'mean_wait':float(np.mean([v['mean_wait'] for v in values]))})
    pairs=[]
    for seed in sorted({r['seed'] for r in rows}):
        paired={r['mode']:r for r in rows if r['seed']==seed}
        a=next(c for c in paired['evolution']['comparisons'] if c['id']=='selected')
        b=next(c for c in paired['no_evolution']['comparisons'] if c['id']=='selected')
        if a['trace_hashes']!=b['trace_hashes']:raise ValueError('Paired test workloads differ')
        pairs.append({'seed':seed,'acceptance_delta_percentage_points':100*(a['accepted_rate']-b['accepted_rate']),
            'mean_wait_delta':a['mean_wait']-b['mean_wait']})
    return {'policies':policies,'paired_differences':pairs,
        'interpretation':'Macro average over fixed test workloads, then search seeds. Seed SD describes search variation only; no significance claim.'}


def benchmark(data,progress=print):
    cfg=engine.config_from(data)
    # Freeze the same canonical configuration for both search modes.
    cfg['mode']='evolution'
    if cfg['provider']=='api' and not providers.settings()['configured']:
        raise ValueError('Chưa cấu hình model/API key. Chưa gọi API hoặc tạo kết quả LLM.')
    splits=public_data.search_splits(cfg['count'],cfg['dataset'],cfg) if public_data.is_public(cfg['dataset']) else None
    public=providers.public_settings() if cfg['provider']=='api' else {'configured':False}
    start=engine.initial_program(cfg)
    plan={'protocol':engine.PROTOCOL,'configuration':cfg,'search_seeds':[7,19,42],
        'modes':['evolution','no_evolution'],'source_sha256':engine.code_hash(),
        'provider_endpoint':public.get('base'),'model':public.get('model'),
        'generation_parameters':providers.generation_parameters(providers.settings()) if cfg['provider']=='api' else None,
        'maximum_candidate_api_calls':6*cfg['rounds'] if cfg['provider']=='api' else 0,
        'transport_policy':providers.transport_policy() if cfg['provider']=='api' else None,
        'maximum_http_attempts':6*cfg['rounds']*providers.transport_policy()['max_http_attempts'] if cfg['provider']=='api' else 0,
        'initial_policy':start['policy'],'initial_expression':start['expression'],'paper_role':start['paper_role'],
        'dataset_hashes':{k:[t['sha256'] for t in v] for k,v in splits.items()} if splits else None,
        'evaluation_status':'exploratory_public_trace_replication',
        'limitations':['Legacy google2011 test was inspected in development. Track test access separately for other profiles.',
            'Search seeds do not resample the public dataset.',
            'Admission rate is not the paper fleet resource recovery metric.']}
    fingerprint=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    directory=engine.RESULTS/'studies'/fingerprint[:16]
    plan_path=directory/'plan.json';checkpoint=directory/'checkpoint.json'
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding='utf-8'))!=plan:raise ValueError('Study plan changed')
    else:engine.write_json(plan_path,plan)
    # Keep executable sources, not just their hashes, with the frozen study.
    for name in ('simulator.py','event_simulator.py','public_data.py','providers.py','engine.py','study.py','__init__.py'):
        source=(engine.ROOT/'datacenter'/name).read_bytes()
        snapshot=directory/'source'/'datacenter'/name
        snapshot.parent.mkdir(parents=True,exist_ok=True)
        if snapshot.exists() and snapshot.read_bytes()!=source:raise ValueError('Source snapshot mismatch')
        snapshot.write_bytes(source)
    for name in ('run_datacenter.py','requirements.txt'):
        snapshot=directory/'source'/name
        source=(engine.ROOT/name).read_bytes()
        if snapshot.exists() and snapshot.read_bytes()!=source:raise ValueError('CLI/dependency snapshot mismatch')
        snapshot.write_bytes(source)
    rows=json.loads(checkpoint.read_text(encoding='utf-8')) if checkpoint.exists() else []
    for seed in plan['search_seeds']:
        for mode in plan['modes']:
            previous=next((r for r in rows if r['seed']==seed and r['mode']==mode),None)
            if previous:
                summary_path=engine.STORE/previous['run_id']/'summary.json'
                saved=json.loads(summary_path.read_text(encoding='utf-8'))
                if saved['source_sha256']!=plan['source_sha256'] or saved['protocol']!=engine.PROTOCOL:
                    raise ValueError('Checkpoint source/protocol mismatch')
                progress(f'Reused seed {seed}, mode {mode}');continue
            if engine.code_hash()!=plan['source_sha256']:raise RuntimeError('Source changed while study was running')
            engine.write_json(directory/'status.json',{'status':'running','seed':seed,'mode':mode,'completed_runs':len(rows)})
            try:
                summary=engine.train({**cfg,'seed':seed,'mode':mode},
                    progress=lambda event:progress(f"seed={seed} mode={mode} {event['round']}/{event['total']} {event['stage']}"))
            except Exception as error:
                engine.write_json(directory/'status.json',{'status':'interrupted','seed':seed,'mode':mode,
                    'completed_runs':len(rows),'error':str(error)[:700]})
                raise
            if summary['source_sha256']!=plan['source_sha256']:raise RuntimeError('Source changed during training')
            if cfg['provider']=='api' and summary['evidence_kind']!='live_api':
                raise ValueError('Study requires live API evidence')
            rows.append({'seed':seed,'mode':mode,'run_id':summary['run_id'],
                'provider':cfg['provider'],'evidence_kind':summary['evidence_kind'],
                'api_calls':summary['api_calls'],'api_responses':summary['api_responses'],
                'http_attempts':summary['http_attempts'],
                'valid_proposals':sum(c['valid'] for c in summary['history'][1:]),
                'unique_candidates':summary['unique_candidates'],'selected_id':summary['selected']['id'],
                'usage':summary['usage'],
                'seconds':summary['seconds'],'comparisons':summary['comparisons'],
                'distribution_shift':summary['distribution_shift']})
            engine.write_json(checkpoint,rows)
            progress(f'Completed seed {seed}, mode {mode}')
    result={'protocol':engine.PROTOCOL,'study_id':fingerprint[:16],'completed_at_utc':datetime.now(timezone.utc).isoformat(),
        'status':'complete','runs':rows,'n_search_seeds':len(plan['search_seeds']),
        'configuration':cfg,'plan':plan,'aggregation':aggregate(rows),
        'note':'Paired exploratory benchmark. Same fixed test workloads across public-data search seeds; no significance claim.'}
    engine.write_json(directory/'benchmark.json',result)
    engine.write_json(directory/'status.json',{'status':'complete','completed_runs':len(rows)})
    suffix='' if cfg['dataset'] in {'google2011','synthetic'} else '_'+cfg['dataset']
    engine.write_json(engine.RESULTS/f"benchmark_{cfg['provider']}{suffix}.json",result)
    if cfg['provider']=='api':
        model=''.join(c if c.isalnum() or c in '-_' else '_' for c in str(public.get('model','unknown')))
        engine.write_json(engine.RESULTS/f'benchmark_api_{model}_{start["policy"]}{suffix}.json',result)
    engine.write_json(engine.RESULTS/'benchmark.json',result)
    # Display a predefined run, not the seed with the highest test result.
    selected_run=next(r for r in rows if r['seed']==42 and r['mode']=='evolution')
    summary=json.loads((engine.STORE/selected_run['run_id']/'summary.json').read_text(encoding='utf-8'))
    engine.write_json(engine.STORE/'latest.json',summary)
    return result
