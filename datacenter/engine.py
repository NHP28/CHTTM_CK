"""Train priority programs, select on validation, evaluate once on held-out traces.

This is a small, synchronous reproduction of evaluator-guided program evolution,
not Google's implementation. Expression programs deliberately restrict code scope.
"""
from __future__ import annotations
import hashlib
import ast
import json
import math
from pathlib import Path
import platform
import time
from datetime import datetime, timezone
import uuid

import numpy as np

from . import providers
from . import public_data
from .simulator import (BEST_FIT_EXPRESSION, PAPER_EXPRESSION, SCENARIOS, Priority,
                        audit_schedule, make_trace, simulate)

ROOT=Path(__file__).resolve().parents[1]
STORE=ROOT/'artifacts'/'datacenter'
RESULTS=ROOT/'results'/'datacenter'
BASELINES={'first_fit':None,'best_fit':BEST_FIT_EXPRESSION,'paper':PAPER_EXPRESSION,
           'balanced':'-((a-b)*(a-b)+(a+b)*0.1)'}
LABELS={'first_fit':'First Fit','best_fit':'Best Fit','paper':'Heuristic bài báo',
        'balanced':'Cân bằng phần dư','selected':'Chương trình được chọn'}
PROTOCOL='priority_search_v3'
INITIAL_COEFFICIENTS=[0,0,1,0,0,0,0,0]


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def code_hash():
    digest=hashlib.sha256()
    for name in ('simulator.py','event_simulator.py','public_data.py','providers.py','engine.py','study.py'):
        digest.update(name.encode());digest.update((Path(__file__).parent/name).read_bytes())
    return digest.hexdigest()


def config_from(data):
    if not isinstance(data,dict): raise ValueError('Configuration must be an object')
    dataset=str(data.get('dataset','synthetic'))
    cfg={'dataset':dataset,'seed':int(data.get('seed',42)),'scenario':str(data.get('scenario','mixed')),
         'count':int(data.get('count',600 if public_data.is_public(dataset) else 360)),'machines':int(data.get('machines',12)),
         'horizon':int(data.get('horizon') or 90),'max_wait':int(data.get('max_wait',300 if public_data.is_public(dataset) else 12)),
         'rounds':int(data.get('rounds',8)),'provider':str(data.get('provider','offline')),
         'mode':str(data.get('mode','evolution')),
         'initial_policy':str(data.get('initial_policy','best_fit'))}
    if dataset!='synthetic' and not public_data.is_public(dataset):raise ValueError('Unknown dataset')
    if public_data.is_public(dataset):cfg['scenario']=dataset
    if not 0<=cfg['seed']<=1000000 or (dataset=='synthetic' and cfg['scenario'] not in SCENARIOS):
        raise ValueError('Invalid seed or scenario')
    if not 60<=cfg['count']<=2000 or not 4<=cfg['machines']<=64 or not 30<=cfg['horizon']<=240 or not 0<=cfg['max_wait']<=(86400 if public_data.is_public(dataset) else 30):
        raise ValueError('Cluster configuration out of range')
    if not 1<=cfg['rounds']<=48 or cfg['provider'] not in {'offline','api'} or cfg['mode'] not in {'evolution','no_evolution'}:
        raise ValueError('Invalid search configuration')
    if cfg['initial_policy'] not in {'best_fit','paper'}:raise ValueError('Unknown initial policy')
    if public_data.is_public(dataset):
        cfg['horizon']=None
        cfg.update({split+'_windows':n for split,n in public_data.window_counts(dataset,data).items()})
        cfg['arrival_speedup']=float(data.get('arrival_speedup',1))
        if not math.isfinite(cfg['arrival_speedup']) or not 1<=cfg['arrival_speedup']<=10000:
            raise ValueError('Use arrival speedup 1-10000')
    return cfg


def evaluate(expression,traces,cfg):
    metrics=[simulate(trace,expression,cfg['machines'],cfg['max_wait'])['metrics'] for trace in traces]
    return {'score':float(np.mean([m['utility'] for m in metrics])),
            'accepted_rate':float(np.mean([m['accepted_rate'] for m in metrics])),
            'mean_wait':float(np.mean([m['mean_wait'] for m in metrics])),
            'per_trace':metrics,'trace_hashes':[t['sha256'] for t in traces]}


def evaluate_with_audit(expression,traces,cfg):
    """Final evaluation also checks the reconstructed resource allocation."""
    runs=[simulate(trace,expression,cfg['machines'],cfg['max_wait'],record=True) for trace in traces]
    audits=[audit_schedule(trace,run) for trace,run in zip(traces,runs)]
    metrics=[run['metrics'] for run in runs]
    return {'score':float(np.mean([m['utility'] for m in metrics])),
            'accepted_rate':float(np.mean([m['accepted_rate'] for m in metrics])),
            'mean_wait':float(np.mean([m['mean_wait'] for m in metrics])),
            'per_trace':metrics,'trace_hashes':[t['sha256'] for t in traces],'audits':audits}


def priority_code(expression):
    return ('# Interpreted arithmetic program; generated source is for review.\n'
            'def priority(cpu, ram, free_cpu, free_ram):\n'
            '    u, v = cpu / free_cpu, ram / free_ram\n'
            '    a, b = free_cpu - cpu, free_ram - ram\n'
            f'    return {expression}\n')


def initial_program(cfg):
    paper=cfg['initial_policy']=='paper'
    return {'policy':cfg['initial_policy'],'expression':PAPER_EXPRESSION if paper else BEST_FIT_EXPRESSION,
            'coefficients':[1,1,0,0,0,0,0,0] if paper else INITIAL_COEFFICIENTS.copy(),
            'paper_role':'initial_and_evaluation' if paper else 'evaluation_only'}


def expression_key(expression):
    return ast.dump(Priority(expression).tree,include_attributes=False)


def prompt_for(parent,archive,cfg,history=()):
    task=('Improve a two-resource cluster scheduling priority function. '
          'A pending job is placed on the feasible machine with the highest priority. '
          'Variables u=cpu/free_cpu, v=ram/free_ram, a=free_cpu-cpu, b=free_ram-ram. '
          'Also available: cpu, ram, free_cpu, free_ram. '
          'Allowed syntax: finite numbers, + - * /, parentheses, abs(x), minimum(x,y), maximum(x,y). '
          'Only these eight input variables exist: u, v, a, b, cpu, ram, free_cpu, free_ram. '
          'max_wait, mean_wait, accepted_rate, job duration, future arrivals and task IDs are NOT input variables. '
          'Division is protected with epsilon 1e-9. No loops, imports, attributes, indexing, powers or arbitrary functions. '
          'Objective: maximize the fraction admitted before queue deadlines, with a small waiting penalty. '
          'Fitness = accepted_rate - 0.001 * mean_wait/(max_wait+1). '
          'Return ONLY one JSON object with string fields expression and rationale. '
          'For example: '+json.dumps({'expression':parent['expression'],'rationale':'Short explanation of the change.'})+'. '
          'Change the ranking of feasible machines, not just the scale or a constant offset of the current score. '
          'Explore resource balance, normalized ratios, residual products, or smooth min/max trade-offs. '
          'Prefer a concise expression with at most 80 AST nodes. Explain the scheduling idea in rationale. '
          'Never include markdown or Python function definitions.')
    per_trace=parent['train'].get('per_trace') or []
    train_summary={'score':parent['train']['score'],'accepted_rate':parent['train']['accepted_rate'],
        'mean_wait':parent['train']['mean_wait'],'num_train_windows':len(per_trace),
        'window_accepted_rates':[round(m['accepted_rate'],4) for m in per_trace],
        'window_mean_waits':[round(m['mean_wait'],2) for m in per_trace],
        'trace_hashes':parent['train'].get('trace_hashes',[])}
    context={'dataset':cfg['dataset'],'scenario':cfg['scenario'],'target_tasks_per_workload':cfg['count'],'machines':cfg['machines'],
        'max_wait':cfg['max_wait'],'current_program':parent['expression'],
        'time_unit':'seconds' if public_data.is_public(cfg['dataset']) else 'ticks',
        'arrival_speedup':cfg.get('arrival_speedup',1),
        'machine_capacity':public_data.metadata(cfg['dataset'])['machine_capacity'] if public_data.is_public(cfg['dataset']) else [1,1],
        'current_train_metrics':train_summary}
    if cfg['mode']=='evolution':
        context['previous_programs']=[{'expression':c['expression'],'train_score':c['train']['score'],
            'accepted_rate':c['train']['accepted_rate'],'mean_wait':c['train']['mean_wait'],
            'rationale':(c.get('rationale') or '')[:160]}
            for c in sorted(archive,key=lambda c:c['train']['score'],reverse=True)[:5]]
        context['recent_feedback']=[{'expression':c.get('expression'),'valid':c['valid'],
            'error':c.get('error'),'train_score':c.get('train',{}).get('score'),
            'accepted_rate':c.get('train',{}).get('accepted_rate'),
            'duplicate_of':c.get('duplicate_of')} for c in history[-8:] if c['id']>0]
    return [{'role':'system','content':task},{'role':'user','content':json.dumps(context,ensure_ascii=False)}]


def offline_proposal(parent,rng):
    coeff=np.asarray(parent.get('coefficients') or INITIAL_COEFFICIENTS,dtype=float)
    change=rng.choice(8,size=int(rng.integers(1,4)),replace=False)
    coeff=coeff.copy();coeff[change]+=rng.normal(0,1.5,len(change))
    coeff=np.clip(coeff,-8,8)
    terms=['(u+v)','(u/v+v/u)','(a+b)','(a-b)*(a-b)','a*b','u*v','(u-v)*(u-v)','1/(a+b+0.001)']
    expression='-('+ '+'.join(f'({v:.5f})*{term}' for v,term in zip(coeff,terms) if abs(v)>.00001)+')'
    return expression,coeff.tolist(),'Đột biến hệ số theo ngữ pháp offline; không gọi LLM.'


def train(data, progress=None, api_proposer=None):
    cfg=config_from(data)
    start=initial_program(cfg)
    if cfg['provider']=='api' and api_proposer is None and not providers.settings()['configured']:
        raise ValueError('Chưa có model/API key. Điền .env.local rồi khởi động lại server.')
    started=time.perf_counter(); rng=np.random.default_rng(cfg['seed'])
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:10]
    directory=STORE/run_id;directory.mkdir(parents=True)
    created=datetime.now(timezone.utc).isoformat()
    # Splits are decided before search. Validation/test values never enter prompts.
    if public_data.is_public(cfg['dataset']):traces=public_data.search_splits(cfg['count'],cfg['dataset'],cfg)
    else:
        traces={split:[make_trace(cfg['seed']+offset+i,cfg['scenario'],cfg['count'],cfg['horizon']) for i in range(number)]
                for split,offset,number in [('train',10000,2),('validation',20000,2),('test',30000,3)]}
    write_json(directory/'dataset.json',traces)
    write_json(directory/'config.json',{'protocol':PROTOCOL,'configuration':cfg,'created_at_utc':created,
               'source_sha256':code_hash(),'environment':{'python':platform.python_version(),'numpy':np.__version__}})
    history=[];api_calls=api_responses=0
    usage={k:0 for k in ('prompt_tokens','completion_tokens','total_tokens')}
    # This declaration is persisted before search. Test values are never used to
    # select the initial program, parents, finalists or the winner.
    write_json(directory/'protocol.json',{'id':PROTOCOL,'initial_policy':start['policy'],
        'initial_expression':start['expression'],'paper_role':start['paper_role'],
        'prompt_feedback':'Train scores and rejected proposal diagnostics for evolution only.',
        'duplicates':'Exact AST duplicates reuse train evaluation and do not enter the archive again; no replacement API call.',
        'fitness':'accepted_rate - 0.001 * mean_wait/(max_wait+1)',
        'selection':'Top five train candidates plus initial; maximize validation score, then train score, then shorter expression.',
        'dataset_hashes':{k:[t['sha256'] for t in v] for k,v in traces.items()},
        'evaluation_status':'exploratory_public_trace_replication',
        'limitation':'Exploratory replay. Legacy google2011 test was inspected in development; record test access history separately for each new dataset.'})

    def emit(stage,step=0):
        if progress: progress({'stage':stage,'round':step,'total':cfg['rounds'],
            'history':[{'id':h['id'],'parent':h.get('parent'),'valid':h['valid'],
                       'score':h.get('train',{}).get('score'),'rationale':h.get('rationale',''),
                       'expression':h.get('expression',''),'error':h.get('error')} for h in history]})

    initial={'id':0,'parent':None,'expression':start['expression'],'coefficients':start['coefficients'],
             'origin':start['policy'],'rationale':('Cải tiến từ heuristic công bố; không nhận là tìm lại từ đầu.' if start['policy']=='paper'
                 else 'Xuất phát từ Best Fit; heuristic bài báo chỉ dùng làm đối chứng đánh giá.'),
             'valid':True,'train':evaluate(start['expression'],traces['train'],cfg)}
    archive=[initial]; history.append(initial)
    evaluated={expression_key(initial['expression']):initial}
    write_json(directory/'candidate_000.json',initial)
    (directory/'candidate_000.py').write_text(priority_code(start['expression']),encoding='utf-8')
    emit('Đã đánh giá chương trình ban đầu')
    for step in range(1,cfg['rounds']+1):
        tick=time.perf_counter()
        if cfg['mode']=='no_evolution': parent=initial
        else:
            ranked=sorted(archive,key=lambda c:c['train']['score'],reverse=True)
            # Top programs plus random selection maintain a modest population.
            parent=ranked[0] if rng.random()<.65 else ranked[int(rng.integers(min(4,len(ranked))))]
        candidate={'id':step,'parent':parent['id'],'valid':False,'origin':cfg['provider']}
        emit('Đang gọi LLM' if cfg['provider']=='api' else 'Đang tạo đột biến offline',step)
        try:
            if cfg['provider']=='api':
                messages=prompt_for(parent,archive,cfg,history)
                write_json(directory/f'prompt_{step:03d}.json',messages)
                api_calls+=1
                response=(api_proposer or providers.propose)(messages)
                api_responses+=1
                write_json(directory/f'response_{step:03d}.json',response)
                for name in usage:usage[name]+=int(response.get('usage',{}).get(name,0) or 0)
                candidate['transport']=response.get('transport',{'http_attempts':1,'retry_delays_seconds':[]})
                expression,rationale=providers.parse_proposal(response['text'])
                candidate.update({'model':response.get('model'),'usage':response.get('usage',{})})
                coeff=None
            else:
                # Paired ablations share mutation noise; only parent feedback differs.
                noise=np.random.default_rng(np.random.SeedSequence([cfg['seed'],step,73]))
                expression,coeff,rationale=offline_proposal(parent,noise)
            candidate.update({'expression':expression,'coefficients':coeff,'rationale':rationale})
            key=expression_key(expression)
            if key in evaluated:
                candidate['train']=evaluated[key]['train']
                candidate['duplicate_of']=evaluated[key]['id']
            else:
                # Cheap feasibility stage before the full train workloads.
                simulate(make_trace(991,'mixed',24,30),expression,4,min(cfg['max_wait'],30))
                candidate['train']=evaluate(expression,traces['train'],cfg)
                evaluated[key]=candidate
                archive.append(candidate)
            candidate['valid']=True
            (directory/f'candidate_{step:03d}.py').write_text(priority_code(expression),encoding='utf-8')
        except (ValueError,SyntaxError,RuntimeError,TypeError,KeyError,IndexError,RecursionError) as exc:
            candidate['error']=str(exc)[:500]
            if isinstance(exc,providers.LLMAPIError):candidate['transport']={'http_attempts':exc.http_attempts,'http_status':exc.status}
        candidate['seconds']=time.perf_counter()-tick
        history.append(candidate)
        write_json(directory/f'candidate_{step:03d}.json',candidate)
        emit('Đã kiểm tra ứng viên',step)
        if candidate.get('error','').startswith('LLM API trả HTTP') or 'Không kết nối được LLM API' in candidate.get('error',''):
            raise RuntimeError(candidate['error']+' Log đã được giữ trong '+run_id)
    emit('Đang chọn trên validation',cfg['rounds'])
    finalists=sorted(archive,key=lambda c:c['train']['score'],reverse=True)[:5]
    if initial not in finalists: finalists.append(initial)
    for candidate in finalists: candidate['validation']=evaluate(candidate['expression'],traces['validation'],cfg)
    selected=max(finalists,key=lambda c:(c['validation']['score'],c['train']['score'],-len(c['expression'])))
    write_json(directory/'selection.json',{'selected_at_utc':datetime.now(timezone.utc).isoformat(),
        'test_evaluation_started':False,'selected_id':selected['id'],'expression':selected['expression'],
        'finalists':[{'id':c['id'],'train_score':c['train']['score'],'validation_score':c['validation']['score']} for c in finalists]})
    # Test evaluation begins only after the selected program is frozen.
    emit('Đang kiểm tra trên dữ liệu mới',cfg['rounds'])
    comparisons=[];test_cache={}
    for name,expression in [*BASELINES.items(),('selected',selected['expression'])]:
        if expression not in test_cache:test_cache[expression]=evaluate_with_audit(expression,traces['test'],cfg)
        comparisons.append({'id':name,'name':LABELS[name], 'expression':expression,
                            **test_cache[expression]})
    if public_data.is_public(cfg['dataset']):
        ood_scenario=cfg['dataset']+'_extra_test_windows'
        offset=public_data.window_counts(cfg['dataset'],cfg)['test']
        ood=public_data.workloads(cfg['count'],cfg['dataset'],cfg['arrival_speedup'])['test'][offset:offset+2]
    else:
        ood_scenario='ram_heavy' if cfg['scenario']!='ram_heavy' else 'cpu_heavy'
        ood=[make_trace(cfg['seed']+40000+i,ood_scenario,cfg['count'],cfg['horizon']) for i in range(2)]
    write_json(directory/'ood_dataset.json',ood)
    shift=[{'id':name,'name':LABELS[name],**evaluate_with_audit(expression,ood,cfg)}
           for name,expression in [('best_fit',BEST_FIT_EXPRESSION),('paper',PAPER_EXPRESSION),('selected',selected['expression'])]] if ood else []
    result={'protocol':PROTOCOL,'run_id':run_id,'created_at_utc':created,'configuration':cfg,'source_sha256':code_hash(),
        'initial_policy':start['policy'],'initial_expression':start['expression'],'paper_role':start['paper_role'],
        'llm_used':api_responses>0,'provider':cfg['provider'],'mode':cfg['mode'],
        'history':history,'selected':selected,'comparisons':comparisons,'ood_scenario':ood_scenario,
        'distribution_shift':shift,'valid_candidates':sum(c['valid'] for c in history),
        'unique_candidates':len(archive),'duplicate_candidates':sum('duplicate_of' in c for c in history),
        'api_calls':api_calls,'api_responses':api_responses,
        'usage':usage,
        'http_attempts':sum(c.get('transport',{}).get('http_attempts',0) for c in history),
        'evidence_kind':('injected_test_provider' if api_proposer is not None else 'live_api') if api_responses else 'offline',
        'seconds':time.perf_counter()-started,'dataset_hashes':{k:[t['sha256'] for t in v] for k,v in traces.items()},
        'dataset_metadata':public_data.metadata(cfg['dataset']) if public_data.is_public(cfg['dataset']) else {'synthetic':True},
        'scope':'Tiến hóa hàm ưu tiên trong miền biểu thức số học hạn chế. Trace công khai được phát lại bằng mô phỏng sự kiện; workload tổng hợp được gắn nhãn riêng. Hạn chờ và số máy là thiết lập nhóm, không phải Borg hoặc mốc 0,7%.'}
    write_json(directory/'summary.json',result)
    write_json(STORE/'latest.json',result)
    emit('Hoàn thành',cfg['rounds'])
    return result


def latest_training():
    path=STORE/'latest.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def compare(data):
    cfg=config_from(data)
    baseline=data.get('baseline','best_fit')
    if baseline not in BASELINES: raise ValueError('Unknown baseline')
    previous=latest_training()
    use_selected=data.get('candidate','selected')=='selected'
    if use_selected and previous is None: raise ValueError('Hãy tìm chương trình trước hoặc chọn heuristic bài báo.')
    if use_selected and previous.get('protocol')!=PROTOCOL:
        raise ValueError('Chương trình đã lưu dùng protocol cũ. Hãy tìm lại chương trình hoặc chọn heuristic bài báo.')
    expression=previous['selected']['expression'] if use_selected else PAPER_EXPRESSION
    label=('LLM' if previous['llm_used'] else 'Tiến hóa offline') if use_selected else 'Heuristic bài báo'
    trace=public_data.comparison_trace(cfg['seed'],cfg['count'],cfg['dataset'],cfg) if public_data.is_public(cfg['dataset']) else make_trace(cfg['seed'],cfg['scenario'],cfg['count'],cfg['horizon'])
    started=time.perf_counter()
    left=simulate(trace,BASELINES[baseline],cfg['machines'],cfg['max_wait'],record=True)
    right=simulate(trace,expression,cfg['machines'],cfg['max_wait'],record=True)
    for run in (left,right): run['audit']=audit_schedule(trace,run)
    seen=bool(use_selected and trace['sha256'] in sum(previous['dataset_hashes'].values(),[]))
    extra_seen=bool(use_selected and any(trace['sha256'] in row['trace_hashes'] for row in previous['distribution_shift']))
    result={'protocol':PROTOCOL,'created_at_utc':datetime.now(timezone.utc).isoformat(),'configuration':cfg,
        'baseline_id':baseline,
        'source_sha256':code_hash(),'trace':trace,'baseline':{'name':LABELS[baseline],**left},
        'candidate':{'name':label,'training_run_id':previous['run_id'] if use_selected else None,
            'training_dataset':previous['configuration']['dataset'] if use_selected else None,
            'transferred_from_other_dataset':bool(use_selected and previous['configuration']['dataset']!=cfg['dataset']),
            'llm_used':bool(use_selected and previous['llm_used']),**right},
        'seconds':time.perf_counter()-started,
        'test_seed_was_used_during_search':seen,'evaluated_as_extra_test':extra_seen,
        'note':'Hoạt ảnh phát lại trace vừa tính. Dữ liệu train/validation/test của lần tìm kiếm được lưu riêng.'}
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    write_json(RESULTS/f'comparison_{run_id}.json',result)
    write_json(RESULTS/'latest.json',result)
    return result
