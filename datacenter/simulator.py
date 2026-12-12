"""Discrete-time CPU/RAM scheduler with arrivals, departures and queue deadlines.

All policies see identical job traces, capacity, deadlines and queue order.
Generated priorities are interpreted as a small arithmetic language, never exec'd.
"""
from __future__ import annotations

import ast
import hashlib
import json
import heapq
from dataclasses import dataclass

import numpy as np

SCENARIOS = ('mixed', 'cpu_heavy', 'ram_heavy', 'bursty', 'correlated')
PAPER_EXPRESSION = '-(u + v + u/v + v/u)'
BEST_FIT_EXPRESSION = '-(a+b)'


class Priority:
    def __init__(self, expression):
        if not isinstance(expression, str) or len(expression) > 1800:
            raise ValueError('Priority must be an arithmetic expression under 1800 characters')
        self.expression = expression.strip()
        self.tree = ast.parse(self.expression, mode='eval')
        nodes = list(ast.walk(self.tree))
        if len(nodes) > 160:
            raise ValueError('Priority expression is too complex')
        allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult,
                   ast.Div, ast.USub, ast.UAdd, ast.Name, ast.Load, ast.Constant, ast.Call)
        for node in nodes:
            if not isinstance(node, allowed):
                raise ValueError(f'Unsupported syntax: {type(node).__name__}')
            if isinstance(node, ast.Name) and node.id not in {'u','v','a','b','cpu','ram','free_cpu','free_ram','abs','minimum','maximum'}:
                raise ValueError('Unknown priority variable')
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in {'abs','minimum','maximum'} or node.keywords or len(node.args) != (1 if node.func.id == 'abs' else 2):
                    raise ValueError('Only abs(x), minimum(x,y), maximum(x,y) are allowed')
            if isinstance(node, ast.Constant) and (type(node.value) not in (int,float) or not np.isfinite(node.value) or abs(node.value)>1e6):
                raise ValueError('Invalid numeric constant')
        self._fn = self._compile(self.tree)

    def _compile(self, node):
        if isinstance(node, ast.Expression): return self._compile(node.body)
        if isinstance(node, ast.Constant):
            val = float(node.value)
            return lambda env: val
        if isinstance(node, ast.Name):
            name = node.id
            if name in {'abs','minimum','maximum'}:
                raise ValueError('Function name cannot be used as a variable')
            return lambda env: env[name]
        if isinstance(node, ast.UnaryOp):
            operand = self._compile(node.operand)
            return (lambda env: -operand(env)) if isinstance(node.op, ast.USub) else operand
        if isinstance(node, ast.Call):
            fn = {'abs':np.abs,'minimum':np.minimum,'maximum':np.maximum}[node.func.id]
            args = [self._compile(v) for v in node.args]
            if len(args) == 1:
                a0 = args[0]
                return lambda env: fn(a0(env))
            a0, a1 = args
            return lambda env: fn(a0(env), a1(env))
        left, right = self._compile(node.left), self._compile(node.right)
        if isinstance(node.op, ast.Add): return lambda env: left(env) + right(env)
        if isinstance(node.op, ast.Sub): return lambda env: left(env) - right(env)
        if isinstance(node.op, ast.Mult): return lambda env: left(env) * right(env)
        def _div(env):
            r = right(env)
            denom = np.where(np.abs(r)<1e-9, np.where(np.asarray(r)<0, -1e-9, 1e-9), r)
            return left(env) / denom
        return _div

    def scores(self, cpu, ram, free):
        fc = free[:,0]; fr = free[:,1]
        with np.errstate(all='ignore'):
            values=self._fn({'u':cpu/fc,'v':ram/fr,
                'a':fc-cpu,'b':fr-ram,'cpu':cpu,'ram':ram,
                'free_cpu':fc,'free_ram':fr})
            values=np.broadcast_to(np.asarray(values,dtype=float),(len(free),)).copy()
        if not np.all(np.isfinite(values)):
            raise ValueError('Priority produced non-finite scores')
        return values


def make_trace(seed=42, scenario='mixed', count=600, horizon=120):
    if scenario not in SCENARIOS: raise ValueError('Unknown workload scenario')
    if not 1 <= count <= 5000 or not 10 <= horizon <= 600: raise ValueError('Workload size out of range')
    rng=np.random.default_rng(seed)
    if scenario=='bursty':
        centers=rng.choice(np.arange(5,horizon-4),3,replace=False)
        arrivals=np.clip(np.round(rng.normal(rng.choice(centers,count),3)),0,horizon-1).astype(int)
    else:
        arrivals=rng.integers(0,horizon,count)
    jobs=[]
    for order,tick in enumerate(arrivals):
        group=int(rng.integers(3))
        if scenario=='cpu_heavy' or (scenario in {'mixed','bursty'} and group==0):
            cpu,ram=rng.uniform(.25,.65),rng.uniform(.04,.2)
        elif scenario=='ram_heavy' or (scenario in {'mixed','bursty'} and group==1):
            cpu,ram=rng.uniform(.04,.2),rng.uniform(.25,.65)
        elif scenario=='correlated':
            size=rng.uniform(.12,.55)
            cpu,ram=np.clip(size+rng.normal(0,.025,2),.04,.7)
        else:
            cpu,ram=rng.uniform(.1,.4,2)
        jobs.append({'id':order,'arrival':int(tick),'duration':int(rng.integers(5,25)),
                     'cpu':round(float(cpu),5),'ram':round(float(ram),5)})
    jobs.sort(key=lambda job:(job['arrival'],job['id']))
    for index,job in enumerate(jobs): job['id']=index
    trace={'seed':int(seed),'scenario':scenario,'count':count,'horizon':horizon,
           'synthetic':True,'jobs':jobs}
    trace['sha256']=hashlib.sha256(json.dumps(trace,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return trace


def validate_trace(trace):
    ids=set()
    for job in trace['jobs']:
        if job['id'] in ids or type(job['arrival']) is not int or type(job['duration']) is not int or not 0<=job['arrival']<trace['horizon'] or not 1<=job['duration']<=100:
            raise ValueError('Invalid job identity or timing')
        if not all(np.isfinite(job[k]) and 0<job[k]<=1 for k in ['cpu','ram']):
            raise ValueError('Invalid job resource requirements')
        ids.add(job['id'])
    if len(ids)!=trace['count']: raise ValueError('Job count mismatch')


def simulate(trace, expression=None, machines=16, max_wait=12, record=False):
    if trace.get('source') in {'google2011','google2011_extended','alibaba2018'}:
        from .event_simulator import simulate_events
        return simulate_events(trace,expression,machines,max_wait,record)
    validate_trace(trace)
    if not 1<=machines<=128 or not 0<=max_wait<=60: raise ValueError('Cluster settings out of range')
    priority=Priority(expression) if expression is not None else None
    free=np.ones((machines,2))
    jobs=sorted(trace['jobs'],key=lambda job:(job['arrival'],job['id']))
    by_id={job['id']:job for job in jobs}
    active=[]
    pending=[]
    starts={}
    assignments={}
    rejected=[]
    completed=0
    cursor=0
    snapshots=[]
    utilization=[]
    decisions=0
    total_ticks=trace['horizon']+max_wait+max(job['duration'] for job in jobs)+1
    for tick in range(total_ticks):
        events=[]
        while active and active[0][0]<=tick:
            _,job_id,machine=heapq.heappop(active)
            job=by_id[job_id]
            free[machine]+=[job['cpu'],job['ram']]
            completed+=1
            if record: events.append({'type':'complete','job':job_id,'machine':machine})
        while cursor<len(jobs) and jobs[cursor]['arrival']<=tick:
            pending.append(jobs[cursor]);cursor+=1
        remaining=[]
        for job in pending:
            if tick-job['arrival']>max_wait:
                rejected.append(job['id'])
                if record: events.append({'type':'expired','job':job['id']})
                continue
            eligible=np.flatnonzero((free[:,0]+1e-10>=job['cpu'])&(free[:,1]+1e-10>=job['ram']))
            if len(eligible)==0:
                remaining.append(job);continue
            decisions+=1
            machine=int(eligible[0] if priority is None else eligible[np.argmax(priority.scores(job['cpu'],job['ram'],free[eligible]))])
            free[machine]-=[job['cpu'],job['ram']]
            starts[job['id']]=tick
            assignments[job['id']]=machine
            heapq.heappush(active,(tick+job['duration'],job['id'],machine))
            if record: events.append({'type':'start','job':job['id'],'machine':machine,'wait':tick-job['arrival']})
        pending=remaining
        if np.min(free)<-1e-8 or np.max(free)>1+1e-8:
            raise AssertionError('Resource conservation failed')
        used=np.clip(1-free,0,1)
        utilization.append(used.mean(axis=0))
        if record:
            snapshots.append({'tick':tick,'arrived':cursor,'accepted':len(starts),
                'completed':completed,'rejected':len(rejected),'waiting':len(pending),
                'running':len(active),'cpu':np.round(used[:,0],5).tolist(),
                'ram':np.round(used[:,1],5).tolist(),
                'queued_ids':[j['id'] for j in pending[:12]],'events':events})
    if pending or active or completed!=len(starts) or completed+len(rejected)!=len(jobs):
        raise AssertionError('Unaccounted jobs after simulation drain')
    waits=[start-by_id[job_id]['arrival'] for job_id,start in starts.items()]
    average_wait=float(np.mean(waits)) if waits else 0.
    admission=len(starts)/len(jobs)
    metrics={'jobs':len(jobs),'accepted':len(starts),'completed':completed,'rejected':len(rejected),
        'accepted_rate':admission,'mean_wait':average_wait,'p95_wait':float(np.percentile(waits,95)) if waits else 0.,
        'mean_cpu':float(np.mean(utilization,axis=0)[0]),'mean_ram':float(np.mean(utilization,axis=0)[1]),
        'valid':True,'decisions':decisions,'ticks':total_ticks,
        'utility':admission-.001*average_wait/(max_wait+1)}
    result={'metrics':metrics,'trace_sha256':trace['sha256'],'machines':machines,'max_wait':max_wait,
            'expression':expression,'snapshots':snapshots}
    if record:
        result.update({'assignments':assignments,'starts':starts,'rejected_ids':rejected})
    return result


def audit_schedule(trace, result):
    """Independent reconstruction from the assignments, not the simulator's counters."""
    if trace.get('source') in {'google2011','google2011_extended','alibaba2018'}:
        from .event_simulator import audit_events
        return audit_events(trace,result)
    count=result['machines']; horizon=result['metrics']['ticks']
    used=np.zeros((horizon,count,2)); starts=result['starts']; assignments=result['assignments']
    starts={int(k):v for k,v in starts.items()}; assignments={int(k):v for k,v in assignments.items()}
    rejected=set(result['rejected_ids']); ids={j['id'] for j in trace['jobs']}
    if set(starts)&rejected or set(starts)|rejected!=ids: raise AssertionError('Job partition mismatch')
    for job in trace['jobs']:
        if job['id'] not in starts: continue
        tick=starts[job['id']]; machine=assignments[job['id']]
        if not job['arrival']<=tick<=job['arrival']+result['max_wait'] or not 0<=machine<count:
            raise AssertionError('Invalid admission timing or machine')
        used[tick:tick+job['duration'],machine]+=[job['cpu'],job['ram']]
    if used.max()>1+1e-8: raise AssertionError('Independent capacity audit failed')
    if len(starts)!=result['metrics']['accepted']: raise AssertionError('Counter mismatch')
    return {'valid':True,'max_resource_load':float(used.max()),'jobs_accounted':len(ids)}
