"""Event-driven replay in seconds for public traces with long service times."""
import bisect
import heapq
import math

import numpy as np

from .simulator import Priority


def validate(trace):
    ids=set()
    if not trace['jobs'] or not math.isfinite(trace['horizon']) or trace['horizon']<=0:raise ValueError('Empty or invalid public trace')
    for job in trace['jobs']:
        if job['id'] in ids or not all(math.isfinite(job[k]) for k in ['arrival','duration','cpu','ram']):raise ValueError('Invalid public job')
        if not 0<=job['arrival']<trace['horizon'] or job['duration']<=0 or not 0<job['cpu']<=1 or not 0<job['ram']<=1:raise ValueError('Invalid public job timing/resources')
        ids.add(job['id'])
    if len(ids)!=trace['count']:raise ValueError('Task count mismatch')


def simulate_events(trace,expression=None,machines=16,max_wait=300,record=False):
    validate(trace)
    if not 1<=machines<=128 or not 0<=max_wait<=86400:raise ValueError('Cluster settings out of range')
    priority=Priority(expression) if expression is not None else None
    capacity=np.asarray(trace['machine_capacity'],dtype=float)
    if capacity.shape!=(2,) or not np.all((capacity>0)&(capacity<=1)):raise ValueError('Invalid machine capacity')
    free=np.tile(capacity,(machines,1));jobs=sorted(trace['jobs'],key=lambda j:(j['arrival'],j['id']))
    by_id={j['id']:j for j in jobs};active=[];pending=[];starts={};assignments={};rejected=[]
    cursor=completed=decisions=0;tick=0.;last=0.;integral=np.zeros(2);states=[]
    end=trace['horizon']+max_wait+max(j['duration'] for j in jobs)
    steps=0
    while cursor<len(jobs) or active or pending:
        integral+=np.mean((capacity-free)/capacity,axis=0)*(tick-last);last=tick
        released=False;events=[]
        while active and active[0][0]<=tick+1e-9:
            _,job_id,machine=heapq.heappop(active);job=by_id[job_id]
            free[machine]+=[job['cpu'],job['ram']];completed+=1;released=True
            if record:events.append({'type':'complete','job':job_id,'machine':machine})
        new=[]
        while cursor<len(jobs) and jobs[cursor]['arrival']<=tick+1e-9:
            new.append(jobs[cursor]);cursor+=1
        # Without released capacity, old pending jobs still cannot fit. Avoid
        # retrying them merely because another job arrived or a deadline expired.
        if released:
            candidates=pending+new;pending=[]
        else:candidates=new
        for job in candidates:
            if tick>job['arrival']+max_wait+1e-9:
                rejected.append(job['id']);continue
            eligible=np.flatnonzero((free[:,0]+1e-10>=job['cpu'])&(free[:,1]+1e-10>=job['ram']))
            if not len(eligible):pending.append(job);continue
            machine=int(eligible[0] if priority is None else eligible[np.argmax(priority.scores(job['cpu'],job['ram'],free[eligible]))])
            free[machine]-=[job['cpu'],job['ram']]
            starts[job['id']]=tick;assignments[job['id']]=machine;decisions+=1
            # The source clock has microsecond resolution. Round arithmetic back
            # to that clock so a completion and arrival at the same instant tie.
            heapq.heappush(active,(round(tick+job['duration'],6),job['id'],machine))
            if record:events.append({'type':'start','job':job['id'],'machine':machine,'wait':tick-job['arrival']})
        waiting=[]
        for job in pending:
            if job['arrival']+max_wait<=tick+1e-9:
                rejected.append(job['id'])
                if record:events.append({'type':'expired','job':job['id']})
            else:waiting.append(job)
        pending=waiting
        if np.min(free)<-1e-8 or np.max(free-capacity)>1e-8:raise AssertionError('Capacity violation')
        if record:
            used=np.clip((capacity-free)/capacity,0,1)
            states.append({'tick':tick,'arrived':cursor,'accepted':len(starts),'completed':completed,
                'rejected':len(rejected),'waiting':len(pending),'running':len(active),
                'cpu':np.round(used[:,0],6).tolist(),'ram':np.round(used[:,1],6).tolist(),
                'queued_ids':[j['id'] for j in pending[:12]],'events':events})
        choices=[]
        if cursor<len(jobs):choices.append(jobs[cursor]['arrival'])
        if active:choices.append(active[0][0])
        if pending:choices.append(min(j['arrival']+max_wait for j in pending))
        if not choices:break
        next_tick=round(min(choices),6)
        if next_tick<=tick+1e-10:raise AssertionError('Event clock did not advance')
        tick=next_tick;steps+=1
    if completed+len(rejected)!=len(jobs) or completed!=len(starts):raise AssertionError('Unaccounted jobs')
    waits=[starts[j['id']]-j['arrival'] for j in jobs if j['id'] in starts]
    mean_wait=float(np.mean(waits)) if waits else 0.
    rate=len(starts)/len(jobs)
    metrics={'jobs':len(jobs),'accepted':len(starts),'completed':completed,'rejected':len(rejected),
        'accepted_rate':rate,'mean_wait':mean_wait,'p95_wait':float(np.percentile(waits,95)) if waits else 0.,
        'mean_cpu':float(integral[0]/end),'mean_ram':float(integral[1]/end),
        'valid':True,'decisions':decisions,'ticks':end,'event_steps':steps,'time_unit':'seconds',
        'utility':rate-.001*mean_wait/(max_wait+1)}
    snapshots=[]
    if record:
        times=[state['tick'] for state in states]
        empty={'arrived':0,'accepted':0,'completed':0,'rejected':0,'waiting':0,'running':0,
            'cpu':[0.]*machines,'ram':[0.]*machines,'queued_ids':[],'events':[]}
        for t in np.linspace(0,end,240):
            index=bisect.bisect_right(times,float(t))-1
            snapshots.append({**(states[index] if index>=0 else empty),'tick':float(t)})
    result={'metrics':metrics,'trace_sha256':trace['sha256'],'machines':machines,'max_wait':max_wait,
            'machine_capacity':capacity.tolist(),'expression':expression,'snapshots':snapshots,
            'time_unit':'seconds','clock_resolution_us':1,'simulator':'event_driven'}
    if record:result.update({'assignments':assignments,'starts':starts,'rejected_ids':rejected})
    return result


def audit_events(trace,result):
    starts={int(k):v for k,v in result['starts'].items()};assigned={int(k):v for k,v in result['assignments'].items()}
    rejected=set(result['rejected_ids']);ids={j['id'] for j in trace['jobs']}
    if set(starts)&rejected or set(starts)|rejected!=ids:raise AssertionError('Task partition mismatch')
    events=[]
    for job in trace['jobs']:
        if job['id'] not in starts:continue
        start=starts[job['id']];machine=assigned[job['id']]
        if not job['arrival']-1e-8<=start<=job['arrival']+result['max_wait']+1e-8:raise AssertionError('Deadline violated')
        if not 0<=machine<result['machines']:raise AssertionError('Unknown machine')
        delta=np.array([job['cpu'],job['ram']]);events.extend([(start,1,job['id'],machine,delta),(start+job['duration'],0,job['id'],machine,-delta)])
    used=np.zeros((result['machines'],2));capacity=np.array(result['machine_capacity']);peak=np.zeros(2)
    # Reconstruct the original integer clock independently; floating point
    # addition must not put an arrival before a simultaneous resource release.
    for _,_,_,machine,delta in sorted(events,key=lambda v:(int(round(v[0]*1e6)),v[1],v[2])):
        used[machine]+=delta;peak=np.maximum(peak,used[machine])
        if np.min(used)<-1e-8 or np.max(used-capacity)>1e-8:raise AssertionError('Independent capacity audit failed')
    if len(starts)!=result['metrics']['accepted']:raise AssertionError('Acceptance counter mismatch')
    return {'valid':True,'peak_normalized_load':(peak/capacity).tolist(),'jobs_accounted':len(ids)}
