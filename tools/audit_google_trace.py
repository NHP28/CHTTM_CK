import csv
import gzip
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def read_lifetimes(raw_root=None,sources=None,compact=False,progress=None):
    tasks={};counts=Counter();first_time=None;last_time=0
    raw_root=Path(raw_root) if raw_root is not None else ROOT/'datasets/raw/google2011'
    sources=sorted(sources if sources is not None else (raw_root/'task_events').glob('*.csv.gz'))
    if compact:return read_lifetimes_compact(sources,progress)
    for source in sources:
        with gzip.open(source,'rt',newline='') as stream:
            for row in csv.reader(stream):
                counts['event_rows']+=1
                timestamp=int(row[0]);kind=int(row[5]);key=(row[2],row[3])
                last_time=max(last_time,timestamp)
                if timestamp>0:first_time=timestamp if first_time is None else min(first_time,timestamp)
                state=tasks.setdefault(key,{'events':Counter(),'bad':False,'resources':None})
                state['events'][kind]+=1
                if row[1] or row[12]=='1':state['bad']=True
                if kind==0:
                    state['submit']=timestamp
                    try:state['resources']=(float(row[9]),float(row[10]))
                    except ValueError:pass
                elif kind==1:state['schedule']=timestamp
                elif kind==4:state['finish']=timestamp
    valid=[]
    for (job,index),state in tasks.items():
        if state['bad']:counts['excluded_missing_info_or_spread_constraint']+=1;continue
        if state['events']!=Counter({0:1,1:1,4:1}):counts['excluded_complex_or_incomplete_lifecycle']+=1;continue
        if not 0<state['submit']<=state['schedule']<state['finish']:counts['excluded_invalid_or_left_censored_time']+=1;continue
        if state['resources'] is None or not all(0<v<=1 for v in state['resources']):counts['excluded_missing_or_invalid_requests']+=1;continue
        valid.append({'job_id':job,'task_index':index,'submit_us':state['submit'],
            'scheduled_us':state['schedule'],'finished_us':state['finish'],
            'cpu':state['resources'][0],'ram':state['resources'][1]})
    counts['task_identities']=len(tasks);counts['retained_simple_complete_tasks']=len(valid)
    return valid,dict(counts),{'first_positive_event_us':first_time,'last_event_us':last_time,'shards':len(sources)}


def read_lifetimes_compact(sources,progress=None):
    """Same single-lifecycle filter, with compact keys and early invalidation.

    Keep allowed events in any order. A later event invalidates an already
    completed task, so restarts after FINISH cannot enter the processed data.
    """
    active={};complete={};invalid=set();event_rows=0;first_time=None;last_time=0
    for source in sources:
        with gzip.open(source,'rt',newline='') as stream:
            for row in csv.reader(stream):
                event_rows+=1
                timestamp=int(row[0]);kind=int(row[5]);job=int(row[2]);index=int(row[3])
                if not 0<=index<2**64 or job<0:raise ValueError('Invalid trace identifier')
                key=(job<<64)|index
                last_time=max(last_time,timestamp)
                if timestamp>0:first_time=timestamp if first_time is None else min(first_time,timestamp)
                if key in invalid:continue
                if key in complete or row[1] or row[12]=='1' or kind not in (0,1,4):
                    active.pop(key,None);complete.pop(key,None);invalid.add(key);continue
                state=active.setdefault(key,[None,None,None,None,None])
                slot={0:0,1:1,4:2}[kind]
                if state[slot] is not None:
                    active.pop(key,None);invalid.add(key);continue
                state[slot]=timestamp
                if kind==0:
                    try:state[3:]=[float(row[9]),float(row[10])]
                    except ValueError:
                        active.pop(key,None);invalid.add(key);continue
                    if not timestamp>0 or not all(0<v<=1 for v in state[3:]):
                        active.pop(key,None);invalid.add(key);continue
                if all(v is not None for v in state):
                    active.pop(key)
                    if not 0<state[0]<=state[1]<state[2]:invalid.add(key);continue
                    complete[key]={'job_id':str(job),'task_index':str(index),'submit_us':state[0],
                        'scheduled_us':state[1],'finished_us':state[2],'cpu':state[3],'ram':state[4]}
        if progress:progress(f'Parsed {source.name}: {event_rows:,} events, {len(complete):,} complete tasks')
    counts={'event_rows':event_rows,'task_identities':len(active)+len(complete)+len(invalid),
            'retained_simple_complete_tasks':len(complete),'excluded_invalid_or_complex_tasks':len(invalid),
            'excluded_incomplete_lifecycles':len(active),'reader':'compact_single_lifecycle_v1'}
    return list(complete.values()),counts,{'first_positive_event_us':first_time,'last_event_us':last_time,'shards':len(sources)}


if __name__=='__main__':
    import numpy as np
    rows,counts,span=read_lifetimes()
    report={'counts':counts,'time_range':span,'jobs':len({r['job_id'] for r in rows}),
        'submit_seconds_quantiles':np.percentile([r['submit_us']/1e6 for r in rows],[0,25,50,75,100]).tolist(),
        'duration_seconds_quantiles':np.percentile([(r['finished_us']-r['scheduled_us'])/1e6 for r in rows],[0,25,50,75,95,100]).tolist(),
        'cpu_quantiles':np.percentile([r['cpu'] for r in rows],[0,25,50,75,100]).tolist(),
        'ram_quantiles':np.percentile([r['ram'] for r in rows],[0,25,50,75,100]).tolist()}
    print(json.dumps(report,ensure_ascii=False,indent=2))
