import csv
import gzip
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def read_lifetimes():
    tasks={};counts=Counter();first_time=None;last_time=0
    sources=sorted((ROOT/'datasets/raw/google2011/task_events').glob('*.csv.gz'))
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


if __name__=='__main__':
    import numpy as np
    rows,counts,span=read_lifetimes()
    report={'counts':counts,'time_range':span,'jobs':len({r['job_id'] for r in rows}),
        'submit_seconds_quantiles':np.percentile([r['submit_us']/1e6 for r in rows],[0,25,50,75,100]).tolist(),
        'duration_seconds_quantiles':np.percentile([(r['finished_us']-r['scheduled_us'])/1e6 for r in rows],[0,25,50,75,95,100]).tolist(),
        'cpu_quantiles':np.percentile([r['cpu'] for r in rows],[0,25,50,75,100]).tolist(),
        'ram_quantiles':np.percentile([r['ram'] for r in rows],[0,25,50,75,100]).tolist()}
    print(json.dumps(report,ensure_ascii=False,indent=2))
