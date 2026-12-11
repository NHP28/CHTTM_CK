"""Create a chronological, job-disjoint research subset from public task events."""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.audit_google_trace import read_lifetimes


def prepare(max_tasks=50000):
    if not 10000<=max_tasks<=100000:raise ValueError('Use 10k–100k tasks')
    downloaded=json.loads((ROOT/'datasets/manifests/google2011_download.json').read_text())
    for entry in downloaded['files']:
        if hashlib.sha256((ROOT/entry['local_path']).read_bytes()).hexdigest()!=entry['sha256']:
            raise ValueError('Raw checksum mismatch: '+entry['object'])
    with (ROOT/'datasets/raw/google2011/schema.csv').open(newline='') as f:
        task_schema={row['content']:int(row['field number'])-1 for row in csv.DictReader(f)
                     if row['file pattern'].startswith('task_events/')}
    expected={'time':0,'missing info':1,'job ID':2,'task index':3,'event type':5,'CPU request':9,'memory request':10}
    if any(task_schema.get(k)!=v for k,v in expected.items()):raise ValueError('Unexpected task schema')
    rows,counts,span=read_lifetimes()
    first,second=np.quantile([r['submit_us'] for r in rows],[.6,.8]).astype(np.int64).tolist()
    groups=defaultdict(list)
    for row in rows:groups[row['job_id']].append(row)
    partitions={name:[] for name in ['train','validation','test']}
    removed_crossing=0
    for group in groups.values():
        start=min(r['submit_us'] for r in group);end=max(r['submit_us'] for r in group)
        if start<first<=end or start<second<=end:removed_crossing+=len(group);continue
        split='train' if start<first else 'validation' if start<second else 'test'
        partitions[split].append(group)
    limits={'train':int(max_tasks*.6),'validation':int(max_tasks*.2),'test':int(max_tasks*.2)}
    selected={};skipped={}
    for split,job_groups in partitions.items():
        picked=[];skipped[split]=0
        for group in sorted(job_groups,key=lambda g:min(r['submit_us'] for r in g)):
            if len(picked)+len(group)>limits[split]:skipped[split]+=len(group);continue
            picked.extend(group)
        picked.sort(key=lambda r:(r['submit_us'],r['job_id'],int(r['task_index'])))
        selected[split]=picked
    job_sets={k:{r['job_id'] for r in v} for k,v in selected.items()}
    for left,right in [('train','validation'),('train','test'),('validation','test')]:
        if job_sets[left]&job_sets[right]:raise AssertionError('Job leakage across splits')
        if max(r['submit_us'] for r in selected[left])>=min(r['submit_us'] for r in selected[right]):
            raise AssertionError('Chronological split ordering failed')
    profiles=Counter()
    with gzip.open(ROOT/'datasets/raw/google2011/machine_events/part-00000-of-00001.csv.gz','rt',newline='') as stream:
        for row in csv.reader(stream):
            if row[0]=='0' and row[2]=='0' and row[4] and row[5]:profiles[(float(row[4]),float(row[5]))]+=1
    profile,frequency=profiles.most_common(1)[0]
    processed=ROOT/'datasets/processed/google2011';processed.mkdir(parents=True,exist_ok=True)
    files={}
    for split,records in selected.items():
        output=processed/(split+'.json')
        payload={'source':'google2011','synthetic':False,'split':split,'records':records}
        output.write_text(json.dumps(payload,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
        files[split]={'path':str(output.relative_to(ROOT)).replace('\\','/'),'tasks':len(records),
            'jobs':len(job_sets[split]),'sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
            'first_submit_us':records[0]['submit_us'],'last_submit_us':records[-1]['submit_us']}
    manifest={'dataset':'Google Cluster Data 2011, version 2.1','synthetic':False,
        'source':'https://github.com/google/cluster-data/blob/master/ClusterData2011_2.md',
        'schema_url':'https://storage.googleapis.com/clusterdata-2011-2/schema.csv',
        'license':'CC-BY; credit Google, Charles Reiss and John Wilkes',
        'download_manifest':'datasets/manifests/google2011_download.json',
        'raw_audit':counts,'raw_time_range':span,'schema_positions':task_schema,
        'chronological_boundaries_us':[first,second],
        'excluded_tasks_in_jobs_crossing_split_boundaries':removed_crossing,
        'excluded_by_per_split_task_budget':skipped,'files':files,
        'machine_capacity':list(profile),'machine_profile_frequency':frequency,
        'normalization':'Keep original CPU/memory units; each virtual machine uses the most frequent initial hardware capacity profile. No min-max fit on test.',
        'rules':['Keep exactly one SUBMIT(0), SCHEDULE(1), FINISH(4), positive submission time and positive running duration.',
                 'Exclude missing-info records, resource updates, restarts, eviction, failure, kill, incomplete lifetimes and spread constraints.',
                 'Use CPU and memory REQUEST at submission; do not substitute observed usage.',
                 'Arrival is SUBMIT time. Service duration is FINISH minus SCHEDULE, not FINISH minus SUBMIT.',
                 'Use microseconds from source; replay converts to seconds without rounding to ticks.',
                 'Partition chronologically at 60/80 percent submission quantiles; exclude whole jobs spanning a boundary.',
                 'Retain whole observed eligible-job groups within per-split task budgets in chronological order.'],
        'limitations':['Only first six shards, not a representative sample of all 29 days.',
            'Completed simple lifetimes are selected; right-censoring and workload filtering introduce selection bias.',
            'A retained job may have other tasks excluded by lifecycle filtering; full job dependency semantics are not reconstructed.',
            'CPU/RAM only; placement constraints, priorities, disk, failures and performance interference are not modeled.',
            'Logged runtime is assumed invariant under simulated placement. Its future value is never exposed to the priority function.',
            'Queue deadlines and virtual machine count are experiment settings, not SLAs supplied by the trace.']}
    (ROOT/'datasets/manifests/google2011_subset.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'retained':{k:v['tasks'] for k,v in files.items()},'jobs':{k:v['jobs'] for k,v in files.items()},
                      'capacity':profile,'excluded_cross_boundary':removed_crossing},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--max-tasks',type=int,default=50000)
    prepare(parser.parse_args().max_tasks)
