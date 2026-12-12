"""Load trace-derived workloads without using the synthetic generator."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/'datasets/manifests/google2011_subset.json'
PUBLIC_DATASETS={
    'google2011':{'name':'Google 2011 (50k)','windows':{'train':4,'validation':2,'test':5}},
    'google2011_extended':{'name':'Google 2011 extended (300k)','windows':{'train':12,'validation':6,'test':8}},
    'alibaba2018':{'name':'Alibaba 2018','windows':{'train':12,'validation':6,'test':8}},
}


def is_public(dataset):return dataset in PUBLIC_DATASETS


def manifest_path(dataset):
    if not is_public(dataset):raise ValueError('Unknown public dataset')
    return MANIFEST if dataset=='google2011' else ROOT/f'datasets/manifests/{dataset}_subset.json'


def available(dataset='google2011'):return manifest_path(dataset).exists()


def metadata(dataset='google2011'):
    if not available(dataset):return {'available':False,'dataset_id':dataset}
    data=json.loads(manifest_path(dataset).read_text(encoding='utf-8'))
    return {'available':True,'dataset_id':dataset,'name':data['dataset'],'synthetic':False,
            'files':data['files'],'machine_capacity':data['machine_capacity'],'limitations':data['limitations'],
            'arrival_semantics':data.get('arrival_semantics','Observed SUBMIT time; service duration FINISH minus SCHEDULE.'),
            'default_windows':PUBLIC_DATASETS[dataset]['windows']}


def catalog():return {key:metadata(key) for key in PUBLIC_DATASETS}


@lru_cache(maxsize=3)
def source_records(dataset='google2011'):
    if not available(dataset):raise ValueError('Dataset not prepared; run its fetch and prepare scripts first.')
    data=json.loads(manifest_path(dataset).read_text(encoding='utf-8'));records={}
    for split,entry in data['files'].items():
        path=(ROOT/entry['path']).resolve()
        if not path.is_relative_to(ROOT.resolve()):raise ValueError('Dataset path outside project')
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=entry['sha256']:raise ValueError('Processed dataset checksum mismatch')
        records[split]=json.loads(raw)['records']
    return data,records


@lru_cache(maxsize=6)
def workloads(target_count=600,dataset='google2011',arrival_speedup=1.):
    if not 1<=target_count<=2000:raise ValueError('Invalid task target')
    if not math.isfinite(arrival_speedup) or not 1<=arrival_speedup<=10000:raise ValueError('Use arrival speedup 1-10000')
    manifest,records=source_records(dataset);result={}
    for split,rows in records.items():
        groups=defaultdict(list)
        for row in rows:groups[row['job_id']].append(row)
        chunks=[];current=[]
        for group in sorted(groups.values(),key=lambda g:min(r['submit_us'] for r in g)):
            if current and len(current)+len(group)>target_count:
                chunks.append(current);current=[]
            current.extend(group)
        if current:chunks.append(current)
        traces=[]
        for index,chunk in enumerate(chunks):
            origin=min(r['submit_us'] for r in chunk)
            jobs=[{'id':i,'arrival':round((row['submit_us']-origin)/1e6/arrival_speedup,6),
                   'duration':(row['finished_us']-row['scheduled_us'])/1e6,
                   'cpu':row['cpu'],'ram':row['ram'],'source_job_id':row['job_id'],
                   'source_task_index':row['task_index']} for i,row in enumerate(sorted(chunk,key=lambda r:(r['submit_us'],r['job_id'],r['task_index'])))]
            trace={'source':dataset,'synthetic':False,'split':split,'window':index,
                'scenario':dataset,'seed':None,'count':len(jobs),'jobs':jobs,
                'horizon':max(1.,max(j['arrival'] for j in jobs)+1e-6),
                'time_unit':'seconds','origin_submit_us':origin,'machine_capacity':manifest['machine_capacity'],
                'dataset_sha256':manifest['files'][split]['sha256']}
            if dataset!='google2011':trace['arrival_semantics']=manifest['arrival_semantics']
            if arrival_speedup!=1:trace['arrival_speedup']=arrival_speedup
            trace['sha256']=hashlib.sha256(json.dumps(trace,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            traces.append(trace)
        result[split]=traces
    return result


def window_counts(dataset='google2011',configuration=None):
    required=dict(PUBLIC_DATASETS[dataset]['windows'])
    for split in required:
        value=(configuration or {}).get(split+'_windows')
        if value is not None:required[split]=int(value)
        if not 1<=required[split]<=64:raise ValueError('Use 1-64 windows per split')
    return required


def search_splits(target_count=600,dataset='google2011',configuration=None):
    data=workloads(target_count,dataset,float((configuration or {}).get('arrival_speedup',1)))
    required=window_counts(dataset,configuration)
    if any(len(data[split])<n for split,n in required.items()):raise ValueError('Not enough disjoint windows; choose a smaller task target.')
    return {split:data[split][:n] for split,n in required.items()}


def comparison_trace(seed=90042,target_count=600,dataset='google2011',configuration=None):
    tests=workloads(target_count,dataset,float((configuration or {}).get('arrival_speedup',1)))['test']
    unseen=tests[window_counts(dataset,configuration)['test']:] or tests
    return unseen[int(seed)%len(unseen)]
