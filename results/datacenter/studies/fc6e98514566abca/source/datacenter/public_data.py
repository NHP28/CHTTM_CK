"""Load trace-derived workloads without using the synthetic generator."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/'datasets/manifests/google2011_subset.json'


def available():return MANIFEST.exists()


def metadata():
    if not available():return {'available':False}
    data=json.loads(MANIFEST.read_text(encoding='utf-8'))
    return {'available':True,'name':data['dataset'],'synthetic':False,
            'files':data['files'],'machine_capacity':data['machine_capacity'],'limitations':data['limitations']}


@lru_cache(maxsize=1)
def source_records():
    if not available():raise ValueError('Google trace chưa sẵn sàng. Chạy fetch và prepare trước.')
    data=json.loads(MANIFEST.read_text(encoding='utf-8'));records={}
    for split,entry in data['files'].items():
        path=ROOT/entry['path'];raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=entry['sha256']:raise ValueError('Processed dataset checksum mismatch')
        records[split]=json.loads(raw)['records']
    return data,records


@lru_cache(maxsize=12)
def workloads(target_count=600):
    manifest,records=source_records();result={}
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
            jobs=[{'id':i,'arrival':(row['submit_us']-origin)/1e6,
                   'duration':(row['finished_us']-row['scheduled_us'])/1e6,
                   'cpu':row['cpu'],'ram':row['ram'],'source_job_id':row['job_id'],
                   'source_task_index':row['task_index']} for i,row in enumerate(sorted(chunk,key=lambda r:(r['submit_us'],r['job_id'],r['task_index'])))]
            trace={'source':'google2011','synthetic':False,'split':split,'window':index,
                'scenario':'google2011','seed':None,'count':len(jobs),'jobs':jobs,
                'horizon':max(1.,max(j['arrival'] for j in jobs)+1e-6),
                'time_unit':'seconds','origin_submit_us':origin,'machine_capacity':manifest['machine_capacity'],
                'dataset_sha256':manifest['files'][split]['sha256']}
            trace['sha256']=hashlib.sha256(json.dumps(trace,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            traces.append(trace)
        result[split]=traces
    return result


def search_splits(target_count=600):
    data=workloads(target_count)
    required={'train':4,'validation':2,'test':5}
    if any(len(data[split])<n for split,n in required.items()):raise ValueError('Not enough disjoint windows; choose a smaller task target.')
    return {split:data[split][:n] for split,n in required.items()}


def comparison_trace(seed=90042,target_count=600):
    tests=workloads(target_count)['test']
    unseen=tests[5:] or tests
    return unseen[int(seed)%len(unseen)]
