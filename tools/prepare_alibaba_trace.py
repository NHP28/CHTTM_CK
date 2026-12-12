"""Prepare a documented CPU/RAM replay subset from Alibaba batch tasks.

Only complete observed jobs made entirely of independent, single-instance
tasks are included. Recorded start time is a release-time proxy, not SUBMIT.
"""
import argparse
from collections import Counter,defaultdict
from contextlib import contextmanager
import csv
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import sys
import tarfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.fetch_alibaba_trace import sha256


@contextmanager
def csv_rows(path,filename):
    # Stream the regular CSV member; never extract names supplied by an archive.
    with tarfile.open(path,'r:gz') as archive:
        for member in archive:
            if member.isfile() and PurePosixPath(member.name).name==filename:
                with archive.extractfile(member) as raw:
                    with io.TextIOWrapper(raw,encoding='utf-8-sig',newline='') as stream:
                        yield csv.reader(stream)
                return
    raise ValueError('CSV member not found: '+filename)


def hardware_profile(path):
    initial={}
    with csv_rows(path,'machine_meta.csv') as rows:
        for row in rows:
            if len(row)!=7:raise ValueError('Unexpected Alibaba machine schema')
            if row[6]!='USING':continue
            try:time=int(row[1]);cpu=float(row[4]);ram=float(row[5])
            except ValueError:continue
            if not cpu>0 or not 0<ram<=100:continue
            if row[0] not in initial or time<initial[row[0]][0]:initial[row[0]]=(time,cpu,ram)
    if not initial:raise ValueError('No usable machine hardware metadata')
    maximum_cpu=max(v[1] for v in initial.values())
    profiles=Counter((v[1],v[2]) for v in initial.values())
    profile,frequency=profiles.most_common(1)[0]
    return {'reference_cpu_cores':maximum_cpu,'modal_cpu_cores':profile[0],'modal_memory_percent':profile[1],
            'machine_capacity':[profile[0]/maximum_cpu,profile[1]/100],
            'machine_count':len(initial),'profile_frequency':frequency}


def independent_jobs(path,reference_cpu_cores,progress=None):
    groups={};excluded=set();counts=Counter()
    with csv_rows(path,'batch_task.csv') as rows:
        for row in rows:
            counts['task_rows']+=1
            if counts['task_rows']%1000000==0 and progress:
                progress(f'Scanned {counts["task_rows"]:,} Alibaba rows; {len(groups):,} candidate jobs')
            if len(row)!=9:raise ValueError('Unexpected Alibaba batch task schema')
            job=row[2]
            if job in excluded:continue
            reason=None
            if not row[0].startswith('task_'):reason='dag_or_unsupported_task_name'
            elif row[1]!='1':reason='multiple_instances'
            elif row[4]!='Terminated':reason='unfinished_or_failed_status'
            if reason is None:
                try:start=int(row[5]);end=int(row[6]);cpu=float(row[7]);ram=float(row[8])
                except ValueError:reason='invalid_time_or_requests'
                else:
                    if not 0<start<end or not 0<cpu<=100*reference_cpu_cores or not 0<ram<=100:
                        reason='invalid_time_or_requests'
            if reason is None and row[0] in groups.get(job,{}):reason='duplicate_task_identity'
            if reason:
                counts['jobs_excluded_'+reason]+=1;excluded.add(job);groups.pop(job,None);continue
            groups.setdefault(job,{})[row[0]]={'job_id':job,'task_index':row[0],
                'submit_us':start*1000000,'scheduled_us':start*1000000,'finished_us':end*1000000,
                'cpu':cpu/(100*reference_cpu_cores),'ram':ram/100,
                'original_plan_cpu':cpu,'original_plan_mem':ram,'instance_num':1,
                'arrival_is_proxy':True}
    counts['excluded_jobs']=len(excluded)
    counts['eligible_jobs']=len(groups)
    counts['eligible_tasks']=sum(len(g) for g in groups.values())
    return [list(g.values()) for g in groups.values()],dict(counts)


def prepare(max_tasks=200000):
    if not 10000<=max_tasks<=500000:raise ValueError('Use 10k-500k tasks')
    download=json.loads((ROOT/'datasets/manifests/alibaba2018_download.json').read_text(encoding='utf-8'))
    objects={}
    for entry in download['files']:
        path=(ROOT/entry['local_path']).resolve()
        if not path.is_relative_to(ROOT.resolve()) or sha256(path)!=entry['sha256']:
            raise ValueError('Alibaba archive path/checksum mismatch')
        objects[entry['object']]=path
    hardware=hardware_profile(objects['machine_meta.tar.gz'])
    groups,counts=independent_jobs(objects['batch_task.tar.gz'],hardware['reference_cpu_cores'],
        progress=lambda message:print(message,flush=True))
    if sum(len(g) for g in groups)<10000:raise ValueError('Insufficient independent single-instance tasks; do not invent instance timings')
    times=[r['submit_us'] for g in groups for r in g]
    first,second=np.quantile(times,[.6,.8]).astype(np.int64).tolist()
    partitions=defaultdict(list);crossing=0
    for group in groups:
        start=min(r['submit_us'] for r in group);end=max(r['submit_us'] for r in group)
        if start<first<=end or start<second<=end:crossing+=len(group);continue
        split='train' if start<first else 'validation' if start<second else 'test'
        partitions[split].append(group)
    limits={'train':int(max_tasks*.6),'validation':int(max_tasks*.2),'test':int(max_tasks*.2)}
    processed=ROOT/'datasets/processed/alibaba2018';processed.mkdir(parents=True,exist_ok=True)
    files={};seen=set();previous_end=-1
    for split in ['train','validation','test']:
        records=[]
        for group in sorted(partitions[split],key=lambda g:min(r['submit_us'] for r in g)):
            if len(records)+len(group)<=limits[split]:records.extend(group)
        records.sort(key=lambda r:(r['submit_us'],r['job_id'],r['task_index']))
        if not records:raise ValueError('Empty Alibaba split after filtering')
        jobs={r['job_id'] for r in records}
        if seen&jobs or records[0]['submit_us']<=previous_end:raise AssertionError('Alibaba split leakage')
        seen|=jobs;previous_end=records[-1]['submit_us']
        output=processed/(split+'.json')
        output.write_text(json.dumps({'source':'alibaba2018','synthetic':False,'split':split,'records':records},
            ensure_ascii=False,separators=(',',':')),encoding='utf-8')
        files[split]={'path':output.relative_to(ROOT).as_posix(),'tasks':len(records),'jobs':len(jobs),
            'sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
            'first_submit_us':records[0]['submit_us'],'last_submit_us':records[-1]['submit_us']}
    manifest={'dataset':'Alibaba Cluster Trace 2018, independent single-instance subset',
        'dataset_id':'alibaba2018','synthetic':False,'files':files,
        'source':download['documentation'],'schema_url':download['schema'],
        'download_manifest':'datasets/manifests/alibaba2018_download.json',
        'attribution':'Alibaba Open Cluster Trace Program. See upstream README for research-use terms.',
        'raw_audit':counts,'chronological_boundaries_us':[first,second],
        'excluded_tasks_in_jobs_crossing_split_boundaries':crossing,
        'machine_capacity':hardware['machine_capacity'],'hardware':hardware,
        'arrival_semantics':'Recorded task start_time is used as a release-time proxy; original submission times are unavailable.',
        'normalization':'CPU request = plan_cpu / (100 * maximum observed hardware CPU cores); memory request = plan_mem / 100. Hardware defines the units; no test min-max fit.',
        'rules':['Keep whole observed jobs containing only task_ names, exactly one instance per task, Terminated status and valid positive duration/requests.',
                 'Exclude an entire job if any observed row has a DAG name, multiple instances, failed status, invalid values or a duplicate task identity.',
                 'Do not expand instances or substitute measured CPU/memory usage for requested resources.',
                 'Replay duration=end_time-start_time; observed start_time is the common release-time proxy for all policies.',
                 'Split chronologically 60/20/20; exclude jobs crossing boundaries; retain whole jobs within task budgets.'],
        'limitations':['Original queue arrival times and waiting times are unavailable, so this is trace-derived counterfactual replay, not exact production queue reproduction.',
            'Only independent single-instance jobs survive; this subset does not represent all Alibaba batch jobs or DAG scheduling.',
            'Task requests and task lifetime stand for a single task instance; no per-instance trace was downloaded.',
            'Homogeneous virtual machines, empty initial clusters and fixed runtime/queue deadlines are experimental assumptions.',
            'Reported wait is simulation wait after the release proxy, not observed historical waiting.',
            'CPU/RAM requests are normalized from documented hardware units; resource interference, online containers, failures and priorities are not modeled.']}
    (ROOT/'datasets/manifests/alibaba2018_subset.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'retained':{k:v['tasks'] for k,v in files.items()},'hardware':hardware,'raw_audit':counts},ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-tasks',type=int,default=200000)
    prepare(parser.parse_args().max_tasks)
