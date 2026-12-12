"""Check provenance/splits and replay TRAIN only; never score held-out test."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from datacenter import engine,public_data
from datacenter.simulator import simulate,audit_schedule


def validate(dataset,target=1200,arrival_speedup=1.):
    manifest,records=public_data.source_records(dataset)
    seen=set();previous_end=-1
    for split in ('train','validation','test'):
        rows=records[split];jobs={r['job_id'] for r in rows}
        if jobs&seen:raise AssertionError('Job leakage')
        if min(r['submit_us'] for r in rows)<=previous_end:raise AssertionError('Chronological leakage')
        if not all(0<r['submit_us']<=r['scheduled_us']<r['finished_us'] and
                   0<r['cpu']<=1 and 0<r['ram']<=1 for r in rows):raise AssertionError('Invalid source row')
        previous_end=max(r['submit_us'] for r in rows);seen|=jobs
    windows=public_data.workloads(target,dataset,arrival_speedup)
    for split,traces in windows.items():
        seen=set()
        for trace in traces:
            jobs={j['source_job_id'] for j in trace['jobs']}
            if jobs&seen:raise AssertionError('Job repeated across windows')
            seen|=jobs
    selected=public_data.search_splits(target,dataset,{'arrival_speedup':arrival_speedup})
    trace=selected['train'][0];audits={}
    for name,expression in engine.BASELINES.items():
        run=simulate(trace,expression,12,300,record=True)
        audit=audit_schedule(trace,run)
        if not audit['valid']:raise AssertionError('Replay audit failed')
        audits[name]={'valid':True,'metrics':run['metrics']}
    if dataset=='google2011_extended':
        legacy,old=public_data.source_records('google2011')
        old_jobs={r['job_id'] for rows in old.values() for r in rows}
        if old_jobs&{r['job_id'] for r in records['test']}:raise AssertionError('Legacy job in new test')
        if min(r['submit_us'] for r in records['test'])<=legacy['raw_time_range']['last_event_us']:
            raise AssertionError('New test predates legacy raw data end')
    report={'dataset':dataset,'source_sha256':engine.code_hash(),'integrity_valid':True,'test_performance_evaluated':False,
        'processed_tasks':{k:len(v) for k,v in records.items()},
        'available_windows':{k:len(v) for k,v in windows.items()},
        'default_search_windows':{k:len(v) for k,v in selected.items()},
        'default_search_tasks':{k:sum(t['count'] for t in v) for k,v in selected.items()},
        'target_tasks_per_window':target,'arrival_speedup':arrival_speedup,'train_replay_window_sha256':trace['sha256'],
        'train_only_replay_audits':audits,'arrival_semantics':manifest.get('arrival_semantics'),
        'files':manifest['files']}
    suffix='' if arrival_speedup==1 else f'_speedup{arrival_speedup:g}'
    engine.write_json(ROOT/f'results/data_validation/{dataset}{suffix}.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=list(public_data.PUBLIC_DATASETS),required=True)
    parser.add_argument('--jobs',type=int,default=1200)
    parser.add_argument('--arrival-speedup',type=float,default=1.)
    args=parser.parse_args()
    print(json.dumps(validate(args.dataset,args.jobs,args.arrival_speedup),ensure_ascii=False,indent=2))
