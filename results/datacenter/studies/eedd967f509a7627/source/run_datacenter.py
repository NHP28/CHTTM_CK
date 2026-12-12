"""CLI for the primary AI Data Center Lab demo."""
import argparse
import json
from datacenter.engine import compare, train
from datacenter.study import benchmark

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['train','compare','benchmark'])
    parser.add_argument('--provider',choices=['offline','api'],default='offline')
    parser.add_argument('--dataset',choices=['google2011','google2011_extended','alibaba2018','synthetic'],default='google2011')
    parser.add_argument('--train-windows',type=int,default=None)
    parser.add_argument('--validation-windows',type=int,default=None)
    parser.add_argument('--test-windows',type=int,default=None)
    parser.add_argument('--arrival-speedup',type=float,default=1.,help='Compress arrival intervals only; preserve runtimes and resource requests')
    parser.add_argument('--max-wait',type=int,default=None)
    parser.add_argument('--mode',choices=['evolution','no_evolution'],default='evolution')
    parser.add_argument('--initial-policy',choices=['best_fit','paper'],default='best_fit')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--scenario',default='mixed')
    parser.add_argument('--jobs',type=int,default=360)
    parser.add_argument('--machines',type=int,default=12)
    parser.add_argument('--rounds',type=int,default=8)
    parser.add_argument('--baseline',choices=['first_fit','best_fit','paper','balanced'],default='best_fit')
    args=parser.parse_args()
    cfg={'dataset':args.dataset,'provider':args.provider,'mode':args.mode,'seed':args.seed,'scenario':args.scenario,
         'count':args.jobs,'machines':args.machines,'rounds':args.rounds,'baseline':args.baseline,
         'initial_policy':args.initial_policy,'arrival_speedup':args.arrival_speedup}
    if args.max_wait is not None:cfg['max_wait']=args.max_wait
    for split in ('train','validation','test'):
        value=getattr(args,split+'_windows')
        if value is not None:cfg[split+'_windows']=value
    if args.action=='train':
        result=train(cfg,progress=lambda event:print(json.dumps({'stage':event['stage'],'round':event['round']},ensure_ascii=False),flush=True))
        print(json.dumps({'run_id':result['run_id'],'seconds':result['seconds'],'selected':result['selected']['expression']},ensure_ascii=False))
    elif args.action=='compare':
        result=compare(cfg)
        print(json.dumps({k:result[k]['metrics'] for k in ['baseline','candidate']},ensure_ascii=False))
    else:
        result=benchmark(cfg,progress=lambda message:print(message,flush=True))
        print(json.dumps({'study_id':result['study_id'],'status':result['status'],
                          'provider':result['configuration']['provider']},ensure_ascii=False))
