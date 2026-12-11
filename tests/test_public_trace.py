import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from datacenter import public_data
from datacenter.simulator import simulate,audit_schedule


class EventReplayTests(unittest.TestCase):
    def test_decimal_time_release_does_not_create_false_overlap(self):
        trace={'source':'google2011','count':2,'horizon':1.,'sha256':'fixture',
            'machine_capacity':[.5,.5],'jobs':[
                {'id':0,'arrival':.1,'duration':.2,'cpu':.5,'ram':.5},
                {'id':1,'arrival':.3,'duration':.2,'cpu':.5,'ram':.5}]}
        result=simulate(trace,None,1,0,True)
        self.assertEqual(result['metrics']['accepted'],2)
        self.assertTrue(audit_schedule(trace,result)['valid'])

    def test_long_fractional_service_time_is_preserved(self):
        trace={'source':'google2011','count':2,'horizon':4000.,'sha256':'fixture',
            'machine_capacity':[.5,.25],'jobs':[
                {'id':0,'arrival':.125,'duration':2500.5,'cpu':.5,'ram':.25},
                {'id':1,'arrival':2400.25,'duration':150.125,'cpu':.5,'ram':.25}]}
        result=simulate(trace,None,1,300,True)
        self.assertEqual(result['metrics']['accepted'],2)
        self.assertAlmostEqual(result['starts'][1],2500.625)
        self.assertGreater(result['metrics']['mean_wait'],0)
        self.assertTrue(audit_schedule(trace,result)['valid'])
        self.assertEqual(len(result['snapshots']),240)
        self.assertEqual(result['snapshots'][-1]['completed'],2)

    def test_deadline_release_at_same_instant(self):
        trace={'source':'google2011','count':2,'horizon':10.,'sha256':'fixture',
            'machine_capacity':[.5,.5],'jobs':[
                {'id':0,'arrival':0.,'duration':5.,'cpu':.5,'ram':.5},
                {'id':1,'arrival':1.,'duration':2.,'cpu':.5,'ram':.5}]}
        result=simulate(trace,None,1,4,True)
        self.assertEqual(result['metrics']['accepted'],2)
        self.assertEqual(result['starts'][1],5.)
        self.assertTrue(audit_schedule(trace,result)['valid'])
        rejected=simulate(trace,None,1,3,True)
        self.assertEqual(rejected['rejected_ids'],[1])
        self.assertTrue(audit_schedule(trace,rejected)['valid'])


@unittest.skipUnless(public_data.available(),'Public dataset has not been prepared')
class GoogleDataInvariants(unittest.TestCase):
    def test_dataset_is_job_disjoint_and_chronological(self):
        manifest,records=public_data.source_records()
        previous_end=-1;seen=set()
        for split in ['train','validation','test']:
            rows=records[split];jobs={r['job_id'] for r in rows}
            self.assertFalse(jobs&seen);seen|=jobs
            self.assertGreater(min(r['submit_us'] for r in rows),previous_end)
            previous_end=max(r['submit_us'] for r in rows)
            self.assertTrue(all(0<r['submit_us']<=r['scheduled_us']<r['finished_us'] for r in rows))

    def test_workloads_preserve_resources_and_duration(self):
        _,records=public_data.source_records()
        indexed={(r['job_id'],r['task_index']):r for r in records['test']}
        for trace in public_data.workloads(600)['test'][:3]:
            self.assertFalse(trace['synthetic'])
            for job in trace['jobs']:
                source=indexed[(job['source_job_id'],job['source_task_index'])]
                self.assertEqual(job['cpu'],source['cpu']);self.assertEqual(job['ram'],source['ram'])
                self.assertAlmostEqual(job['duration'],(source['finished_us']-source['scheduled_us'])/1e6)
                self.assertAlmostEqual(job['arrival'],(source['submit_us']-trace['origin_submit_us'])/1e6)

    def test_splitting_does_not_repeat_jobs_across_windows(self):
        for split,traces in public_data.workloads(600).items():
            seen=set()
            for trace in traces:
                current={job['source_job_id'] for job in trace['jobs']}
                self.assertFalse(current&seen);seen|=current

    def test_real_trace_replay_passes_independent_audit(self):
        trace=public_data.comparison_trace(90042,600)
        for expression in [None,'-(a+b)']:
            result=simulate(trace,expression,12,300,True)
            self.assertTrue(audit_schedule(trace,result)['valid'])
            self.assertEqual(result['metrics']['completed']+result['metrics']['rejected'],trace['count'])


if __name__=='__main__':unittest.main()
