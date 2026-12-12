import csv
import gzip
import io
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from datacenter import engine,public_data
from tools.audit_google_trace import read_lifetimes
from tools.prepare_alibaba_trace import hardware_profile,independent_jobs


def archive_csv(path,name,rows):
    content=io.StringIO();csv.writer(content).writerows(rows)
    data=content.getvalue().encode()
    with tarfile.open(path,'w:gz') as archive:
        member=tarfile.TarInfo(name);member.size=len(data)
        archive.addfile(member,io.BytesIO(data))


class SourceReaderTests(unittest.TestCase):
    def test_compact_reader_matches_reference_with_late_invalidations(self):
        rows=[]
        def event(job,kind,time,missing='',spread='',cpu='.2'):
            return [time,missing,str(job),'0','machine',kind,'user','0','0',cpu,'.1','0',spread]
        # Valid ordered and out-of-order lifetimes; invalid duplicate, restart,
        # missing fields, spread, zero requests and incomplete lifecycle.
        for job in range(1,9):
            for kind,time in [(0,10),(1,20),(4,30)]:rows.append(event(job,kind,time))
        rows.extend([event(2,4,30),event(3,0,40),event(4,2,15),
                     event(5,4,31,missing='1'),event(6,4,31,spread='1')])
        rows.extend([event(9,0,10,cpu='0'),event(9,1,20),event(9,4,30),event(10,0,10)])
        rows.extend([event(11,4,30),event(11,0,10),event(11,1,20)])
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'events.csv.gz'
            with gzip.open(source,'wt',newline='') as stream:csv.writer(stream).writerows(rows)
            reference,counts,span=read_lifetimes(sources=[source])
            compact,new_counts,new_span=read_lifetimes(sources=[source],compact=True)
            key=lambda row:(row['job_id'],row['task_index'])
            self.assertEqual(sorted(reference,key=key),sorted(compact,key=key))
            self.assertEqual({r['job_id'] for r in compact},{'1','7','8','11'})
            self.assertEqual(span,new_span)
            self.assertEqual(counts['task_identities'],new_counts['task_identities'])

    def test_alibaba_excludes_entire_invalid_jobs_and_preserves_units(self):
        def task(job,name='task_a',instances='1',status='Terminated',start='10',end='20'):
            return [name,instances,job,'1',status,start,end,'100','10']
        rows=[task('valid'),task('pair','task_a'),task('pair','task_b'),
              task('dag'),task('dag','R2_1'),task('dag','task_after'),
              task('multi'),task('multi','task_b',instances='2'),
              task('failed',status='Failed'),task('zero',end='10'),
              task('duplicate'),task('duplicate')]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'tasks.tar.gz';archive_csv(path,'batch_task.csv',rows)
            groups,counts=independent_jobs(path,96)
            records=[row for group in groups for row in group]
            self.assertEqual({r['job_id'] for r in records},{'valid','pair'})
            self.assertEqual(counts['eligible_tasks'],3)
            self.assertEqual(counts['excluded_jobs'],5)
            self.assertEqual(records[0]['cpu'],1/96)
            self.assertEqual(records[0]['ram'],.1)
            self.assertEqual(records[0]['scheduled_us'],records[0]['submit_us'])
            self.assertTrue(records[0]['arrival_is_proxy'])
            archive_csv(path,'machine_meta.csv',[
                ['m1','0','1','1','96','100','USING'],
                ['m1','100','1','1','48','100','USING'],
                ['m2','0','1','1','96','100','USING']])
            hardware=hardware_profile(path)
            self.assertEqual(hardware['machine_capacity'],[1.,1.])
            self.assertEqual(hardware['machine_count'],2)


class ExpandedPipelineTests(unittest.TestCase):
    def test_configuration_rejects_invalid_load_and_window_budgets(self):
        for dataset in ('google2011_extended','alibaba2018'):
            cfg=engine.config_from({'dataset':dataset})
            self.assertEqual([cfg[s+'_windows'] for s in ('train','validation','test')],[12,6,8])
            self.assertIsNone(cfg['horizon']);self.assertEqual(cfg['max_wait'],300)
            for value in (0,65):
                with self.assertRaises(ValueError):engine.config_from({'dataset':dataset,'train_windows':value})
            for value in (0,float('nan'),10001):
                with self.assertRaises(ValueError):engine.config_from({'dataset':dataset,'arrival_speedup':value})

    def test_new_sources_run_through_search_and_audit_using_fixture_only(self):
        for dataset in ('google2011_extended','alibaba2018'):
            def trace(index):
                return {'source':dataset,'synthetic':False,'split':'fixture','window':index,
                    'horizon':3.,'sha256':f'{dataset}-{index}','count':3,'time_unit':'seconds',
                    'machine_capacity':[1.,1.],
                    'jobs':[{'id':i,'arrival':i*.5,'duration':2.,'cpu':.7,'ram':.5} for i in range(3)]}
            splits={split:[trace(i)] for i,split in enumerate(('train','validation','test'))}
            with tempfile.TemporaryDirectory() as directory,patch.object(engine,'STORE',Path(directory)),\
                 patch.object(public_data,'search_splits',return_value=splits),\
                 patch.object(public_data,'workloads',return_value={'test':[]}):
                result=engine.train({'dataset':dataset,'rounds':1,'count':60,'machines':4})
                self.assertEqual(result['configuration']['dataset'],dataset)
                self.assertEqual(result['distribution_shift'],[])
                self.assertTrue(all(a['valid'] for r in result['comparisons'] for a in r['audits']))
                self.assertFalse(result['llm_used'])

    @unittest.skipUnless(public_data.available('alibaba2018'),'Alibaba data not prepared')
    def test_speedup_changes_arrivals_only_and_records_provenance(self):
        original=public_data.workloads(1200,'alibaba2018')['train'][0]
        faster=public_data.workloads(1200,'alibaba2018',100)['train'][0]
        self.assertNotEqual(original['sha256'],faster['sha256'])
        self.assertEqual(faster['arrival_speedup'],100)
        for left,right in zip(original['jobs'],faster['jobs']):
            self.assertAlmostEqual(left['arrival']/100,right['arrival'])
            for key in ('duration','cpu','ram','source_job_id','source_task_index'):
                self.assertEqual(left[key],right[key])

    def test_catalog_exposes_all_profiles(self):
        self.assertEqual(set(public_data.catalog()),{'google2011','google2011_extended','alibaba2018'})

    def test_submicrosecond_arrivals_share_the_replay_clock(self):
        dataset='google2011_extended'
        rows=[{'job_id':str(i),'task_index':'0','submit_us':1+i,'scheduled_us':1+i,
               'finished_us':11+i,'cpu':.2,'ram':.2} for i in range(3)]
        manifest={'arrival_semantics':'fixture','machine_capacity':[1.,1.],
                  'files':{'train':{'sha256':'fixture'}}}
        with patch.object(public_data,'source_records',return_value=(manifest,{'train':rows})):
            trace=public_data.workloads.__wrapped__(60,dataset,3.)['train'][0]
        self.assertEqual([job['arrival'] for job in trace['jobs']],[0.,0.,.000001])
        result=engine.simulate(trace,None,4,0,record=True)
        self.assertEqual(result['metrics']['accepted'],3)
        self.assertTrue(engine.audit_schedule(trace,result)['valid'])


if __name__=='__main__':unittest.main()
