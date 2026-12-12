import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from datacenter import engine,providers
from datacenter.simulator import Priority,SCENARIOS,make_trace,simulate,audit_schedule,PAPER_EXPRESSION,BEST_FIT_EXPRESSION


class SimulatorTests(unittest.TestCase):
    def test_same_trace_is_deterministic(self):
        trace=make_trace(7,'bursty',80,40)
        self.assertEqual(trace,make_trace(7,'bursty',80,40))
        a=simulate(trace,PAPER_EXPRESSION,4,4,True)
        b=simulate(trace,PAPER_EXPRESSION,4,4,True)
        self.assertEqual(a,b)
        self.assertTrue(audit_schedule(trace,a)['valid'])

    def test_resource_conservation_all_scenarios(self):
        for scenario in SCENARIOS:
            trace=make_trace(12,scenario,100,40)
            for expression in (None,PAPER_EXPRESSION,'-(a+b)'):
                result=simulate(trace,expression,4,3,True)
                audit=audit_schedule(trace,result)
                self.assertLessEqual(audit['max_resource_load'],1+1e-8)
                metrics=result['metrics']
                self.assertEqual(metrics['completed']+metrics['rejected'],trace['count'])
                self.assertEqual(metrics['accepted'],metrics['completed'])

    def test_capacity_is_released_before_new_arrivals(self):
        trace={'horizon':10,'count':2,'sha256':'manual','jobs':[
            {'id':0,'arrival':0,'duration':2,'cpu':1.,'ram':1.},
            {'id':1,'arrival':2,'duration':2,'cpu':1.,'ram':1.}]}
        result=simulate(trace,None,1,0,True)
        self.assertEqual(result['metrics']['accepted'],2)
        self.assertEqual(result['metrics']['mean_wait'],0)
        self.assertTrue(audit_schedule(trace,result)['valid'])

    def test_deadline_applies_and_overload_can_reject(self):
        trace={'horizon':10,'count':2,'sha256':'manual','jobs':[
            {'id':0,'arrival':0,'duration':5,'cpu':1.,'ram':1.},
            {'id':1,'arrival':0,'duration':2,'cpu':1.,'ram':1.}]}
        result=simulate(trace,None,1,1,True)
        self.assertEqual(result['rejected_ids'],[1])
        self.assertTrue(audit_schedule(trace,result)['valid'])
        corrupted=copy.deepcopy(result);corrupted['starts'][1]=0;corrupted['assignments'][1]=0;corrupted['rejected_ids']=[]
        with self.assertRaises(AssertionError):audit_schedule(trace,corrupted)

    def test_priority_interpreter_and_rejection(self):
        free=np.array([[1.,.5],[.7,.8]])
        scores=Priority(PAPER_EXPRESSION).scores(.2,.1,free)
        u,v=.2/free[:,0],.1/free[:,1]
        np.testing.assert_allclose(scores,-(u+v+u/v+v/u))
        np.testing.assert_array_equal(Priority('1').scores(.2,.1,free),[1,1])
        self.assertTrue(np.all(np.isfinite(Priority('1/(a-a)').scores(.2,.1,free))))
        for bad in ["__import__('os')",'free_cpu[0]','cpu.__class__','cpu**999','(lambda:1)()', 'True','1e999','minimum(a)', 'a if a else b']:
            with self.assertRaises((ValueError,SyntaxError)):Priority(bad)


class EvolutionTests(unittest.TestCase):
    def test_paper_warm_start_is_explicit_and_feedback_excludes_test(self):
        prompts=[]
        def fake(messages):
            prompts.append(json.loads(messages[-1]['content']))
            expression='mean_wait + a' if len(prompts)==1 else PAPER_EXPRESSION
            return {'text':json.dumps({'expression':expression,'rationale':'fixture'})}
        with tempfile.TemporaryDirectory() as tmp,patch.object(engine,'STORE',Path(tmp)):
            result=engine.train({'provider':'api','initial_policy':'paper','count':60,'machines':4,'horizon':30,'rounds':2},api_proposer=fake)
            protocol=json.loads((Path(tmp)/result['run_id']/'protocol.json').read_text())
        self.assertEqual(result['initial_expression'],PAPER_EXPRESSION)
        self.assertEqual(result['paper_role'],'initial_and_evaluation')
        self.assertEqual(protocol['initial_policy'],'paper')
        self.assertEqual(prompts[0]['current_program'],PAPER_EXPRESSION)
        self.assertEqual(prompts[1]['recent_feedback'][0]['error'],'Unknown priority variable')
        for prompt in prompts:
            self.assertNotIn('test',prompt)
            self.assertNotIn('validation',prompt)

    def test_duplicate_proposals_reuse_evaluation_without_extra_requests(self):
        calls=[]
        def fake(messages):
            calls.append(messages)
            return {'text':'{"expression":"-(a + b)","rationale":"duplicate"}'}
        with tempfile.TemporaryDirectory() as tmp,patch.object(engine,'STORE',Path(tmp)),patch.object(engine,'evaluate',wraps=engine.evaluate) as evaluate:
            result=engine.train({'provider':'api','count':60,'machines':4,'horizon':30,'rounds':2},api_proposer=fake)
        self.assertEqual(len(calls),2)
        self.assertEqual(result['duplicate_candidates'],2)
        self.assertEqual(result['unique_candidates'],1)
        self.assertEqual(evaluate.call_count,2)  # Initial train plus final validation.
        self.assertEqual(result['selected']['id'],0)

    def test_paper_no_evolution_keeps_initial_parent_without_feedback(self):
        prompts=[]
        def fake(messages):
            prompts.append(json.loads(messages[-1]['content']))
            return {'text':json.dumps({'expression':PAPER_EXPRESSION,'rationale':'fixture'})}
        with tempfile.TemporaryDirectory() as tmp,patch.object(engine,'STORE',Path(tmp)):
            engine.train({'provider':'api','initial_policy':'paper','mode':'no_evolution','count':60,'machines':4,'horizon':30,'rounds':2},api_proposer=fake)
        self.assertEqual(prompts[0],prompts[1])
        self.assertNotIn('recent_feedback',prompts[0])
        self.assertEqual(prompts[0]['current_program'],PAPER_EXPRESSION)

    def test_api_programs_logged_without_test_leakage(self):
        prompts=[]
        def fake(messages):
            prompts.append(messages)
            return {'text':json.dumps({'expression':'-(a+b)','rationale':'Test transport only'}),'usage':{'total_tokens':12},'model':'unit-test-only'}
        with tempfile.TemporaryDirectory() as tmp,patch.object(engine,'STORE',Path(tmp)):
            result=engine.train({'provider':'api','count':60,'machines':4,'horizon':30,'rounds':2},api_proposer=fake)
            self.assertEqual(len(prompts),2)
            self.assertTrue(result['llm_used'])
            self.assertEqual(result['initial_policy'],'best_fit')
            self.assertEqual(result['history'][0]['expression'],BEST_FIT_EXPRESSION)
            self.assertEqual(result['evidence_kind'],'injected_test_provider')
            self.assertEqual(result['api_calls'],2)
            self.assertEqual(result['api_responses'],2)
            self.assertEqual(result['usage']['total_tokens'],24)
            self.assertNotIn(PAPER_EXPRESSION,json.dumps(prompts))
            self.assertEqual(json.loads(prompts[0][-1]['content'])['current_program'],BEST_FIT_EXPRESSION)
            selection=json.loads((Path(tmp)/result['run_id']/'selection.json').read_text())
            self.assertEqual(selection['selected_id'],result['selected']['id'])
            self.assertFalse(selection['test_evaluation_started'])
            self.assertTrue(all(a['valid'] for row in result['comparisons'] for a in row['audits']))
            self.assertTrue((Path(tmp)/result['run_id']/'prompt_001.json').exists())
            self.assertTrue((Path(tmp)/result['run_id']/'candidate_001.py').exists())
            for messages in prompts:
                data=json.loads(messages[-1]['content'])
                self.assertNotIn('validation',data)
                self.assertNotIn('test',data)
                self.assertEqual(data['current_train_metrics']['trace_hashes'],result['dataset_hashes']['train'])
            self.assertTrue(set(result['dataset_hashes']['train']).isdisjoint(result['dataset_hashes']['test']))
            self.assertEqual(len(result['comparisons']),5)

    def test_no_evolution_reuses_same_parent(self):
        prompts=[]
        def fake(messages):
            prompts.append(json.loads(messages[-1]['content']))
            return {'text':'{"expression":"-(a+b)","rationale":"test"}'}
        with tempfile.TemporaryDirectory() as tmp,patch.object(engine,'STORE',Path(tmp)):
            engine.train({'provider':'api','mode':'no_evolution','count':60,'machines':4,'horizon':30,'rounds':2},api_proposer=fake)
        self.assertEqual(prompts[0],prompts[1])
        self.assertNotIn('previous_programs',prompts[0])

    def test_malicious_candidate_is_rejected_without_execution(self):
        def fake(messages):
            return {'text':json.dumps({'expression':"__import__('os').getcwd()"})}
        with tempfile.TemporaryDirectory() as tmp,patch.object(engine,'STORE',Path(tmp)):
            result=engine.train({'provider':'api','count':60,'machines':4,'horizon':30,'rounds':1},api_proposer=fake)
        self.assertFalse(result['history'][1]['valid'])
        self.assertEqual(result['selected']['id'],0)

    def test_missing_configuration_never_falls_back_to_offline(self):
        with patch.object(providers,'settings',return_value={'configured':False}):
            with self.assertRaises(ValueError):engine.train({'provider':'api'})

    def test_offline_mutation_represents_best_fit_parent(self):
        # With zero mutation noise the coefficients must represent the same
        # function as the initial policy, rather than secretly seeding the paper.
        class ZeroNoise:
            def integers(self,*args):return 1
            def choice(self,*args,**kwargs):return np.array([0])
            def normal(self,*args):return np.zeros(args[-1])
        expression,coeff,_=engine.offline_proposal({'coefficients':engine.INITIAL_COEFFICIENTS},ZeroNoise())
        free=np.array([[1.,.5],[.7,.8]])
        np.testing.assert_allclose(Priority(expression).scores(.2,.1,free),Priority(BEST_FIT_EXPRESSION).scores(.2,.1,free))
        self.assertEqual(coeff,[0,0,1,0,0,0,0,0])


if __name__=='__main__':unittest.main()
