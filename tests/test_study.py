import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from datacenter import engine,study


class StudyTests(unittest.TestCase):
    def test_completed_study_resumes_without_repeating_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with patch.object(engine,'STORE',root/'artifacts'),patch.object(engine,'RESULTS',root/'results'):
                cfg={'dataset':'synthetic','provider':'offline','count':60,'machines':4,'horizon':30,'rounds':1}
                result=study.benchmark(cfg,progress=lambda _:None)
                self.assertEqual(len(result['runs']),6)
                self.assertTrue(all(r['evidence_kind']=='offline' and r['api_calls']==0 for r in result['runs']))
                first=json.loads((engine.STORE/result['runs'][0]['run_id']/'summary.json').read_text())
                self.assertEqual(first['history'][0]['origin'],'best_fit')
                self.assertTrue((engine.RESULTS/'benchmark_offline.json').exists())
                with patch.object(engine,'train',side_effect=AssertionError('Completed candidates must not be requested again')):
                    resumed=study.benchmark(cfg,progress=lambda _:None)
                self.assertEqual(resumed['study_id'],result['study_id'])
                latest=json.loads((engine.STORE/'latest.json').read_text())
                self.assertEqual(latest['configuration']['seed'],42)
                self.assertEqual(latest['mode'],'evolution')
                corrupted=copy.deepcopy(result['runs'])
                corrupted[1]['comparisons'][-1]['trace_hashes']=['different-workload']
                with self.assertRaisesRegex(ValueError,'Paired test workloads differ'):study.aggregate(corrupted)


if __name__=='__main__':unittest.main()
