import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import server


class CleanProjectHTTPTests(unittest.TestCase):
    def test_empty_state_and_comparison_without_legacy_imports(self):
        class QuietHandler(server.Handler):
            def log_message(self,*args): pass
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with patch.object(server.engine,'STORE',root/'artifacts'),patch.object(server.engine,'RESULTS',root/'results'):
                http=server.ThreadingHTTPServer(('127.0.0.1',0),QuietHandler)
                worker=threading.Thread(target=http.serve_forever,daemon=True);worker.start()
                base=f'http://127.0.0.1:{http.server_port}'
                try:
                    state=json.load(urllib.request.urlopen(base+'/api/lab/state'))
                    self.assertIsNone(state['training']);self.assertIsNone(state['comparison'])
                    self.assertEqual(set(state['public_datasets']),{'google2011','google2011_extended','alibaba2018'})
                    for url in ['/','/index.html','/lab.js','/lab.css','/lab-readable.css']:
                        self.assertEqual(urllib.request.urlopen(base+url).status,200)
                    payload={'candidate':'paper','seed':42,'count':60,'machines':4,'horizon':30}
                    request=urllib.request.Request(base+'/api/lab/compare',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
                    job_id=json.load(urllib.request.urlopen(request))['job_id']
                    deadline=time.monotonic()+10
                    while time.monotonic()<deadline:
                        job=json.load(urllib.request.urlopen(base+'/api/job/'+job_id))
                        if job['status'] in {'done','error'}:break
                        time.sleep(.02)
                    self.assertEqual(job['status'],'done',job)
                    self.assertTrue(job['result']['baseline']['audit']['valid'])
                    self.assertTrue(job['result']['candidate']['audit']['valid'])
                    self.assertTrue((root/'results'/'latest.json').exists())
                    with self.assertRaises(urllib.error.HTTPError) as caught:
                        urllib.request.urlopen(base+'/api/latest')
                    self.assertEqual(caught.exception.code,404);caught.exception.close()
                finally:
                    http.shutdown();http.server_close();worker.join()


if __name__=='__main__':unittest.main()
