import io
import json
import time
import urllib.error
import urllib.request
import zipfile

BASE='http://127.0.0.1:8765'

def post(endpoint,payload):
    request=urllib.request.Request(BASE+endpoint,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    return json.load(urllib.request.urlopen(request))

def wait(job_id):
    deadline=time.monotonic()+90
    while time.monotonic()<deadline:
        result=json.load(urllib.request.urlopen(BASE+'/api/job/'+job_id))
        if result['status'] in {'done','error'}:
            assert result['status']=='done',result
            return result['result']
        time.sleep(.1)
    raise AssertionError('HTTP job timed out')

assert b'AI Data Center' in urllib.request.urlopen(BASE+'/').read()
for asset in ['lab.css','lab.js','index.html']:
    assert urllib.request.urlopen(BASE+'/'+asset).status==200
state=json.load(urllib.request.urlopen(BASE+'/api/lab/state'))
assert 'key' not in state['api']
training=wait(post('/api/lab/train',{'provider':'offline','seed':42,'count':600,'rounds':12})['job_id'])
assert not training['llm_used']
comparison=wait(post('/api/lab/compare',{'provider':'offline','seed':90042,'count':600})['job_id'])
assert comparison['baseline']['audit']['valid'] and comparison['candidate']['audit']['valid']
assert not comparison['test_seed_was_used_during_search']
archive=urllib.request.urlopen(BASE+'/api/lab/artifact/'+training['run_id']).read()
with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
    assert 'dataset.json' in bundle.namelist()
    assert 'candidate_000.py' in bundle.namelist()
    assert 'summary.json' in bundle.namelist()
    assert not any('.env' in n for n in bundle.namelist())
try:
    post('/api/lab/train',{'provider':'bad'})
    raise AssertionError('Invalid provider accepted')
except urllib.error.HTTPError as error:assert error.code==400
print('Data Center HTTP checks passed: actual offline training, comparison, independent audit, ZIP bundle, invalid input, no API key disclosure.')
