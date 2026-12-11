import argparse
import json
import time
import urllib.request

parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8766)
base=f'http://127.0.0.1:{parser.parse_args().port}'
state=json.load(urllib.request.urlopen(base+'/api/lab/state'))
assert state['public_dataset']['available']
assert sum(item['tasks'] for item in state['public_dataset']['files'].values())==50000
payload={'dataset':'google2011','candidate':'paper','count':600,'seed':90042,'machines':12,'max_wait':300}
request=urllib.request.Request(base+'/api/lab/compare',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
job_id=json.load(urllib.request.urlopen(request))['job_id']
deadline=time.monotonic()+60
while time.monotonic()<deadline:
    result=json.load(urllib.request.urlopen(base+'/api/job/'+job_id))
    if result['status'] in {'done','error'}:break
    time.sleep(.1)
assert result['status']=='done',result
run=result['result']
assert run['trace']['synthetic'] is False and run['trace']['source']=='google2011'
assert run['baseline']['audit']['valid'] and run['candidate']['audit']['valid']
assert len(run['baseline']['snapshots'])==240
assert run['trace']['machine_capacity']==[.5,.4995]
assert all('source_job_id' in job for job in run['trace']['jobs'])
print('Public-trace HTTP replay passed:',run['trace']['count'],'tasks, source hash',run['trace']['dataset_sha256'])
