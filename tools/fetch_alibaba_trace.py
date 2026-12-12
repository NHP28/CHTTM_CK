"""Download only task requests and hardware metadata from Alibaba 2018.

The original archives remain compressed; no archive paths are extracted.
Checksums are published in the upstream trace_2018.md.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
BASE='https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces/'
FILES={
    'machine_meta.tar.gz':'b5b1b786b22cd413a3674b8f2ebfb2f02fac991c95df537f363ef2797c8f6d55',
    'batch_task.tar.gz':'7c4b32361bd1ec2083647a8f52a6854a03bc125ca5c202652316c499fbf978c6',
}


def sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        while chunk:=stream.read(1024*1024):digest.update(chunk)
    return digest.hexdigest()


def fetch(max_mb=160):
    if not 128<=max_mb<=512:raise ValueError('Use a download budget between 128 and 512 MiB')
    raw=ROOT/'datasets/raw/alibaba2018';raw.mkdir(parents=True,exist_ok=True)
    manifest_path=ROOT/'datasets/manifests/alibaba2018_download.json'
    manifest={'dataset':'Alibaba Cluster Trace 2018','dataset_id':'alibaba2018','source':BASE,
        'documentation':'https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2018/trace_2018.md',
        'schema':'https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2018/schema.txt',
        'retrieved_at_utc':datetime.now(timezone.utc).isoformat(),'budget_bytes':max_mb*1024*1024,'files':[]}
    total=0
    for name,expected in FILES.items():
        destination=raw/name;url=BASE+name
        cached=destination.exists() and sha256(destination)==expected
        if cached:
            size=destination.stat().st_size;etag=modified=None
            if total+size>manifest['budget_bytes']:raise ValueError('Cached archives exceed budget')
            print('Cached '+name,flush=True)
        else:
            with urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=30) as response:
                size=int(response.headers.get('Content-Length',0))
                etag=response.headers.get('ETag');modified=response.headers.get('Last-Modified')
            if size<=0 or total+size>manifest['budget_bytes']:raise ValueError('Download exceeds explicit budget')
            partial=destination.with_suffix(destination.suffix+'.partial')
            digest=hashlib.sha256();written=0
            with urllib.request.urlopen(url,timeout=60) as response,partial.open('wb') as stream:
                while chunk:=response.read(1024*1024):
                    written+=len(chunk)
                    if total+written>manifest['budget_bytes']:raise ValueError('Streaming download exceeds budget')
                    digest.update(chunk);stream.write(chunk)
                    if written%(16*1024*1024)==0:print(f'{name}: {written//1048576} MiB',flush=True)
            if written!=size or digest.hexdigest()!=expected:raise ValueError('Upstream archive checksum/size mismatch: '+name)
            partial.replace(destination)
            print(f'Verified {name}: {size:,} bytes',flush=True)
        total+=size
        manifest['files'].append({'object':name,'url':url,'bytes':size,'sha256':expected,'etag':etag,
            'last_modified':modified,'local_path':destination.relative_to(ROOT).as_posix()})
        manifest['downloaded_bytes']=total
        manifest_path.parent.mkdir(parents=True,exist_ok=True)
        manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Saved Alibaba manifest; {total:,} bytes.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-mb',type=int,default=160)
    fetch(parser.parse_args().max_mb)
