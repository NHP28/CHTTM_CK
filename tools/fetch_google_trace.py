"""Fetch a bounded subset from Google's public 2011 trace bucket.

No credentials or full-dataset download. Preserve source URLs and SHA256.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import urllib.request
import shutil

ROOT=Path(__file__).resolve().parents[1]
BASE='https://storage.googleapis.com/clusterdata-2011-2/'


def fetch(parts=6,max_mb=64,dataset='google2011'):
    if dataset not in {'google2011','google2011_extended'}:raise ValueError('Unknown Google dataset version')
    if not 1<=parts<=60 or not 1<=max_mb<=512:
        raise ValueError('Use 1-60 task shards and a 1-512 MiB download budget')
    raw=ROOT/'datasets'/'raw'/dataset
    manifest_path=ROOT/'datasets'/'manifests'/f'{dataset}_download.json'
    manifest_path.parent.mkdir(parents=True,exist_ok=True)
    prior=json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
    known={entry['object']:entry for entry in prior.get('files',[])}
    legacy_path=ROOT/'datasets/manifests/google2011_download.json'
    legacy=json.loads(legacy_path.read_text(encoding='utf-8')) if dataset!='google2011' and legacy_path.exists() else {}
    reusable={entry['object']:entry for entry in legacy.get('files',[])}
    objects=['schema.csv','machine_events/part-00000-of-00001.csv.gz']+[
        f'task_events/part-{index:05d}-of-00500.csv.gz' for index in range(parts)]
    manifest={'dataset':'Google Cluster Data 2011 version 2.1','dataset_id':dataset,'source':BASE,
        'documentation':'https://github.com/google/cluster-data/blob/master/ClusterData2011_2.md',
        'license':'CC-BY; attribution to Google, John Wilkes and Charles Reiss',
        'retrieved_at_utc':datetime.now(timezone.utc).isoformat(),'task_shards_requested':parts,
        'budget_bytes':max_mb*1024*1024,'files':[]}
    total=0
    for name in objects:
        destination=raw/name
        previous=known.get(name)
        if previous is None and name in reusable:
            entry=reusable[name];cached=ROOT/entry['local_path']
            if cached.exists() and hashlib.sha256(cached.read_bytes()).hexdigest()==entry['sha256']:
                destination.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(cached,destination)
                previous={**entry,'local_path':destination.relative_to(ROOT).as_posix()}
        if previous and destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest()==previous['sha256']:
            total+=destination.stat().st_size
            if total>manifest['budget_bytes']:raise ValueError('Selected local shards exceed budget')
            manifest['files'].append(previous)
            print(f'Cached {name}',flush=True);continue
        url=BASE+name
        with urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=30) as response:
            size=int(response.headers.get('Content-Length',0))
        if size<=0 or total+size>manifest['budget_bytes']:
            raise ValueError('Download would exceed the explicit budget')
        destination.parent.mkdir(parents=True,exist_ok=True)
        partial=destination.with_suffix(destination.suffix+'.partial')
        digest=hashlib.sha256();written=0
        with urllib.request.urlopen(url,timeout=60) as response,partial.open('wb') as output:
            etag=response.headers.get('ETag');modified=response.headers.get('Last-Modified')
            while chunk:=response.read(1024*1024):
                written+=len(chunk)
                if total+written>manifest['budget_bytes']:raise ValueError('Streaming download exceeds budget')
                output.write(chunk);digest.update(chunk)
        if written!=size:raise ValueError('Download length mismatch')
        partial.replace(destination);total+=written
        manifest['files'].append({'object':name,'url':url,'bytes':written,'sha256':digest.hexdigest(),
            'etag':etag,'last_modified':modified,'local_path':str(destination.relative_to(ROOT)).replace('\\','/')})
        manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'Downloaded {name}: {written:,} bytes',flush=True)
    manifest['downloaded_bytes']=total
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Saved manifest, {total:,} bytes total.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--parts',type=int,default=6)
    parser.add_argument('--max-mb',type=int,default=64)
    parser.add_argument('--dataset',choices=['google2011','google2011_extended'],default='google2011')
    args=parser.parse_args();fetch(args.parts,args.max_mb,args.dataset)
