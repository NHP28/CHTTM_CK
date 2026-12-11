import { JSDOM } from 'jsdom';
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
// Optional read-only fixtures let local QA inspect old results without restoring them.
const fixtureArg=process.argv.indexOf('--fixtures');
const fixtureRoot=fixtureArg>=0?path.resolve(process.argv[fixtureArg+1]):null;
const training=fixtureRoot?JSON.parse(fs.readFileSync(path.join(fixtureRoot,'artifacts/datacenter/latest.json'),'utf8')):null;
const comparison=fixtureRoot?JSON.parse(fs.readFileSync(path.join(fixtureRoot,'results/datacenter/latest.json'),'utf8')):null;
const dom=new JSDOM(fs.readFileSync(path.join(root,'web/lab.html'),'utf8'),{url:'http://127.0.0.1:8765',runScripts:'outside-only',pretendToBeVisual:true});
const w=dom.window;let posts=[];
w.fetch=async(url,options)=>{
 if(url==='/api/lab/state')return{ok:true,json:async()=>({training,comparison,api:{configured:false},public_dataset:training?.dataset_metadata})};
 if(url==='/api/lab/compare'){posts.push(JSON.parse(options.body));return{ok:true,json:async()=>({job_id:'comparison'})};}
 if(url==='/api/job/comparison')return{ok:true,json:async()=>({status:'done',result:comparison})};
 throw new Error('Unexpected request: '+url);
};
w.eval(fs.readFileSync(path.join(root,'web/lab.js'),'utf8'));
await new Promise(r=>setTimeout(r,30));
if(comparison){
assert.equal(w.document.querySelectorAll('#left-rack .server-tile').length,comparison.configuration.machines);
assert.equal(w.document.querySelectorAll('#right-rack .server-tile').length,comparison.configuration.machines);
assert.ok(w.document.querySelector('#comparison-table').textContent.includes(comparison.baseline.name));
assert.equal(w.document.querySelector('#history').children.length,training.history.length);
assert.equal(w.document.querySelector('#artifact').hidden,false);
const slider=w.document.querySelector('#timeline');slider.value='10';slider.dispatchEvent(new w.Event('input'));
if(comparison.trace.source==='google2011')assert.match(w.document.querySelector('#tick').textContent,/ s$/);
else assert.equal(w.document.querySelector('#tick').textContent,'t = 10');
assert.equal(Number(w.document.querySelector('#left-metric-0').textContent),comparison.baseline.snapshots[10].accepted);
w.document.querySelector('#compare').click();
assert.equal(w.document.querySelector('#compare').disabled,true);
await new Promise(r=>setTimeout(r,500));
assert.equal(posts.length,1);
assert.equal(posts[0].max_wait,comparison.configuration.max_wait,'Use the queue deadline shown in the form.');
assert.equal(w.document.querySelector('#compare').disabled,false);
w.document.querySelector('#provider').value='api';w.document.querySelector('#train').click();
assert.match(w.document.querySelector('#status').textContent,/API key/);
assert.equal(posts.length,1);
w.document.querySelector('#history [data-candidate="0"]').click();
assert.match(w.document.querySelector('#code').textContent,/return/);
}else{
 assert.equal(w.document.querySelectorAll('#left-rack .server-tile').length,12);
 assert.equal(w.document.querySelector('#timeline').disabled,true);
 assert.equal(w.document.querySelector('#candidate').value,'paper');
 w.document.querySelector('#provider').value='api';w.document.querySelector('#train').click();
 assert.match(w.document.querySelector('#status').textContent,/API key/);
 assert.equal(posts.length,0);
}
dom.window.close();
console.log('Data Center DOM checks passed: racks, real metrics, timeline, code/history, async run, API configuration guard.');
