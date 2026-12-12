'use strict';
const el=id=>document.getElementById(id);
const escape=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(x,d=1)=>Number(x).toLocaleString('vi-VN',{maximumFractionDigits:d,minimumFractionDigits:d});
const pct=x=>`${fmt(100*x)}%`;
let training=null,comparison=null,api=null,publicDatasets={},busy=false,frame=0,playing=false,lastTime=0,animation=null;
const datasetName=id=>({'google2011':'Google 2011 · 50k','google2011_extended':'Google 2011 · 300k','alibaba2018':'Alibaba 2018','synthetic':'Tổng hợp'}[id]||id);

async function request(url,options){
 const response=await fetch(url,options);const data=await response.json();
 if(!response.ok)throw new Error(data.error||`HTTP ${response.status}`);
 return data;
}

function cfg(){
 const config={dataset:el('dataset').value,scenario:el('scenario').value,count:Number(el('count').value),machines:Number(el('machines').value),max_wait:Number(el('max-wait').value),
 seed:Number(el('seed').value),rounds:Number(el('rounds').value),provider:el('provider').value,
 mode:el('mode').value,initial_policy:el('initial-policy').value,horizon:90,baseline:el('baseline').value,candidate:el('candidate').value};
 if(!Number.isInteger(config.seed)||config.seed<0||config.seed>1000000)throw new Error('Seed phải là số nguyên từ 0 đến 1000000.');
 if(config.dataset!=='synthetic'){
  for(const split of ['train','validation','test'])config[split+'_windows']=Number(el(split+'-windows').value);
  config.arrival_speedup=Number(el('arrival-speedup').value);
 }
 return config;
}

function setBusy(value){
 busy=value;el('train').disabled=value;el('compare').disabled=value;
 document.querySelectorAll('.config input,.config select,.training-controls input,.training-controls select').forEach(c=>c.disabled=value);
 datasetControls();
}

function datasetControls(){
 const dataset=el('dataset').value,real=dataset!=='synthetic',info=publicDatasets[dataset];
 el('scenario').disabled=busy||real;
 el('max-wait').max=real?'86400':'30';
 el('arrival-speedup').disabled=busy||!real;
 for(const split of ['train','validation','test'])el(split+'-windows').disabled=busy||!real;
 for(const id of Object.keys(publicDatasets))el('dataset').querySelector(`[value="${id}"]`).disabled=!publicDatasets[id].available;
 if(real&&info?.available){
  const files=info.files;
  el('dataset-info').textContent=`${datasetName(dataset)} · ${files.train.tasks+files.validation.tasks+files.test.tasks} task sau lọc · ${files.train.tasks} train / ${files.validation.tasks} validation / ${files.test.tasks} test · Hạn chờ tính bằng giây. Số task mỗi cửa sổ có thể lệch để giữ cùng job. Mỗi lượt chỉ dùng số cửa sổ đã chọn. Tăng tốc > 1 nén khoảng đến, giữ nguyên thời lượng và CPU/RAM. ${dataset==='alibaba2018'?'Alibaba: chỉ job độc lập, một instance/task; thời điểm bắt đầu chạy được dùng làm mốc đến. Chờ mô phỏng không phải chờ lịch sử.':'Arrival là thời điểm SUBMIT.'}`;
 }else el('dataset-info').textContent='Workload tổng hợp phục vụ kiểm thử; không phải trace công khai. Hạn chờ tính bằng tick.';
}

function setWindowControls(configuration={}){
 const defaults=publicDatasets[el('dataset').value]?.default_windows||{train:4,validation:2,test:5};
 for(const split of ['train','validation','test'])el(split+'-windows').value=configuration[split+'_windows']??defaults[split];
 el('arrival-speedup').value=configuration.arrival_speedup??1;
}

function codeFor(expression){
 return `def priority(cpu, ram, free_cpu, free_ram):\n    u = cpu / free_cpu\n    v = ram / free_ram\n    a = free_cpu - cpu\n    b = free_ram - ram\n    return ${expression}`;
}

function showCandidate(candidate){
 el('code').textContent=candidate.expression?codeFor(candidate.expression):'Ứng viên không có biểu thức hợp lệ.';
 el('rationale').textContent=candidate.rationale||candidate.error||'';
 el('code-title').textContent=`Chương trình #${candidate.id}${training?.selected?.id===candidate.id?' · được chọn':''}`;
}

function showHistory(items,selectedId=null){
 el('history').innerHTML=items.map(item=>{
  const score=item.train?.score??item.score;
  return `<div class="history-item ${item.id===selectedId?'selected':''}" tabindex="0" role="button" data-candidate="${item.id}"><div class="history-top"><span>#${String(item.id).padStart(2,'0')} ${item.id===selectedId?'· Được chọn':''}</span><span class="${item.valid?'success':'failure'}">${item.valid?fmt(score,5):'Bị loại'}</span></div><div class="history-bottom">${item.parent==null?'Chương trình ban đầu':`Từ chương trình #${item.parent}`} · ${escape(item.error||item.rationale||'')}</div></div>`;
 }).join('')||'Chưa có chương trình.';
 el('history').querySelectorAll('[data-candidate]').forEach(node=>{
  const select=()=>{const candidate=items.find(i=>i.id===Number(node.dataset.candidate));if(candidate)showCandidate(candidate);};
  node.addEventListener('click',select);node.addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();select();}});
 });
}

function trainingView(){
 if(!training)return;
 showHistory(training.history,training.selected.id);showCandidate(training.selected);
 el('artifact').hidden=false;el('artifact').href=`/api/lab/artifact/${training.run_id}`;
 el('initial-policy').value=training.initial_policy||'best_fit';
 el('progress').textContent=`${training.initial_policy==='paper'?'Cải tiến từ heuristic bài báo':'Xuất phát từ Best Fit · Heuristic bài báo chỉ làm đối chứng'} · Đã lưu ${training.valid_candidates}/${training.history.length} chương trình hợp lệ · ${training.llm_used?'Lượt tìm kiếm có gọi LLM API':'Tiến hóa offline, không gọi LLM'} · ${fmt(training.seconds,2)} giây`;
 const rows=training.comparisons.map(row=>`<tr><td>${escape(row.name)}</td><td>${pct(row.accepted_rate)}</td><td>${fmt(row.mean_wait,2)}</td><td>${fmt(row.score,5)}</td></tr>`).join('');
 const shifted=training.distribution_shift.map(row=>`<tr><td>${escape(row.name)}</td><td>${pct(row.accepted_rate)}</td><td>${fmt(row.mean_wait,2)}</td></tr>`).join('');
 el('test-results').innerHTML=`<p>Chương trình #${training.selected.id} được chọn bằng validation. Dữ liệu: <strong>${escape(datasetName(training.configuration.dataset))}</strong>. Nguồn đề xuất: <strong>${training.llm_used?'LLM qua API':'ngữ pháp offline'}</strong>. ${training.selected.id===0?'Quy trình giữ chương trình ban đầu; chưa có ứng viên mới được chọn thay thế.':''}</p><h3>${training.dataset_hashes.test.length} cửa sổ test tách khỏi train/validation</h3><table><thead><tr><th>Phương pháp</th><th>Tiếp nhận</th><th>Chờ trung bình</th><th>Điểm</th></tr></thead><tbody>${rows}</tbody></table><h3>${training.configuration.dataset!=='synthetic'?'Các cửa sổ test bổ sung':`Chuyển phân phối: ${escape(training.ood_scenario)}`}</h3><table><thead><tr><th>Phương pháp</th><th>Tiếp nhận</th><th>Chờ trung bình</th></tr></thead><tbody>${shifted}</tbody></table><p class="footnote">Mỗi giá trị là trung bình không trọng số giữa các cửa sổ. Thực nghiệm thăm dò: tập test công khai đã được xem khi phát triển; cần tập cuối chưa xem nếu muốn kết luận xác nhận. Các seed tìm kiếm dùng chung dữ liệu test. Kiểm tra độc lập: ${training.comparisons.every(row=>row.audits?.every(a=>a.valid))&&training.comparisons.every(row=>row.audits)?'đã dựng lại lịch cho mọi đối chứng và chương trình được chọn':'xem log để xác nhận'}.</p>`;
 el('provenance').textContent=`Run: ${training.run_id} · ${training.created_at_utc} · SHA256: ${training.source_sha256}`;
}

function buildRacks(count){
 for(const side of ['left','right']){
  el(`${side}-rack`).innerHTML=Array.from({length:count},(_,i)=>`<div class="server-tile" id="${side}-machine-${i}"><div class="server-label"><span>SRV ${String(i+1).padStart(2,'0')}</span><i class="server-light"></i></div><div class="resource-bar cpu"><span></span></div><div class="resource-bar ram"><span></span></div></div>`).join('');
  el(`${side}-stats`).innerHTML=['Tiếp nhận','Đang chạy','Hoàn thành','Từ chối'].map((label,i)=>`<div class="cluster-stat"><small>${label}</small><b id="${side}-metric-${i}">0</b></div>`).join('');
 }
}

function paint(){
 if(!comparison)return;
 for(const [side,key]of [['left','baseline'],['right','candidate']]){
  const snapshot=comparison[key].snapshots[frame];if(!snapshot)continue;
  [snapshot.accepted,snapshot.running,snapshot.completed,snapshot.rejected].forEach((value,i)=>el(`${side}-metric-${i}`).textContent=value);
  snapshot.cpu.forEach((cpu,i)=>{
   const tile=el(`${side}-machine-${i}`);tile.classList.toggle('busy',cpu>0||snapshot.ram[i]>0);
   tile.querySelector('.cpu span').style.width=`${Math.min(100,cpu*100)}%`;
   tile.querySelector('.ram span').style.width=`${Math.min(100,snapshot.ram[i]*100)}%`;
   tile.title=`Máy ${i+1}: CPU ${pct(cpu)}, RAM ${pct(snapshot.ram[i])}`;
  });
  el(`${side}-queue`).innerHTML=snapshot.waiting?`${snapshot.queued_ids.map(id=>`<span class="job-chip">J${id}</span>`).join('')}<span class="job-chip">${snapshot.waiting} chờ</span>`:'<span class="empty-queue">Không có công việc chờ</span>';
  el(`${side}-load`).textContent=`${snapshot.arrived} / ${comparison.trace.count} đã đến`;
 }
 const moment=comparison.baseline.snapshots[frame].tick;
 el('timeline').value=frame;el('tick').textContent=`t = ${Number.isInteger(moment)?moment:fmt(moment,1)}${comparison.trace.time_unit==='seconds'?' s':''}`;
}

function stop(){playing=false;if(animation!=null)cancelAnimationFrame(animation);animation=null;el('play').textContent='Phát hoạt ảnh';}
function animate(time){
 if(!playing)return;
 const interval=320/Number(el('speed').value);
 if(time-lastTime>=interval){frame++;lastTime=time;if(frame>=comparison.baseline.snapshots.length){frame=comparison.baseline.snapshots.length-1;paint();stop();return;}paint();}
 animation=requestAnimationFrame(animate);
}

function chart(){
 const ticks=comparison.baseline.snapshots.length-1,max=Math.max(1,comparison.trace.count);
 const poly=key=>comparison[key].snapshots.map((s,i)=>`${45+910*i/ticks},${165-135*s.completed/max}`).join(' ');
 el('chart').innerHTML=`<svg viewBox="0 0 1000 205" role="img" aria-label="Số công việc hoàn thành theo thời gian"><path d="M45 15V165H960" stroke="#344862" fill="none"/><path d="M45 97H960M45 30H960" stroke="#22314a" fill="none" stroke-dasharray="4 5"/><polyline points="${poly('baseline')}" fill="none" stroke="#42dbdb" stroke-width="2.5"/><polyline points="${poly('candidate')}" fill="none" stroke="#b395ff" stroke-width="2.5"/><text x="47" y="196" fill="#819ab9" font-size="11">Thời gian mô phỏng</text><text x="6" y="34" fill="#819ab9" font-size="10">${max}</text><text x="23" y="167" fill="#819ab9" font-size="10">0</text><text x="600" y="196" fill="#42dbdb" font-size="11">Đối chứng</text><text x="770" y="196" fill="#b395ff" font-size="11">Ứng viên</text></svg>`;
}

function comparisonView(){
 if(!comparison)return;
 stop();frame=0;buildRacks(comparison.configuration.machines);
 for(const id of ['count','machines','seed'])el(id).value=comparison.configuration[id];
 el('dataset').value=comparison.configuration.dataset||'synthetic';
 setWindowControls(comparison.configuration);
 if(el('dataset').value==='synthetic')el('scenario').value=comparison.configuration.scenario;
 el('max-wait').value=comparison.configuration.max_wait;datasetControls();
 if(comparison.baseline_id)el('baseline').value=comparison.baseline_id;
 el('left-name').textContent=comparison.baseline.name;el('right-name').textContent=comparison.candidate.name;
 el('provider-label').textContent=comparison.candidate.llm_used?'RUN CÓ LLM':'KHÔNG GỌI LLM';
 const left=comparison.baseline.metrics,right=comparison.candidate.metrics;
 const delta=right.accepted-left.accepted;
 el('verdict').innerHTML=`Ứng viên ${delta>0?`tiếp nhận thêm <strong>${delta}</strong>`:delta<0?`tiếp nhận ít hơn <strong>${-delta}</strong>`:'tiếp nhận cùng số'} công việc so với ${escape(comparison.baseline.name)}. Chờ trung bình: ${fmt(left.mean_wait,2)} và ${fmt(right.mean_wait,2)} ${comparison.trace.time_unit==='seconds'?'giây':'tick'}. ${comparison.test_seed_was_used_during_search?'Trace này trùng một lô train/validation/test chính của lần tìm kiếm.':'Trace so sánh không trùng các lô train/validation/test chính; có thể thuộc các lô test bổ sung đã đánh giá.'}`;
 if(comparison.candidate.transferred_from_other_dataset)el('verdict').textContent+=` Chương trình được tìm trên ${datasetName(comparison.candidate.training_dataset)}; đây là thử chuyển sang dữ liệu khác, chưa phải tìm kiếm lại trên bộ đang chọn.`;
 const row=(value,name)=>`<tr><td>${escape(name)}</td><td>${value.accepted} / ${value.jobs}</td><td>${pct(value.accepted_rate)}</td><td>${fmt(value.mean_wait,2)}</td><td>${fmt(value.p95_wait,1)}</td><td>${pct(value.mean_cpu)}</td><td>${pct(value.mean_ram)}</td><td class="success">Đạt</td></tr>`;
 el('comparison-table').innerHTML=`<table><thead><tr><th>Phương pháp</th><th>Tiếp nhận</th><th>Tỷ lệ</th><th>Chờ TB</th><th>Chờ P95</th><th>CPU TB</th><th>RAM TB</th><th>Kiểm tra</th></tr></thead><tbody>${row(left,comparison.baseline.name)}${row(right,comparison.candidate.name)}</tbody></table>`;
 el('timeline').max=comparison.baseline.snapshots.length-1;el('timeline').disabled=false;
 el('play').disabled=false;el('reset').disabled=false;el('download').disabled=false;
 el('result-label').textContent=comparison.trace.synthetic===false?`${datasetName(comparison.trace.source)} · ${comparison.trace.split} / cửa sổ ${comparison.trace.window} · ${comparison.trace.count} task`:`${comparison.trace.scenario} · seed ${comparison.trace.seed} · ${comparison.trace.count} công việc`;
 chart();paint();
}

async function action(kind){
 if(busy)return;
 try{
  const config=cfg();
  if(kind==='train'){
   config.seed=Number(el('train-seed').value);
   if(!Number.isInteger(config.seed)||config.seed<0||config.seed>1000000)throw new Error('Seed tìm kiếm không hợp lệ.');
   if(config.provider==='api'&&!api?.configured)throw new Error('Điền model và API key trong file .env.local, rồi khởi động lại server. Không nhập key vào giao diện.');
  }
  stop();setBusy(true);el('status').textContent=kind==='train'?'Đang tìm chương trình…':'Đang tính hai cụm máy chủ…';
  const {job_id}=await request(`/api/lab/${kind}`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(config)});
  let job;
  do{
   await new Promise(resolve=>setTimeout(resolve,400));job=await request(`/api/job/${job_id}`);
   if(job.progress){
    el('progress').textContent=`${job.progress.stage} · ${job.progress.round}/${job.progress.total}`;
    if(job.progress.history)showHistory(job.progress.history);
   }
  }while(job.status==='queued'||job.status==='running');
  if(job.status==='error')throw new Error(job.error);
  if(kind==='train'){training=job.result;trainingView();el('candidate').value='selected';el('status').textContent='Đã chọn chương trình. Bấm Chạy so sánh để thử trên luồng công việc mới.';}
  else{comparison=job.result;comparisonView();el('status').textContent='Đã tính xong và lưu log. Bấm Phát hoạt ảnh để xem từng bước.';}
 }catch(error){el('status').textContent=`Lỗi: ${error.message}`;}
 finally{setBusy(false);}
}

el('compare').addEventListener('click',()=>action('compare'));
el('dataset').addEventListener('change',()=>{el('max-wait').value=el('dataset').value!=='synthetic'?300:12;setWindowControls();datasetControls();});
el('train').addEventListener('click',()=>action('train'));
el('play').addEventListener('click',()=>{
 if(playing){stop();return;}if(!comparison)return;
 if(frame>=comparison.baseline.snapshots.length-1)frame=0;
 playing=true;lastTime=0;el('play').textContent='Tạm dừng';animation=requestAnimationFrame(animate);
});
el('reset').addEventListener('click',()=>{stop();frame=0;paint();});
el('timeline').addEventListener('input',()=>{stop();frame=Number(el('timeline').value);paint();});
el('download').addEventListener('click',()=>{
 const url=URL.createObjectURL(new Blob([JSON.stringify(comparison,null,2)],{type:'application/json'}));
 const a=document.createElement('a');a.href=url;a.download=comparison.trace.synthetic===false?`datacenter-${comparison.trace.source}-${comparison.trace.split}-${comparison.trace.window}.json`:`datacenter-seed-${comparison.trace.seed}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});

buildRacks(12);
request('/api/lab/state').then(state=>{
 training=state.training;comparison=state.comparison;api=state.api;publicDatasets=state.public_datasets||{google2011:state.public_dataset};
 el('dataset').value=publicDatasets.google2011?.available?'google2011':'synthetic';
 el('max-wait').value=el('dataset').value!=='synthetic'?300:12;setWindowControls();datasetControls();
 el('api-state').textContent=api.configured?`API đã cấu hình · ${api.model}`:'API chưa cấu hình · offline sẵn sàng';
 if(training)trainingView();else el('candidate').value='paper';
 if(comparison){comparisonView();el('status').textContent='Đang xem kết quả đã lưu. Bấm Chạy so sánh để tính lượt mới.';}
 else el('status').textContent='Tìm chương trình hoặc chọn heuristic bài báo để bắt đầu.';
}).catch(error=>{el('status').textContent=`Chưa kết nối được server: ${error.message}`;});
