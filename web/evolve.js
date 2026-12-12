'use strict';
// Replay of saved AlphaEvolve circle-packing runs. All data comes from /api/evolve/*.
const $ = (id) => document.getElementById(id);
const SVG = 'http://www.w3.org/2000/svg';
const MODE = { full: 'Đầy đủ', no_evolution: 'Không tiến hóa', no_context: 'Không ngữ cảnh' };
const state = { runs: [], run: null, index: 0, program: null, tab: 'diff', timer: null, shown: null, override: null, token: 0 };

const num = (value, digits = 6) => (value === null || value === undefined ? '—' : Number(value).toFixed(digits).replace('.', ','));
const el = (name, attrs = {}, text) => {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
};

async function api(path, body) {
  const response = await fetch(path, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : undefined);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

function setStatus(text) { $('status').textContent = text; }

async function loadRuns(select) {
  const { runs } = await api('/api/evolve/runs');
  state.runs = runs.filter((run) => run.samples > 0).sort((a, b) => b.best - a.best);
  const menu = $('run');
  menu.replaceChildren();
  for (const run of state.runs) {
    const option = document.createElement('option');
    option.value = `${run.study}/${run.run}`;
    option.textContent = `${run.study} · ${MODE[run.mode] || run.mode} · seed ${run.seed} · ${run.samples}/${run.target} mẫu · ${num(run.best, 4)}`;
    menu.append(option);
  }
  if (!state.runs.length) { setStatus('Chưa có lượt chạy nào trong artifacts/alphaevolve. Chạy run_alphaevolve.py study trước.'); return; }
  menu.value = select && state.runs.some((run) => `${run.study}/${run.run}` === select) ? select : menu.options[0].value;
  await openRun(menu.value);
}

async function openRun(value, index) {
  stop();
  const [study, run] = value.split('/');
  setStatus('Đang đọc lượt chạy…');
  state.run = await api(`/api/evolve/run?study=${encodeURIComponent(study)}&run=${encodeURIComponent(run)}`);
  state.override = null;
  const last = state.run.history.length - 1;
  $('timeline').max = last;
  select(index === undefined ? last : Math.min(index, last));
  const cfg = state.run.configuration;
  setStatus(`Model ${state.run.llm.fast_model} · mỗi chương trình được chạy ${num(cfg.time_budget, 0)} giây · ${cfg.islands} đảo · seed ${cfg.seed}`);
}

// The best valid program at or before history position `index`.
function bestUpTo(index) {
  let best = null;
  for (const line of state.run.history.slice(0, index + 1)) if (line.valid && (!best || line.score > best.score)) best = line;
  return best;
}

function tiles() {
  const history = state.run.history;
  const line = history[state.index];
  const best = bestUpTo(state.index);
  const samples = history.slice(1, state.index + 1);
  const valid = samples.filter((item) => item.valid).length;
  const paper = state.run.paper;
  const slsqp = state.run.baselines.filter((row) => row.program === 'slsqp_baseline').sort((a, b) => b.time_budget - a.time_budget)[0];
  const gap = paper ? best.score - paper.alphaevolve : null;
  const items = [
    ['Tốt nhất đến mẫu ' + line.iteration, num(best.score), `tìm thấy ở mẫu ${best.iteration}`],
    ['Bài báo (AlphaEvolve)', paper ? num(paper.alphaevolve, 3) : '—', gap === null ? '' : `chênh ${gap >= 0 ? '+' : '−'}${num(Math.abs(gap), 4)}`],
    ['Chương trình khởi đầu', num(history[0].score, 4), 'lưới hình tròn bằng nhau'],
    ['SLSQP viết tay', slsqp ? num(slsqp.score, 4) : '—', slsqp ? `không dùng LLM, ${num(slsqp.time_budget, 0)} giây` : ''],
    ['Mẫu hợp lệ', `${valid}/${samples.length}`, 'chạy được và qua kiểm chứng'],
  ];
  $('tiles').replaceChildren(...items.map(([label, value, note]) => {
    const tile = document.createElement('div');
    tile.className = 'tile';
    tile.innerHTML = '<small></small><b></b><span></span>';
    tile.children[0].textContent = label; tile.children[1].textContent = value; tile.children[2].textContent = note;
    return tile;
  }));
}

function drawPacking(construction) {
  const svg = $('packing');
  svg.replaceChildren(el('rect', { class: 'square', x: 0, y: 0, width: 1, height: 1 }));
  if (!construction) return;
  construction.centers.forEach(([x, y], i) => {
    const circle = el('circle', { class: 'circle', cx: x, cy: 1 - y, r: construction.radii[i] });
    circle.append(el('title', {}, `Hình tròn ${i + 1}: tâm (${num(x, 4)}; ${num(y, 4)}), bán kính ${num(construction.radii[i], 5)}`));
    svg.append(circle);
  });
}

function packing() {
  const line = state.run.history[state.index];
  let shown; let construction; let caption;
  if (state.override) {
    shown = state.override.id; construction = state.override.construction;
    caption = `Kết quả <b>chạy lại</b> chương trình của mẫu ${shown}: tổng bán kính <b>${num(state.override.score)}</b>.`;
  } else if ($('show-best').checked) {
    const best = bestUpTo(state.index);
    shown = best.id; construction = state.run.records[String(best.id)];
    caption = `Cách xếp tốt nhất tính đến mẫu ${line.iteration}, do chương trình của <b>mẫu ${best.iteration}</b> tạo ra. Tổng bán kính <b>${num(best.score)}</b>.`;
  } else {
    shown = line.id; construction = state.program && state.program.id === line.id ? state.program.construction : null;
    caption = line.valid ? `Cách xếp do chương trình của mẫu ${line.iteration} tạo ra. Tổng bán kính <b>${num(line.score)}</b>.`
      : `Mẫu ${line.iteration} không cho cách xếp hợp lệ, nên không có gì để vẽ.`;
  }
  state.shown = shown;
  drawPacking(construction);
  $('packing-title').textContent = construction ? `${construction.radii.length} hình tròn · mẫu ${shown}` : `Mẫu ${shown}`;
  $('packing-caption').innerHTML = caption;
  $('verify').disabled = !construction || Boolean(state.override);
  $('rerun').disabled = !state.run.history.find((item) => item.id === shown)?.valid;
}

function chart() {
  const svg = $('chart');
  const width = svg.clientWidth || 700; const height = svg.clientHeight || 360;
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  const history = state.run.history;
  const margin = { left: 52, right: 16, top: 22, bottom: 52 };
  const strip = height - margin.bottom + 16; // row for failed / off-scale samples
  const paper = state.run.paper ? state.run.paper.alphaevolve : null;
  const top = Math.max(paper || 0, ...history.map((line) => line.best_so_far)) + 0.008;
  const bottom = $('zoom').checked ? 2.55 : Math.min(2.15, history[0].score - 0.02);
  const last = Math.max(state.run.configuration.iterations, history.length - 1, 1);
  const x = (i) => margin.left + (width - margin.left - margin.right) * i / last;
  const y = (v) => margin.top + (height - margin.top - margin.bottom) * (top - v) / (top - bottom);
  svg.replaceChildren();

  const step = top - bottom > 0.3 ? 0.1 : 0.02;
  for (let tick = Math.ceil(bottom / step) * step; tick < top - 1e-9; tick += step) {
    svg.append(el('line', { class: 'grid', x1: margin.left, x2: width - margin.right, y1: y(tick), y2: y(tick) }));
    svg.append(el('text', { x: margin.left - 8, y: y(tick) + 4, 'text-anchor': 'end' }, num(tick, 2)));
  }
  for (let tick = 0; tick <= last; tick += last > 30 ? 10 : last > 10 ? 5 : 1) {
    svg.append(el('text', { x: x(tick), y: height - 22, 'text-anchor': 'middle' }, String(tick)));
  }
  svg.append(el('line', { class: 'axis', x1: margin.left, x2: width - margin.right, y1: height - margin.bottom, y2: height - margin.bottom }));
  svg.append(el('text', { x: (margin.left + width - margin.right) / 2, y: height - 4, 'text-anchor': 'middle' }, 'Số mẫu LLM đã dùng'));
  svg.append(el('text', { x: margin.left - 8, y: strip + 4, 'text-anchor': 'end' }, 'lỗi'));
  if (paper) {
    svg.append(el('line', { class: 'reference', x1: margin.left, x2: width - margin.right, y1: y(paper), y2: y(paper) }));
    svg.append(el('text', { x: margin.left + 6, y: y(paper) - 5 }, `Bài báo: ${num(paper, 3)}`));
  }

  // Best-so-far as a step line: it only changes at the sample that improved it.
  let path = '';
  history.slice(0, state.index + 1).forEach((line, i) => {
    const value = Math.max(line.best_so_far, bottom);
    path += i === 0 ? `M${x(0)},${y(value)}` : `H${x(i)}V${y(value)}`;
  });
  svg.append(el('path', { class: 'best', d: path }));

  history.forEach((line, i) => {
    const cx = x(i);
    const later = i > state.index ? ' later' : ''; // samples after the one being viewed are dimmed
    if (!line.valid) {
      svg.append(el('path', { class: 'failed' + later, d: `M${cx - 4},${strip - 4}L${cx + 4},${strip + 4}M${cx - 4},${strip + 4}L${cx + 4},${strip - 4}` }));
    } else if (line.score < bottom) {
      svg.append(el('path', { class: 'below' + later, d: `M${cx - 5},${strip - 4}H${cx + 5}L${cx},${strip + 5}Z` }));
    } else {
      svg.append(el('circle', { class: 'sample' + later, cx, cy: y(line.score), r: 4.5 }));
    }
  });

  const chosen = history[state.index];
  const cy = !chosen.valid || chosen.score < bottom ? strip : y(chosen.score);
  svg.append(el('line', { class: 'cursor', x1: x(state.index), x2: x(state.index), y1: margin.top, y2: height - margin.bottom }));
  svg.append(el('circle', { class: 'chosen', cx: x(state.index), cy, r: 8 }));

  // One hit column per sample: hover shows the tooltip, click selects.
  const band = (width - margin.left - margin.right) / last;
  history.forEach((line, i) => {
    const hit = el('rect', { class: 'hit', x: x(i) - band / 2, y: margin.top, width: band, height: height - margin.top - 24 });
    hit.addEventListener('mousemove', (event) => tooltip(event, line));
    hit.addEventListener('mouseleave', () => { $('tooltip').hidden = true; });
    hit.addEventListener('click', () => { stop(); select(i); });
    svg.append(hit);
  });
}

function tooltip(event, line) {
  const box = $('tooltip');
  const outcome = line.valid ? `Tổng bán kính ${num(line.score)}` : `Lỗi: ${line.error.slice(0, 70)}`;
  box.replaceChildren();
  for (const text of [`Mẫu ${line.iteration}${line.parent === null ? ' (khởi đầu)' : ` · sửa từ mẫu ${line.parent}`}`, outcome, `Tốt nhất đến lúc này ${num(line.best_so_far)}`]) {
    const row = document.createElement('div'); row.textContent = text; box.append(row);
  }
  box.hidden = false;
  const frame = $('chart').getBoundingClientRect();
  const left = event.clientX - frame.left + 14;
  box.style.left = `${Math.min(left, frame.width - box.offsetWidth - 4)}px`;
  box.style.top = `${Math.max(4, event.clientY - frame.top - box.offsetHeight - 10)}px`;
}

function renderCode() {
  const pre = $('code');
  pre.replaceChildren();
  const program = state.program;
  if (!program) { pre.textContent = 'Đang đọc…'; return; }
  const text = state.tab === 'diff' ? (program.diff || (program.parent === null ? 'Đây là chương trình khởi đầu, không có chương trình cha.' : 'Không có thay đổi để hiển thị (mẫu bị loại trước khi tạo được chương trình).')) : (program.code || 'Không có mã nguồn cho mẫu này.');
  for (const line of text.split('\n')) {
    const row = document.createElement('span');
    if (state.tab === 'diff') {
      if (line.startsWith('@@')) row.className = 'hunk';
      else if (line.startsWith('+') && !line.startsWith('+++')) row.className = 'add';
      else if (line.startsWith('-') && !line.startsWith('---')) row.className = 'del';
    }
    row.textContent = line + '\n';
    pre.append(row);
  }
}

async function detail() {
  const line = state.run.history[state.index];
  const token = ++state.token;
  $('detail-title').textContent = line.parent === null ? 'Mẫu 0 · chương trình khởi đầu' : `Mẫu ${line.iteration} · sửa từ mẫu ${line.parent}`;
  const kind = { diff: 'sửa từng đoạn (SEARCH/REPLACE)', rewrite: 'viết lại cả khối' }[line.edit] || '';
  $('detail-meta').innerHTML = line.valid
    ? `Hợp lệ. Tổng bán kính <b>${num(line.score)}</b>. Đảo ${line.island}${kind ? `, kiểu sửa: ${kind}` : ''}. Cả vòng (gọi LLM, chạy, chấm) mất ${num(line.seconds, 1)} giây.`
    : `Không hợp lệ, dừng ở bước <b>${line.stage || '—'}</b>. Lý do: ${escapeHtml(line.error)}`;
  try {
    const program = await api(`/api/evolve/program?study=${encodeURIComponent(state.run.study)}&run=${encodeURIComponent(state.run.run)}&id=${line.id}`);
    if (token !== state.token) return;
    state.program = program;
    $('idea').textContent = program.idea || (line.parent === null ? 'Chương trình do nhóm viết: xếp các hình tròn bằng nhau thành lưới 6 × 6 rồi lấy 26 hình.' : 'LLM không viết lời giải thích cho mẫu này.');
    renderCode();
    if (!$('show-best').checked && !state.override) packing();
  } catch (error) {
    if (token === state.token) { state.program = null; $('code').textContent = String(error.message); }
  }
}

function escapeHtml(text) { const node = document.createElement('span'); node.textContent = text; return node.innerHTML; }

function table() {
  const rows = state.run.history.map((line, i) => `<tr data-index="${i}"${i === state.index ? ' class="selected"' : ''}><td class="num">${line.iteration}</td><td class="num">${line.parent ?? '—'}</td><td class="num">${line.island}</td><td>${line.valid ? 'hợp lệ' : 'lỗi'}</td><td class="num">${line.valid ? num(line.score) : '—'}</td><td class="num">${num(line.best_so_far)}</td><td>${escapeHtml(line.valid ? '' : line.error.slice(0, 80))}</td></tr>`);
  $('table').innerHTML = '<thead><tr><th class="num">Mẫu</th><th class="num">Cha</th><th class="num">Đảo</th><th>Kết quả</th><th class="num">Tổng bán kính</th><th class="num">Tốt nhất</th><th>Lý do lỗi</th></tr></thead><tbody>' + rows.join('') + '</tbody>';
}

function select(index) {
  state.index = index;
  state.override = null;
  $('action-result').textContent = '';
  $('action-result').className = 'result';
  $('timeline').value = index;
  $('tick').textContent = `mẫu ${state.run.history[index].iteration}`;
  tiles(); chart(); packing(); table(); detail();
}

function stop() { clearInterval(state.timer); state.timer = null; $('play').textContent = 'Phát'; }

function play() {
  if (state.timer) return stop();
  const last = state.run.history.length - 1;
  if (state.index >= last) select(0);
  $('play').textContent = 'Dừng';
  state.timer = setInterval(() => { if (state.index >= last) stop(); else select(state.index + 1); }, 450);
}

async function action(button, label, work) {
  const result = $('action-result');
  const text = button.textContent;
  button.disabled = true; button.textContent = label; result.className = 'result';
  try { result.innerHTML = await work(); } catch (error) { result.className = 'result error'; result.textContent = error.message; }
  button.textContent = text; button.disabled = false;
}

$('verify').addEventListener('click', () => action($('verify'), 'Đang kiểm chứng…', async () => {
  const check = await api('/api/evolve/verify', { study: state.run.study, run: state.run.run, id: state.shown });
  const exact = check.exact;
  return `Mẫu ${state.shown}, kiểm bằng số hữu tỉ chính xác (không cho sai số): <b>${exact.valid ? 'hợp lệ' : 'KHÔNG hợp lệ'}</b>. `
    + `${exact.inside_square ? 'Mọi hình tròn nằm trong hình vuông' : 'Có hình tròn lòi ra ngoài'}; ${exact.overlapping_pairs} trên ${exact.pairs_checked} cặp chồng nhau. `
    + `Tổng bán kính <b>${num(exact.sum_radii, 10)}</b>.`;
}));

$('rerun').addEventListener('click', () => action($('rerun'), 'Đang chạy 10 giây…', async () => {
  const id = state.shown;
  const out = await api('/api/evolve/rerun', { study: state.run.study, run: state.run.run, id, time_budget: 10 });
  if (!out.valid) return `Chạy lại mẫu ${id}: không cho cách xếp hợp lệ (${escapeHtml(out.error)}).`;
  state.override = { id, construction: out.construction, score: out.score };
  packing();
  const delta = out.score - out.score_during_search;
  return `Chạy lại chương trình của mẫu ${id} trong ${num(out.time_budget, 0)} giây: <b>${num(out.score)}</b>. Lúc tìm kiếm nó cho ${num(out.score_during_search)} (chênh ${delta >= 0 ? '+' : '−'}${num(Math.abs(delta))}). Hai lần có thể khác nhau vì chương trình dùng số ngẫu nhiên và bị giới hạn theo thời gian chạy.`;
}));

$('step').addEventListener('click', async () => {
  const button = $('step'); const result = $('live-result');
  button.disabled = true; result.className = 'result'; result.textContent = 'Đang gọi LLM rồi chạy chương trình mới (thường 20–60 giây)…';
  try {
    const run = await api('/api/evolve/step', { mode: $('live-mode').value });
    const line = run.history[run.history.length - 1];
    result.textContent = line.valid ? `Mẫu ${line.iteration}: hợp lệ, tổng bán kính ${num(line.score)}. Tốt nhất của lượt live: ${num(line.best_so_far)}.` : `Mẫu ${line.iteration}: không hợp lệ (${line.error.slice(0, 120)}).`;
    await loadRuns(`${run.study}/${run.run}`);
  } catch (error) { result.className = 'result error'; result.textContent = error.message; }
  button.disabled = false;
});

$('run').addEventListener('change', (event) => openRun(event.target.value).catch((error) => setStatus(error.message)));
$('timeline').addEventListener('input', (event) => { stop(); select(Number(event.target.value)); });
$('play').addEventListener('click', play);
$('show-best').addEventListener('change', () => { state.override = null; packing(); });
$('zoom').addEventListener('change', chart);
$('tab-diff').addEventListener('click', () => { state.tab = 'diff'; $('tab-diff').classList.add('active'); $('tab-code').classList.remove('active'); renderCode(); });
$('tab-code').addEventListener('click', () => { state.tab = 'code'; $('tab-code').classList.add('active'); $('tab-diff').classList.remove('active'); renderCode(); });
$('table').addEventListener('click', (event) => { const row = event.target.closest('tr[data-index]'); if (row) { stop(); select(Number(row.dataset.index)); } });
window.addEventListener('resize', () => { if (state.run) chart(); });

loadRuns('main35/full_s0').catch((error) => setStatus(error.message));
