"""Turn the raw run folders of a study into tables and figures for the report.

Everything here is recomputed from the saved files; the best construction of every
run is verified again with the independent checker before it is reported.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import evaluator
from .circle_packing import TOLERANCE, PAPER_RESULTS, validate
from .controller import ARTIFACTS, ROOT, write_json

RESULTS = ROOT / 'results' / 'alphaevolve'
LABELS = {'full': 'Đầy đủ (tiến hóa + ngữ cảnh)', 'no_evolution': 'Không tiến hóa', 'no_context': 'Không ngữ cảnh'}
# Validated for colour-vision deficiency on a white surface (blue / orange / aqua).
COLORS = {'full': '#257de0', 'no_evolution': '#f47230', 'no_context': '#00b894'}
SHORT = {'full': 'Đầy đủ', 'no_evolution': 'Không tiến hóa', 'no_context': 'Không ngữ cảnh'}


def load_runs(name):
    runs = []
    for run_dir in sorted((ARTIFACTS / name).glob('*_s*')):
        history = run_dir / 'history.jsonl'
        if not history.exists():
            continue
        lines = [json.loads(line) for line in history.read_text(encoding='utf-8').splitlines() if line.strip()]
        config = json.loads((run_dir / 'config.json').read_text(encoding='utf-8'))
        proposals = lines[1:]
        best_line = max((line for line in lines if line['valid']), key=lambda line: (line['score'], -line['id']))
        construction = json.loads((run_dir / 'programs' / f"{best_line['id']:04d}.json").read_text(encoding='utf-8'))['construction']
        check = validate(construction['centers'], construction['radii'], config['configuration']['n'])
        if not check['valid'] or abs(check['sum_radii'] - best_line['score']) > 1e-12:
            raise AssertionError(f'{run_dir.name}: stored best construction failed re-verification')
        runs.append({'run': run_dir.name, 'mode': config['configuration']['mode'], 'seed': config['configuration']['seed'],
                     'configuration': config['configuration'], 'llm': config['llm'],
                     'complete': (run_dir / 'summary.json').exists(), 'llm_samples': len(proposals),
                     'initial_score': lines[0]['score'], 'best_score': best_line['score'], 'best_program': best_line['id'],
                     'best_found_at_iteration': best_line['iteration'],
                     'valid_fraction': float(np.mean([line['valid'] for line in proposals])) if proposals else 0.0,
                     'failures': {stage: sum(1 for line in proposals if not line['valid'] and line['meta'].get('stage') == stage)
                                  for stage in ('edit', 'screen', 'smoke', 'full')},
                     'total_tokens': sum(int(line['usage'].get('total_tokens') or 0) for line in proposals),
                     'curve': [line['best_so_far'] for line in lines], 'construction': construction,
                     'valid_scores': [line['score'] for line in proposals if line['valid']]})
    return runs


def aggregate(runs, n):
    paper = PAPER_RESULTS.get(n)
    modes = []
    for mode in LABELS:
        members = [run for run in runs if run['mode'] == mode]
        if not members:
            continue
        scores = [run['best_score'] for run in members]
        modes.append({'mode': mode, 'name': LABELS[mode], 'seeds': [run['seed'] for run in members],
                      'best_scores': scores, 'mean': float(np.mean(scores)),
                      'sd': float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0, 'max': float(max(scores)),
                      'mean_valid_fraction': float(np.mean([run['valid_fraction'] for run in members])),
                      'llm_samples_per_run': [run['llm_samples'] for run in members],
                      'all_complete': all(run['complete'] for run in members)})
    best = max(runs, key=lambda run: run['best_score'])
    comparison = None
    if paper:
        comparison = {'paper_alphaevolve': paper['alphaevolve'], 'paper_previous_sota': paper['previous'],
                      'ours_best': best['best_score'], 'ours_best_run': best['run'],
                      'gap_absolute': paper['alphaevolve'] - best['best_score'],
                      'gap_percent': 100 * (paper['alphaevolve'] - best['best_score']) / paper['alphaevolve']}
    return {'n': n, 'modes': modes, 'comparison': comparison,
            'note': 'Seed SD describes run-to-run variation of the search only; LLM sampling is not seeded.'}


def _figures(runs, summary, baselines, directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.2, 4.4))
    for mode in LABELS:
        curves = [run['curve'] for run in runs if run['mode'] == mode]
        if not curves:
            continue
        length = min(len(curve) for curve in curves)
        stacked = np.array([curve[:length] for curve in curves])
        for curve in stacked:
            axis.plot(range(length), curve, color=COLORS[mode], alpha=0.25, linewidth=1)
        axis.plot(range(length), stacked.mean(axis=0), color=COLORS[mode], linewidth=2.2,
                  label=f'{LABELS[mode]} (trung bình {len(curves)} seed)')
    if summary['comparison']:
        axis.axhline(summary['comparison']['paper_alphaevolve'], color='black', linestyle='--', linewidth=1,
                     label=f"AlphaEvolve trong bài báo ({summary['comparison']['paper_alphaevolve']})")
    for row in baselines or []:
        if row['program'] == 'slsqp_baseline' and row['valid']:
            axis.axhline(row['score'], color='gray', linestyle=':', linewidth=1,
                         label=f"SLSQP viết tay, {row['time_budget']:g}s ({row['score']:.4f})")
    axis.set_xlabel('Số mẫu LLM đã dùng')
    axis.set_ylabel('Tổng bán kính tốt nhất tìm được')
    axis.set_title(f"Xếp {summary['n']} hình tròn trong hình vuông đơn vị")
    axis.legend(fontsize=7, loc='lower right')
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(directory / 'curves.png', dpi=200)
    plt.close(figure)

    # Zoom on the region where the three configurations differ; lines are labelled at their ends.
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    ends = []
    for mode in LABELS:
        curves = [run['curve'] for run in runs if run['mode'] == mode]
        if not curves:
            continue
        length = min(len(curve) for curve in curves)
        stacked = np.array([curve[:length] for curve in curves])
        for curve in stacked:
            axis.plot(range(length), curve, color=COLORS[mode], alpha=0.3, linewidth=1, drawstyle='steps-post')
        mean = stacked.mean(axis=0)
        axis.plot(range(length), mean, color=COLORS[mode], linewidth=2, drawstyle='steps-post')
        ends.append((mean[-1], length - 1, mode))
    ends.sort()
    low, placed = 2.55, []
    for value, last, mode in ends:  # keep end labels at least 0.006 apart
        position = max(value, placed[-1] + 0.006) if placed else value
        placed.append(position)
        axis.annotate(f'{SHORT[mode]} ({value:.4f})', (last, value), xytext=(last + 1.5, position), fontsize=8,
                      va='center', color='#222222', arrowprops={'arrowstyle': '-', 'color': COLORS[mode], 'linewidth': 1})
    if summary['comparison']:
        paper = summary['comparison']['paper_alphaevolve']
        axis.axhline(paper, color='#444444', linestyle='--', linewidth=1)
        axis.text(0.5, paper + 0.001, f'AlphaEvolve trong bài báo: {paper}', fontsize=8, color='#222222', va='bottom')
    axis.set_ylim(low, 2.642)
    axis.set_xlim(0, max(last for _, last, _ in ends) + 17)
    axis.set_xticks(range(0, 61, 10))
    axis.set_xlabel('Số mẫu LLM đã dùng')
    axis.set_ylabel('Tổng bán kính tốt nhất tìm được')
    axis.set_title('Đường đậm: trung bình 3 seed. Đường mờ: từng seed.', fontsize=9, loc='left')
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)
    axis.grid(axis='y', alpha=0.25)
    figure.tight_layout()
    figure.savefig(directory / 'curves_zoom.png', dpi=200)
    plt.close(figure)

    # Every valid sample (not only the running best): how good is a typical program per configuration?
    figure, axis = plt.subplots(figsize=(6.4, 4.0))
    floor, rng = 2.40, np.random.default_rng(0)
    for column, mode in enumerate(LABELS):
        scores = np.array([score for run in runs if run['mode'] == mode for score in run['valid_scores']])
        if not len(scores):
            continue
        shown = np.maximum(scores, floor)
        axis.scatter(column + rng.uniform(-0.28, 0.28, len(shown)), shown, s=11, color=COLORS[mode], alpha=0.55, linewidths=0)
        median = float(np.median(scores))
        axis.plot([column - 0.36, column + 0.36], [median, median], color='#222222', linewidth=1.6)
        axis.text(column + 0.38, median, f'{median:.4f}', fontsize=8, va='center', color='#222222')
        below = int((scores < floor).sum())
        axis.text(column, floor - 0.012, f'{len(scores)} mẫu hợp lệ\n{below} mẫu dưới {floor:.2f}'.replace('.', ','), fontsize=8,
                  ha='center', va='top', color='#222222')
    if summary['comparison']:
        axis.axhline(summary['comparison']['paper_alphaevolve'], color='#444444', linestyle='--', linewidth=1)
    axis.set_xticks(range(len(LABELS)))
    axis.set_xticklabels([SHORT[mode] for mode in LABELS])
    axis.set_ylim(floor - 0.045, 2.645)
    axis.set_xlim(-0.6, len(LABELS) - 0.25)
    axis.set_ylabel('Tổng bán kính của từng mẫu hợp lệ')
    axis.set_title('Mỗi chấm là một chương trình do LLM đề xuất. Vạch đen: trung vị.', fontsize=9, loc='left')
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)
    axis.grid(axis='y', alpha=0.25)
    figure.tight_layout()
    figure.savefig(directory / 'samples.png', dpi=200)
    plt.close(figure)

    best = max(runs, key=lambda run: run['best_score'])
    figure, axis = plt.subplots(figsize=(4.6, 4.6))
    for (x, y), radius in zip(best['construction']['centers'], best['construction']['radii']):
        axis.add_patch(plt.Circle((x, y), radius, facecolor='#9ecae1', edgecolor='#08519c', linewidth=0.8))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_aspect('equal')
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title(f"Tổng bán kính = {best['best_score']:.6f} ({best['run']})", fontsize=9)
    figure.tight_layout()
    figure.savefig(directory / 'best_packing.png', dpi=200)
    plt.close(figure)


def report(name):
    runs = load_runs(name)
    if not runs:
        raise ValueError(f'Không có lượt chạy nào trong artifacts/alphaevolve/{name}')
    n = runs[0]['configuration']['n']
    summary = aggregate(runs, n)
    directory = RESULTS / name
    directory.mkdir(parents=True, exist_ok=True)
    baseline_path = RESULTS / 'baselines.json'
    baselines = json.loads(baseline_path.read_text(encoding='utf-8'))['rows'] if baseline_path.exists() else None
    summary['baselines'] = baselines
    summary['runs'] = [{key: value for key, value in run.items() if key not in ('construction', 'curve', 'valid_scores')} for run in runs]
    summary['curves'] = {run['run']: run['curve'] for run in runs}
    write_json(directory / 'summary.json', summary)
    _figures(runs, summary, baselines, directory)

    lines = [f'# Kết quả study `{name}` (n = {n})', '',
             '| Cấu hình | Số seed | Trung bình | Độ lệch chuẩn | Tốt nhất | Tỷ lệ chương trình hợp lệ | Hoàn tất |',
             '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for mode in summary['modes']:
        lines.append(f"| {mode['name']} | {len(mode['seeds'])} | {mode['mean']:.6f} | {mode['sd']:.6f} | {mode['max']:.6f} | "
                     f"{100 * mode['mean_valid_fraction']:.1f}% | {'có' if mode['all_complete'] else 'chưa'} |")
    if summary['comparison']:
        c = summary['comparison']
        lines += ['', f"Bài báo (B.12): {c['paper_alphaevolve']} (kỷ lục trước đó {c['paper_previous_sota']}). "
                      f"Tốt nhất của nhóm: {c['ours_best']:.6f} ({c['ours_best_run']}), "
                      f"{'thấp hơn' if c['gap_absolute'] > 0 else 'cao hơn'} bài báo {abs(c['gap_absolute']):.6f} "
                      f"({abs(c['gap_percent']):.3f}%)."]
    lines += ['', '| Lượt chạy | Tốt nhất (sai số 1e-9) | Tìm thấy ở mẫu | Tốt nhất, kiểm chính xác | Bán kính phải co | Mẫu hợp lệ |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for run in runs:
        strict = strict_score(run['construction'])
        lines.append(f"| {run['run']} | {run['best_score']:.7f} | {run['best_found_at_iteration']} | {strict['sum_radii']:.7f} | "
                     f"{strict['shrink']:.0e} | {100 * run['valid_fraction']:.1f}% |")
    lines += ['', 'Cột "kiểm chính xác": mọi bất đẳng thức được kiểm bằng số hữu tỉ, không cho sai số. Cách xếp nào còn chồng nhau '
                  'trong phạm vi sai số 1e-9 thì mọi bán kính bị trừ đi lượng ở cột "bán kính phải co" trước khi tính tổng.']
    (directory / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary


def rescale(name, budgets, progress=print):
    """Re-run the best program of every run with larger time budgets (no LLM calls).

    The search used a short budget per program; the paper allowed about 1000 seconds.
    This measures how much of the remaining gap is evaluation time rather than search.
    """
    rows = []
    for run_dir in sorted((ARTIFACTS / name).glob('*_s*')):
        best = run_dir / 'best_program.py'
        if not best.exists():
            continue
        config = json.loads((run_dir / 'config.json').read_text(encoding='utf-8'))['configuration']
        searched = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))['best_score']
        for budget in budgets:
            result = evaluator.evaluate(best.read_text(encoding='utf-8'), config['n'], budget)
            rows.append({'run': run_dir.name, 'mode': config['mode'], 'seed': config['seed'],
                         'search_time_budget': config['time_budget'], 'score_during_search': searched,
                         'time_budget': budget, 'valid': result['valid'], 'score': result['score'],
                         'error': result['error'], 'construction': result['construction']})
            progress(f"{run_dir.name} @ {budget:g}s: {result['score']:.6f}" + ('' if result['valid'] else ' (lỗi)'))
            write_json(RESULTS / name / 'rescale.json', {'rows': rows})
    return rows


def exact_check(centers, radii):
    """Verify a construction with exact rational arithmetic (no tolerance at all).

    Every float is converted to the exact fraction it stores, so the inequalities
    below are decided without rounding. Squared distances avoid any square root.
    """
    from fractions import Fraction
    points = [(Fraction(x), Fraction(y)) for x, y in centers]
    sizes = [Fraction(r) for r in radii]
    inside = all(r > 0 and r <= x <= 1 - r and r <= y <= 1 - r for (x, y), r in zip(points, sizes))
    overlaps = 0
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            dx, dy = points[i][0] - points[j][0], points[i][1] - points[j][1]
            overlaps += dx * dx + dy * dy < (sizes[i] + sizes[j]) ** 2
    return {'valid': bool(inside and not overlaps), 'inside_square': bool(inside), 'overlapping_pairs': int(overlaps),
            'pairs_checked': len(points) * (len(points) - 1) // 2, 'sum_radii': float(sum(sizes))}


def strict_score(construction):
    """Sum of radii once the packing passes the exact check.

    The search accepts gaps down to -TOLERANCE. If the exact check finds such an overlap,
    every radius is reduced by TOLERANCE, which restores exact feasibility.
    """
    for shrink in (0.0, TOLERANCE):
        radii = [radius - shrink for radius in construction['radii']]
        check = exact_check(construction['centers'], radii)
        if check['valid']:
            return {'sum_radii': check['sum_radii'], 'shrink': shrink}
    raise AssertionError('construction is infeasible beyond the search tolerance')
