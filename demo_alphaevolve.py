"""Local demo server for the circle-packing experiment (replay of saved runs + live steps).

  python -X utf8 demo_alphaevolve.py --port 8766

Replay needs no LLM: it reads the run folders under artifacts/alphaevolve/.
"Chạy lại" re-executes a saved program; "Tiến hóa thêm 1 bước" makes one real LLM call.
The server listens on 127.0.0.1 only.
"""
import argparse
import difflib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import threading
import urllib.parse

from alphaevolve import analysis, controller, diffs, evaluator
from alphaevolve import llm as llm_module
from alphaevolve.circle_packing import PAPER_RESULTS, validate
from alphaevolve.llm import LLMClient, LLMUnavailable
from datacenter import providers

ROOT = Path(__file__).resolve().parent
NAME = re.compile(r'[A-Za-z0-9_\-]{1,64}')
BUSY = threading.Lock()  # one CPU/LLM action at a time
LIVE_STUDY, LIVE_BUDGET = 'live', 5.0
llm_module.MAX_ATTEMPTS = 2  # a live demo should report a provider problem quickly instead of waiting minutes


def run_folder(study, run):
    if not (NAME.fullmatch(study or '') and NAME.fullmatch(run or '')):
        raise ValueError('Tên lượt chạy không hợp lệ')
    folder = controller.ARTIFACTS / study / run
    if not (folder / 'history.jsonl').exists():
        raise ValueError('Không tìm thấy lượt chạy')
    return folder


def read_history(folder):
    return [json.loads(line) for line in (folder / 'history.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]


def list_runs():
    runs = []
    for history in sorted(controller.ARTIFACTS.glob('*/*/history.jsonl')):
        folder = history.parent
        lines = read_history(folder)
        config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        runs.append({'study': folder.parent.name, 'run': folder.name, 'mode': config['configuration']['mode'],
                     'seed': config['configuration']['seed'], 'samples': len(lines) - 1,
                     'target': config['configuration']['iterations'], 'best': lines[-1]['best_so_far'],
                     'model': config['llm'].get('fast_model'), 'complete': (folder / 'summary.json').exists()})
    return runs


def load_run(study, run):
    folder = run_folder(study, run)
    lines = read_history(folder)
    config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    # Constructions of the programs that set a new best: enough to replay the improvement.
    records, best = {}, -1.0
    for line in lines:
        if line['valid'] and line['score'] > best:
            best = line['score']
            data = json.loads((folder / 'programs' / f"{line['id']:04d}.json").read_text(encoding='utf-8'))
            records[line['id']] = data['construction']
    baselines = analysis.RESULTS / 'baselines.json'
    return {'study': study, 'run': run, 'configuration': config['configuration'], 'llm': config['llm'],
            'history': [{key: line[key] for key in ('iteration', 'id', 'parent', 'island', 'valid', 'score',
                                                    'best_so_far', 'error', 'radius_std', 'seconds')}
                        | {'edit': line['meta'].get('edit'), 'stage': line['meta'].get('stage')} for line in lines],
            'records': records, 'paper': PAPER_RESULTS.get(config['configuration']['n']),
            'baselines': json.loads(baselines.read_text(encoding='utf-8'))['rows'] if baselines.exists() else []}


def load_program(study, run, identifier):
    folder = run_folder(study, run)
    lines = {line['id']: line for line in read_history(folder)}
    if identifier not in lines:
        raise ValueError('Không có mẫu này')
    line = lines[identifier]
    code_path = folder / 'programs' / f'{identifier:04d}.py'
    code = code_path.read_text(encoding='utf-8') if code_path.exists() else ''
    data = json.loads((folder / 'programs' / f'{identifier:04d}.json').read_text(encoding='utf-8'))
    diff, idea = '', ''
    parent_path = folder / 'programs' / f"{line['parent']:04d}.py" if line['parent'] is not None else None
    if code and parent_path and parent_path.exists():
        before = diffs.evolve_block(parent_path.read_text(encoding='utf-8')).splitlines()
        after = diffs.evolve_block(code).splitlines()
        diff = '\n'.join(difflib.unified_diff(before, after, f"cha (mẫu {line['parent']})", f'con (mẫu {identifier})', lineterm='', n=2))
    response = folder / 'responses' / f'{identifier:04d}.json'
    if response.exists():
        text = json.loads(response.read_text(encoding='utf-8')).get('text', '')
        idea = re.split(r'<{7} SEARCH|```', text, maxsplit=1)[0].strip()[:900]
    return {'id': identifier, 'parent': line['parent'], 'valid': line['valid'], 'score': line['score'],
            'error': line['error'], 'code': diffs.evolve_block(code) if code else '', 'diff': diff, 'idea': idea,
            'construction': data.get('construction')}


def live_step(mode):
    """Extend the live run by exactly one LLM sample and return the refreshed run."""
    if mode not in controller.MODES:
        raise ValueError('Cấu hình không hợp lệ')
    folder = controller.ARTIFACTS / LIVE_STUDY / f'{mode}_s0'
    done = len(read_history(folder)) - 1 if (folder / 'history.jsonl').exists() else 0
    config = controller.RunConfig(mode=mode, seed=0, iterations=done + 1, time_budget=LIVE_BUDGET)
    # Same optional key pool as the CLI: move on when a key has used up its daily quota.
    providers.load_env()
    pool = [key.strip() for key in os.environ.get('ALPHA_LLM_API_KEYS', '').split(',') if key.strip()]
    for position in range(max(1, len(pool))):
        if pool:
            os.environ['ALPHA_LLM_API_KEY'] = pool[(live_step.key + position) % len(pool)]
        try:
            controller.run(config, folder, LLMClient(), progress=lambda _: None)
            live_step.key += position
            break
        except LLMUnavailable as exc:
            if 'HTTP 429' not in str(exc) or position + 1 >= len(pool):
                raise
    return load_run(LIVE_STUDY, folder.name)


live_step.key = 0


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / 'web'), **kwargs)

    def log_message(self, *args):
        pass

    def reply(self, payload, status=200):
        data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        query = {key: values[0] for key, values in urllib.parse.parse_qs(url.query).items()}
        try:
            if url.path in {'/', '/index.html'}:
                self.path = '/evolve.html'
            elif url.path == '/api/evolve/runs':
                return self.reply({'runs': list_runs()})
            elif url.path == '/api/evolve/run':
                return self.reply(load_run(query.get('study'), query.get('run')))
            elif url.path == '/api/evolve/program':
                return self.reply(load_program(query.get('study'), query.get('run'), int(query.get('id', -1))))
            elif url.path.startswith('/api/'):
                return self.reply({'error': 'Unknown API'}, 404)
        except (ValueError, KeyError, OSError) as exc:
            return self.reply({'error': str(exc)}, 400)
        return super().do_GET()

    def do_POST(self):
        origin = self.headers.get('Origin')
        if origin:
            parsed = urllib.parse.urlparse(origin)
            if parsed.hostname not in {'127.0.0.1', 'localhost'} or parsed.port != self.server.server_port:
                return self.reply({'error': 'Cross-origin actions are not allowed'}, 403)
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= 4096:
                raise ValueError('Invalid request size')
            data = json.loads(self.rfile.read(length))
            if not BUSY.acquire(blocking=False):
                return self.reply({'error': 'Một tác vụ đang chạy. Vui lòng chờ.'}, 409)
            try:
                if self.path == '/api/evolve/step':
                    return self.reply(live_step(str(data.get('mode', 'full'))))
                program = load_program(data.get('study'), data.get('run'), int(data.get('id', -1)))
                n = load_run(data.get('study'), data.get('run'))['configuration']['n']
                if self.path == '/api/evolve/verify':
                    if not program['construction']:
                        raise ValueError('Mẫu này không có cách xếp hợp lệ để kiểm chứng')
                    c = program['construction']
                    return self.reply({'float': validate(c['centers'], c['radii'], n, tol=0.0),
                                       'exact': analysis.exact_check(c['centers'], c['radii'])})
                if self.path == '/api/evolve/rerun':
                    folder = run_folder(data.get('study'), data.get('run'))
                    code = (folder / 'programs' / f"{program['id']:04d}.py").read_text(encoding='utf-8')
                    budget = min(60.0, max(1.0, float(data.get('time_budget', 10))))
                    result = evaluator.evaluate(code, n, budget, smoke=False)
                    return self.reply({key: result.get(key) for key in ('valid', 'score', 'error', 'seconds', 'construction')}
                                      | {'time_budget': budget, 'score_during_search': program['score']})
                return self.reply({'error': 'Unknown API'}, 404)
            finally:
                BUSY.release()
        except LLMUnavailable as exc:
            return self.reply({'error': f'{exc}. Có thể đã hết lượt gọi miễn phí trong ngày.'}, 503)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            return self.reply({'error': str(exc)}, 400)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'AlphaEvolve circle packing demo: http://127.0.0.1:{args.port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
