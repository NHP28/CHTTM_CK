"""Local-only demo server. One queued CPU job at a time; no code execution API."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import io
from pathlib import Path
import re
import threading
import urllib.parse
import uuid
import zipfile

from datacenter import engine
from datacenter.providers import public_settings

ROOT = Path(__file__).resolve().parent
POOL = ThreadPoolExecutor(max_workers=1)
JOBS = {}
LOCK = threading.Lock()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT/'web'), **kwargs)

    def reply(self, payload, status=200):
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in {'/', '/lab', '/index.html'}:
            self.path='/lab.html'
        if self.path == '/api/lab/state':
            path=engine.RESULTS/'latest.json'
            return self.reply({'training':engine.latest_training(),
                'comparison':json.loads(path.read_text(encoding='utf-8')) if path.exists() else None,
                'api':public_settings(),'public_dataset':engine.public_data.metadata(),
                'public_datasets':engine.public_data.catalog()})
        if self.path.startswith('/api/lab/artifact/'):
            run_id=self.path.rsplit('/',1)[-1]
            if not re.fullmatch(r'\d{8}T\d{6}_[a-f0-9]{10}',run_id):
                return self.reply({'error':'Invalid run id'},400)
            directory=engine.STORE/run_id
            if not (directory/'summary.json').exists():
                return self.reply({'error':'Run not found'},404)
            output=io.BytesIO()
            with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as bundle:
                for path in directory.iterdir():
                    if path.is_file() and path.suffix in {'.json','.py'}:
                        bundle.write(path,path.name)
            data=output.getvalue()
            self.send_response(200)
            self.send_header('Content-Type','application/zip')
            self.send_header('Content-Disposition',f'attachment; filename="{run_id}.zip"')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers();self.wfile.write(data);return
        if self.path.startswith('/api/job/'):
            with LOCK:
                value = JOBS.get(self.path.rsplit('/', 1)[-1])
            return self.reply(value or {'error': 'Không tìm thấy lượt chạy'}, 200 if value else 404)
        if self.path.startswith('/api/'):
            return self.reply({'error': 'Unknown API'}, 404)
        super().do_GET()

    def do_POST(self):
        origin=self.headers.get('Origin')
        if origin:
            parsed=urllib.parse.urlparse(origin)
            if parsed.hostname not in {'127.0.0.1','localhost'} or parsed.port!=self.server.server_port:
                return self.reply({'error':'Cross-origin actions are not allowed'},403)
        if self.path in {'/api/lab/train','/api/lab/compare'}:
            return self.lab_action()
        return self.reply({'error': 'Unknown API'}, 404)

    def lab_action(self):
        try:
            length=int(self.headers.get('Content-Length',0))
            if not 0<length<=4096: raise ValueError('Invalid request size')
            data=json.loads(self.rfile.read(length))
            engine.config_from(data)
            training=self.path.endswith('/train')
            if training and data.get('provider')=='api' and not public_settings().get('configured'):
                raise ValueError('Chưa cấu hình model và API key trong .env.local.')
            with LOCK:
                if any(v['status'] in {'running','queued'} for v in JOBS.values()):
                    return self.reply({'error':'Một tác vụ đang chạy. Vui lòng chờ.'},409)
                job_id=uuid.uuid4().hex
                JOBS[job_id]={'status':'queued'}
            def execute():
                with LOCK: JOBS[job_id]={'status':'running'}
                def progress(value):
                    with LOCK: JOBS[job_id]={'status':'running','progress':value}
                try:
                    result=engine.train(data,progress) if training else engine.compare(data)
                    with LOCK: JOBS[job_id]={'status':'done','result':result,'kind':'train' if training else 'compare'}
                except Exception as exc:
                    with LOCK: JOBS[job_id]={'status':'error','error':str(exc)}
            POOL.submit(execute)
            self.reply({'job_id':job_id},202)
        except (ValueError,TypeError,KeyError) as exc:
            self.reply({'error':str(exc)},400)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'AlphaEvolve Lab: http://127.0.0.1:{args.port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        POOL.shutdown(wait=False, cancel_futures=True)
