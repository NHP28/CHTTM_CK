import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import sys
import threading
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from datacenter import providers


class ProviderTransportTests(unittest.TestCase):
    def setUp(self):
        self.requests=[]
        requests=self.requests
        class Handler(BaseHTTPRequestHandler):
            def do_POST(handler):
                body=json.loads(handler.rfile.read(int(handler.headers['Content-Length'])))
                requests.append({'path':handler.path,'body':body,'auth':handler.headers.get('Authorization')})
                model=body['model']
                code=401 if model=='error-model' else 200
                if model=='rate-limited-model' and len(requests)==1:code=429
                if model=='unavailable-model':code=503
                if model=='long-wait-model':code=429
                payload={'error':'secret-test-token'} if code!=200 else {
                    'model':body['model'],'choices':[{'message':{'content':'{"expression":"-(a+b)","rationale":"fixture"}'}}],
                    'usage':{'total_tokens':20}}
                data=json.dumps(payload).encode()
                handler.send_response(code);handler.send_header('Content-Type','application/json')
                if model=='long-wait-model':handler.send_header('Retry-After','120')
                handler.end_headers();handler.wfile.write(data)
            def log_message(self,*args):pass
        self.server=HTTPServer(('127.0.0.1',0),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.env=patch.dict(os.environ,{'ALPHA_LLM_BASE_URL':f'http://127.0.0.1:{self.server.server_port}/v1',
            'ALPHA_LLM_MODEL':'fixture-model','ALPHA_LLM_API_KEY':'secret-test-token'})
        self.env.start();self.loader=patch.object(providers,'load_env');self.loader.start()

    def tearDown(self):
        self.loader.stop();self.env.stop();self.server.shutdown();self.server.server_close();self.thread.join()

    def test_chat_completions_contract_and_no_secret_in_public_state(self):
        result=providers.propose([{'role':'user','content':'unit test'}])
        self.assertEqual(result['usage']['total_tokens'],20)
        self.assertEqual(result['transport']['http_attempts'],1)
        self.assertEqual(self.requests[0]['path'],'/v1/chat/completions')
        self.assertEqual(self.requests[0]['auth'],'Bearer secret-test-token')
        self.assertFalse(self.requests[0]['body']['stream'])
        self.assertNotIn('secret-test-token',json.dumps(providers.public_settings()))
        expression,_=providers.parse_proposal(result['text'])
        self.assertEqual(expression,'-(a+b)')

    def test_auth_failure_does_not_echo_secret(self):
        os.environ['ALPHA_LLM_MODEL']='error-model'
        with self.assertRaises(RuntimeError) as caught:
            providers.propose([{'role':'user','content':'test'}])
        self.assertIn('HTTP 401',str(caught.exception))
        self.assertNotIn('secret-test-token',str(caught.exception))
        self.assertEqual(len(self.requests),1)

    def test_rate_limit_is_retried_and_attempts_are_recorded(self):
        os.environ['ALPHA_LLM_MODEL']='rate-limited-model'
        with patch.object(providers.time,'sleep') as sleep:
            result=providers.propose([{'role':'user','content':'test'}])
        self.assertEqual(len(self.requests),2)
        self.assertEqual(self.requests[0]['body'],self.requests[1]['body'])
        self.assertEqual(result['transport'],{'http_attempts':2,'retry_delays_seconds':[20]})
        sleep.assert_called_once_with(20)

    def test_transient_error_stops_at_attempt_budget(self):
        os.environ['ALPHA_LLM_MODEL']='unavailable-model'
        with patch.object(providers.time,'sleep') as sleep:
            with self.assertRaises(providers.LLMAPIError) as caught:
                providers.propose([{'role':'user','content':'test'}])
        self.assertEqual(caught.exception.http_attempts,3)
        self.assertEqual(len(self.requests),3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list],[20,40])
        self.assertNotIn('secret-test-token',str(caught.exception))

    def test_long_retry_after_does_not_retry_prematurely(self):
        os.environ['ALPHA_LLM_MODEL']='long-wait-model'
        with patch.object(providers.time,'sleep') as sleep:
            with self.assertRaises(providers.LLMAPIError):
                providers.propose([{'role':'user','content':'test'}])
        self.assertEqual(len(self.requests),1)
        sleep.assert_not_called()

    def test_remote_plain_http_is_rejected(self):
        os.environ['ALPHA_LLM_BASE_URL']='http://example.org/v1'
        with self.assertRaises(ValueError):providers.settings()

    def test_deepseek_requests_json_with_thinking_disabled(self):
        cfg={'base':'https://api.deepseek.com','model':'deepseek-flash','key':'private-test-key','configured':True}
        payload={'model':'deepseek-flash','choices':[{'message':{'content':'{"expression":"-(a+b)","rationale":"test"}'},'finish_reason':'stop'}]}
        with patch.object(providers,'settings',return_value=cfg),patch.object(providers.urllib.request,'urlopen') as transport:
            transport.return_value.__enter__.return_value.read.return_value=json.dumps(payload).encode()
            result=providers.propose([{'role':'user','content':'Return JSON.'}])
        request=transport.call_args.args[0]
        sent=json.loads(request.data)
        self.assertEqual(request.full_url,'https://api.deepseek.com/chat/completions')
        self.assertEqual(sent['response_format'],{'type':'json_object'})
        self.assertEqual(sent['thinking'],{'type':'disabled'})
        self.assertEqual(result['generation_parameters']['max_tokens'],1600)

    def test_empty_or_truncated_completion_is_rejected(self):
        for choices in [[],[{'message':{'content':'   '}}],[{'message':{'content':'{"expression":'},'finish_reason':'length'}]]:
            with self.subTest(choices=choices),patch.object(providers.urllib.request,'urlopen') as transport:
                transport.return_value.__enter__.return_value.read.return_value=json.dumps({'choices':choices}).encode()
                with self.assertRaises(ValueError):providers.propose([{'role':'user','content':'test'}])


class EnvLoadingTests(unittest.TestCase):
    def test_deepseek_never_uses_gemini_fallback_key(self):
        with patch.dict(os.environ,{'ALPHA_LLM_BASE_URL':'https://api.deepseek.com','ALPHA_LLM_MODEL':'deepseek-flash',
                                   'GEMINI_API_KEY':'old-gemini-key'},clear=True),patch.object(providers,'load_env'):
            self.assertFalse(providers.settings()['configured'])
            os.environ['DEEPSEEK_API_KEY']='deepseek-test-key'
            self.assertEqual(providers.settings()['key'],'deepseek-test-key')

    def test_private_settings_override_defaults_but_not_external_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'.env').write_text('ALPHA_LLM_MODEL=default-model\nALPHA_LLM_API_KEY=\nPUBLIC_SETTING=default\n')
            (root/'.env.local').write_text('ALPHA_LLM_MODEL=private-model\nALPHA_LLM_API_KEY=private-test-key\n')
            with patch.object(providers,'ROOT',root),patch.dict(os.environ,{'ALPHA_LLM_MODEL':'external-model'},clear=True):
                providers.load_env()
                self.assertEqual(os.environ['ALPHA_LLM_MODEL'],'external-model')
                self.assertEqual(os.environ['ALPHA_LLM_API_KEY'],'private-test-key')
                self.assertEqual(os.environ['PUBLIC_SETTING'],'default')


if __name__=='__main__':unittest.main()
