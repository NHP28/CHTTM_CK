"""OpenAI-compatible HTTP transport, no SDK required and no secret logging."""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import http.client
import urllib.error
import urllib.parse
import urllib.request

ROOT=Path(__file__).resolve().parents[1]


def transport_policy():
    """Bound retries so a rate limit cannot silently spend an unlimited budget."""
    return {'max_http_attempts':3,'retry_statuses':[429,503],
            'backoff_seconds':20,'max_retry_delay_seconds':60}


class LLMAPIError(RuntimeError):
    def __init__(self,status,attempts):
        self.status=status
        self.http_attempts=attempts
        super().__init__(f'LLM API trả HTTP {status} sau {attempts} lần gọi; kiểm tra model, key và hạn mức.')


def retry_delay(value,attempt,policy):
    """Honor Retry-After in seconds or HTTP-date; never retry sooner than asked."""
    delay=policy['backoff_seconds']*2**(attempt-1)
    if value is not None:
        try:
            delay=float(value)
        except ValueError:
            try:
                when=parsedate_to_datetime(value)
                if when.tzinfo is None:when=when.replace(tzinfo=timezone.utc)
                delay=(when-datetime.now(timezone.utc)).total_seconds()
            except (ValueError,TypeError,OverflowError):pass
    if not 0<=delay<=policy['max_retry_delay_seconds']:return None
    return delay


def load_env():
    # External environment wins over private overrides and public defaults.
    for name in ('.env.local','.env'):
        path=ROOT/name
        if not path.exists():continue
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            line=line.strip()
            if not line or line.startswith('#') or '=' not in line: continue
            key,value=line.split('=',1)
            if re.fullmatch(r'[A-Z][A-Z0-9_]*',key.strip()):
                os.environ.setdefault(key.strip(),value.strip().strip('"').strip("'"))


def settings():
    load_env()
    base=os.environ.get('ALPHA_LLM_BASE_URL','https://generativelanguage.googleapis.com/v1beta/openai').rstrip('/')
    model=os.environ.get('ALPHA_LLM_MODEL','').strip()
    parsed=urllib.parse.urlparse(base)
    if parsed.scheme not in {'http','https'} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('Invalid LLM base URL')
    if parsed.scheme!='https' and parsed.hostname not in {'localhost','127.0.0.1','::1'}:
        raise ValueError('Remote LLM endpoint must use HTTPS')
    local=parsed.hostname in {'localhost','127.0.0.1','::1'}
    fallback='DEEPSEEK_API_KEY' if parsed.hostname=='api.deepseek.com' else 'GEMINI_API_KEY' if parsed.hostname=='generativelanguage.googleapis.com' else ''
    key=os.environ.get('ALPHA_LLM_API_KEY') or os.environ.get(fallback,'')
    return {'base':base,'model':model,'key':key,'local':local,
            'configured':bool(model and (key or local))}


def generation_parameters(cfg):
    parameters={'temperature':.7,'max_tokens':1000,'stream':False}
    if urllib.parse.urlparse(cfg['base']).hostname=='api.deepseek.com':
        parameters.update({'max_tokens':1600,'thinking':{'type':'disabled'},
                           'response_format':{'type':'json_object'}})
    return parameters


def public_settings():
    try:
        cfg=settings()
        return {k:cfg[k] for k in ('base','model','configured')}
    except ValueError as exc:
        return {'configured':False,'error':str(exc)}


def propose(messages):
    cfg=settings()
    if not cfg['configured']:
        raise ValueError('Chưa cấu hình ALPHA_LLM_MODEL và API key trong .env.local hoặc biến môi trường.')
    parameters=generation_parameters(cfg)
    body={'model':cfg['model'],'messages':messages,**parameters}
    headers={'Content-Type':'application/json'}
    if cfg['key']: headers['Authorization']='Bearer '+cfg['key']
    req=urllib.request.Request(cfg['base']+'/chat/completions',data=json.dumps(body).encode(),headers=headers)
    policy=transport_policy();delays=[]
    for attempt in range(1,policy['max_http_attempts']+1):
        try:
            with urllib.request.urlopen(req,timeout=90) as response:
                raw=json.loads(response.read(1024*1024))
            break
        except urllib.error.HTTPError as exc:
            # Provider errors can echo credentials: never persist their raw body.
            status=exc.code;retry_after=exc.headers.get('Retry-After')
            exc.close()
            delay=retry_delay(retry_after,attempt,policy)
            if status not in policy['retry_statuses'] or attempt==policy['max_http_attempts'] or delay is None:
                raise LLMAPIError(status,attempt) from None
            delays.append(delay);time.sleep(delay)
        except (urllib.error.URLError,TimeoutError,http.client.HTTPException):
            # A network failure may follow a successful server-side generation;
            # do not automatically submit a second potentially billable request.
            raise RuntimeError('Không kết nối được LLM API; kiểm tra endpoint và mạng.') from None
    choices=raw.get('choices')
    if not isinstance(choices,list) or not choices or not isinstance(choices[0],dict):
        raise ValueError('LLM response has no completion choice')
    content=choices[0].get('message',{}).get('content')
    if not isinstance(content,str) or not content.strip(): raise ValueError('LLM response has empty text content')
    if choices[0].get('finish_reason')=='length':raise ValueError('LLM output truncated at token budget')
    return {'text':content,'usage':raw.get('usage',{}),'model':raw.get('model',cfg['model']),
            'transport':{'http_attempts':attempt,'retry_delays_seconds':delays},
            'generation_parameters':parameters,'finish_reason':choices[0].get('finish_reason')}


def parse_proposal(text):
    clean=text.strip()
    if clean.startswith('```'):
        clean=re.sub(r'^```(?:json)?\s*','',clean)
        clean=re.sub(r'\s*```$','',clean)
    data=json.loads(clean)
    if not isinstance(data,dict) or not isinstance(data.get('expression'),str):
        raise ValueError('LLM must return JSON with expression and rationale')
    return data['expression'].strip(),str(data.get('rationale',''))[:2000]
