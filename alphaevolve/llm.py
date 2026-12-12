"""LLM ensemble over an OpenAI-compatible endpoint (paper section 2.3, scaled down).

Configuration is shared with the scheduling experiment (.env / .env.local):
  ALPHA_LLM_BASE_URL, ALPHA_LLM_API_KEY, ALPHA_LLM_MODEL          fast model (most proposals)
  ALPHA_LLM_MODEL_STRONG   optional stronger model, used with probability `strong_probability`
  ALPHA_LLM_MIN_INTERVAL   optional minimum seconds between requests (rate-limit pacing)
  ALPHA_LLM_MAX_TOKENS     optional output token limit (default 16000)
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from datacenter import providers

RETRY_STATUSES = (429, 500, 503)
MAX_ATTEMPTS = 5
MAX_DELAY = 120.0


class LLMUnavailable(RuntimeError):
    """The provider kept failing; the run should stop and be resumed later."""


class LLMClient:
    def __init__(self, strong_probability=0.0, temperature=0.8):
        cfg = providers.settings()
        if not cfg['configured']:
            raise ValueError('Chưa cấu hình LLM. Tạo .env.local với ALPHA_LLM_MODEL và ALPHA_LLM_API_KEY.')
        self.base, self.key = cfg['base'], cfg['key']
        self.fast = cfg['model']
        self.strong = os.environ.get('ALPHA_LLM_MODEL_STRONG', '').strip() or None
        self.strong_probability = strong_probability if self.strong else 0.0
        self.temperature = temperature
        self.min_interval = float(os.environ.get('ALPHA_LLM_MIN_INTERVAL', '0') or 0)
        self.max_tokens = int(os.environ.get('ALPHA_LLM_MAX_TOKENS', '16000') or 16000)
        self._last_request = 0.0

    def describe(self):
        return {'endpoint': self.base, 'fast_model': self.fast, 'strong_model': self.strong,
                'strong_probability': self.strong_probability, 'temperature': self.temperature,
                'max_tokens': self.max_tokens, 'min_interval_seconds': self.min_interval}

    def complete(self, messages, rng):
        model = self.strong if rng.random() < self.strong_probability else self.fast
        body = {'model': model, 'messages': messages, 'temperature': self.temperature,
                'max_tokens': self.max_tokens, 'stream': False}
        headers = {'Content-Type': 'application/json'}
        if self.key:
            headers['Authorization'] = 'Bearer ' + self.key
        request = urllib.request.Request(self.base + '/chat/completions', data=json.dumps(body).encode(), headers=headers)
        delays = []
        for attempt in range(1, MAX_ATTEMPTS + 1):
            wait = self._last_request + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=240) as response:
                    raw = json.loads(response.read(8 * 1024 * 1024))
                break
            except urllib.error.HTTPError as exc:
                # Provider error bodies can echo credentials: keep only the status code.
                status, retry_after = exc.code, exc.headers.get('Retry-After')
                exc.close()
                if status not in RETRY_STATUSES or attempt == MAX_ATTEMPTS:
                    raise LLMUnavailable(f'LLM API trả HTTP {status} sau {attempt} lần gọi') from None
                try:
                    delay = float(retry_after)
                except (TypeError, ValueError):
                    delay = 20.0 * 2 ** (attempt - 1)
                delay = min(max(delay, 1.0), MAX_DELAY)
                delays.append(delay)
                time.sleep(delay)
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                raise LLMUnavailable('Không kết nối được LLM API; kiểm tra endpoint và mạng') from None
        choice = (raw.get('choices') or [{}])[0]
        text = (choice.get('message') or {}).get('content')
        if not isinstance(text, str) or not text.strip():
            text = ''
        return {'text': text, 'model': raw.get('model', model), 'usage': raw.get('usage', {}),
                'finish_reason': choice.get('finish_reason'), 'http_attempts': attempt, 'retry_delays_seconds': delays}
