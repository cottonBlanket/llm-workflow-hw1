"""OpenRouter transport. Валидация и исправление находятся в generation.py."""
from __future__ import annotations
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

class APIError(Exception):
    def __init__(self, code: str, detail: str = ''):
        super().__init__(code)
        self.code, self.detail = code, detail

@dataclass
class Completion:
    content: str
    usage: dict
    finish_reason: str | None = 'stop'
    generation_id: str | None = None
    model: str | None = None


def load_key(env_file: Path | None = None) -> str:
    """Сначала окружение, затем только явно указанный env-файл."""
    key = os.environ.get('OPENROUTER_API_KEY', '').strip()
    if not key and env_file is not None and env_file.is_file():
        for line in env_file.read_text().splitlines():
            name, sep, value = line.partition('=')
            if sep and name.strip() == 'OPENROUTER_API_KEY':
                key = value.strip().strip('\"\'')
                break
    if not key:
        raise APIError('missing_api_key', 'Задайте OPENROUTER_API_KEY или --env-file')
    return key

class OpenRouterClient:
    def __init__(self, model: str, key: str, *, interval: float = 4, timeout: float = 90,
                 max_tokens: int = 4096, max_requests: int = 45):
        if interval < 0 or timeout <= 0 or max_requests < 1:
            raise ValueError('invalid transport settings')
        self.model, self._key = model, key
        self.interval, self.timeout = interval, timeout
        self.max_tokens, self.max_requests = max_tokens, max_requests
        self.requests = 0
        self._finished_at = None
        self.history = []

    def complete(self, messages: list[dict], mode: str, schema: dict) -> Completion:
        if mode not in ('prompt_only', 'json_schema', 'json_mode'):
            raise ValueError('unknown output mode')
        if self.requests >= self.max_requests:
            raise APIError('request_budget_exhausted')
        if self._finished_at is not None:
            time.sleep(max(0, self.interval - (time.monotonic() - self._finished_at)))
        body = {'model': self.model, 'messages': messages, 'temperature': 0,
                'max_tokens': self.max_tokens, 'provider': {'require_parameters': True}}
        if mode == 'json_schema':
            body['response_format'] = {'type': 'json_schema', 'json_schema': {
                'name': 'review_result', 'strict': True, 'schema': schema}}
        elif mode == 'json_mode':
            body['response_format'] = {'type': 'json_object'}
        request = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions',
            json.dumps(body, ensure_ascii=False).encode(),
            {'Authorization': 'Bearer ' + self._key, 'Content-Type': 'application/json'})
        self.requests += 1
        start = time.perf_counter()
        entry = {'mode': mode, 'ok': False}
        self.history.append(entry)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                try:
                    envelope = json.load(response)
                except (ValueError, TypeError) as exc:
                    raise APIError('invalid_envelope') from exc
            if not isinstance(envelope, dict):
                raise APIError('invalid_envelope')
            if envelope.get('error'):
                raise APIError('api_error', str(envelope['error']) .replace(self._key, '[REDACTED]')[:1500])
            try:
                choice = envelope['choices'][0]
                content = choice['message']['content']
                if not isinstance(content, str):
                    raise TypeError('non-text response')
                result = Completion(content, envelope.get('usage') or {}, choice.get('finish_reason'),
                                    envelope.get('id'), envelope.get('model', self.model))
            except (KeyError, IndexError, TypeError) as exc:
                raise APIError('invalid_envelope') from exc
            entry['ok'] = True
            return result
        except urllib.error.HTTPError as exc:
            try:
                err = json.loads(exc.read(16000)).get('error', {})
                detail = str(err.get('message', '')) + ' ' + str(err.get('metadata', {}).get('raw', ''))
            except (ValueError, AttributeError):
                detail = 'No JSON error message'
            raise APIError(f'http_{exc.code}', detail.replace(self._key, '[REDACTED]')[:1500]) from exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise APIError('network_error') from exc
        finally:
            self._finished_at = time.monotonic()
            entry['seconds'] = time.perf_counter() - start
