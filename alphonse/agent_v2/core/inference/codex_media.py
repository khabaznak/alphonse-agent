"""One ephemeral, signed-in Codex App Server turn for the owner's media.

The local paths are private transport files. Never copy RPC errors, server
diagnostics, credentials, paths or raw media to task history.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import selectors
import subprocess
import time
import tomllib

from .images import IMAGE_SUFFIXES
from .models import ModelContextRejected


_AUDIO = {'audio/ogg': '.ogg', 'audio/webm': '.webm', 'audio/mpeg': '.mp3',
          'audio/mp4': '.m4a', 'audio/wav': '.wav', 'audio/x-wav': '.wav',
          'audio/flac': '.flac', 'audio/aac': '.aac'}
_UNAVAILABLE = 'openai_codex_media_unavailable'
_UNSUPPORTED = 'openai_codex_media_unsupported'
_AUTH = 'openai_codex_subscription_auth_unverified'


def _options(env):
    # App Server has no --ignore-user-config. Empty table overrides merge
    # with user entries, so disable individual connectors before startup
    # and verify the effective config before opening a thread.
    options = ['-c', 'notify=[]', '-c', 'chatgpt_base_url="https://chatgpt.com/backend-api"',
               '--enable', 'skip_host_skill_discovery']
    for feature in ('shell_tool', 'unified_exec', 'apps', 'browser_use', 'tool_suggest',
                    'computer_use', 'image_generation', 'hooks', 'multi_agent', 'code_mode_host'):
        options.extend(['--disable', feature])
    home = Path(env.get('CODEX_HOME') or Path(env['HOME']) / '.codex')
    try:
        with (home / 'config.toml').open('rb') as stream:
            config = tomllib.load(stream)
    except FileNotFoundError:
        return options
    for group in ('mcp_servers', 'plugins'):
        for name in config.get(group, {}):
            if not re.fullmatch(r'[a-zA-Z0-9@_-]+', name):
                raise ValueError(_UNAVAILABLE)
            options.extend(['-c', f'{group}.{name}.enabled=false'])
    return options


class _Session:
    """Single RPC in flight. Poll both pipes so large prompts remain cancellable."""

    def __init__(self, process, stop, timeout):
        self.process = process
        self.stop = stop
        self.deadline = time.monotonic() + timeout if timeout is not None else None
        self.buffer = bytearray()
        self.number = 0
        self.signed_in = False
        for pipe in (process.stdin, process.stdout):
            os.set_blocking(pipe.fileno(), False)

    def check(self):
        if self.stop():
            raise ValueError('inference_cancelled')
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise ValueError('openai_codex_timeout')

    def receive(self):
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            while b'\n' not in self.buffer:
                self.check()
                if selector.select(.1):
                    data = self.process.stdout.read(65536)
                    if not data:
                        raise ValueError(_UNAVAILABLE)
                    self.buffer.extend(data)
        line, _, self.buffer = self.buffer.partition(b'\n')
        event = json.loads(line)
        if ('id' in event and 'method' in event or 'error' in event
                or event.get('method') in ('model/rerouted', 'thread/closed')
                or event.get('method') == 'account/updated' and self.signed_in):
            raise ValueError(_UNAVAILABLE)
        return event

    def call(self, method, **params):
        message = {'method': method, 'params': params}
        if method != 'initialized':
            self.number += 1
            message['id'] = self.number
        data = memoryview((json.dumps(message) + '\n').encode())
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdin, selectors.EVENT_WRITE)
            while data:
                if selector.select(.1):
                    self.check()
                    data = data[os.write(self.process.stdin.fileno(), data):]
                else:
                    self.check()
        if method != 'initialized':
            while True:
                event = self.receive()
                if 'id' in event:
                    if event['id'] != self.number:
                        raise ValueError(_UNAVAILABLE)
                    return event['result']

    def start(self, model, modalities, cwd):
        self.call('initialize', clientInfo={'name': 'alphonse', 'version': '2'})
        self.call('initialized')
        config = self.call('config/read')['config']
        if (config.get('web_search') != 'disabled' or config.get('notify') or
                config.get('chatgpt_base_url') != 'https://chatgpt.com/backend-api' or
                any(config.get(k) for k in ('openai_base_url', 'model_catalog_json',
                                             'model_instructions_file', 'developer_instructions')) or
                any(entry.get('enabled') is not False for group in ('mcp_servers', 'plugins')
                    for entry in config.get(group, {}).values())):
            raise ValueError(_UNAVAILABLE)
        if (self.call('account/read')['account'] or {}).get('type') != 'chatgpt':
            raise ValueError(_AUTH)
        self.signed_in = True
        cursor = None
        while True:
            catalog = self.call('model/list', cursor=cursor)
            if any(m['model'] == model and modalities <= set(m.get('inputModalities', []))
                   for m in catalog['data']):
                break
            cursor = catalog.get('nextCursor')
            if not cursor:
                raise ValueError(_UNSUPPORTED)
        result = self.call('thread/start', model=model, modelProvider='openai', cwd=cwd, ephemeral=True,
                           sandbox='read-only', approvalPolicy='never',
                           baseInstructions='Return one structured decision. Never use tools or take actions. '
                           'If media is unclear or inaccessible, report the gap. Never invent its contents.')
        if (result['model'] != model or result['modelProvider'] != 'openai'
                or result['thread']['ephemeral'] is not True or result['approvalPolicy'] != 'never'
                or result['sandbox'] != {'type': 'readOnly', 'networkAccess': False}):
            raise ValueError(_UNAVAILABLE)
        return result['thread']['id']

    def decision(self, thread, inputs, schema):
        turn = self.call('turn/start', threadId=thread, input=inputs, outputSchema=schema)['turn']['id']
        usage, answer, accepted = {}, None, False
        while True:
            event = self.receive()
            method, params = event.get('method'), event.get('params', {})
            if params.get('threadId', thread) != thread or params.get('turnId', turn) != turn:
                raise ValueError(_UNAVAILABLE)
            if method == 'warning' or method == 'error' and not params.get('willRetry'):
                # A warning may indicate rejected or omitted input.
                raise ValueError(_UNAVAILABLE)
            if method == 'thread/tokenUsage/updated':
                counters = params['tokenUsage']['total']
                usage = {key: counters[name] for key, name in (('input_tokens', 'inputTokens'),
                         ('output_tokens', 'outputTokens')) if type(counters.get(name)) is int and counters[name] >= 0}
            elif method in ('item/started', 'item/completed'):
                item = params['item']
                if item['type'] not in ('userMessage', 'reasoning', 'agentMessage'):
                    raise ValueError(_UNAVAILABLE)
                if method == 'item/completed' and item['type'] == 'userMessage':
                    # The server may add detail to localImage. It must echo
                    # every submitted field in the same item order.
                    echoed = item['content']
                    if (accepted or len(echoed) != len(inputs)
                            or any(actual.get(k) != v for expected, actual in zip(inputs, echoed)
                                   for k, v in expected.items())):
                        raise ValueError(_UNAVAILABLE)
                    accepted = True
                if method == 'item/completed' and item['type'] == 'agentMessage':
                    if answer is not None or item.get('phase') != 'final_answer':
                        raise ValueError(_UNAVAILABLE)
                    answer = item['text']
            elif method == 'turn/completed':
                done = params['turn']
                code = (done.get('error') or {}).get('codexErrorInfo')
                if code == 'contextWindowExceeded':
                    raise ModelContextRejected(usage)
                if code == 'usageLimitExceeded':
                    raise ValueError('openai_codex_usage_quota')
                if (done['id'] != turn or done['status'] != 'completed' or done.get('error')
                        or not accepted or not isinstance(answer, str) or not answer):
                    raise ValueError(_UNAVAILABLE)
                self.check()
                return answer, usage


def media_decision(cli, options, env, cwd, request, model, prompt, media, timeout):
    from .openai_codex import _terminate_process_group

    files, should_stop = media
    if not model or not files or request.images:
        raise ValueError(_UNSUPPORTED)

    def stop():
        return should_stop() or (request.cancel_checker and request.cancel_checker())

    if stop():
        raise ValueError('inference_cancelled')
    try:
        command = [cli, *options, *_options(env), 'app-server', '--stdio']
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              cwd=cwd, start_new_session=True, env=env, bufsize=0) as process:
            try:
                session = _Session(process, stop, timeout)
                thread = session.start(model, {mime.split('/')[0] for mime, _ in files}, cwd)
                inputs = [dict(type='text', text=prompt, text_elements=[])]
                for index, (mime, content) in enumerate(files):
                    suffix = _AUDIO.get(mime) or IMAGE_SUFFIXES.get(mime)
                    if not suffix or not content:
                        raise ValueError(_UNSUPPORTED)
                    path = Path(cwd) / f'input-{index}{suffix}'
                    path.write_bytes(content)
                    inputs.append(dict(type='localAudio' if mime in _AUDIO else 'localImage', path=str(path)))
                return session.decision(thread, inputs, request.output_schema)
            finally:
                _terminate_process_group(process)
    except (OSError, KeyError, AttributeError, TypeError, json.JSONDecodeError, tomllib.TOMLDecodeError):
        raise ValueError(_UNAVAILABLE) from None
