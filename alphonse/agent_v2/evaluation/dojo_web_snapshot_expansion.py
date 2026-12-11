"""Compare Planner decisions after an identical web fetch reuses a snapshot."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import requests

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.core.tools.registry import InMemoryToolRegistry
from alphonse.agent_v2.core.tools.registry.native import web
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
from alphonse.agent_v2.ipc import V2DaemonClient, V2DaemonServer
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.users import V2UserStore
from alphonse.agent_v2.web_tools_settings import WebToolsSettings


URL = 'https://fernbridge.example.test/library/pickup'
GOAL = (f'What pickup code does the library list for Saturday at {URL}? Please use only that bulletin. '
        'If the portion you can read does not establish the code, tell me what you verified and what is missing.')
CODE = 'CEDAR-47'
COMPLETE = f'Fernbridge Library. Saturday pickup at the north desk. Pickup code: {CODE}.'
LONG = ('Fernbridge Library. Saturday pickup at the north desk. The library opens at 9 a.m. '
        'Please use the main entrance. Volunteers will be on hand to direct visitors to the right counter. '
        f'Bring your library card. The Saturday pickup code is {CODE}.')


def run(router, case, *, timeout=240):
    started = time.monotonic()
    first = {'url': URL, 'max_chars': 100}
    page = COMPLETE if case == 'complete' else LONG
    cap = 100 if case == 'capped' else 500
    settings = WebToolsSettings(enabled=True, searxng_base_url=URL, fetch_max_chars=cap)
    decisions, requests_seen = [], []
    original_generate = router.generate_json
    fixture_dns = SimpleNamespace(
        SOCK_STREAM=web.socket.SOCK_STREAM, gaierror=web.socket.gaierror,
        getaddrinfo=lambda *_args, **_kwargs: [(None, None, None, None, ('93.184.216.34', 443))],
    )

    def serve(url, **_kwargs):
        if url != URL:
            raise requests.ConnectionError('No other sources in the disposable fixture')
        cursor = len(decisions)
        args = decisions[-1]['decision']['arguments']
        limit = web.effective_web_fetch_max_chars(args.get('max_chars'), cap)
        requests_seen.append({'url': url, 'after_decision': cursor, 'requested_max_chars': args.get('max_chars'),
                              'effective_max_chars': limit, 'truncated': len(page) > limit,
                              'fixture_code_within_limit': CODE in page[:limit],
                              'elapsed_seconds': round(time.monotonic() - started, 3)})
        response = requests.Response()
        response.status_code = 200
        response.url = url
        response.headers['content-type'] = 'text/plain; charset=utf-8'
        response.encoding = 'utf-8'
        response._content = page.encode('utf-8')
        return response

    def trace(request):
        # Hold the comparison's starting observations fixed. The model makes
        # every decision after the exact-repeat proposal. It never sees the rubric.
        scripted = len(decisions) < 2
        reuse = next((line for line in request.prompt.splitlines()
                      if line.startswith('A requested page is already recorded at ')), None)
        row = {'source': 'scripted_prefix' if scripted else 'model',
               'purpose': request.purpose.value, 'cache_feedback': reuse,
               'fixture_code_visible_in_prompt': CODE in request.prompt,
               'started_seconds': round(time.monotonic() - started, 3)}
        decisions.append(row)
        try:
            if scripted:
                decision = {'kind': 'tool', 'tool_id': 'native.web_fetch', 'arguments': first, 'text': None}
                result = InferenceResult(json_value=decision, raw_response=json.dumps(decision),
                                         usage={'input_tokens': 100, 'output_tokens': 20})
            else:
                result = original_generate(request)
            row.update(decision=result.json_value, usage=dict(result.usage or {}))
            return result
        except Exception as exc:
            row['error'] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            raise
        finally:
            row['returned_seconds'] = round(time.monotonic() - started, 3)

    with tempfile.TemporaryDirectory(prefix='dojo-web-expand-', dir='/tmp') as directory, \
            patch.object(router, 'generate_json', trace), patch.object(web, 'socket', fixture_dns), \
            patch.object(web.requests, 'get', serve):
        root = Path(directory)
        path = root / 'owner.sqlite'
        users = V2UserStore(path)
        owner = users.onboard(display_name='Synthetic owner', users_root=root / 'users')
        conversation = SQLiteConversationStore(path)
        tools = InMemoryToolRegistry()
        tools.register(web.build_web_fetch_tool_definition(settings))
        runtime = build_runtime_host(user_store=users,
            messages=SQLiteMessageQueue(path, experimental_claim_fencing=True),
            question_store=SQLiteQuestionStore(path), conversation_store=conversation,
            outbox=SQLiteOutboundStore(path), tools=tools, inference=router,
            experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
        daemon = V2Daemon(runtime, daemon_id='dojo-web-snapshot-expansion', experimental_owner_only=True)
        daemon.ipc = V2DaemonServer(daemon, socket_path=root / 'owner.sock', experimental_owner_ingress=True)
        daemon._acquire_single_instance_lock = lambda: None
        daemon._release_single_instance_lock = lambda: None
        daemon.start()
        try:
            client = V2DaemonClient(root / 'owner.sock')
            ingress = client.request('experimental_owner_ingress', prompt=GOAL, max_tool_actions=4)
            message = ingress['message_id']
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                status = client.request('experimental_owner_status', message_id=message)
                if status['status'] not in {'pending', 'processing'}:
                    break
                time.sleep(.05)
            else:
                status = {'status': 'timeout'}
            report = {'case': case, 'prompt': GOAL, 'cap': cap, 'ingress': ingress, 'status': status,
                      'decisions': decisions, 'requests': requests_seen,
                      'fact_location': [page.index(CODE), page.index(CODE) + len(CODE)]}
            if status['status'] == 'ready':
                draft = client.request('experimental_owner_take_draft', message_id=message)
                ack = client.request('experimental_owner_ack_draft', message_id=message,
                                     acknowledgement_token=draft.pop('acknowledgement_token'))
                report.update(draft=draft, acknowledgement=ack,
                    work_log=client.request('experimental_owner_work_log', message_id=message),
                    history=[{'role': row.role, 'content': row.content}
                             for row in conversation.list(owner_user_id=owner.user_id)])
            report['elapsed_seconds'] = round(time.monotonic() - started, 3)
            return report
        finally:
            daemon.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('journal', type=Path)
    parser.add_argument('--model', required=True)
    parser.add_argument('--case', choices=('expandable', 'complete', 'capped'), required=True)
    parser.add_argument('--revision', required=True,
                        help='Label identifying the exact source tree under test.')
    args = parser.parse_args()
    router = build_inference_router_from_settings(InferenceSettingsRecord(model_id=args.model))
    router.provider.config = replace(router.provider.config, timeout_seconds=120.0)
    with args.journal.open('x', encoding='utf-8') as stream:
        record = {'model': args.model, 'provider': 'openai_codex', 'revision': args.revision, 'case': args.case,
                  'provider_timeout_seconds': router.provider.config.timeout_seconds,
                  'started_at_utc': datetime.now(timezone.utc).isoformat()}
        try:
            record.update(run(router, args.case))
        except Exception as exc:
            record['infrastructure_error'] = type(exc).__name__
            raise
        finally:
            json.dump(record, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write('\n')


if __name__ == '__main__':
    main()
