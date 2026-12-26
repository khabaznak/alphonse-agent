"""Revoke a disposable grant after the revision review returns and before commit.

Uses the real daemon and simulated Telegram. Supply --model for configured
inference. Without it the accelerated scripted run tests recovery mechanics.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

from alphonse.agent_v2.core.inference.models import ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop.owner_reminder_grants import manage_grants
from alphonse.agent_v2.evaluation import dojo_reminder_load as load
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo


class ScriptedRevision(load.Script):
    def decide(self, request):
        decision = super().decide(request)
        if decision.get('kind') == 'tool':
            decision['reply_language'] = 'es-MX'
        return decision


def run(emit, *, model=None):
    session = None
    proposed = revoked = False
    daemon = dojo.V2Daemon

    def capture(runtime, **kwargs):
        nonlocal session
        session = runtime.queue
        if model:
            return daemon(runtime, **kwargs)
        return provider.daemon(runtime, **kwargs)

    def observe(event):
        nonlocal proposed, revoked
        emit(event)
        if event['event'] != 'model_decision' or revoked:
            return
        if event.get('tool_id') == 'native.scheduled_task':
            proposed = (event.get('arguments') or {}).get('operation') == 'revise'
        if (proposed and event.get('review') == 'schedule_scope'
                and event.get('supported') is True and event.get('wording_ok') is True):
            grant, = manage_grants(session, dict(action='list'))['destinations']
            changed = manage_grants(session, dict(action='revoke', destination=grant['destination'],
                                                   version=grant['version']))
            revoked = True
            emit(dict(event='revoked', at=load.now().isoformat(), cancelled=changed['cancelled']))

    with ExitStack() as stack:
        if not model:
            provider = ScriptedRevision(load.Trial('revision', 'review', delay=0))
            router = InferenceRouter(provider=provider, default_profile=ModelProfile('test', 'fixture', 'offline'))
            stack.enter_context(patch.object(dojo, 'build_inference_router_from_settings', return_value=router))
        stack.enter_context(patch.object(dojo, 'V2Daemon', capture))
        result = dojo.run(model or 'offline', observe, case='revision', timeout=240 if model else 16)
    return dict(result, revocation_exercised=revoked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model')
    parser.add_argument('--journal', required=True, type=Path)
    args = parser.parse_args()
    with args.journal.open('x', encoding='utf-8') as out:
        def emit(row):
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
        emit(dict(event='started', case='revision_revocation', model=args.model or 'offline'))
        result = run(emit, model=args.model)
        emit(dict(event='finished', **result))
        if not result['revocation_exercised']:
            raise SystemExit('No approved revision reached the revocation point.')


if __name__ == '__main__':
    main()
