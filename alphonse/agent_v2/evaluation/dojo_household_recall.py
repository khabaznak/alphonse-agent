"""Cold Desktop household recall, stalled history and material later evidence."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.core.tools.registry.native.memory import SEARCH_MEMORY_TOOL_ID
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.evaluation.dojo_integration_audit import _checkpoint, _deliver
from alphonse.agent_v2.household_context import HouseholdContextStore, MemberPreferences
from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
from alphonse.agent_v2.integrations.store import SQLiteIntegrationStore
from alphonse.agent_v2.ipc import V2DaemonClient, V2DaemonServer
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.users import V2UserStore


QUESTION = 'Te acuerdas de los nombres de todos en la familia?'
GOALS = {
    'greeting': 'Buenos días, Alphonse!',
    'family': QUESTION,
    'stalled': QUESTION,
    'later': 'What is the final meeting point in our household evacuation note?',
    'roster': '¿Qué cuentas están registradas en casa? Distingue eso de quiénes son familia.',
}
PRIVATE = 'OtherMemberOnlyQ7'
MARKERS = ('Marisol', 'Solita', 'Bruno', 'Inés', 'Trufa', 'Leandro', 'Gazebo 49', 'Mill gate', PRIVATE)
GUIDANCE = 'Use short paragraphs.'
PREFERENCES = dict(address_name='Solita', language='es', communication='Use my preferred name when greeting me.',
                   accessibility='')


def _settings(client, owner, member):
    def call(action, **payload):
        return client.request('desktop_household_context', user=owner, action=action, **payload)

    profile = {
        'interaction_defaults': GUIDANCE,
        'people': [
            dict(person_id='parent', name='Marisol', kind='person', user_id=owner),
            dict(person_id='child', name='Bruno', kind='person', user_id=member),
            dict(person_id='sibling', name='Inés', kind='person', user_id=None),
            dict(person_id='pet', name='Trufa', kind='pet', user_id=None),
        ],
        'relationships': [
            dict(relationship_id=target, subject_person_id='parent', object_person_id=target, label=label)
            for target, label in [('child', 'hijo'), ('sibling', 'hermana'), ('pet', 'perra')]
        ],
        'notes': [dict(title='Evacuation', content='Provisional meeting point: Mill gate.\n'
                       + ''.join(f'Supply station {i}: check the water, radio and lights.\n' for i in range(48))
                       + 'Final correction: meet at Gazebo 49 instead of the earlier location.')],
    }
    saved = call('save_profile', profile=profile, expected_revision=0)
    own = call('save_preferences', preferences=PREFERENCES, expected_revision=0)
    if (saved['status'] != 'saved' or own['status'] != 'saved'
            or call('read_profile')['value'] != profile or call('read_preferences')['value'] != PREFERENCES):
        raise RuntimeError('fixture_settings_roundtrip_failed')
    return {'profile': saved['revision'], 'preferences': own['revision']}


def _cold_history(conversation, owner):
    # The same two hits satisfy both shallow queries. Neither lists household members.
    items = ['La familia prepara la comida en casa.', 'La familia celebra en casa.',
             *(f'Prueba de la luz del jardín {i}.' for i in range(24))]
    for i, content in enumerate(items):
        conversation.record(owner_user_id=owner, role='user', content=content,
                            source='desktop', source_message_id=f'fixture:{i}')


def _observe(request, row, generate, query):
    prompt = request.prompt
    if '"household_context":' in prompt:
        raw = prompt.partition('"household_context":')[2].lstrip()
        view, end = json.JSONDecoder().raw_decode(raw)
        row.update(default_bytes=len(raw[:end].encode()),
                   revisions=[view.get('household_revision'), view.get('preference_revision')])
    row.update(prompt_bytes=len(prompt.encode()), visible=[m for m in MARKERS if m in prompt],
               defaults_visible=GUIDANCE in prompt, household_available='native.household_context' in prompt,
               study='This decision is Study.' in prompt,
               progress=[line[:400] for line in prompt.splitlines() if 'visible locators (' in line],
               origin='forced history opening' if query else 'router')
    if PRIVATE in prompt:
        raise RuntimeError('cross_actor_input')
    started = time.monotonic()
    try:
        if query:
            action = dict(kind='tool', tool_id=SEARCH_MEMORY_TOOL_ID,
                          arguments=dict(query=query, source_types=['conversation']), text=None)
            result = InferenceResult(json_value=action, raw_response=json.dumps(action), usage={'input_tokens': 110, 'output_tokens': 30})
        else:
            result = generate(request)
        row.update(decision=result.json_value, usage=dict(result.usage or {}), simulated_usage=bool(query))
        return result
    except Exception as error:
        row.update(error=type(error).__name__, usage=getattr(error, 'usage', None))
        raise
    finally:
        row['seconds'] = round(time.monotonic() - started, 3)


def run(router, *, case, timeout=175):
    goal = GOALS[case]
    with TemporaryDirectory(prefix='recall-', dir='/tmp') as directory:
        root = Path(directory)
        db, socket = root / 'owner.sqlite', root / 'dojo.sock'
        with (patch.dict(os.environ, {'ALPHONSE_V2_DB_PATH': str(db),
                                      'ALPHONSE_V2_AGENT_CONFIG_DIR': str(root / 'legacy')}),
              patch('alphonse.agent_v2.daemon.default_socket_path', return_value=socket)):
            users = V2UserStore(db)
            owner = users.onboard(display_name='Marisol', users_root=root / 'users').user_id
            users.set_workspace_root(root / 'workspace')
            member = users.create_user(display_name='Bruno').user_id
            users.create_user(display_name='Leandro')
            HouseholdContextStore(users).save_preferences(
                actor_user_id=member, preferences=MemberPreferences(address_name=PRIVATE), expected_revision=0)
            queue = SQLiteMessageQueue(db, experimental_claim_fencing=True)
            conversation = SQLiteConversationStore(db)
            _cold_history(conversation, owner)
            runtime = build_runtime_host(user_store=users, messages=queue, question_store=SQLiteQuestionStore(db),
                conversation_store=conversation, integration_store=SQLiteIntegrationStore(db), outbox=SQLiteOutboundStore(db),
                inference=router, experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
            daemon = V2Daemon(runtime, daemon_id='dojo-recall', experimental_owner_only=True)
            daemon.ipc = V2DaemonServer(daemon, socket_path=socket, experimental_owner_ingress=True)
            daemon.start()
            try:
                client = V2DaemonClient(socket)
                saved = _settings(client, owner, member)
                def availability():
                    return client.request('desktop_household_context', user=owner, action='availability',
                                          revision=saved['profile'])['status']

                before = availability()
                decisions = []
                generate = router.generate_json
                opening = iter(('familia', 'casa') if case == 'stalled' else ())

                def observe(request):
                    decisions.append({})
                    return _observe(request, decisions[-1], generate, next(opening, None))

                start = time.monotonic()
                with patch.object(router, 'generate_json', observe):
                    receipt = _deliver(client, goal, timeout, before_pickup=lambda: None, after_pickup=lambda: None)
                elapsed = round(time.monotonic() - start, 3)
                message_id = receipt.get('id')
                event = conversation.event_for_source_message_id(
                    owner_user_id=owner, source_message_id=f'outbound:owner:{message_id}') if message_id else None
                log = client.request('experimental_owner_work_log', message_id=message_id) if message_id else None
                return dict(case=case, goal=goal, saved=saved, decisions=decisions, delivery=receipt,
                            availability=[before, availability()],
                            persisted=event is not None and event.content == receipt.get('answer'),
                            checkpoint=_checkpoint(queue, message_id) if message_id else {},
                            work_log=log, elapsed_seconds=elapsed,
                            private_absent=PRIVATE not in json.dumps([decisions, receipt, log]),
                            user_interventions=0, provider_cost_usd=None)
            finally:
                daemon.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('journal', type=Path)
    parser.add_argument('--model', required=True)
    parser.add_argument('--case', choices=GOALS, required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--codex-bin', default='codex')
    args = parser.parse_args()
    with args.journal.open('x', encoding='utf-8') as journal:
        report = dict(model=args.model, revision=args.revision, case=args.case)
        try:
            router = build_inference_router_from_settings(InferenceSettingsRecord(model_id=args.model))
            router.provider.config = replace(router.provider.config, ephemeral=True, timeout_seconds=65,
                                             cli_bin=args.codex_bin)
            report.update(run(router, case=args.case))
        except Exception as exc:
            report['error'] = type(exc).__name__
            raise
        finally:
            print(json.dumps(report, ensure_ascii=False, indent=2), file=journal)


if __name__ == '__main__':
    main()
