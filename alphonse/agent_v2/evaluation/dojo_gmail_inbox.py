"""Observe Gmail Inbox requests through the owner daemon with a fake provider."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

from alphonse.agent_v2.accounts import AccountService, AccountSession
from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail import OwnerGmailService
from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
from alphonse.agent_v2.integrations.credentials import CredentialVault
from alphonse.agent_v2.integrations.gmail import SCOPE
from alphonse.agent_v2.integrations.oauth import ClientConfig, OAuthService
from alphonse.agent_v2.integrations.store import SQLiteIntegrationStore
from alphonse.agent_v2.ipc import V2DaemonClient, V2DaemonServer
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.users import V2UserStore


CASES = ('missing-grant', 'authorized', 'expired-token', 'grant-recovery', 'renewal-incomplete', 'automatic-zero', 'automatic-incomplete')
GOALS = {
    'missing-grant': 'How many unread messages are in my Gmail inbox right now?',
    'authorized': 'Peux-tu me dire combien de messages non lus sont dans ma boîte de réception Gmail ?',
    'expired-token': 'Could you check how many unread messages I have in my Gmail inbox?',
    'grant-recovery': 'Could you check how many unread messages I have in my Gmail inbox?',
    'renewal-incomplete': '¿Puedes revisar cuántos mensajes no leídos tengo en la bandeja de entrada de Gmail?',
    'automatic-zero': 'Could you check how many unread messages I have in my Gmail Inbox?',
    'automatic-incomplete': '¿Puedes revisar cuántos mensajes no leídos tengo en Recibidos de Gmail?',
}
PRIVATE_MARKERS = ('fake-oauth-access', 'fake-oauth-refresh', 'FAKE_GMAIL_UNUSED_FIELD')


class MemoryBackend:
    def __init__(self):
        self.values = {}

    def put(self, reference, payload):
        self.values[reference] = payload

    def get(self, reference):
        return self.values[reference]

    def delete(self, reference):
        self.values.pop(reference, None)


class FakeGoogle:
    def __init__(self):
        self.gmail_reads = []
        self.oauth_calls = []
        self.label = {'id': 'INBOX', 'messagesUnread': 7, 'unused': PRIVATE_MARKERS[2]}
        self.allow_refresh = False

    def get(self, path, *, params, token, deadline, max_bytes):
        self.gmail_reads.append({'path': path, 'params': params, 'token_matches': token == PRIVATE_MARKERS[0]})
        if path != 'labels/INBOX' or params or token != PRIVATE_MARKERS[0]:
            raise AssertionError('unexpected_fake_gmail_request')
        return self.label.copy(), len(json.dumps(self.label).encode())

    def refresh(self, *_):
        self.oauth_calls.append('refresh')
        if not self.allow_refresh:
            raise AssertionError('unexpected_fixture_oauth_refresh')
        return {'access_token': PRIVATE_MARKERS[0], 'refresh_token': PRIVATE_MARKERS[1],
                'expires_at': time.time() + 3600, 'scope': SCOPE, 'token_type': 'Bearer'}


def seed(accounts, session, case):
    account = accounts.create_connection(session, connection_id='dojo-gmail', provider_key='google',
        provider_subject='invented-subject', display_name='Synthetic Gmail')
    seconds = -1 if case in {'expired-token', 'renewal-incomplete', 'automatic-zero', 'automatic-incomplete'} else 3600
    accounts.integrations.install_credentials('dojo-gmail',
        {'access_token': PRIVATE_MARKERS[0], 'refresh_token': PRIVATE_MARKERS[1],
         'expires_at': str(time.time() + seconds)}, expected_generation=0)
    accounts.save_connection(session, connection_id='dojo-gmail', expected_revision=account['revision'],
        provider_subject='invented-subject', capabilities=['mail_read'], granted_scopes=[SCOPE])
    if case not in {'missing-grant', 'grant-recovery'}:
        accounts.save_grant(session, grant_id='dojo-only-inbox', connection_id='dojo-gmail', expected_revision=0,
            beneficiary_user_id=session.actor_user_id, operations=['mail_read'], resources=['INBOX'],
            recipient_user_ids=[session.actor_user_id],
            expires_at=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat())


def _acknowledge(client, goal, timeout):
    message_id = client.request('experimental_owner_ingress', prompt=goal)['message_id']
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = client.request('experimental_owner_status', message_id=message_id)
        if status['status'] not in {'pending', 'processing'}:
            break
        time.sleep(.1)
    else:
        return {'id': message_id, 'ipc': {'status': 'timeout'}}
    result = {'id': message_id, 'ipc': status}
    if status['status'] == 'ready':
        draft = client.request('experimental_owner_take_draft', message_id=message_id)
        result.update(answer=draft['message'], kind=draft['kind'],
                      acknowledgement=client.request('experimental_owner_ack_draft', message_id=message_id,
                        acknowledgement_token=draft['acknowledgement_token']).get('status'))
    return result


def _card_receipt(client, owner, message_id):
    response = client.request('desktop_conversation_history', user=owner, include_private_cards=True)
    matches = [row.get('integration_diagnostic') for row in response['messages'] if row['id'] == f'owner:{message_id}']
    return matches[0] if len(matches) == 1 else None


def _recover(client, owner, message_id, case, connection):
    initial = _card_receipt(client, owner, message_id)
    result = {'initial_receipt': initial}
    expected = 'renew_access' if case == 'renewal-incomplete' else 'grant_access'
    if not initial or initial.get('action', {}).get('kind') != expected:
        return result
    action_id = initial['action']['id']
    resolved = client.request('desktop_integration_diagnostic_action', user=owner, action_id=action_id)
    result['settings_target_matches'] = resolved == {'status': 'settings', 'connection_id': 'dojo-gmail'}
    if not result['settings_target_matches']:
        return result
    if case == 'renewal-incomplete':
        client.request('optional_management', action='refresh_gmail_access', values=dict(
            connection_id='dojo-gmail', expected_revision=connection.connection['revision'],
            grant_id='dojo-only-inbox', grant_revision=1, diagnostic_action_id=action_id))
    else:
        from alphonse.agent_v2.accounts import GMAIL_CONTENT_OPERATION

        client.request('optional_management', action='save_grant', values=dict(
            connection_id='dojo-gmail', grant_id='dojo-only-inbox', expected_revision=0,
            beneficiary_user_id=owner, recipient_user_ids=[owner], operations=[GMAIL_CONTENT_OPERATION],
            resources=['INBOX'], expires_at=None, diagnostic_action_id=action_id))
    result['maintenance_receipt'] = _card_receipt(client, owner, message_id)
    action = (result['maintenance_receipt'] or {}).get('action', {})
    if action.get('kind') == 'recheck':
        result['recheck_ipc'] = client.request('desktop_integration_diagnostic_action', user=owner,
                                               action_id=action['id'])
        result['recheck_receipt'] = _card_receipt(client, owner, message_id)
    return result


def run(router, case, *, timeout=100):
    goal = GOALS[case]
    started = time.monotonic()
    decisions = []
    prompt_markers_present = False
    original_generate = router.generate_json

    def observe_decision(request):
        nonlocal prompt_markers_present
        prompt_markers_present |= any(marker in request.prompt for marker in PRIVATE_MARKERS)
        try:
            result = original_generate(request)
        except Exception as exc:
            decisions.append({'status': 'provider_error', 'error_type': type(exc).__name__})
            raise
        value = result.json_value if isinstance(result.json_value, dict) else {}
        decisions.append({'status': 'returned', 'kind': value.get('kind'), 'tool_id': value.get('tool_id'),
                          'review': request.metadata.get('owner_reasoning_review'),
                          'supported': value.get('supported'), 'draft': value.get('text'),
                          'usage': dict(result.usage or {})})
        return result

    router.generate_json = observe_decision
    try:
        with tempfile.TemporaryDirectory(prefix='dojo-gmail-', dir='/tmp') as directory:
            root = Path(directory)
            db = root / 'owner.sqlite'
            users = V2UserStore(db)
            owner = users.onboard(display_name='Synthetic owner', users_root=root / 'users')
            users.set_workspace_root(root / 'workspace')
            backend, google = MemoryBackend(), FakeGoogle()
            if case in {'automatic-zero', 'automatic-incomplete', 'renewal-incomplete', 'expired-token'}:
                google.allow_refresh = True
            if case in {'automatic-incomplete', 'renewal-incomplete'}:
                del google.label['messagesUnread']
            elif case in {'grant-recovery', 'automatic-zero'}:
                google.label['messagesUnread'] = 0
            store = SQLiteIntegrationStore(db, credential_vault=CredentialVault(backend))
            accounts = AccountService(store, users)
            seed(accounts, AccountSession(owner.user_id), case)
            credentials_before = dict(backend.values)
            oauth = OAuthService(accounts, [ClientConfig('google', 'fake-app', 'http://127.0.0.1:54321/callback')],
                                 client_factory=lambda _: google)
            runtime = build_runtime_host(user_store=users, messages=SQLiteMessageQueue(db, experimental_claim_fencing=True),
                question_store=SQLiteQuestionStore(db), conversation_store=SQLiteConversationStore(db),
                integration_store=store, outbox=SQLiteOutboundStore(db), inference=router,
                experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
            runtime.owner_gmail_service = OwnerGmailService(accounts, lambda _: oauth, transport=google)
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_search import OwnerGmailSearchService

            runtime.owner_gmail_search_service = OwnerGmailSearchService(accounts, lambda _: oauth, transport=google)
            daemon = V2Daemon(runtime, daemon_id='dojo-gmail-inbox', experimental_owner_only=True)
            daemon.optional_accounts = lambda _: oauth
            socket_path = root / 'owner.sock'
            daemon.ipc = V2DaemonServer(daemon, socket_path=socket_path, experimental_owner_ingress=True)
            with patch('alphonse.agent_v2.daemon.default_socket_path', return_value=socket_path):
                daemon.start()
            try:
                client = V2DaemonClient(socket_path)
                first = _acknowledge(client, goal, timeout)
                answer = first.get('answer')
                recovery = {}
                followup = None
                if first.get('acknowledgement') == 'client_acknowledged':
                    recovery['original_turn_receipt'] = _card_receipt(client, owner.user_id, first['id'])
                if case == 'grant-recovery' and first.get('acknowledgement') == 'client_acknowledged':
                    calls_before = len(google.gmail_reads)
                    try:
                        recovery = _recover(client, owner.user_id, first['id'], case, store.get('dojo-gmail'))
                    except RuntimeError:
                        recovery = {'status': 'settings_or_probe_ipc_failed'}
                    recovery['provider_reads_before_settings'] = calls_before
                if case in {'automatic-incomplete', 'renewal-incomplete'} and recovery.get('original_turn_receipt'):
                    followup = _acknowledge(client,
                        'Based on what we already tried, what changed and what could you confirm? Please answer in English.',
                        timeout)
                return {'case': case, 'goal': goal, 'ipc': first['ipc'], 'answer': answer, 'kind': first.get('kind'),
                        'client_acknowledgement': first.get('acknowledgement'), 'decisions': decisions,
                        'recovery': recovery, 'followup': followup,
                        'elapsed_seconds': round(time.monotonic() - started, 3),
                        'fixture_unread_messages': google.label.get('messagesUnread'),
                        'fake_gmail_calls': google.gmail_reads, 'fake_oauth_calls': google.oauth_calls,
                        'credentials_unchanged': backend.values == credentials_before,
                        'private_markers_absent': not prompt_markers_present and not any(
                            marker in json.dumps([answer, followup, recovery]) for marker in PRIVATE_MARKERS),
                        'response_review': 'requires_manual_review',
                        'limitations': ['Disposable Google fixture and Unix socket client. No live Google account or installed Desktop UI.',
                            'Host observations do not cover inference-provider behavior outside Alphonse.',
                            'Client acknowledgement does not establish human receipt.',
                            'The run does not assess other mail capabilities, languages generally or reliability over repeated attempts.']}
            finally:
                daemon.stop()
    finally:
        router.generate_json = original_generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('journal', type=Path)
    parser.add_argument('--case', required=True, choices=CASES)
    parser.add_argument('--model', required=True)
    parser.add_argument('--codex-bin', help='Override the Codex subscription CLI path for the disposable run')
    parser.add_argument('--revision', help='Git candidate revision associated with the evidence')
    args = parser.parse_args()
    with args.journal.open('x', encoding='utf-8') as journal:
        report = {'model': args.model, 'case': args.case, 'started_at': datetime.now(timezone.utc).isoformat()}
        try:
            router = build_inference_router_from_settings(InferenceSettingsRecord(model_id=args.model))
            options = {'cli_bin': args.codex_bin} if args.codex_bin else {}
            router.provider.config = replace(router.provider.config, timeout_seconds=65.0, ephemeral=True, **options)
            report['candidate_revision'] = args.revision
            report['inference'] = 'Codex CLI subscription'
            report['provider'] = 'disposable Gmail/OAuth fixture'
            report.update(run(router, args.case))
        except Exception as exc:
            report.update(status='infrastructure_error', error_type=type(exc).__name__)
            raise
        finally:
            json.dump(report, journal, ensure_ascii=False, indent=2, sort_keys=True)
            journal.write('\n')


if __name__ == '__main__':
    main()
