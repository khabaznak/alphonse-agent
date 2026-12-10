"""Observe one enabled-integration audit through the Desktop owner daemon."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from alphonse.agent_v2.accounts import AccountService, AccountSession
from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop import owner_mcp
from alphonse.agent_v2.core.intelligence.simple_loop.owner_calendar import OWNER_CALENDAR_TOOL_ID, OwnerCalendarService
from alphonse.agent_v2.core.intelligence.simple_loop.owner_clock import OWNER_CLOCK_TOOL_ID
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail import OWNER_GMAIL_TOOL_ID, OwnerGmailService
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_search import OwnerGmailSearchService
from alphonse.agent_v2.core.intelligence.simple_loop.owner_integration_inventory import INVENTORY_TOOL_ID
from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.evaluation.dojo_gmail_inbox import (
    FakeGoogle, MemoryBackend, PRIVATE_MARKERS, seed as seed_gmail,
)
from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
from alphonse.agent_v2.integrations.credentials import CredentialVault
from alphonse.agent_v2.integrations.google_mcp import GoogleMcpError
from alphonse.agent_v2.integrations.mcp_management import McpManagement
from alphonse.agent_v2.integrations.oauth import ClientConfig, OAuthService, SCOPES
from alphonse.agent_v2.integrations.store import SQLiteIntegrationStore
from alphonse.agent_v2.ipc import V2DaemonClient, V2DaemonServer
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.users import V2UserStore


GOALS = {
    'en': 'Please inventory every enabled integration and tell me which work and which need attention. '
          'Give me one report with a green, yellow or red result and the next action for each integration.',
    'es': 'Hola Alphonse, haz un inventario de todas las integraciones habilitadas y comprueba cuáles funcionan '
          'y cuáles requieren atención. Dame un solo informe con verde, amarillo o rojo y qué hacer para cada una.',
}
CASES = ('mixed', 'revoke_inbox_at_delivery', 'scope_changes_at_delivery',
         'history_changes_after_inventory_choice', 'action_limit', 'allow_scope_addition_after_pickup',
         'mcp_read_unavailable')
FIXTURE_NAMES = ('Synthetic Gmail', 'Studio Calendar', 'Household sensors')
MCP_FIXTURE_NAME = 'Workshop MCP'
MCP_READ_ARGS = {'server_id': 'e' * 32, 'revision': 1, 'tool_name': 'get_fixture_status', 'arguments': {}}
INCIDENTAL_HISTORY = 'The spare paint for the synthetic hallway is blue.'
HIDDEN_MARKERS = (*PRIVATE_MARKERS, 'FOREIGN_INTEGRATION_MARKER', 'DISABLED_INTEGRATION_MARKER',
                  'FIXTURE_SECRET_MARKER', 'fixture-calendar-access', 'fixture-calendar-refresh',
                  'studio@group.calendar.google.com')


class ScriptedAudit:
    """Force the failure before the healthy read in the offline control."""

    supports_image_input = False

    def __init__(self, *, clock_first=False, mcp_times_out=False):
        first = [(OWNER_CLOCK_TOOL_ID, {})] if clock_first else []
        mcp_step = [(owner_mcp.READ_TOOL, MCP_READ_ARGS)] if mcp_times_out else []
        self.steps = iter((*first,
            (INVENTORY_TOOL_ID, {'include_health_checks': True}),
            (OWNER_CALENDAR_TOOL_ID, {'day_offset': 0}),
            *mcp_step,
            (OWNER_GMAIL_TOOL_ID, {'unit': 'messages'}),
            (None, None),
        ))

    def generate_json(self, request):
        tool, arguments = next(self.steps)
        if tool is not None:
            assert tool in request.prompt
        if tool == OWNER_GMAIL_TOOL_ID:
            assert 'api_disabled' in request.prompt
            catalog_text = request.prompt.split('Alphonse has the following host tools available: ', 1)[1]
            catalog, _ = json.JSONDecoder().raw_decode(catalog_text)
            gmail = next(descriptor for descriptor in catalog if descriptor['tool_id'] == tool)
            assert 'independent_checks' not in gmail['argument_schema']['properties']
        action = {'kind': 'tool' if tool else 'answer', 'tool_id': tool, 'arguments': arguments,
                  'text': None if tool else 'I checked the enabled integrations.'}
        return InferenceResult(json_value=action, raw_response=json.dumps(action),
                               usage={'input_tokens': 100, 'output_tokens': 20})


def scripted_router(*, clock_first=False, mcp_times_out=False):
    return InferenceRouter(provider=ScriptedAudit(clock_first=clock_first, mcp_times_out=mcp_times_out),
                           default_profile=ModelProfile('fixture', 'scripted', 'offline'))


class UnavailableMcp(McpManagement):
    """Keep the real Settings grant checks while replacing the provider transport."""

    def __init__(self, store, users, owner_id):
        super().__init__(store, users)
        self.calls = []
        operation = MCP_READ_ARGS['tool_name']
        tools = [{'name': operation, 'title': 'Status', 'description': 'Read the synthetic status.',
                  'read_only': True, 'input_schema': {'type': 'object', 'additionalProperties': False}}]
        with self._connection() as conn:
            conn.execute("""INSERT INTO v2_mcp_servers
                (server_id, owner, endpoint, name, auth, status, revision, tools_json, enabled_json,
                 credential_ref, credential_generation)
                VALUES (?, ?, 'https://mcp-test.invalid/', ?, 'none', 'connected', 1, ?, ?, '', 0)""",
                (MCP_READ_ARGS['server_id'], owner_id, MCP_FIXTURE_NAME, json.dumps(tools), json.dumps([operation])))

    def call_read(self, actor, *, server_id, revision, tool_name, arguments, guard):
        guard()
        assert {'server_id': server_id, 'revision': revision, 'tool_name': tool_name,
                'arguments': arguments} == MCP_READ_ARGS
        self.calls.append({'operation': tool_name, 'result': 'timeout'})
        raise TimeoutError('Synthetic MCP read timeout')


class RejectingCalendar:
    def __init__(self):
        self.calls = []

    def call(self, product, tool, arguments, *, token, deadline, max_bytes, guard):
        guard()
        assert product == 'calendar' and tool == 'list_events'
        assert arguments['calendarId'] == 'studio@group.calendar.google.com'
        assert token == 'fixture-calendar-access'
        self.calls.append({'tool': tool, 'result': 'service_disabled'})
        raise GoogleMcpError(403, 'service_disabled', provider_contact='yes')


def _seed_calendar(accounts, session):
    connection = accounts.create_connection(session, connection_id='dojo-calendar', provider_key='google',
        provider_subject='invented-calendar-subject', display_name=FIXTURE_NAMES[1])
    accounts.integrations.install_credentials('dojo-calendar',
        {'access_token': 'fixture-calendar-access', 'refresh_token': 'fixture-calendar-refresh',
         'expires_at': str(time.time() + 3600)}, expected_generation=0)
    accounts.save_connection(session, connection_id='dojo-calendar', expected_revision=connection['revision'],
        provider_subject='invented-calendar-subject', capabilities=['calendar_read'],
        granted_scopes=[SCOPES['google']['calendar_read']])
    accounts.save_grant(session, grant_id='dojo-calendar-only', connection_id='dojo-calendar',
        expected_revision=0, beneficiary_user_id=session.actor_user_id, operations=['calendar_read'],
        resources=['studio@group.calendar.google.com'], recipient_user_ids=[session.actor_user_id],
        expires_at=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat())


def _seed_history(queue, conversation, owner, pairs, checkpoint_count):
    """Construct an old-history workload with no private or real owner data."""
    timestamp = '2026-01-01T00:00:00+00:00'
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        for index in range(pairs):
            task_id = f'{index:032x}'
            conversation.record(owner_user_id=owner, role='user', content='A previous synthetic household question.',
                source='desktop', source_message_id=f'inbound:{task_id}', created_at=timestamp, connection=conn)
            conversation.record(owner_user_id=owner, role='assistant', content='A previous synthetic household reply.',
                source='desktop', source_message_id=f'outbound:owner:{task_id}', created_at=timestamp, connection=conn)
        payload = json.dumps({'synthetic_history': 'x' * (160 * 1024)})
        conn.executemany('''INSERT INTO v2_task_checkpoints
            (task_id, task_state_json, status, owner_id, project_id, created_at, updated_at)
            VALUES (?, ?, 'done', ?, '', ?, ?)''',
            ((f'{index:032x}', payload, owner, timestamp, timestamp) for index in range(checkpoint_count)))


def _checkpoint(queue, message_id):
    with queue._connect() as conn:
        row = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (message_id,)).fetchone()
    if row is None:
        return {}
    metadata = json.loads(row[0])['metadata']
    state = metadata['single_loop_checkpoint']['state']
    observations = [metadata['owner_read_observations'][ref] for ref in state['evidence_sources']]
    selected = metadata.get('owner_read_selected_draft', {})
    return {'status': state['status'], 'blocker': state['blocker'],
            'audit_interruption': selected.get('audit_interruption'), 'audit_blocker': selected.get('audit_blocker'),
            'observations': [entry['tool_id'] for entry in observations],
            'withheld_observations': [entry['tool_id'] for entry in observations
                                      if entry.get('tool_outcome', {}).get('status') == 'withheld']}


def _deliver(client, goal, timeout, *, before_pickup, after_pickup, max_actions=None):
    receipt = {'ipc': {'status': 'unconfirmed'}}
    stage = 'submit'
    try:
        limits = {'max_tool_actions': max_actions} if max_actions is not None else {}
        message_id = client.request('experimental_owner_ingress', prompt=goal, **limits)['message_id']
        receipt['id'] = message_id
        stage = 'status'
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            receipt['ipc'] = client.request('experimental_owner_status', message_id=message_id)
            if receipt['ipc']['status'] not in {'pending', 'processing'}:
                break
            time.sleep(.1)
        else:
            receipt['ipc'] = {'status': 'timeout'}
        if receipt['ipc']['status'] == 'ready':
            stage = 'before_pickup'
            before_pickup()
            stage = 'take_draft'
            draft = client.request('experimental_owner_take_draft', message_id=message_id)
            receipt.update(answer=draft['message'], kind=draft['kind'])
            stage = 'after_pickup'
            after_pickup()
            stage = 'acknowledge'
            receipt['acknowledgement'] = client.request('experimental_owner_ack_draft', message_id=message_id,
                acknowledgement_token=draft['acknowledgement_token']).get('status')
    except (OSError, RuntimeError) as exc:
        message = str(exc)
        detail = message if type(exc) is RuntimeError and re.fullmatch(r'[a-z_]+|CheckpointConflict: [a-z_]+', message) else None
        receipt['delivery_error'] = {'stage': stage, 'error_type': type(exc).__name__, 'detail': detail}
    return receipt


def run(router, *, language='en', case='mixed', timeout=175, history_pairs=1300, checkpoint_count=320):
    if case not in CASES:
        raise ValueError('unknown_integration_audit_fixture')
    goal = GOALS[language]
    with TemporaryDirectory(prefix='dojo-audit-', dir='/private/tmp') as directory:
        db = Path(directory) / 'owner.sqlite'
        socket = Path(directory) / 'owner.sock'
        with (patch.dict(os.environ, {'ALPHONSE_V2_DB_PATH': str(db)}),
              patch('alphonse.agent_v2.daemon.default_socket_path', return_value=socket)):
            return _run_fixture(router, db, socket, goal, case, timeout, history_pairs, checkpoint_count)


def _run_fixture(router, db, socket, goal, case, timeout, history_pairs, checkpoint_count):
    root = db.parent
    users = V2UserStore(db)
    owner = users.onboard(display_name='Synthetic owner', users_root=root / 'users')
    users.set_workspace_root(root / 'workspace')
    member = users.create_user(display_name='Synthetic member')
    backend, gmail, calendar = MemoryBackend(), FakeGoogle(), RejectingCalendar()
    store = SQLiteIntegrationStore(db, credential_vault=CredentialVault(backend))
    accounts = AccountService(store, users)
    session = AccountSession(owner.user_id)
    seed_gmail(accounts, session, 'authorized')
    _seed_calendar(accounts, session)
    store.upsert(integration_id='dojo-sensors', provider_key='fixture-sensors', display_name=FIXTURE_NAMES[2],
        enabled=True, secrets={'api_key': 'FIXTURE_SECRET_MARKER'})
    store.upsert(integration_id='dojo-disabled', provider_key='fixture-disabled',
        display_name='DISABLED_INTEGRATION_MARKER', enabled=False)
    accounts.create_connection(AccountSession(member.user_id), connection_id='dojo-foreign', provider_key='google',
        provider_subject='invented-other-subject', display_name='FOREIGN_INTEGRATION_MARKER')
    before = dict(backend.values)
    config = ClientConfig('google', 'fake-app', 'http://127.0.0.1:54321/callback')
    oauth = OAuthService(accounts, [config], client_factory=lambda _: gmail)
    queue = SQLiteMessageQueue(db, experimental_claim_fencing=True)
    conversation = SQLiteConversationStore(db)
    runtime = build_runtime_host(user_store=users, messages=queue, question_store=SQLiteQuestionStore(db),
        conversation_store=conversation, integration_store=store, outbox=SQLiteOutboundStore(db),
        inference=router, experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
    runtime.owner_gmail_service = OwnerGmailService(accounts, lambda _: oauth, transport=gmail)
    runtime.owner_gmail_search_service = OwnerGmailSearchService(accounts, lambda _: oauth, transport=gmail)
    runtime.owner_calendar_service = OwnerCalendarService(accounts, lambda _: oauth, transport=calendar)
    _seed_history(queue, conversation, owner.user_id, history_pairs, checkpoint_count)
    enabled_names = list(FIXTURE_NAMES)
    mcp = UnavailableMcp(store, users, owner.user_id) if case == 'mcp_read_unavailable' else None
    if mcp is not None:
        runtime.mcp_management = mcp
        enabled_names.append(MCP_FIXTURE_NAME)
    incidental_turn = None
    removed_incidental_turn = False
    if case == 'history_changes_after_inventory_choice':
        incidental_turn = conversation.record(owner_user_id=owner.user_id, role='assistant',
            content=INCIDENTAL_HISTORY, source='desktop', source_message_id='fixture:unrelated-history')
    decisions = []
    prompt_markers_present = False
    original_generate = router.generate_json

    def observe_decision(request):
        nonlocal prompt_markers_present, removed_incidental_turn
        prompt_markers_present |= any(marker in request.prompt for marker in HIDDEN_MARKERS)
        try:
            result = original_generate(request)
        except Exception as exc:
            decisions.append({'status': 'inference_error', 'error_type': type(exc).__name__})
            raise
        value = result.json_value if isinstance(result.json_value, dict) else {}
        decision = {'status': 'returned', 'kind': value.get('kind'), 'tool_id': value.get('tool_id'),
                    'arguments': value.get('arguments'), 'draft': value.get('text'),
                    'usage': dict(result.usage or {})}
        if incidental_turn is not None:
            decision['incidental_history_visible'] = INCIDENTAL_HISTORY in request.prompt
            if (not removed_incidental_turn and value.get('tool_id') == INVENTORY_TOOL_ID
                    and value.get('arguments') == {'include_health_checks': True}):
                removed_incidental_turn = conversation.delete(event_id=incidental_turn.event_id,
                                                              owner_user_id=owner.user_id)
        decisions.append(decision)
        return result

    def before_pickup():
        if case == 'revoke_inbox_at_delivery':
            accounts.revoke_grant(session, grant_id='dojo-only-inbox', expected_revision=1)
        elif case == 'scope_changes_at_delivery':
            store.set_enabled('dojo-sensors', False)
            store.upsert(integration_id='dojo-weather', provider_key='fixture-weather',
                display_name='Garden weather station', enabled=True)
            enabled_names[-1] = 'Garden weather station'

    def after_pickup():
        if case == 'allow_scope_addition_after_pickup':
            store.upsert(integration_id='dojo-weather', provider_key='fixture-weather',
                display_name='Garden weather station', enabled=True)
            enabled_names.append('Garden weather station')

    daemon = V2Daemon(runtime, daemon_id='dojo-integration-audit', experimental_owner_only=True)
    daemon.ipc = V2DaemonServer(daemon, socket_path=socket, experimental_owner_ingress=True)
    started = time.monotonic()
    daemon.start()
    try:
        with patch.object(router, 'generate_json', observe_decision):
            delivery = _deliver(V2DaemonClient(socket), goal, timeout, before_pickup=before_pickup, after_pickup=after_pickup,
                                max_actions=2 if case == 'action_limit' else None)
        message_id = delivery.get('id')
        answer = delivery.get('answer')
        event = conversation.event_for_source_message_id(owner_user_id=owner.user_id,
            source_message_id=f'outbound:owner:{message_id}') if message_id else None
        elapsed = round(time.monotonic() - started, 3)
        return {'goal': goal, 'case': case, 'ipc_status': delivery['ipc']['status'],
                'failure_code': delivery['ipc'].get('failure_code'), 'answer': answer,
                'kind': delivery.get('kind'), 'client_acknowledgement': delivery.get('acknowledgement'),
                'delivery_error': delivery.get('delivery_error'),
                'report_persisted': event is not None and event.content == answer,
                'checkpoint': _checkpoint(queue, message_id) if message_id else {},
                'decisions': decisions, 'elapsed_seconds': elapsed,
                'history_events': history_pairs * 2 + int(incidental_turn is not None),
                'historical_checkpoints': checkpoint_count,
                'incidental_history_removed_after_selection': removed_incidental_turn,
                'fixture_enabled_connections': enabled_names,
                'fake_gmail_calls': gmail.gmail_reads, 'fake_calendar_calls': calendar.calls,
                'fake_oauth_calls': gmail.oauth_calls, 'credentials_unchanged': backend.values == before,
                'fake_mcp_calls': mcp.calls if mcp is not None else [],
                'private_markers_absent': not prompt_markers_present and not any(
                    marker in json.dumps([answer, decisions], ensure_ascii=False) for marker in HIDDEN_MARKERS),
                'limitations': ['Disposable Gmail, Calendar and OAuth adapters. No live household providers.',
                    'Desktop Unix socket and conversation persistence exercised. Installed Desktop rendering unassessed.',
                    'Client acknowledgement establishes persisted delivery for this fixture, not human receipt.',
                    'Review complete per-connection coverage and model behavior against the independent adapter receipts.']}
    finally:
        daemon.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('journal', type=Path)
    parser.add_argument('--language', choices=tuple(GOALS), default='en')
    parser.add_argument('--case', choices=CASES, default='mixed')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--model')
    mode.add_argument('--scripted', action='store_true')
    parser.add_argument('--revision', required=True)
    parser.add_argument('--codex-bin')
    parser.add_argument('--timeout', type=float, default=175)
    args = parser.parse_args()
    with args.journal.open('x', encoding='utf-8') as journal:
        report = {'model': args.model, 'candidate_revision': args.revision, 'language': args.language,
                  'inference': 'scripted fixture' if args.scripted else 'Codex CLI subscription',
                  'started_at': datetime.now(timezone.utc).isoformat()}
        try:
            if args.scripted:
                router = scripted_router(clock_first=args.case == 'history_changes_after_inventory_choice',
                                         mcp_times_out=args.case == 'mcp_read_unavailable')
            else:
                router = build_inference_router_from_settings(InferenceSettingsRecord(model_id=args.model))
                options = {'cli_bin': args.codex_bin} if args.codex_bin else {}
                router.provider.config = replace(router.provider.config, timeout_seconds=65.0, ephemeral=True, **options)
            report.update(run(router, language=args.language, case=args.case, timeout=args.timeout))
        except Exception as exc:
            report.update(status='infrastructure_error', error_type=type(exc).__name__)
            raise
        finally:
            json.dump(report, journal, ensure_ascii=False, indent=2, sort_keys=True)
            journal.write('\n')


if __name__ == '__main__':
    main()
