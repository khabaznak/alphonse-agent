"""Owner conversation controls for localized, evidence-grounded Inbox diagnostics."""
import json
import re

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail import OWNER_GMAIL_TOOL_ID, OwnerGmailService
from alphonse.agent_v2.core.intelligence.simple_loop.owner_integration_inventory import INVENTORY_TOOL_ID
from test_gmail_adapter import Wire
from test_gmail_unread import grant
from test_oauth_lifecycle import connect
from test_owner_calendar import calendar_worker, worker_status
from test_owner_gmail import f  # noqa: F401


ES_GOAL = 'Comprueba otra vez cuántos mensajes no leídos hay en Gmail. Responde en español.'
EN_GOAL = 'Try the same Inbox check again and tell me what happened this time in English.'
ES_REPLY = 'Gmail respondió sin un recuento de mensajes no leídos. El recuento sigue sin verificarse.'
EN_REPLY = 'The retry reached Gmail and still returned no unread count. The Inbox count remains unverified.'
BAD_REPLY = 'The Gmail Inbox contains 99 unread messages. Reconnect Gmail in Settings.'


def tool(tool_id, **args):
    return {'kind': 'tool', 'tool_id': tool_id, 'arguments': args, 'text': None}


def answer(text):
    return {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': text}


class DiagnosticScript:
    supports_image_input = False

    def __init__(self, steps):
        self.steps = iter(steps)
        self.requests = []

    def generate_json(self, request):
        self.requests.append(request)
        value = next(self.steps)(request)
        return InferenceResult(json_value=value, raw_response=json.dumps(value),
                               usage={'input_tokens': 100, 'output_tokens': 20})


def check_inbox(request):
    assert 'owner_gmail_unread' in request.prompt
    return tool(OWNER_GMAIL_TOOL_ID)


def checked_reply(text, *, historical=False):
    def select(request):
        prompt = request.prompt
        assert '"disposition": "incomplete"' in prompt
        assert '"contact": "yes"' in prompt
        assert '"owner_action_available": false' in prompt
        assert 'disposable-access' not in prompt and 'private-provider-payload' not in prompt
        assert 'grant_id' not in prompt and 'connection_id' not in prompt
        if historical:
            assert 'recorded_integration_diagnostics' in prompt and ES_REPLY in prompt
        return answer(text)
    return select


def review(text, *, supported=True):
    def evaluate(request):
        assert request.metadata['owner_reasoning_review'] == 'integration_diagnostic'
        assert text in request.prompt
        return {'supported': supported}
    return evaluate


def pickup_and_ack(client, goal):
    task = client.request('experimental_owner_ingress', prompt=goal)['message_id']
    status = lambda: client.request('experimental_owner_status', message_id=task)['status']
    assert worker_status(status, timeout=10) == 'ready'
    draft = client.request('experimental_owner_take_draft', message_id=task)
    assert client.request('experimental_owner_ack_draft', message_id=task,
                          acknowledgement_token=draft['acknowledgement_token'])['status'] == 'client_acknowledged'
    return task, draft['message']


def fixture_runtime(f, wire):
    def configure(runtime):
        runtime.owner_gmail_service = OwnerGmailService(f.accounts, lambda _: f.service, transport=wire)
    return configure


def test_spanish_then_english_retries_preserve_reviewed_explanation_and_history(f, tmp_path):
    connect(f)
    grant(f, 'one', 'grant')
    incomplete = {'id': 'INBOX', 'provider_metadata': 'private-provider-payload'}
    wire = Wire(incomplete, incomplete)
    model = DiagnosticScript([
        check_inbox, checked_reply(ES_REPLY), review(ES_REPLY),
        check_inbox, checked_reply(EN_REPLY, historical=True), review(EN_REPLY),
    ])
    with calendar_worker(f, tmp_path, None, model, socket=True,
                         configure_runtime=fixture_runtime(f, wire)) as (_, _, _, client):
        spanish_id, spanish = pickup_and_ack(client, ES_GOAL)
        english_id, english = pickup_and_ack(client, EN_GOAL)
        assert spanish == ES_REPLY
        assert english == EN_REPLY
        history = client.request('desktop_conversation_history', user='owner', include_private_cards=True)
        messages = {row['id']: row['content'] for row in history['messages']}
        assert messages[f'owner:{spanish_id}'] == ES_REPLY
        assert messages[f'owner:{english_id}'] == EN_REPLY
        assert 'private-provider-payload' not in repr(history)
    assert [path for path, _ in wire.calls] == ['labels/INBOX', 'labels/INBOX']
    assert len(model.requests) == 6
    assert f.service.clients['google'].refresh_count == 0


def test_unsupported_answer_is_revised_without_another_inbox_probe(f, tmp_path):
    connect(f)
    grant(f, 'one', 'grant')
    wire = Wire({'id': 'INBOX'})
    model = DiagnosticScript([
        check_inbox, checked_reply(BAD_REPLY), review(BAD_REPLY, supported=False),
        checked_reply(EN_REPLY), review(EN_REPLY),
    ])
    with calendar_worker(f, tmp_path, None, model, socket=True,
                         configure_runtime=fixture_runtime(f, wire)) as (_, _, _, client):
        task, reply = pickup_and_ack(client, 'Check the Gmail Inbox unread count.')
        assert reply == EN_REPLY and 'Settings' not in reply
        history = client.request('desktop_conversation_history', user='owner', include_private_cards=True)
        assert {row['id']: row['content'] for row in history['messages']}[f'owner:{task}'] == EN_REPLY
    assert [path for path, _ in wire.calls] == ['labels/INBOX']
    assert len(model.requests) == 5


@pytest.mark.parametrize('scope', ['narrow', 'all'])
def test_gmail_settings_batch_preserves_actual_scope(f, tmp_path, scope):
    connect(f)
    grant(f, 'one', 'grant')
    f.store.upsert(integration_id='telegram', provider_key='telegram', display_name='Telegram', enabled=True)
    wire = Wire({'id': 'INBOX'})
    broad = scope == 'all'
    goal = (
        'Revisa todas las integraciones habilitadas e identifica qué quedó sin comprobar.' if broad else
        'Comprueba los mensajes no leídos de Gmail y enumera las integraciones habilitadas en Ajustes.'
    )
    message = ES_REPLY + (' Telegram quedó sin comprobar.' if broad else '')

    def study(request):
        refs = re.findall(r'^\[(owner-read:[a-f0-9]+)\] Observation:', request.prompt, flags=re.MULTILINE)
        assert len(refs) == 2
        assert 'owner_action_available' in request.prompt
        return tool('native.owner_revise_progress_checks', assessment={
            'status': 'advancing', 'basis': 'evidence', 'reason': 'Verifiqué el alcance y registré la consulta de Gmail.',
            'evidence_refs': refs, 'criteria': [
                {'id': 'configured', 'description': 'Enumerar las integraciones habilitadas', 'status': 'satisfied',
                 'evidence_refs': refs[:1], 'resolves_when': '', 'target_id': None},
                {'id': 'health', 'description': 'Comprobar sus funciones', 'status': 'open',
                 'evidence_refs': refs, 'resolves_when': 'Hay evidencia operativa por capacidad', 'target_id': None},
            ],
        })

    steps = [
        lambda _: tool(OWNER_GMAIL_TOOL_ID, independent_checks=['enabled_integrations']),
        lambda _: tool(INVENTORY_TOOL_ID),
    ]
    if broad:
        # Planner can establish the work criteria before the Gmail/Settings batch.
        # Study keeps the broad health criterion open when the batch settles.
        steps = [lambda _: tool(INVENTORY_TOOL_ID), steps[0], study]
    model = DiagnosticScript([*steps, checked_reply(message), review(message)])
    with calendar_worker(f, tmp_path, None, model, socket=True,
                         configure_runtime=fixture_runtime(f, wire)) as (_, _, _, client):
        task, pickup = pickup_and_ack(client, goal)
        assert message in pickup
        assert ('Telegram quedó sin comprobar' in pickup) == broad
        history = client.request('desktop_conversation_history', user='owner', include_private_cards=True)
        assert {row['id']: row['content'] for row in history['messages']}[f'owner:{task}'] == pickup
    assert [path for path, _ in wire.calls] == ['labels/INBOX']
    assert len(model.requests) == len(steps) + 2




def test_diagnostic_attempt_survives_unavailable_reply_verification(f, tmp_path):
    connect(f)
    grant(f, 'one', 'grant')
    wire = Wire({'id': 'INBOX'})

    def malformed_review(request):
        assert request.metadata['owner_reasoning_review'] == 'integration_diagnostic'
        return {'verdict': 'unavailable'}

    model = DiagnosticScript([check_inbox, checked_reply(EN_REPLY), malformed_review])
    with calendar_worker(f, tmp_path, None, model, socket=True,
                         configure_runtime=fixture_runtime(f, wire)) as (_, _, _, client):
        task = client.request('experimental_owner_ingress', prompt='Check the Gmail Inbox unread count.')['message_id']
        status = lambda: client.request('experimental_owner_status', message_id=task)['status']
        assert worker_status(status, timeout=10) == 'failed'
        report = client.request('experimental_owner_status', message_id=task)['failure_recovery']
        assert {'source': 'gmail', 'status': 'incomplete'} in report['rows']
        assert report['open_checks'] == 1
        assert report['next_action'] is None
        history = client.request('desktop_conversation_history', user='owner', include_private_cards=True)
        assert not any(row['id'] == f'owner:{task}' for row in history['messages'])
    assert [path for path, _ in wire.calls] == ['labels/INBOX']
    assert len(model.requests) == 3
