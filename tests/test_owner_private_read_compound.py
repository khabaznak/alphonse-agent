"""Trusted Desktop compound private reads with an independent Settings check."""

from dataclasses import replace
import json

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.intelligence.simple_loop import owner_mcp
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_search import OWNER_GMAIL_SEARCH_TOOL_ID, OwnerGmailSearchService
from alphonse.agent_v2.core.intelligence.simple_loop.owner_integration_inventory import INVENTORY_TOOL_ID
from alphonse.agent_v2.integrations.mcp_management import McpManagement
from alphonse.agent_v2.ipc import V2DaemonClient
from test_owner_calendar import calendar_worker, worker_status
from test_owner_gmail import f
from test_owner_gmail_search_conversation import BODY, SUBJECT, inbox_fixture, seed_mail
from test_owner_mcp_conversation import CallbackFixture, DEVICE_OBSERVATION, ENDPOINT, HOME_CONTEXT_TOOL, HomeFixture, owner_worker

SETTINGS = 'fixture-status (1)'
SETTINGS_GAP = 'I couldn’t verify which integrations are enabled in Settings.'


class Planner:
    supports_image_input = False

    def __init__(self, source, expected, answer, case):
        self.source = source
        self.expected = expected
        self.answer = answer
        self.case = case
        self.arguments = {}
        self.catalogs = []

    def generate_json(self, request):
        catalog_text = request.prompt.split('following host tools available: ', 1)[1].split('. To use a tool', 1)[0]
        tools = {row['tool_id'] for row in json.loads(catalog_text)}
        self.catalogs.append(tools)
        if len(self.catalogs) == 1:
            args = dict(self.arguments)
            if self.case != 'standalone':
                assert 'independent_checks' in catalog_text
                args['independent_checks'] = ['enabled_integrations']
            action = {'kind': 'tool', 'tool_id': self.source, 'arguments': args, 'text': None}
        elif self.case != 'standalone' and len(self.catalogs) == 2:
            assert tools == {INVENTORY_TOOL_ID}
            assert self.expected not in request.prompt and SUBJECT not in request.prompt
            assert 'The private provider result is handled separately.' in request.prompt
            action = {'kind': 'tool', 'tool_id': INVENTORY_TOOL_ID, 'arguments': {}, 'text': None}
        else:
            assert not tools and self.expected in request.prompt
            action = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': self.answer}
        return InferenceResult(json_value=action, raw_response=json.dumps(action),
                               usage={'input_tokens': 100, 'output_tokens': 20})


def start_read(client, request, case):
    if case != 'standalone':
        request += ' Also list the enabled integrations in Settings.'
    task = client.request('experimental_owner_ingress', prompt=request)['message_id']
    status = lambda: client.request('experimental_owner_status', message_id=task)['status']
    assert worker_status(status, timeout=10) == 'ready', status()
    return task


def prove_scope(queue, task, source, case):
    with queue._connect() as conn:
        [raw] = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (task,)).fetchone()
    bound = json.loads(raw)['metadata']['owner_read_observations']
    assert sorted(item['tool_id'] for item in bound.values()) == sorted(
        [source] if case == 'standalone' else [source, INVENTORY_TOOL_ID])


def acknowledge(client, task, pickup):
    return client.request('experimental_owner_ack_draft', message_id=task,
                          acknowledgement_token=pickup['acknowledgement_token'])


def history_answer(client, owner, task):
    rows = client.request('desktop_conversation_history', user=owner, include_private_cards=True)['messages']
    return next((row for row in rows if row['id'] == 'owner:' + task), None)


def assert_withheld(result, source, secret):
    assert result['failure_code'] == 'source_changed'
    rows = result['failure_recovery']['rows']
    assert {'source': source, 'status': 'withheld'} in rows
    assert any(row['source'] == 'inventory' and row.get('provider') == 'fixture-status'
               and row['count'] == 1 for row in rows)
    assert secret not in json.dumps(result)


@pytest.mark.parametrize('case', ['authorized', 'standalone', 'withheld_before', 'withheld_late', 'settings_gap',
                                  'changed_settings'])
def test_private_gmail_search_preserves_independent_settings_over_owner_ipc(f, tmp_path, case):
    seed_mail(f)
    f.store.upsert(integration_id='independent-system', provider_key='fixture-status',
                   display_name='Synthetic status', config={}, secrets={}, enabled=True)
    wire = inbox_fixture()
    model = Planner(OWNER_GMAIL_SEARCH_TOOL_ID, BODY, 'The workshop starts at 11:30. Bring a plain apron. [1]', case)
    model.arguments = {'query': 'pottery workshop'}

    def configure(runtime):
        runtime.owner_gmail_search_service = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire)
        if case == 'settings_gap':
            registry = runtime.core.tools
            original = registry.get_definition(INVENTORY_TOOL_ID)

            def unavailable(_arguments, *, context):
                raise OSError('Synthetic local Settings inventory failure')

            registry.register(replace(original, callable=unavailable))

    with calendar_worker(f, tmp_path, None, model, socket=True, configure_runtime=configure) as (_, queue, _, client):
        task = start_read(client, 'Summarize the last Gmail message about the pottery workshop.', case)
        prove_scope(queue, task, OWNER_GMAIL_SEARCH_TOOL_ID, case)
        assert len(wire.calls) == 2
        if case == 'withheld_before':
            f.accounts.revoke_grant(f.owner, grant_id='content', expected_revision=1)
            assert_withheld(client.request('experimental_owner_take_draft', message_id=task), 'gmail', SUBJECT)
            assert history_answer(client, 'owner', task) is None
            return
        pickup = client.request('experimental_owner_take_draft', message_id=task)
        assert pickup['private_gmail'] and SUBJECT in pickup['message']
        if case == 'standalone':
            assert 'private_card_companion' not in pickup
            assert SETTINGS not in pickup['message']
        else:
            expected = SETTINGS_GAP if case == 'settings_gap' else SETTINGS
            assert expected in pickup['private_card_companion'] and expected in pickup['message']
        if case == 'withheld_late':
            f.accounts.revoke_grant(f.owner, grant_id='content', expected_revision=1)
            assert_withheld(acknowledge(client, task, pickup), 'gmail', SUBJECT)
            assert history_answer(client, 'owner', task) is None
            assert len(wire.calls) == 2
            return
        if case == 'changed_settings':
            f.store.set_enabled('independent-system', False)
            with pytest.raises(RuntimeError, match='owner_integration_inventory_unavailable'):
                acknowledge(client, task, pickup)
            assert history_answer(client, 'owner', task) is None
            return
        for _ in range(2):
            assert acknowledge(client, task, pickup)['status'] == 'client_acknowledged'
    with calendar_worker(f, tmp_path, None, model, socket=True, configure_runtime=configure) as (_, _, _, client):
        saved = history_answer(client, 'owner', task)
        assert SUBJECT not in saved['content'] and BODY not in saved['content']
        assert saved['private_card']['provider'] == 'gmail'
        if case != 'standalone':
            assert expected in saved['content'] and expected in saved['private_card']['companion']
        f.accounts.revoke_grant(f.owner, grant_id='content', expected_revision=1)
        saved = history_answer(client, 'owner', task)
        assert 'private_card' not in saved and SUBJECT not in saved['content']
        if case != 'standalone':
            assert expected in saved['content']
        assert len(wire.calls) == 2


@pytest.mark.parametrize('case', ['authorized', 'standalone', 'withheld_late'])
def test_private_mcp_read_preserves_independent_settings_over_owner_ipc(owner_worker, tmp_path, case):
    home = HomeFixture()
    home.sensor = DEVICE_OBSERVATION
    model = Planner(owner_mcp.READ_TOOL, DEVICE_OBSERVATION, 'The synthetic living room is 21.6 °C.', case)

    def bind(runtime):
        runtime.integration_store.upsert(integration_id='independent-system', provider_key='fixture-status',
                                         display_name='Synthetic status', config={}, secrets={}, enabled=True)
        return McpManagement(runtime.integration_store, runtime.user_store, http=home,
                             callback_factory=CallbackFixture)

    socket = tmp_path / 'm.sock'
    daemon, queue = owner_worker(model, bind, socket_path=socket)
    actor = daemon.runtime.user_store.admin_user().user_id
    client = V2DaemonClient(socket)

    def management(action, **values):
        return client.request('mcp_management', action=action, values=values)

    draft = management('prepare', endpoint=ENDPOINT, bearer_token=home.access_token)
    server = management('commit', draft_id=draft['id'], tool_names=[HOME_CONTEXT_TOOL])
    model.arguments = {'server_id': server['id'], 'revision': server['revision'], 'tool_name': HOME_CONTEXT_TOOL,
                       'arguments': {}}
    task = start_read(client, 'Read the living room temperature using the approved Home Assistant connection.', case)
    prove_scope(queue, task, owner_mcp.READ_TOOL, case)
    pickup = client.request('experimental_owner_take_draft', message_id=task)
    assert pickup['private_mcp_read'] and '21.6' in pickup['message']
    assert (SETTINGS in pickup['message']) is (case != 'standalone')
    assert home.calls == [(HOME_CONTEXT_TOOL, {})] and not home.lamp_on
    if case == 'withheld_late':
        management('pause', server_id=server['id'], revision=server['revision'])
        assert_withheld(acknowledge(client, task, pickup), 'mcp', DEVICE_OBSERVATION)
        assert history_answer(client, actor, task) is None
    else:
        for _ in range(2):
            assert acknowledge(client, task, pickup)['status'] == 'client_acknowledged'
        daemon.stop()
        owner_worker(model, bind, socket_path=socket, daemon_id='mcp-compound-reload')
        saved = history_answer(V2DaemonClient(socket), actor, task)
        assert owner_mcp.READ_RECEIPT in saved['content'] and '21.6' not in saved['content']
        assert (SETTINGS in saved['content']) is (case != 'standalone')
    assert home.calls == [(HOME_CONTEXT_TOOL, {})] and not home.lamp_on
