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


def planner_catalog(request):
    fields = request.output_schema['properties']
    if 'tool' not in fields['kind']['enum']:
        assert fields['tool_id']['type'] == fields['arguments']['type'] == 'null'
        assert 'following host tools available' not in request.prompt
        return {}
    catalog, _ = json.JSONDecoder().raw_decode(request.prompt.split('following host tools available: ', 1)[1])
    return {item['tool_id']: item for item in catalog}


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
        catalog = planner_catalog(request)
        tools = set(catalog)
        self.catalogs.append(tools)
        if len(self.catalogs) == 1:
            args = dict(self.arguments)
            if self.case != 'standalone':
                assert 'independent_checks' in catalog[self.source]['argument_schema']['properties']
                args['independent_checks'] = ['enabled_integrations']
            action = {'kind': 'tool', 'tool_id': self.source, 'arguments': args, 'text': None}
        elif self.case != 'standalone' and len(self.catalogs) == 2:
            assert tools == {INVENTORY_TOOL_ID}
            assert self.expected not in request.prompt and SUBJECT not in request.prompt
            assert 'The private provider result is handled separately.' in request.prompt
            action = {'kind': 'tool', 'tool_id': INVENTORY_TOOL_ID, 'arguments': {}, 'text': None}
            if self.source == owner_mcp.READ_TOOL:
                action['reply_language'] = 'en'
        else:
            assert not tools and self.expected in request.prompt
            if self.case != 'standalone':
                assert 'fixture-status' not in request.prompt
                if self.source == owner_mcp.READ_TOOL:
                    assert 'Report what this approved device or service read observed.' in request.prompt
                    assert '"reply_language": "en"' in request.prompt
                    assert 'Also list the enabled integrations' not in request.prompt
                else:
                    assert 'Include only supported findings or limits of this provider read.' in request.prompt
                    assert 'Leave every other request out of the reply' in request.prompt
                assert 'The host will supply the separate Settings result or limitation.' not in request.prompt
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
            assert pickup['message'].count(expected) == pickup['private_card_companion'].count(expected) == 1
            assert expected not in json.dumps(pickup['private_a2ui'], ensure_ascii=False)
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


@pytest.mark.parametrize('compound', [True, False])
def test_named_mcp_read_corrects_wrapper_query_before_any_remote_dispatch(owner_worker, tmp_path, compound):
    from alphonse.agent_v2.core.intelligence.simple_loop.prerequisite import (
        MCP_QUERY_REQUIRES_LIVE_CONTEXT, READ_NOT_DISPATCHED,
    )

    class NamedRead(HomeFixture):
        def request(self, method, url, **options):
            response = super().request(method, url, **options)
            request = json.loads(options['body']) if options.get('body') else {}
            if request.get('method') == 'tools/list':
                select = next(tool for tool in response.data['result']['tools'] if tool['name'] == self.context_tool_name)
                select.update(title='Read living room temperature', description='Read the sensor without arguments.')
                select['inputSchema']['additionalProperties'] = False
            return response

    home = NamedRead()
    home.context_tool_name = 'homeassistant__ReadLivingRoomTemperature'
    home.sensor = DEVICE_OBSERVATION

    class CorrectingPlanner:
        supports_image_input = False

        def __init__(self):
            self.step = 0
            self.arguments = {}

        def generate_json(self, request):
            catalog = planner_catalog(request)
            step, self.step = self.step, self.step + 1
            if step <= 2:
                properties = catalog[owner_mcp.READ_TOOL]['argument_schema']['properties']
                assert 'query' not in properties and 'independent_checks' in properties
                assert not home.calls
            if step in {1, 2}:
                assert 'included a top-level query.' in request.prompt
                assert 'only for GetLiveContext' in request.prompt
                assert 'even if the rejected proposal omitted it' in request.prompt
                assert 'Omit it for a standalone read.' in request.prompt
            if step == 0:
                args = {**self.arguments, 'query': 'living room temperature'}
                args.pop('independent_checks', None)
            elif step == 1:
                args = {**self.arguments, 'arguments': {'query': 'living room temperature'}}
            elif step == 2:
                assert 'Its arguments or current access did not satisfy' in request.prompt
                args = self.arguments
            if step <= 2:
                decision = {'kind': 'tool', 'tool_id': owner_mcp.READ_TOOL, 'arguments': args, 'text': None}
            elif step == 3 and compound:
                assert set(catalog) == {INVENTORY_TOOL_ID} and DEVICE_OBSERVATION not in request.prompt
                decision = {'kind': 'tool', 'tool_id': INVENTORY_TOOL_ID, 'arguments': {}, 'text': None,
                            'reply_language': 'es'}
            else:
                assert step == (4 if compound else 3) and not catalog and DEVICE_OBSERVATION in request.prompt
                if compound:
                    assert '"reply_language": "es"' in request.prompt
                    assert 'Después enumera las integraciones habilitadas en Ajustes.' not in request.prompt
                decision = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': DEVICE_OBSERVATION}
            return InferenceResult(json_value=decision, raw_response=json.dumps(decision),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    planner = CorrectingPlanner()

    def bind(runtime):
        runtime.integration_store.upsert(integration_id='independent-system', provider_key='fixture-status',
                                         display_name='Synthetic status', config={}, secrets={}, enabled=True)
        return McpManagement(runtime.integration_store, runtime.user_store, http=home, callback_factory=CallbackFixture)

    socket = tmp_path / 'm.sock'
    _, queue = owner_worker(planner, bind, socket_path=socket)
    client = V2DaemonClient(socket)
    prepared = client.request('mcp_management', action='prepare',
                              values={'endpoint': ENDPOINT, 'bearer_token': home.access_token})
    server = client.request('mcp_management', action='commit',
                            values={'draft_id': prepared['id'], 'tool_names': [home.context_tool_name]})
    planner.arguments = {'server_id': server['id'], 'revision': server['revision'], 'tool_name': home.context_tool_name,
                         'arguments': {}}
    goal = '¿Qué temperatura reporta Home Assistant en la sala?'
    if compound:
        planner.arguments['independent_checks'] = ['enabled_integrations']
        goal += ' Después enumera las integraciones habilitadas en Ajustes.'
    task = start_read(client, goal, 'standalone')
    prove_scope(queue, task, owner_mcp.READ_TOOL, 'corrected' if compound else 'standalone')
    with queue._connect() as conn:
        [raw] = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (task,)).fetchone()
    state = json.loads(raw)['metadata']['single_loop_checkpoint']['state']
    assert {entry['reason'] for entry in state['action_rejections'].values()} == {
        MCP_QUERY_REQUIRES_LIVE_CONTEXT, READ_NOT_DISPATCHED,
    }
    pickup = client.request('experimental_owner_take_draft', message_id=task)
    assert pickup['private_mcp_read'] and DEVICE_OBSERVATION in pickup['message']
    assert (SETTINGS in pickup['message']) is compound
    assert acknowledge(client, task, pickup)['status'] == 'client_acknowledged'
    assert planner.step == (5 if compound else 4)
    assert home.calls == [(home.context_tool_name, {})] and not home.lamp_on
