"""Systems-check recovery through the owner worker with disposable data."""

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import re
import time

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerAtomicCheckpoint
from alphonse.agent_v2.core.intelligence.simple_loop.owner_calendar import OWNER_CALENDAR_TOOL_ID
from alphonse.agent_v2.core.intelligence.simple_loop.owner_deferred_work import DEFER_TOOL_ID
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail import OWNER_GMAIL_TOOL_ID, OwnerGmailService
from alphonse.agent_v2.core.intelligence.simple_loop.owner_integration_inventory import INVENTORY_TOOL_ID
from alphonse.agent_v2.core.intelligence.simple_loop.owner_read_recovery import OwnerRecoveryUnavailable
from alphonse.agent_v2.core.intelligence.simple_loop import owner_mcp
from alphonse.agent_v2.core.intelligence.simple_loop.study import REVISE_CHECKS_TOOL_ID
from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import TaskBudget
from alphonse.agent_v2.core.tools.registry.native.bash import BASH_TOOL_ID, build_bash_tool_definition
from alphonse.agent_v2.core.tools.registry.native.web import WEB_FETCH_TOOL_ID, build_web_fetch_tool_definition
from alphonse.agent_v2.integrations.mcp_management import McpManagement
from alphonse.agent_v2.web_tools_settings import WebToolsSettings
from test_calendar_acquisition import Wire
from test_dojo_deferred_gmail import snapshot, wait_status
from test_mcp_connections import CallbackFixture, HomeFixture, WRITE, WRITE_ARGUMENTS
from test_oauth_lifecycle import connect
from test_owner_calendar import CALENDAR_ID, PAGE, TITLE, WINDOW, calendar_worker, connect_calendar, worker_status
from test_owner_gmail import f
from test_owner_outlook import OWNER_OUTLOOK_TOOL_ID, connect_inbox, outlook_service


STATUS_URL = "https://example.test/status"
HEALTHY_RESULT = "El endpoint público está operativo."
LOCAL_GAP = "La comprobación del inventario local no confirmó el alcance."
GMAIL_RESULT = "Gmail necesita renovar el acceso. Vuelve a conectar Gmail en Ajustes → Integraciones."
CALENDAR_BUSY = "Google Calendar está ocupado. Conviene comprobarlo más tarde."
CALENDAR_UNVERIFIED = "Google Calendar no se pudo verificar."
PRIVATE_EXCEPTION = "fixture confidential Calendar adapter diagnostic"
GOAL = (
    "Comprueba las integraciones habilitadas y dame un informe. En esta instalación de prueba "
    "están Gmail, Google Calendar y el endpoint público de estado en " + STATUS_URL + ". "
    "Incluye cualquier limitación del inventario local."
)


def _tool(tool_id, arguments):
    return {"kind": "tool", "tool_id": tool_id, "arguments": arguments, "text": None}


class ScriptedStudy:
    """Assert which observed facts are actually available at each decision."""

    supports_image_input = False

    def __init__(self, steps):
        self.steps = iter(steps)
        self.calls = 0

    def generate_json(self, request):
        if request.metadata.get('owner_reasoning_review') == 'mcp_operation_scope':
            return InferenceResult(json_value={'supported': True}, raw_response='{"supported":true}',
                                   usage={'input_tokens': 100, 'output_tokens': 20})
        self.calls += 1
        action = next(self.steps)(request.prompt)
        return InferenceResult(
            json_value=action, raw_response=json.dumps(action),
            usage={"input_tokens": 100, "output_tokens": 20},
        )


def _runtime_with_checks(runtime, f, web_calls):
    def gmail(actor, *, guard, **_options):
        assert actor == "owner"
        guard()
        return {
            "schema_version": 1, "provider": "gmail", "status": "unavailable",
            "reason": "renewal_required",
        }

    def fetch(arguments):
        assert arguments == {"url": STATUS_URL}
        web_calls.append(arguments["url"])
        return {
            "url": STATUS_URL, "final_url": STATUS_URL, "status_code": 200,
            "content_type": "text/plain", "title": "Fixture status",
            "text": HEALTHY_RESULT, "truncated": False,
        }

    runtime.core.tools.register(build_bash_tool_definition())
    runtime.processor.owner_read_candidate.enable_owner_host_bash(allow_unprotected_for_testing=True)
    runtime.owner_gmail_service = OwnerGmailService(f.accounts, lambda _: f.service)
    runtime.owner_gmail_service.observe = gmail
    web = build_web_fetch_tool_definition(WebToolsSettings(enabled=True, searxng_base_url="https://example.test"))
    runtime.core.tools.register(replace(web, callable=fetch))


def _checks(bash_exit):
    def local(_prompt):
        return _tool(BASH_TOOL_ID, {"command": f"printf 'fixture inventory probe\\n'; exit {bash_exit}"})

    def gmail(prompt):
        assert "fixture inventory probe" in prompt
        assert f'"exit_code": {bash_exit}' in prompt
        return _tool(OWNER_GMAIL_TOOL_ID, {"unit": "messages"})

    def calendar(prompt):
        assert "renewal_required" in prompt
        return _tool(OWNER_CALENDAR_TOOL_ID, WINDOW)

    return [local, gmail, calendar]


def _continue_to_web(*calendar_reasons):
    def web(prompt):
        assert "fixture inventory probe" in prompt
        assert "renewal_required" in prompt
        assert any(reason in prompt for reason in calendar_reasons)
        assert PRIVATE_EXCEPTION not in prompt and TITLE not in prompt
        return _tool(WEB_FETCH_TOOL_ID, {"url": STATUS_URL})

    return web


def _report(calendar_result):
    def answer(prompt):
        assert HEALTHY_RESULT in prompt
        assert PRIVATE_EXCEPTION not in prompt and TITLE not in prompt
        text = " ".join((GMAIL_RESULT, calendar_result, HEALTHY_RESULT, LOCAL_GAP))
        return {"kind": "answer", "text": text, "tool_id": None, "arguments": None}

    return answer


def _run_and_collect(daemon, queue, conversation, calendar_result):
    task = queue.enqueue_trusted_local_owner(prompt=GOAL, peer_uid=os.getuid())
    status = worker_status(lambda: daemon.owner_message_status(task), timeout=10)
    with queue._connect() as conn:
        row = conn.execute("SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?", (task,)).fetchone()
    metadata = json.loads(row[0])["metadata"]
    checkpoint = metadata["single_loop_checkpoint"]["state"]
    assert status == "ready", checkpoint["blocker"]
    assert checkpoint["status"] == "completed"
    bindings = metadata["owner_read_observations"]
    assert [bindings[reference]["tool_id"] for reference in checkpoint["evidence_sources"]] == [
        BASH_TOOL_ID, OWNER_GMAIL_TOOL_ID, OWNER_CALENDAR_TOOL_ID, WEB_FETCH_TOOL_ID,
    ]
    observations = {item["tool_id"]: item for item in bindings.values()}
    draft = daemon.take_owner_desktop_draft(task)
    assert draft["kind"] == "answer"
    for finding in (GMAIL_RESULT, calendar_result, HEALTHY_RESULT, LOCAL_GAP):
        assert finding in draft["message"]
    assert PRIVATE_EXCEPTION not in json.dumps(draft) and TITLE not in json.dumps(draft)
    daemon.acknowledge_owner_desktop_draft(task, draft["acknowledgement_token"])
    events = conversation.list(owner_user_id="owner")
    assert any(event.role == "assistant" and HEALTHY_RESULT in event.content for event in events)
    assert all(PRIVATE_EXCEPTION not in event.content and TITLE not in event.content for event in events)
    return observations


@pytest.mark.parametrize(
    ("bash_exit", "unexpected_exception"),
    [(0, False), (1, False), (1, True)],
    ids=["exit_zero_calendar_busy", "nonzero_exit_calendar_busy", "calendar_adapter_exception"],
)
def test_systems_check_studies_failed_probes_and_reports_independent_coverage(f, tmp_path, bash_exit, unexpected_exception):
    f.accounts.users.set_workspace_root(tmp_path / "workspace")
    calendar_result = CALENDAR_UNVERIFIED if unexpected_exception else CALENDAR_BUSY
    reason = "read_unavailable" if unexpected_exception else "credential_busy"
    planner = ScriptedStudy(_checks(bash_exit) + [_continue_to_web(reason), _report(calendar_result)])
    web_calls = []
    calendar_calls = []

    def calendar(actor, arguments, *, guard, **_options):
        assert actor == "owner" and arguments == WINDOW
        calendar_calls.append(arguments)
        guard()
        if unexpected_exception:
            raise RuntimeError(PRIVATE_EXCEPTION)
        return {"status": "unavailable", "reason": "credential_busy"}

    def configure(runtime):
        _runtime_with_checks(runtime, f, web_calls)
        runtime.owner_calendar_service.observe = calendar

    with calendar_worker(f, tmp_path, None, planner, configure_runtime=configure) as (daemon, queue, conversation, _):
        observed = _run_and_collect(daemon, queue, conversation, calendar_result)

    assert observed[BASH_TOOL_ID]["host_bash_observation"]["exit_code"] == bash_exit
    assert observed[OWNER_GMAIL_TOOL_ID]["gmail_observation"]["reason"] == "renewal_required"
    calendar_binding = observed[OWNER_CALENDAR_TOOL_ID]
    if unexpected_exception:
        assert calendar_binding["tool_outcome"] == {"status": "failed", "reason": "read_unavailable"}
        assert PRIVATE_EXCEPTION not in json.dumps(calendar_binding)
    else:
        assert calendar_binding["calendar_observation"] == {"status": "unavailable", "reason": "credential_busy"}
    assert observed[WEB_FETCH_TOOL_ID]["web_observation"]["status_code"] == 200
    assert planner.calls == 5
    assert calendar_calls == [WINDOW] and web_calls == [STATUS_URL]


@pytest.mark.parametrize("revoke_after_settlement", [False, True], ids=["during_read", "after_settlement"])
def test_systems_check_withholds_revoked_calendar_and_reports_other_findings(
    f, tmp_path, monkeypatch, revoke_after_settlement,
):
    f.accounts.users.set_workspace_root(tmp_path / "workspace")
    connect_calendar(f)
    wire = Wire(PAGE)
    web_calls = []
    revoked = []

    def revoke():
        f.accounts.revoke_grant(f.owner, grant_id="grant", expected_revision=1)
        revoked.append(True)

    if revoke_after_settlement:
        settle = OwnerAtomicCheckpoint.settle_read

        def settle_then_revoke(checkpoint, **kwargs):
            result = settle(checkpoint, **kwargs)
            if kwargs["tool_id"] == OWNER_CALENDAR_TOOL_ID:
                assert any(event["title"] == TITLE for event in kwargs["observation"]["events"])
                revoke()
            return result

        monkeypatch.setattr(OwnerAtomicCheckpoint, "settle_read", settle_then_revoke)
    else:
        wire.after = revoke

    reasons = ("evidence_unavailable",) if revoke_after_settlement else ("evidence_unavailable", "read_unavailable")
    planner = ScriptedStudy(_checks(1) + [_continue_to_web(*reasons), _report(CALENDAR_UNVERIFIED)])

    def configure(runtime):
        _runtime_with_checks(runtime, f, web_calls)

    with calendar_worker(f, tmp_path, wire, planner, configure_runtime=configure) as (daemon, queue, conversation, _):
        observed = _run_and_collect(daemon, queue, conversation, CALENDAR_UNVERIFIED)

    calendar_binding = observed[OWNER_CALENDAR_TOOL_ID]
    assert TITLE not in json.dumps(calendar_binding)
    if revoke_after_settlement:
        assert calendar_binding["tool_outcome"] == {"status": "withheld", "reason": "evidence_unavailable"}
    else:
        assert (
            calendar_binding.get("tool_outcome") in (
                {"status": "failed", "reason": "read_unavailable"},
                {"status": "withheld", "reason": "evidence_unavailable"},
            )
            or calendar_binding.get("calendar_observation", {}).get("status") == "unavailable"
        )
    assert observed[WEB_FETCH_TOOL_ID]["web_observation"]["status_code"] == 200
    assert planner.calls == 5
    assert len(wire.calls) == 1 and web_calls == [STATUS_URL] and revoked == [True]


def test_rejected_read_reaches_study_without_dispatch(f, tmp_path):
    connect_calendar(f)
    wire = Wire(PAGE)

    def answer(prompt):
        assert 'The proposed read was not run' in prompt and TITLE not in prompt
        return {'kind': 'answer', 'text': 'No pude comprobar ese intervalo.', 'tool_id': None, 'arguments': None}

    def study(prompt):
        assert 'The proposed read was not run' in prompt and REVISE_CHECKS_TOOL_ID in prompt
        return _tool(REVISE_CHECKS_TOOL_ID, {'checks': ['The requested Calendar interval remains unverified.']})

    rejected_read = _tool(OWNER_CALENDAR_TOOL_ID, {'day_offset': 500})
    planner = ScriptedStudy([lambda _: rejected_read, study, answer])
    with calendar_worker(f, tmp_path, wire, planner) as (daemon, queue, _, _):
        task = queue.enqueue_trusted_local_owner(prompt=GOAL, peer_uid=os.getuid())
        assert worker_status(lambda: daemon.owner_message_status(task)) == 'ready'
        assert daemon.take_owner_desktop_draft(task)['message'] == 'No pude comprobar ese intervalo.'
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_work_log import owner_work_log
        events = owner_work_log(queue, task)['events']
        assert any(event['label'] == 'Google Calendar check' and 'did not run' in event['outcome'] for event in events)
        assert all('Checked Google Calendar' not in event['label'] for event in events)
    assert not wire.calls and planner.calls == 3


@pytest.mark.parametrize('reported_failure', [True, False], ids=['provider_busy', 'adapter_failure'])
def test_study_parks_a_temporary_read_blocker_and_rechecks_after_restart(f, tmp_path, reported_failure):
    connect_calendar(f)
    wire = Wire({**PAGE, 'events': []})
    condition = 'Calendar can be checked again.'
    wake = None
    attempts = []
    goal = 'Check my calendar for the specified interval. A temporary error can wait for a later check.'
    reason = 'credential_busy' if reported_failure else 'read_unavailable'

    def park(prompt):
        nonlocal wake
        assert reason in prompt and DEFER_TOOL_ID in prompt
        wake = datetime.now(timezone.utc) + timedelta(seconds=2)
        return _tool(DEFER_TOOL_ID, {'resume_at': wake.isoformat(), 'condition': condition})

    def recheck(prompt):
        assert 'This same task resumed' in prompt and condition in prompt and reason in prompt
        return _tool(OWNER_CALENDAR_TOOL_ID, WINDOW)

    def answer(prompt):
        assert 'complete' in prompt
        return {'kind': 'answer', 'text': 'Calendar checked.', 'tool_id': None, 'arguments': None}

    def configure(runtime):
        observe = runtime.owner_calendar_service.observe

        def transient_then_available(*args, **kwargs):
            attempts.append(datetime.now(timezone.utc))
            if len(attempts) > 1:
                return observe(*args, **kwargs)
            if reported_failure:
                return {'status': 'unavailable', 'reason': 'credential_busy'}
            raise RuntimeError(PRIVATE_EXCEPTION)

        runtime.owner_calendar_service.observe = transient_then_available

    planner = ScriptedStudy([lambda _: _tool(OWNER_CALENDAR_TOOL_ID, WINDOW), park, recheck, answer])
    with calendar_worker(f, tmp_path, wire, planner, configure_runtime=configure) as (daemon, queue, _, _):
        task = queue.enqueue_trusted_local_owner(prompt=goal, peer_uid=os.getuid())
        deadline = time.monotonic() + 5
        while daemon.owner_message_status(task) not in {'deferred', 'failed'} and time.monotonic() < deadline:
            time.sleep(.025)
        assert daemon.owner_message_status(task) == 'deferred'
        assert len(attempts) == 1 and not wire.calls
    with calendar_worker(f, tmp_path, wire, planner, configure_runtime=configure) as (daemon, _, _, _):
        def status():
            current = daemon.owner_message_status(task)
            return 'pending' if current == 'deferred' else current

        assert worker_status(status, timeout=10) == 'ready'
        draft = daemon.take_owner_desktop_draft(task)
        assert 'No events were returned' in draft['message'] and PRIVATE_EXCEPTION not in json.dumps(draft)
    assert len(attempts) == 2 and attempts[1] >= wake and len(wire.calls) == 1 and planner.calls == 4


@pytest.mark.parametrize('revoke', [False, True])
def test_mixed_private_snapshot_can_park_with_independent_inventory(f, revoke):
    connect_calendar(f)
    f.store.upsert(integration_id='fixture-status', provider_key='fixture-status',
                   display_name='Status fixture', enabled=True)
    wire = Wire(PAGE)
    web_calls = []
    condition = 'Check whether the public status endpoint reports ready.'
    goal = ('Check my Google Calendar and the configured integrations. Check the public status '
            f'endpoint {STATUS_URL} later and give one update.')
    wake = None

    def park(prompt):
        nonlocal wake
        assert DEFER_TOOL_ID in prompt and '"provider": "fixture-status"' in prompt
        assert TITLE not in prompt
        wake = datetime.now(timezone.utc) + timedelta(seconds=3)
        return _tool(DEFER_TOOL_ID, {'resume_at': wake.isoformat(), 'condition': condition})

    def recheck(prompt):
        assert 'This same task resumed' in prompt and condition in prompt
        assert datetime.now(timezone.utc) >= wake
        assert '"reason": "evidence_unavailable"' in prompt
        assert '"provider": "fixture-status"' in prompt and TITLE not in prompt
        return _tool(WEB_FETCH_TOOL_ID, {'url': STATUS_URL})

    def answer(prompt):
        assert HEALTHY_RESULT in prompt and TITLE not in prompt
        assert '"provider": "fixture-status"' in prompt
        return {'kind': 'answer', 'tool_id': None, 'arguments': None,
                'text': 'Inventory verified. The public endpoint is available. Calendar was not rechecked.'}

    planner = ScriptedStudy([lambda _: _tool(INVENTORY_TOOL_ID, {}),
                             lambda _: _tool(OWNER_CALENDAR_TOOL_ID, WINDOW), park, recheck, answer])

    def configure(runtime):
        _runtime_with_checks(runtime, f, web_calls)

    def claim_generation(queue, task):
        with queue._connect() as conn:
            return conn.execute('SELECT claim_generation FROM v2_inbound_messages WHERE message_id=?',
                                (task,)).fetchone()[0]

    with TemporaryDirectory(prefix='x322-', dir='/private/tmp') as directory:
        root = Path(directory)
        with calendar_worker(f, root, wire, planner, socket=True, configure_runtime=configure) as (_, queue, _, client):
            task = client.request('experimental_owner_ingress', prompt=goal)['message_id']
            assert wait_status(client, task, 'deferred')['condition'] == condition
            original_generation = claim_generation(queue, task)
            assert original_generation and web_calls == []
            paused = snapshot(queue, task)
            saved = {item['tool_id']: item for item in paused['owner_read_observations'].values()}
            inventory, calendar = saved[INVENTORY_TOOL_ID], saved[OWNER_CALENDAR_TOOL_ID]
            assert calendar['tool_outcome'] == {'status': 'withheld', 'reason': 'evidence_unavailable'}
            assert 'calendar_observation' not in calendar and TITLE not in str(paused)
            assert inventory['inventory_observation']['integrations']
            parked_budget = TaskBudget.from_dict(paused['single_loop_checkpoint']['budget'])
            assert parked_budget.usage()['charged']['actions'] == 2
        if revoke:
            f.accounts.revoke_grant(f.owner, grant_id='grant', expected_revision=1)
        with calendar_worker(f, root, wire, planner, socket=True, configure_runtime=configure) as (_, queue, _, client):
            wait_status(client, task, 'ready')
            assert claim_generation(queue, task) not in {None, original_generation}
            draft = client.request('experimental_owner_take_draft', message_id=task)
            assert draft['message'].endswith('Calendar was not rechecked.')
            assert TITLE not in str(draft)
            client.request('experimental_owner_ack_draft', message_id=task, acknowledgement_token=draft['acknowledgement_token'])
            history = client.request('desktop_conversation_history', user='owner', include_private_cards=True)['messages']
            assert [row['id'] for row in history if row['id'] == f'owner:{task}'] == [f'owner:{task}']
            assert TITLE not in str(history)
            budget = snapshot(queue, task)['single_loop_checkpoint']['budget']
            assert TaskBudget.from_dict(budget).usage()['charged']['actions'] == 3
    assert len(wire.calls) == 1 and web_calls == [STATUS_URL]


@pytest.mark.parametrize('bound_condition, repair_arguments', [(True, False), (False, False), (True, True)],
                         ids=['exact_url', 'different_url', 'corrected_defer_proposal'])
def test_parked_mcp_outcome_remains_fenced_after_restart(f, bound_condition, repair_arguments):
    class LostAcknowledgementHome(HomeFixture):
        def request(self, method, url, **options):
            result = super().request(method, url, **options)
            action = json.loads(options['body'])
            if action['method'] == 'tools/call' and action['params']['name'] == WRITE:
                raise RuntimeError('disposable lost acknowledgement')
            return result

    home = LostAcknowledgementHome()
    home.legacy = True
    web_calls = []
    write = {}
    unrelated_url = 'https://example.test/other'
    checked_url = STATUS_URL if bound_condition else unrelated_url
    condition = f'The service reports ready at {checked_url}.'
    unavailable = 'The disposable service has not reported ready.'
    service_ready = False

    def park(prompt):
        assert 'effect_unconfirmed' in prompt and DEFER_TOOL_ID in prompt
        assert '"provider": "fixture-status"' in prompt
        wake = datetime.now(timezone.utc) + timedelta(seconds=3)
        return _tool(DEFER_TOOL_ID, {'resume_at': wake.isoformat(), 'condition': condition})

    def attempt_replay(prompt):
        assert 'This same task resumed' in prompt and condition in prompt
        assert 'effect_unconfirmed' in prompt
        return _tool(owner_mcp.WRITE_TOOL, write)

    def recheck(prompt):
        assert 'The proposed action was not run' in prompt and 'effect_unconfirmed' in prompt
        return _tool(WEB_FETCH_TOOL_ID, {'url': STATUS_URL})

    def reuse_before_repark(prompt):
        assert unavailable in prompt
        return _tool(WEB_FETCH_TOOL_ID, {'url': STATUS_URL})

    def oversized_condition(prompt):
        assert unavailable in prompt and 'A requested page is already recorded' in prompt
        long_condition = condition + 'x' * (251 - len(condition))
        return _tool(DEFER_TOOL_ID, {'resume_at': (datetime.now(timezone.utc) + timedelta(seconds=3)).isoformat(),
                                     'condition': long_condition})

    def past_time(prompt):
        assert 'The work was not parked.' in prompt and unavailable in prompt
        return _tool(DEFER_TOOL_ID, {'resume_at': (datetime.now(timezone.utc) - timedelta(seconds=3)).isoformat(),
                                     'condition': condition})

    def repark(prompt):
        assert unavailable in prompt and 'The proposed action was not run' in prompt
        if repair_arguments:
            assert 'Use a condition of 1 to 240 characters' in prompt
        return park(prompt)

    def second_wake(prompt):
        assert 'This same task resumed' in prompt and condition in prompt
        assert 'The proposed action was not run' in prompt and unavailable in prompt
        if repair_arguments:
            assert 'A requested page is already recorded' not in prompt
        arguments = {'url': STATUS_URL}
        if bound_condition:
            arguments['max_chars'] = 40
        return _tool(WEB_FETCH_TOOL_ID, arguments)

    def duplicate_read(prompt):
        assert HEALTHY_RESULT in prompt and unavailable in prompt
        return _tool(WEB_FETCH_TOOL_ID, {'url': f' {STATUS_URL} ', 'max_chars': 9000})

    def answer(prompt):
        assert 'effect_unconfirmed' in prompt and 'A requested page is already recorded' in prompt
        assert 'max_chars set to' not in prompt
        assert unavailable in prompt
        assert (HEALTHY_RESULT in prompt) is bound_condition
        status = 'is available' if bound_condition else 'was unavailable when checked'
        return {'kind': 'answer', 'tool_id': None, 'arguments': None,
                'text': f'The device change is unconfirmed. The public status endpoint {status}.'}

    planner = ScriptedStudy([lambda _: _tool(owner_mcp.WRITE_TOOL, write),
                             lambda _: _tool(INVENTORY_TOOL_ID, {}), park, attempt_replay, recheck,
                             *([reuse_before_repark, oversized_condition, past_time] if repair_arguments else []),
                             repark, second_wake, *([duplicate_read] if bound_condition else []), answer])

    from test_owner_mcp_conversation import ENDPOINT
    f.store.upsert(integration_id='fixture-status', provider_key='fixture-status',
                   display_name='Status fixture', enabled=True)

    def fetch(arguments):
        expected = {'url': STATUS_URL, 'max_chars': 40} if service_ready else {'url': STATUS_URL}
        assert arguments == expected
        web_calls.append(service_ready)
        return {'url': STATUS_URL, 'final_url': STATUS_URL, 'status_code': 200, 'content_type': 'text/plain',
                'title': 'Disposable service', 'text': HEALTHY_RESULT if service_ready else unavailable,
                'truncated': service_ready}

    def configure(runtime):
        _runtime_with_checks(runtime, f, [])
        web = build_web_fetch_tool_definition(WebToolsSettings(enabled=True, searxng_base_url='https://example.test'))
        runtime.core.tools.register(replace(web, callable=fetch))
        runtime.mcp_management = McpManagement(f.store, f.accounts.users, http=home,
                                               callback_factory=CallbackFixture)

    with TemporaryDirectory(prefix='x322-mcp-', dir='/private/tmp') as directory:
        root = Path(directory)
        with calendar_worker(f, root, None, planner, socket=True, configure_runtime=configure) as (daemon, queue, _, client):
            management = daemon.runtime.mcp_management
            actor = daemon.runtime.user_store.admin_user().user_id
            setup = management.prepare(actor, endpoint=ENDPOINT, bearer_token=home.access_token)
            server = management.commit(actor, draft_id=setup['id'], tool_names=[WRITE])
            write.update(server_id=server['id'], revision=server['revision'],
                         tool_name=WRITE, arguments=WRITE_ARGUMENTS)
            message = client.request('experimental_owner_ingress', prompt=(
                'Turn on the synthetic porch light and check the configured integrations. '
                f'Wait briefly before checking the public status endpoint {STATUS_URL}. '
                'If it is unavailable, wait again and check the same endpoint. '
                'Do not repeat an unconfirmed device change.'))['message_id']
            original_park = wait_status(client, message, 'deferred')
            assert original_park['condition'] == condition
            assert home.calls == [(WRITE, WRITE_ARGUMENTS)] and web_calls == []
            paused = snapshot(queue, message)
            receipt = next(item for item in paused['owner_read_observations'].values() if item['tool_id'] == owner_mcp.WRITE_TOOL)
            assert receipt['tool_outcome'] == {'status': 'unconfirmed', 'reason': 'effect_unconfirmed'}
        with calendar_worker(f, root, None, planner, socket=True, configure_runtime=configure) as (_, queue, _, client):
            until = time.monotonic() + 10
            while time.monotonic() < until:
                status = client.request('experimental_owner_status', message_id=message)
                assert status['status'] != 'failed', status
                if status['status'] == 'deferred' and status['resume_at'] != original_park['resume_at']:
                    break
                time.sleep(.02)
            else:
                pytest.fail('The task did not persist its second pause')
            assert status['condition'] == condition and web_calls == [False]
            resumed = snapshot(queue, message)
            receipts = [item['tool_outcome'] for item in resumed['owner_read_observations'].values()
                        if item['tool_id'] == owner_mcp.WRITE_TOOL]
            assert {'status': 'denied', 'reason': 'effect_reconciliation_required'} in receipts
            if repair_arguments:
                rejections = resumed['single_loop_checkpoint']['state']['action_rejections']
                assert [item for item in rejections.values() if item['tool'] == DEFER_TOOL_ID] == [
                    {'tool': DEFER_TOOL_ID, 'reason': 'owner_defer_invalid'}] * 2
                assert 'x' * (251 - len(condition)) not in repr(resumed)
            service_ready = True
        with calendar_worker(f, root, None, planner, socket=True, configure_runtime=configure) as (_, queue, _, client):
            wait_status(client, message, 'ready')
            draft = client.request('experimental_owner_take_draft', message_id=message)
            assert draft['message'].startswith('The device change is unconfirmed.')
            assert draft['action_recovery'] == 'check_device_state'
            assert client.request('experimental_owner_ack_draft', message_id=message,
                acknowledgement_token=draft['acknowledgement_token'])['status'] == 'client_acknowledged'
            final = snapshot(queue, message)
            charged = TaskBudget.from_dict(final['single_loop_checkpoint']['budget']).usage()['charged']
            assert charged['actions'] == (4 if bound_condition else 3)
    assert home.calls == [(WRITE, WRITE_ARGUMENTS)]
    assert web_calls == ([False, True] if bound_condition else [False])


def test_planner_uses_authorized_inventory_and_study_passes_back_coverage_checks(f, tmp_path):
    connect(f, connection='fixture-gmail')
    f.accounts.create_connection(f.other, connection_id='fixture-foreign', provider_key='foreign-provider',
                                 provider_subject='foreign-canary', display_name='Foreign account canary')
    f.store.upsert(integration_id='disabled', provider_key='disabled-provider', display_name='Disabled', enabled=False)
    f.store.upsert(integration_id='fixture-status', provider_key='fixture-status', display_name='Status fixture',
                   config={'private_url': 'https://hostname-canary.invalid'}, secrets={'private': 'secret-canary'},
                   enabled=True)
    home = HomeFixture()
    home.legacy = True
    home.context_tool_name = 'GetLiveContext'
    home.changed = True
    home.sensor = json.dumps({'success': False, 'result': 'Fixture context unavailable'})
    web_calls = []
    checks = ['Account for each enabled connection in the observed inventory.',
              'Record separate evidence for operational health or the blocker.']
    report = 'Gmail requiere renovar el acceso. MCP no pudo verificarse. ' + HEALTHY_RESULT
    server = None

    def discover(prompt):
        assert 'Planner owns scope and the next action' in prompt and INVENTORY_TOOL_ID in prompt
        return _tool(INVENTORY_TOOL_ID, {})

    def study(prompt):
        assert 'Study the observations' in prompt and 'Operational health, access and recovery require separate observations' in prompt
        assert '"provider": "fixture-status"' in prompt and '"provider": "mcp"' in prompt
        assert '"capabilities": ["mail_read"]' in prompt
        for secret in ('foreign-canary', 'foreign-provider', 'disabled-provider', 'hostname-canary', 'secret-canary'):
            assert secret not in prompt
        return _tool(REVISE_CHECKS_TOOL_ID, {'checks': checks})

    def gmail(prompt):
        assert all(check in prompt for check in checks) and 'Planner owns scope and the next action' in prompt
        return _tool(OWNER_GMAIL_TOOL_ID, {'unit': 'messages'})

    def mcp(prompt):
        assert 'renewal_required' in prompt
        return _tool(owner_mcp.WRITE_TOOL, {'server_id': server['id'], 'revision': server['revision'],
                     'tool_name': 'GetLiveContext', 'arguments': {}, 'query': 'fixture status'})

    def independent(prompt):
        assert 'The entity context could not be verified' in prompt
        assert WEB_FETCH_TOOL_ID in prompt and 'host tools available: []' not in prompt
        return _tool(WEB_FETCH_TOOL_ID, {'url': STATUS_URL})

    def answer(prompt):
        assert HEALTHY_RESULT in prompt and 'renewal_required' in prompt
        assert all(check in prompt for check in checks)
        return {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': report}

    def configure(runtime):
        nonlocal server
        _runtime_with_checks(runtime, f, web_calls)
        runtime.mcp_management = McpManagement(runtime.integration_store, runtime.user_store, http=home,
                                               callback_factory=CallbackFixture)
        draft = runtime.mcp_management.prepare('owner', endpoint='http://homeassistant.local:8123/api/mcp',
                                               bearer_token=home.access_token)
        server = runtime.mcp_management.commit('owner', draft_id=draft['id'], tool_names=['GetLiveContext'])

    planner = ScriptedStudy([discover, study, gmail, mcp, independent, answer])
    with calendar_worker(f, tmp_path, None, planner, configure_runtime=configure) as (daemon, queue, conversation, _):
        task = queue.enqueue_trusted_local_owner(prompt='Revisa todas mis integraciones habilitadas e informa cuáles funcionan.',
                                                 peer_uid=os.getuid())
        assert worker_status(lambda: daemon.owner_message_status(task), timeout=10) == 'ready', daemon.owner_message_status_payload(task)
        with queue._connect() as conn:
            raw, = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (task,)).fetchone()
        metadata = json.loads(raw)['metadata']
        checkpoint = metadata['single_loop_checkpoint']
        assert checkpoint['state']['working_checks'] == checks
        observations = [metadata['owner_read_observations'][ref] for ref in checkpoint['state']['evidence_sources']]
        assert [row['tool_id'] for row in observations] == [INVENTORY_TOOL_ID, OWNER_GMAIL_TOOL_ID, owner_mcp.WRITE_TOOL, WEB_FETCH_TOOL_ID]
        assert [r['provider'] for r in observations[0]['inventory_observation']['integrations']] == ['fixture-status', 'google', 'mcp']
        assert observations[2]['mcp_observation'] == {'status': 'entity_lookup', 'coverage': 'unavailable', 'entities': []}
        draft = daemon.take_owner_desktop_draft(task)
        assert draft['message'] == report and not draft.get('private_mcp_read')
        daemon.acknowledge_owner_desktop_draft(task, draft['acknowledgement_token'])
        assert any(event.role == 'assistant' and event.content == report for event in conversation.list(owner_user_id='owner'))
    assert planner.calls == 6 and home.calls == [('GetLiveContext', {})] and web_calls == [STATUS_URL]


def test_inventory_change_before_pickup_withholds_the_older_scope(f, tmp_path):
    f.store.upsert(integration_id='fixture', provider_key='fixture-status', display_name='Status fixture', enabled=True)

    def answer(prompt):
        assert '"provider": "fixture-status"' in prompt
        return {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': 'The status fixture is configured.'}

    planner = ScriptedStudy([lambda _: _tool(INVENTORY_TOOL_ID, {}), answer])
    with calendar_worker(f, tmp_path, None, planner) as (daemon, queue, conversation, _):
        task = queue.enqueue_trusted_local_owner(prompt='List my enabled integrations.', peer_uid=os.getuid())
        assert worker_status(lambda: daemon.owner_message_status(task)) == 'ready'
        f.store.set_enabled('fixture', False)
        with pytest.raises(OwnerRecoveryUnavailable):
            daemon.take_owner_desktop_draft(task)
        assert all(event.role != 'assistant' for event in conversation.list(owner_user_id='owner'))
    assert planner.calls == 2


@pytest.mark.parametrize('replace_before_report, linked_criteria, attempt_endpoint, real_study', [
    pytest.param(False, False, False, False, id='legacy-outage-reload'),
    pytest.param(False, True, False, False, id='unattempted-endpoint'),
    pytest.param(False, True, True, False, id='attempted-endpoint'),
    pytest.param(True, True, False, False, id='replaced-grant'),
    pytest.param(False, True, False, True, id='combined-study-target'),
    pytest.param(True, True, False, True, id='combined-replaced-grant'),
])
def test_partial_report_survives_inference_outage_restart_and_revocation(
    f, tmp_path, monkeypatch, replace_before_report, linked_criteria, attempt_endpoint, real_study,
):
    from alphonse.agent_v2.core.intelligence.simple_loop import study
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_check_targets import (
        owner_endpoint_check, unattempted_endpoint_proof,
    )
    from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_candidate import CandidateState
    from alphonse.agent_v2.integrations.oauth import OAuthError
    from test_gmail_unread import grant

    if real_study and not hasattr(study, 'StudyTarget'):
        pytest.skip('The combined #314 and #315 candidate exercises the real Study target accessor.')

    connect(f, connection='fixture-gmail')
    grant(f, 'fixture-gmail', 'gmail-owner-grant')
    connect_calendar(f)
    f.store.upsert(integration_id='fixture-status', provider_key='fixture-status', display_name='Status fixture',
                   config={'private_url': 'https://hostname-canary.invalid'}, secrets={'private': 'secret-canary'},
                   enabled=True)
    checks = ['Establish enabled connection scope and check operational health.',
              'Check the status endpoint when its address is available.']
    calendar_calls = []
    web_calls = []
    observed_inference = []

    endpoint = owner_endpoint_check(GOAL)
    assert endpoint.url == STATUS_URL and endpoint.hostname == 'example.test'

    def linked_checks(inventory_ref, gmail_ref, calendar_ref):
        return (
            {'id': 'scope', 'status': 'satisfied', 'description': 'Enabled connections established',
             'evidence_refs': [inventory_ref], 'resolves_when': ''},
            {'id': 'gmail', 'status': 'open', 'description': 'Check the Gmail Inbox',
             'evidence_refs': [gmail_ref], 'resolves_when': 'Gmail confirms a count'},
            {'id': 'calendar', 'status': 'open', 'description': 'Check Calendar: private-study-canary',
             'evidence_refs': [calendar_ref], 'resolves_when': 'Calendar returns an authorized response'},
            {'id': 'public-status', 'status': 'open', 'description': 'Check the public status endpoint',
             'evidence_refs': [], 'resolves_when': 'The status endpoint responds', 'target_id': endpoint.id},
        )

    if linked_criteria and not real_study:
        def criteria_for_refs(state, visible_refs):
            refs = tuple(state.evidence_sources[:3])
            return linked_checks(*refs) if set(refs) <= visible_refs else ()

        monkeypatch.setattr(study, 'study_criteria', criteria_for_refs, raising=False)

    def study_check(prompt):
        projected = re.findall(r'^\[(owner-read:[a-f0-9]+)\] Observation:', prompt, flags=re.MULTILINE)
        assert len(projected) == 3 and endpoint.id in prompt
        assert '"label": "example.test", "disposition": "unattempted"' in prompt
        return _tool(REVISE_CHECKS_TOOL_ID, {'assessment': {'status': 'unknown', 'basis': 'unknown',
            'reason': 'Keep the operational checks open until their outcomes are independently verified.',
            'evidence_refs': projected, 'criteria': list(linked_checks(*projected))}})

    def outage(prompt):
        observed_inference.append(prompt)
        if replace_before_report:
            f.accounts.revoke_grant(f.owner, grant_id='gmail-owner-grant', expected_revision=1)
            grant(f, 'fixture-gmail', 'replacement-gmail-grant')
        raise RuntimeError('private inference exception')

    def calendar(context):
        context.guard()
        calendar_calls.append(context.calendar_window)
        raise OAuthError('oauth_operation_in_progress')

    def gmail(_session, *, guard, **_options):
        guard()
        return {'status': 'blocked', 'reason': 'gmail_access_expired'}

    def configure(runtime):
        _runtime_with_checks(runtime, f, web_calls)
        runtime.owner_gmail_service = OwnerGmailService(f.accounts, lambda _: f.service)
        runtime.owner_gmail_service.reader.count = gmail
        runtime.owner_calendar_service.adapter.list_summary = calendar

    steps = [
        lambda _: _tool(INVENTORY_TOOL_ID, {}),
        lambda _: _tool(OWNER_GMAIL_TOOL_ID, {'unit': 'messages'}),
        lambda _: _tool(OWNER_CALENDAR_TOOL_ID, WINDOW),
    ]
    if real_study:
        steps.append(study_check)
    else:
        steps.insert(1, lambda _: _tool(REVISE_CHECKS_TOOL_ID, {'checks': checks}))
    if attempt_endpoint:
        steps.append(lambda _: _tool(WEB_FETCH_TOOL_ID, {'url': STATUS_URL}))
    planner = ScriptedStudy([*steps, outage])

    def owner_history(client, message_id, *, verified=True):
        history = client.request('desktop_conversation_history', user='owner', include_private_cards=verified)
        matches = [row for row in history['messages'] if row['id'] == message_id]
        assert len(matches) == 1 and matches[0]['role'] == 'user'
        return matches[0]

    with calendar_worker(f, tmp_path, None, planner, socket=True, configure_runtime=configure) as (daemon, queue, conversation, client):
        task = client.request('experimental_owner_ingress', prompt=GOAL)['message_id']
        assert worker_status(lambda: daemon.owner_message_status(task)) == 'failed'
        status = client.request('experimental_owner_status', message_id=task)
        assert status['status'] == 'failed' and status['failure_code'] == 'model_unavailable'
        report = status['failure_recovery']
        assert report == owner_history(client, task)['failure_recovery']
        assert 'failure_recovery' not in owner_history(client, task, verified=False)
        named = linked_criteria and not replace_before_report
        expected_open_checks = 3 if named or real_study else 2
        assert report['open_checks'] == expected_open_checks
        expected_criteria = [{'sources': ['gmail']}, {'sources': ['calendar']}] if named else []
        if named and not attempt_endpoint:
            expected_criteria.append({'hostname': 'example.test', 'status': 'unattempted'})
        assert report['open_criteria'] == expected_criteria
        assert not any(row['status'] == 'unattempted' for row in report['rows'])
        assert STATUS_URL not in json.dumps(report)
        with queue._connect() as conn:
            checkpoint_json, = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (task,)).fetchone()
        raw = json.loads(checkpoint_json)
        state = CandidateState.restore(raw['metadata']['single_loop_checkpoint']['state'])
        assert (unattempted_endpoint_proof(raw, state) is not None) is not attempt_endpoint
        incomplete = deepcopy(raw)
        incomplete['metadata']['owner_read_observations'].pop(state.evidence_sources[0])
        assert unattempted_endpoint_proof(incomplete, state) is None
        pending = deepcopy(raw)
        pending['metadata']['owner_read_pending_action'] = {'kind': 'tool'}
        assert unattempted_endpoint_proof(pending, state) is None
        assert 'Check the public status endpoint' not in json.dumps(report)
        assert 'private-study-canary' not in json.dumps(report)
        gmail_failure = {'source': 'gmail', 'status': 'failed', 'reason': 'renewal_required'}
        assert (gmail_failure in report['rows']) is not replace_before_report
        assert report['next_action'] == (None if replace_before_report else 'open_gmail_settings')
        assert {'source': 'calendar', 'status': 'failed', 'reason': 'credential_busy'} in report['rows']
        assert {'source': 'inventory', 'status': 'configured', 'provider': 'fixture-status', 'count': 1} in report['rows']
        assert all(row['status'] != 'confirmed' for row in report['rows'])
        assert not any(term in json.dumps(report) for term in ('hostname-canary', 'secret-canary',
                                                               'private inference exception', CALENDAR_ID))
        assert len(conversation.list(owner_user_id='owner')) == 1

    with calendar_worker(f, tmp_path, None, planner, socket=True, configure_runtime=configure) as (_, _, _, client):
        assert owner_history(client, task)['failure_recovery'] == report
        assert client.request('experimental_owner_status', message_id=task)['failure_recovery'] == report
        f.accounts.revoke_grant(f.owner, grant_id='grant', expected_revision=1)
        changed = owner_history(client, task)['failure_recovery']
        assert not any(row['source'] == 'calendar' for row in changed['rows'])
        assert changed['open_criteria'] == []
        assert any(row['source'] == 'gmail' for row in changed['rows']) is not replace_before_report
        assert changed['next_action'] == (None if replace_before_report else 'open_gmail_settings')
        assert 'credential_busy' not in json.dumps(changed)
        grant_id = 'replacement-gmail-grant' if replace_before_report else 'gmail-owner-grant'
        f.accounts.revoke_grant(f.owner, grant_id=grant_id, expected_revision=1)
        changed = owner_history(client, task)['failure_recovery']
        assert changed['next_action'] is None
        assert not any(row['source'] in {'calendar', 'gmail'} for row in changed['rows'])
        assert any(row['source'] == 'inventory' for row in changed['rows'])
        assert 'renewal_required' not in json.dumps(changed)
    assert planner.calls == 5 + attempt_endpoint and len(observed_inference) == 1
    assert calendar_calls == [(WINDOW['time_min'], WINDOW['time_max'])]
    assert web_calls == ([STATUS_URL] if attempt_endpoint else [])


@pytest.mark.parametrize('goal', [
    'Check https://password@example.test/status.',
    'Check https://example.test/status?token=private.',
    'Check https://example.test/status#private.',
    'Check https://example.test/status and https://other.test/status.',
])
def test_endpoint_target_does_not_label_ambiguous_or_credential_bearing_urls(goal):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_check_targets import owner_endpoint_check

    assert owner_endpoint_check(goal) is None


@pytest.mark.parametrize('disposition', ['denied', 'failed', 'incomplete', 'pending'])
def test_scoped_execution_receipt_preserves_independent_work_and_original_turn(
    f, tmp_path, monkeypatch, disposition,
):
    from alphonse.agent_v2.core.intelligence.simple_loop import owner_calendar, owner_read_processor
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_tool_outcome import PendingOwnerRead
    from test_owner_calendar import grant_calendar

    connect_calendar(f)
    f.store.upsert(integration_id='fixture-status', provider_key='fixture-status', display_name='Fixture status',
                   enabled=True, config={})
    correlation = 'opaque-private-operation-token'
    diagnostic = 'secret-bearing-adapter-diagnostic'
    dispositions = []
    calls = []
    reserved = []

    def plan_inventory(prompt):
        assert f'"status": "{disposition}"' in prompt
        assert correlation not in prompt and diagnostic not in prompt
        dispositions.append(disposition)
        return _tool(INVENTORY_TOOL_ID, {})

    def outage(prompt):
        assert '"provider": "fixture-status"' in prompt
        assert correlation not in prompt and diagnostic not in prompt
        raise RuntimeError('disposable inference outage')

    def pending_study(prompt):
        assert 'This decision is Study' in prompt and correlation not in prompt
        [ref] = re.findall(r'^\[(owner-read:[a-f0-9]+)\] Observation:', prompt, flags=re.MULTILINE)
        return _tool(REVISE_CHECKS_TOOL_ID, {'assessment': {'status': 'waiting', 'basis': 'condition',
            'reason': 'The Calendar operation was reported pending.',
            'evidence_refs': [ref], 'criteria': [{
                'id': 'calendar-window', 'status': 'open', 'description': 'Check the requested Calendar window.',
                'evidence_refs': [ref], 'resolves_when': 'Calendar finishes processing the request.',
            }]}})

    def repeat_pending(prompt):
        assert 'Previous Study assessment' in prompt and '"status": "waiting"' in prompt
        return _tool(OWNER_CALENDAR_TOOL_ID, WINDOW)

    def inventory_after_refusal(prompt):
        assert 'No second operation was started' in prompt
        return plan_inventory(prompt)

    def inventory_study(prompt):
        assert 'This decision is Study' in prompt and correlation not in prompt
        pending_ref, inventory_ref = re.findall(r'^\[(owner-read:[a-f0-9]+)\] Observation:', prompt, flags=re.MULTILINE)
        return _tool(REVISE_CHECKS_TOOL_ID, {'assessment': {'status': 'advancing', 'basis': 'evidence',
            'reason': 'The enabled integration scope is recorded, and the Calendar result is still pending.',
            'evidence_refs': [pending_ref, inventory_ref], 'criteria': [{
                'id': 'calendar-window', 'status': 'open', 'description': 'Check the requested Calendar window.',
                'evidence_refs': [pending_ref], 'resolves_when': 'Calendar finishes processing the request.',
            }, {
                'id': 'integration-scope', 'status': 'satisfied', 'description': 'Check the enabled integration scope.',
                'evidence_refs': [inventory_ref], 'resolves_when': '',
            }]}})

    steps = [pending_study, repeat_pending, inventory_after_refusal, inventory_study] if disposition == 'pending' else [plan_inventory]
    planner = ScriptedStudy([lambda _: _tool(OWNER_CALENDAR_TOOL_ID, WINDOW), *steps, outage])

    def calendar(actor, arguments, *, guard, **_options):
        assert actor == "owner" and arguments == WINDOW
        guard()
        calls.append(arguments)
        if disposition == 'failed':
            raise RuntimeError(diagnostic)
        if disposition == 'pending':
            return PendingOwnerRead(correlation)
        assert disposition == 'incomplete'
        return {'status': 'complete', 'unexpected_private_field': diagnostic}

    original_reserve = OwnerAtomicCheckpoint.reserve

    def reserve(checkpoint, **kwargs):
        result = original_reserve(checkpoint, **kwargs)
        if kwargs.get('tool_id') == OWNER_CALENDAR_TOOL_ID:
            reserved.append(kwargs['reservation_id'])
        return result

    original_window = owner_read_processor.calendar_window

    def calendar_window(arguments, **options):
        if disposition == 'denied' and reserved:
            raise ValueError('disposable scope changed before dispatch')
        return original_window(arguments, **options)

    monkeypatch.setattr(OwnerAtomicCheckpoint, 'reserve', reserve)
    monkeypatch.setattr(owner_read_processor, 'calendar_window', calendar_window)

    def configure(runtime):
        runtime.owner_calendar_service.observe = calendar
        definition = owner_calendar.build_owner_calendar_tool_definition()
        metadata = {**definition.descriptor.metadata, 'owner_pending_read': True}
        runtime.core.tools.register(replace(definition, descriptor=replace(definition.descriptor, metadata=metadata)))

    def history(client, message_id):
        messages = client.request('desktop_conversation_history', user='owner', include_private_cards=True)['messages']
        return next(message for message in messages if message['id'] == message_id)

    with calendar_worker(f, tmp_path, None, planner, socket=True, configure_runtime=configure) as (daemon, queue, _, client):
        task = client.request('experimental_owner_ingress', prompt=GOAL)['message_id']
        assert worker_status(lambda: daemon.owner_message_status(task)) == 'failed'
        status = client.request('experimental_owner_status', message_id=task)
        report = status['failure_recovery']
        assert status['failure_code'] == 'model_unavailable'
        assert {'source': 'calendar', 'status': disposition} in report['rows']
        assert report['open_checks'] == 1
        assert report['open_criteria'] == [{'sources': ['calendar']}]
        log = client.request('experimental_owner_work_log', message_id=task)
        assert any(event['label'] == 'Google Calendar check' for event in log['events'])
        if disposition == 'denied':
            assert all('Checked Google Calendar' not in event['label'] for event in log['events'])
        assert {'source': 'inventory', 'status': 'configured', 'provider': 'fixture-status', 'count': 1} in report['rows']
        assert report['next_action'] is None and not report['unresolved_action']
        assert history(client, task)['failure_recovery'] == report
        with queue._connect() as conn:
            raw = json.loads(conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?',
                                            (task,)).fetchone()[0])
        metadata = raw['metadata']
        [binding] = [item for item in metadata['owner_read_observations'].values()
                     if item['tool_id'] == OWNER_CALENDAR_TOOL_ID]
        assert binding['tool_outcome']['status'] == disposition
        assert binding.get('pending_correlation') == (correlation if disposition == 'pending' else None)
        reservation = metadata['single_loop_checkpoint']['budget']['reservations'][reserved[0]]
        assert reservation['status'] == ('released' if disposition == 'denied' else 'settled')
        assert diagnostic not in json.dumps(raw)
        assert correlation not in json.dumps(status)

    with calendar_worker(f, tmp_path, None, planner, socket=True, configure_runtime=configure) as (_, _, _, client):
        assert history(client, task)['failure_recovery'] == report
        assert correlation not in json.dumps(history(client, task))
        f.accounts.revoke_grant(f.owner, grant_id='grant', expected_revision=1)
        for replacement in (False, True):
            if replacement:
                grant_calendar(f, CALENDAR_ID, 'replacement-calendar-grant')
            updated = history(client, task)['failure_recovery']
            assert {'source': 'evidence', 'status': 'withheld'} in updated['rows']
            assert not any(row['source'] == 'calendar' for row in updated['rows'])
            assert updated['open_checks'] == 1 and updated['open_criteria'] == []
            assert updated['next_action'] is None
            log = client.request('experimental_owner_work_log', message_id=task)
            assert all('Calendar' not in event['label'] for event in log['events'])
            assert {'label': 'Tool action', 'outcome': 'Earlier evidence is unavailable'} in log['events']

    assert planner.calls == (6 if disposition == 'pending' else 3) and dispositions == [disposition]
    assert calls == ([] if disposition == 'denied' else [WINDOW])


@pytest.mark.parametrize("scope", ["broad", "narrow", "no_followup", "private_success"],
                         ids=["all_enabled", "inbox_and_settings", "no_authorized_followup", "private_calendar_and_independent_check"])
def test_study_keeps_task_scope_after_status_batch(f, tmp_path, scope):
    broad = scope != "narrow"
    private_success = scope == "private_success"
    calendar_checked = scope in {"broad", "private_success"}
    goal = ("Revisa todas las integraciones habilitadas. Dime cuáles funcionan, cuáles fallan "
            "y qué puedes recuperar o qué requiere mi ayuda." if broad else
            "Comprueba únicamente los mensajes no leídos de Gmail y enumera las integraciones habilitadas.")
    if private_success:
        goal += " Incluye los mensajes no leídos de Outlook y el endpoint de prueba " + STATUS_URL + "."
        connect_inbox(f, connection_id="outlook")
    for provider in ("telegram", "mcp"):
        f.store.upsert(integration_id=provider, provider_key=provider, display_name=provider,
                       config={}, secrets={}, enabled=True)
    connect(f, connection="mail")
    connect_calendar(f, grant=calendar_checked)
    calls = []
    calendar_finding = (
        "Outlook requiere permiso para consultar su bandeja de entrada. "
        "Se pudo consultar Google Calendar. " + HEALTHY_RESULT if private_success else
        "No pude comprobar la lectura de Google Calendar porque el acceso estaba ocupado. "
        "Puedo volver a intentarlo más tarde.")
    if broad:
        message = (
            "Revisión parcial.\n\n"
            "Necesito tu ayuda con Gmail: renueva el acceso en Ajustes → Integraciones.\n\n"
            + (calendar_finding + "\n\n" if calendar_checked else "")
            + "Sin verificar: " + ("Google Calendar, " if not calendar_checked else "") + "MCP y Telegram."
        )
    else:
        message = (
            "No pude comprobar los mensajes no leídos de Gmail. "
            "Renueva el acceso en Ajustes → Integraciones.\n\n"
            "Integraciones habilitadas en Ajustes: Gmail, Google Calendar, MCP y Telegram."
        )

    def refs(prompt):
        return re.findall(r"^\[(owner-read:[a-f0-9]+)\] Observation:", prompt, flags=re.MULTILINE)

    def criterion(name, description, evidence, outstanding=""):
        return {"id": name, "description": description, "status": "open" if outstanding else "satisfied",
                "evidence_refs": evidence, "resolves_when": outstanding, "target_id": None}

    def assess(prompt, evidence_count):
        observed = refs(prompt)
        assert len(observed) == evidence_count
        inventory, *checks = observed
        criteria = [criterion("scope", "Identificar el alcance", [inventory])]
        if broad:
            criteria += [
                criterion("health", "Comprobar el estado de cada integración", observed, "Hay un resultado por capacidad"),
                criterion("recovery", "Determinar quién puede actuar", observed, "Se conocen los pasos de recuperación"),
            ]
        else:
            criteria.append(criterion("mail", "Informar el resultado de la consulta de Gmail",
                                       checks, "" if checks else "Hay un resultado del intento"))
        if checks:
            assert "renewal_required" in prompt
        return _tool(REVISE_CHECKS_TOOL_ID, {
            "assessment": {"status": "advancing", "basis": "evidence", "reason": "Se registró otro resultado.",
                           "criteria": criteria, "evidence_refs": observed}})

    def gmail(prompt):
        assert all(name in prompt for name in ("mail_read", "calendar_read", "telegram", "mcp"))
        return _tool(OWNER_GMAIL_TOOL_ID, {"independent_checks": ["enabled_integrations"]})

    def outlook(prompt):
        assert "outlook_inbox_unread" in prompt
        return _tool(OWNER_OUTLOOK_TOOL_ID, {})

    def calendar(prompt):
        assert "The status batch covers only its own checks" in prompt
        if private_success:
            assert "inbox_access_required" in prompt
        assert "renewal_required" in prompt
        assert OWNER_CALENDAR_TOOL_ID in prompt.partition("following host tools available: ")[2].split(". To use a tool")[0]
        return _tool(OWNER_CALENDAR_TOOL_ID, WINDOW)

    def web(prompt):
        assert "The status batch covers only its own checks" in prompt
        catalog = prompt.partition("following host tools available: ")[2].split(". To use a tool")[0]
        available = {item["tool_id"] for item in json.loads(catalog)}
        assert WEB_FETCH_TOOL_ID in available
        assert not {OWNER_CALENDAR_TOOL_ID, OWNER_GMAIL_TOOL_ID, owner_mcp.READ_TOOL} & available
        assert TITLE not in prompt
        return _tool(WEB_FETCH_TOOL_ID, {"url": STATUS_URL})

    def report(prompt):
        catalog = prompt.partition("following host tools available: ")[2].split(". To use a tool")[0]
        assert "List the requested items still unchecked by name" in prompt
        assert len(refs(prompt)) == (5 if private_success else 3 if calendar_checked else 2)
        if private_success:
            assert HEALTHY_RESULT in prompt and TITLE not in prompt
        elif calendar_checked:
            assert "credential_busy" in prompt
        elif not broad:
            assert not catalog and "No tools are available this turn." in prompt
            assert "Use owner_revise_progress_checks" not in prompt
        return {"kind": "answer", "text": message, "tool_id": None, "arguments": None}

    def configure(runtime):
        def observe_mail(actor, *, guard, **_options):
            guard()
            calls.append("gmail")
            return {"schema_version": 1, "provider": "gmail", "status": "unavailable", "reason": "renewal_required"}

        def observe_calendar(actor, arguments, *, guard, **_options):
            guard()
            calls.append("calendar")
            return {"status": "unavailable", "reason": "credential_busy"}

        runtime.owner_gmail_service = OwnerGmailService(f.accounts, lambda _: f.service)
        runtime.owner_gmail_service.observe = observe_mail
        if private_success:
            runtime.owner_outlook_service = outlook_service(f, None)

            def fetch(arguments):
                assert arguments == {"url": STATUS_URL}
                calls.append("web")
                return {"url": STATUS_URL, "final_url": STATUS_URL, "status_code": 200, "content_type": "text/plain",
                        "title": "Fixture status", "text": HEALTHY_RESULT, "truncated": False}

            web_definition = build_web_fetch_tool_definition(
                WebToolsSettings(enabled=True, searxng_base_url="https://example.test"))
            runtime.core.tools.register(replace(web_definition, callable=fetch))
        else:
            runtime.owner_calendar_service.observe = observe_calendar

    steps = [lambda _: _tool(INVENTORY_TOOL_ID, {}), lambda prompt: assess(prompt, 1), gmail,
             lambda prompt: assess(prompt, 2)]
    wire = None
    if private_success:
        wire = Wire(PAGE)
        steps.extend([outlook, lambda prompt: assess(prompt, 3),
                      calendar, lambda prompt: assess(prompt, 4), web, lambda prompt: assess(prompt, 5)])
    elif calendar_checked:
        steps.extend([calendar, lambda prompt: assess(prompt, 3)])
    planner = ScriptedStudy([*steps, report])
    with calendar_worker(f, tmp_path, wire, planner, socket=True, configure_runtime=configure) as (_, queue, _, client):
        task = client.request("experimental_owner_ingress", prompt=goal)["message_id"]
        status = lambda: client.request("experimental_owner_status", message_id=task)["status"]
        with queue._connect() as conn:
            assert worker_status(status, timeout=10) == "ready"
            [raw] = conn.execute("SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?", (task,)).fetchone()
        metadata = json.loads(raw)["metadata"]
        state = metadata["single_loop_checkpoint"]["state"]
        batch = [INVENTORY_TOOL_ID, OWNER_GMAIL_TOOL_ID]
        if private_success:
            batch.append(OWNER_OUTLOOK_TOOL_ID)
        if calendar_checked:
            batch.append(OWNER_CALENDAR_TOOL_ID)
        if private_success:
            batch.append(WEB_FETCH_TOOL_ID)
        assert [metadata["owner_read_observations"][ref]["tool_id"] for ref in state["evidence_sources"]] == batch
        assert {item["id"] for item in state["study_assessment"]["assessment"]["criteria"]
                if item["status"] == "open"} == ({"health", "recovery"} if broad else set())
        pickup = client.request("experimental_owner_take_draft", message_id=task)
        assert pickup["kind"] == "answer"
        if private_success:
            assert pickup["private_calendar"] is True and "outlook_inbox_status" not in pickup
            assert pickup["private_card_companion"] == message
            assert TITLE in pickup["message"] and pickup["message"].endswith(message)
        else:
            assert pickup["message"] == message
        client.request("experimental_owner_ack_draft", message_id=task,
                       acknowledgement_token=pickup["acknowledgement_token"])
        history = client.request("desktop_conversation_history", user="owner", include_private_cards=True)["messages"]
        saved = next(row for row in history if row["id"] == "owner:" + task)
        if private_success:
            assert saved["content"].endswith(message) and TITLE not in saved["content"]
            assert saved["private_card"]["provider"] == "calendar"
            assert saved["private_card"]["companion"] == message
        else:
            assert saved["content"] == message
    if private_success:
        assert calls == ["gmail", "web"]
        assert len(wire.calls) == 1
    else:
        assert calls == (["gmail", "calendar"] if calendar_checked else ["gmail"])
    assert planner.calls == len(steps) + 1
