"""Private test socket, upgraded and fresh controls, simulated owner and receiver."""
from datetime import datetime, timedelta, timezone
import json
import time
from types import SimpleNamespace

import pytest

from alphonse.agent_v2.core.inference import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedules import execute_owner_schedules
from alphonse.agent_v2.core.scheduled_tasks import ScheduledTaskStore
from alphonse.agent_v2.evaluation.dojo_commitment_recovery import (
    Clock, GOALS, V2UserStore, ZONE, _wait, _worker, interrupted, seed, snapshot,
)
from alphonse.agent_v2.owner_desktop_reminders import OwnerDesktopReminders


class Provider:
    supports_image_input = False

    def __init__(self, reply=None):
        self.reply = reply
        self.calls = []

    def generate_json(self, request):
        self.calls.append(request.metadata.get('owner_reasoning_review') or 'planner')
        value = self.reply(request, len(self.calls))
        return InferenceResult(json_value=value, raw_response=json.dumps(value), usage={'input_tokens': 100, 'output_tokens': 20})


def router(provider):
    return InferenceRouter(provider=provider, default_profile=ModelProfile('test', 'fixture', 'offline'))


def home(root):
    path = root / 'owner.sqlite'
    users = V2UserStore(path)
    owner = users.onboard(display_name='Nora', users_root=root / 'users')
    users.set_timezone(ZONE.key, owner.user_id)
    return path, owner.user_id


def test_clear_selected_history_via_owner_ipc_survives_restart(tmp_path):
    path, owner = home(tmp_path)
    clock, model = Clock(), Provider()
    seed(path, owner, clock())
    method = 'owner_commitment_visibility'
    with _worker(tmp_path, router(model), clock, lambda *a, **k: None) as (client, queue):
        before = snapshot(queue)
        report = client.request('owner_commitment_review')
        active, = [i for i in report['items'] if i['attention'] == 'active']
        quiet = [i for i in report['items'] if i['attention'] == 'history']
        assert len(quiet) == 3 and not any(i['cleared'] for i in quiet)
        targets = [dict(id=i['id'], visibility_version=i['visibility_version']) for i in reversed(quiet)]
        request = dict(action='clear', items=targets)
        for invalid in [dict(actor_user_id=owner), dict(action='dismiss'), dict(items=[]),
                        dict(items=targets + targets), dict(items=[None]),
                        dict(items=[dict(targets[0], version='wrong')]),
                        dict(items=targets + [dict(id=active['id'], visibility_version=active['version'])]),
                        dict(items=[targets[0], dict(targets[1], visibility_version='0'*64)])]:
            with pytest.raises(RuntimeError):
                client.request(method, **{**request, **invalid})
        assert client.request('owner_commitment_review') == report
        assert client.request(method, **request) == dict(action='clear', ids=[i['id'] for i in targets])
        assert snapshot(queue) == before
    with _worker(tmp_path, router(model), clock, lambda *a, **k: None) as (client, queue):
        current = client.request('owner_commitment_review')
        assert active in current['items'] and current['counts'] == report['counts']
        hidden = [i for i in current['items'] if i.get('cleared')]
        assert len(hidden) == 3
        first = hidden[0]
        client.request(method, action='restore', items=[dict(id=first['id'], visibility_version=first['visibility_version'])])
        restored = client.request('owner_commitment_review')
        assert [i for i in restored['items'] if i.get('cleared')] == hidden[1:]
        assert snapshot(queue) == before
    assert not model.calls


def test_upgrade_after_preventive_choice_restart_and_lost_ack(tmp_path):
    path, owner = home(tmp_path)
    clock = Clock()
    clock.instant = datetime(2027, 2, 10, 12, tzinfo=timezone.utc)
    model = Provider()
    with _worker(tmp_path, router(model), clock, lambda *a, **k: None) as (client, queue):
        assert client.request('owner_commitment_review')['items'] == []
        assert not client.request('get_dream_settings')['enabled']
        seed(path, owner, clock())
        before = snapshot(queue)
        review = client.request('owner_commitment_review')
        status = client.request('status')
        assert status['outbound_queue_size'] == 1 and status['due_schedules'] == 0
        assert status['commitment_counts'] == review['counts']
        assert snapshot(queue) == before
        risks = [x for x in review['items'] if x['private_review_eligible']]
        assert len(risks) == 1
        item, = risks
        assert item['impact'] == 'missed'
        request = dict(id=item['id'], version=item['version'], action='replace', request_id='5' * 32)
        first = client.request('owner_commitment_resolve', **request)
        assert first['next_run_at'] == '2027-02-15T15:00:00+00:00'
        assert snapshot(queue)['v2_outbox'] == before['v2_outbox']
    with _worker(tmp_path, router(model), clock, lambda *a, **k: None) as (client, queue):
        assert client.request('owner_commitment_resolve', **request) == first
        assert not any(i['private_review_eligible'] for i in client.request('owner_commitment_review')['items'])
        with queue._connect() as conn:
            assert conn.execute('SELECT status FROM v2_scheduled_tasks').fetchone()[0] == 'cancelled'
            assert conn.execute('SELECT count(*) FROM owner_commitment_resolutions').fetchone()[0] == 1
    assert not model.calls
    # Observe the actual offer independently. Lose the acknowledgement,
    # reopen the store, cross a clock rollback, then reach the next month.
    receiver = []
    for instant in ('2027-02-15T15:00', '2027-02-15T15:01', '2027-02-15T14:59',
                    '2027-02-15T15:00', '2027-03-15T15:00', '2027-03-15T15:01'):
        due = datetime.fromisoformat(instant + '+00:00')
        message = OwnerDesktopReminders(path).take_due(owner, now=due)['reminder']
        if message:
            receiver.append(message['due_at'])
    assert receiver == ['2027-02-15T15:00:00+00:00', '2027-03-15T15:00:00+00:00']


def test_normal_schedule_read_protects_linked_source():
    store = ScheduledTaskStore()
    store.create_task(owner_user_id='owner', project_id='revoked', name='Secret title', prompt='Sensitive',
                      schedule_kind='once', run_at=(datetime.now(timezone.utc) + timedelta(days=2)).isoformat())
    context = SimpleNamespace(task=SimpleNamespace(user='owner'), schedule_store=store, cancellation_checker=lambda: False)
    result = execute_owner_schedules({}, context=context)
    assert result['schedules'] == [{'status': 'protected', 'reason': 'project_access_required'}]


@pytest.mark.parametrize('action', ['dismiss', 'restore'])
def test_owner_warning_change_with_dreaming_off(tmp_path, action):
    path, owner = home(tmp_path)
    interrupted(path, owner)
    expected = 'dismissed' if action == 'dismiss' else 'active'

    def reply(request, call):
        if call == 1:
            return dict(kind='tool', tool_id='native.owner_schedules', arguments={'review_commitments': True}, text=None)
        if call == 2:
            assert item['version'] in request.prompt
            assert item['attention_key'] not in request.prompt
            return dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=dict(
                operation='recover', action=action, scheduled_task_id=item['id'], version=item['version'],
                request_quote=GOALS[action]))
        if request.metadata.get('owner_reasoning_review') == 'commitment_recovery':
            assert action in request.prompt
            return {'supported': True}
        assert expected in request.prompt
        return dict(kind='answer', tool_id=None, arguments=None, text='Only the warning has changed.')

    model = Provider(reply)
    with _worker(tmp_path, router(model), Clock(), lambda *a, **k: None) as (client, queue):
        assert not client.request('get_dream_settings')['enabled']
        item, = client.request('owner_commitment_review')['items']
        assert item['attention'] == 'active' and item['dismissible']
        baseline = snapshot(queue)
        if action == 'restore':
            client.request('owner_commitment_attention', id=item['id'], version=item['version'],
                           action='dismiss', request_id='7' * 32)
            item, = client.request('owner_commitment_review')['items']
        mid = client.request('experimental_owner_ingress', prompt=GOALS[action])['message_id']
        assert _wait(client, mid, 8)['status'] == 'ready', model.calls
        assert 'commitment_recovery' in model.calls
        result = client.request('experimental_owner_take_draft', message_id=mid)
        assert result['message'] == 'Only the warning has changed.'
        client.request('experimental_owner_ack_draft', message_id=mid,
                       acknowledgement_token=result['acknowledgement_token'])
    with _worker(tmp_path, router(model), Clock(), lambda *a, **k: None) as (client, queue):
        updated, = client.request('owner_commitment_review')['items']
        assert updated['attention'] == expected
        assert updated['reason'] == item['reason'] == 'execution_unknown'
        assert snapshot(queue) == baseline


@pytest.mark.parametrize('change', ['target', 'unrelated', 'denied'])
def test_commitment_dispatch_rechecks_observation(tmp_path, change):
    path, owner = home(tmp_path)
    clock = Clock()
    seed(path, owner, clock())
    updated = []
    def reply(request, call):
        if call == 1 or (call == 4 and change == 'target'):
            return dict(kind='tool', tool_id='native.owner_schedules', arguments={'review_commitments': True}, text=None)
        if call == 2:
            assert item['version'] in request.prompt
            return dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=dict(
                operation='recover', action='cancel', scheduled_task_id=item['id'], version=item['version'],
                request_quote=GOALS['cancel']))
        if request.metadata.get('owner_reasoning_review') == 'commitment_recovery':
            with queue._connect() as conn:
                if change == 'target':
                    conn.execute("UPDATE v2_scheduled_tasks SET name='Other schedule'")
                elif change == 'unrelated':
                    conn.execute("UPDATE v2_outbox SET status='delivered' WHERE integration_id='desktop'")
            return {'supported': change != 'denied'}
        if change == 'target':
            updated.append('Other schedule' in request.prompt and item['version'] not in request.prompt)
        return dict(kind='answer', tool_id=None, arguments=None,
                    text='Cancelado.' if change == 'unrelated' else 'No hice cambios.')
    model = Provider(reply)
    with _worker(tmp_path, router(model), clock, lambda *a, **k: None) as (client, queue):
        item, = [i for i in client.request('owner_commitment_review')['items'] if i['kind'] == 'schedule']
        mid = client.request('experimental_owner_ingress', prompt=GOALS['cancel'])['message_id']
        status = _wait(client, mid, 8)
        report = client.request('owner_commitment_review')
        assert len(report['history']) == int(change == 'unrelated'), (status, model.calls)
        assert 'commitment_recovery' in model.calls
        if change == 'target':
            assert updated and all(updated)
        if change != 'denied':
            assert status['status'] == 'ready', (status, model.calls)
            result = client.request('experimental_owner_take_draft', message_id=mid)
            assert ('Cancelado' in result['message']) == (change == 'unrelated')


def test_desktop_attention_after_restart(tmp_path):
    """Only the display changes. No resubmission, lost dependency or truncated reminder queue."""
    from alphonse.agent_v2.evaluation.dojo_held_followups import PausedProvider

    home(tmp_path)
    provider = PausedProvider()

    def start():
        return _worker(tmp_path, router(provider), Clock(), lambda *a, **k: None)

    def request(name, **params):
        return client.request('experimental_owner_' + name, **params)

    with start() as (client, _):
        mid = request('ingress', prompt='Prepare a list of fruit.')['message_id']
        try:
            assert provider.entered.wait(8)
            for operation, tag, prompt in [('steer', 'a', 'Use green apples.'), ('followup', 'b', 'Add pears.')]:
                fields = dict(active_message_id=mid, prompt=prompt)
                request('composer_save', id=tag * 32, **fields)
                assert request('composer_list')['items'][-1]['resolution'] == 'unresolved'
                request(operation + '_add', request_id=tag * 32, **fields)
                assert request('composer_list')['items'][-1]['resolution'] == 'submitted'
            assert request('followup_list')['items'][0]['status'] == 'queued'
            assert request('steer_list')['items'][0]['request_active'] is True
        finally:
            provider.release.set()

        for message_id in (mid, 'b' * 32):
            # A held follow-up has no status until the preceding answer is acknowledged.
            deadline = time.monotonic() + 8
            while request('status', message_id=message_id)['status'] != 'ready':
                assert time.monotonic() < deadline, message_id
                time.sleep(.05)
            answer = request('take_draft', message_id=message_id)
            request('ack_draft', message_id=message_id, acknowledgement_token=answer['acknowledgement_token'])

        due = (datetime.now(timezone.utc) + timedelta(days=5)).isoformat()
        # Identical due times force the cursor to use its second key.
        created = {client.request('owner_reminder_create', request_id=f'{i:032x}', due_at=due,
                                  message=f'Water seedling {i}')['id'] for i in range(1, 102)}
        assert len(created) == 101

    with start() as (client, _):
        assert [item['resolution'] for item in request('composer_list')['items']] == ['submitted'] * 2
        followup, = request('followup_list')['items']
        update, = request('steer_list')['items']
        assert followup['status'] == 'completed' and not followup['can_remove']
        assert update['status'] == 'included_in_planning' and not update['request_active']
        assert not update['can_remove'] and update['remove_blocked_reason'] == 'dependent_followups'
        first = client.request('owner_reminder_list')
        second = client.request('owner_reminder_list', cursor=first['next_cursor'])
        assert len(first['reminders']) == 100
        assert len(second['reminders']) == 1 and second['next_cursor'] is None
        assert {item['id'] for item in first['reminders'] + second['reminders']} == created
        assert provider.calls == 3
