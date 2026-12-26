"""Exercise the widget against real disposable schedules and a fake Telegram peer."""
from datetime import datetime, timedelta, timezone

import pytest

from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_origin import create_schedule_origin_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_reminders import deliver_due_reminders
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER, ScheduledTaskStore
from alphonse.agent_v2.owner_desktop_reminders import OwnerDesktopReminders
from alphonse.agent_v2.owner_reminder_snapshot import reminder_snapshot
from test_owner_reminder_grants import allow, update
from test_owner_telegram_handoff import ready


def create(ready, *, delegated=True):
    queue, atomic, _ = ready
    now = datetime.now(timezone.utc)
    due = now + timedelta(minutes=5)
    grant = allow(queue, 'Meal preparation', (due + timedelta(minutes=1)).isoformat()) if delegated else None
    store = ScheduledTaskStore(queue.db_path)
    with atomic._transaction() as conn:
        record = store.create_task(owner_user_id=atomic.task.user, name='Check', prompt=atomic.task.goal,
            schedule_kind='once', run_at=due.isoformat(), delivery_mode='direct',
            job_kind=OWNER_TELEGRAM_REMINDER, payload={'message': 'Check the oven'},
            origin_channel={'reminder_grant': grant['version']} if grant else {},
            idempotency_key='owner-schedule:' + atomic.task.message_id, now=now, connection=conn)
        create_schedule_origin_locked(conn, atomic.task, record)
    return due, record.scheduled_task_id, grant


@pytest.mark.parametrize('accepted', [True, False])
def test_independent_delivery_and_uncertainty_survive_refresh_and_restart(ready, accepted):
    queue, atomic, context = ready
    owner = atomic.task.user
    due, schedule_id, _ = create(ready)
    item, = reminder_snapshot(queue, owner)['items']
    assert item.pop('origin_at')
    assert item == dict(id=schedule_id, message='Check the oven', channel='telegram', delegated=True,
                        activity='Meal preparation', due_at=due.isoformat(), state='pending')
    attempts = []
    queue._owner_schedule_clock = lambda: due + timedelta(seconds=10)
    for _ in range(2):
        deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
            send=lambda **kw: attempts.append(kw) or ('provider-id' if accepted else ''), stopping=lambda: False)
        reopened = SQLiteMessageQueue(queue.db_path, experimental_claim_fencing=True)
        current = reminder_snapshot(reopened, owner)['items']
        if accepted:
            assert current == []
        else:
            assert len(current) == 1 and current[0]['state'] == 'unconfirmed'
    assert len(attempts) == 1


@pytest.mark.parametrize('change', ['revoke', 'expire', 'unlink', 'rotate', 'tamper', 'cancel'])
def test_snapshot_drops_stale_private_records(ready, change):
    queue, atomic, _ = ready
    owner = atomic.task.user
    due, key, grant = create(ready, delegated=change not in ('unlink', 'rotate'))
    assert reminder_snapshot(queue, owner)['items'][0]['id'] == key
    with pytest.raises(PermissionError):
        reminder_snapshot(queue, 'other')
    if change == 'revoke':
        update(queue, grant, 'revoke')
    elif change == 'expire':
        queue._owner_schedule_clock = lambda: due + timedelta(minutes=2)
    else:
        with queue._connect() as conn:
            conn.execute({'unlink': 'UPDATE v2_user_addresses SET is_active=0',
                          'rotate': 'UPDATE v2_integrations SET credential_generation=2',
                          'tamper': "UPDATE v2_scheduled_tasks SET payload_json='{}'",
                          'cancel': "UPDATE v2_scheduled_tasks SET status='cancelled'"}[change])
    assert reminder_snapshot(queue, owner)['items'] == []


def test_desktop_control_updates_a_single_reminder_alongside_telegram(ready):
    queue, atomic, _ = ready
    owner = atomic.task.user
    due, key, _ = create(ready, delegated=False)
    desktop = OwnerDesktopReminders(queue.db_path)
    row = desktop.create(owner, 'Stand by', (due - timedelta(minutes=1)).isoformat(), 'a' * 32)
    assert [item['id'] for item in reminder_snapshot(queue, owner)['items']] == [row['id'], key]
    desktop.control(owner, row['id'], 'snooze', {'minutes': 10}, 'b' * 32)
    first, later = reminder_snapshot(queue, owner)['items']
    assert first['id'] == key and not first['delegated'] and 'activity' not in first
    assert later['due_at'] == (due + timedelta(minutes=9)).isoformat()
    desktop.cancel(owner, later['id'])
    assert reminder_snapshot(queue, owner)['items'] == [first]


def test_verified_ipc_rejects_other_owner_and_does_not_claim_due_alert(ready, monkeypatch):
    from types import SimpleNamespace

    from alphonse.agent_v2.ipc import V2DaemonServer
    from alphonse.agent_v2.users import V2UserStore
    from test_owner_telegram_recovery_visibility import recovery_request

    queue, atomic, _ = ready
    owner = atomic.task.user
    users = V2UserStore(queue.db_path)
    runtime = SimpleNamespace(queue=queue, user_store=users)
    daemon = SimpleNamespace(experimental_owner_only=True, runtime=runtime)
    server = V2DaemonServer(daemon, experimental_owner_ingress=True)
    desktop = OwnerDesktopReminders(queue.db_path)
    now = datetime.now(timezone.utc)
    desktop.create(owner, 'Open the window', (now - timedelta(minutes=1)).isoformat(),
                   'a' * 32, now=now - timedelta(minutes=2))
    for invalid in [{}, {'user': 'other'}, {'user': owner, 'integration': 'other'}]:
        with pytest.raises(RuntimeError):
            recovery_request(server, 'owner_reminder_snapshot', **invalid)
    for _ in range(2):
        result = recovery_request(server, 'owner_reminder_snapshot', user=owner)
        assert result['owner_id'] == owner and result['items'][0]['state'] == 'pending'
    claimed = desktop.take_due(owner)['reminder']
    assert claimed and desktop.take_due(owner)['reminder'] is None
    result = recovery_request(server, 'owner_reminder_snapshot', user=owner)
    assert result['items'][0]['state'] == 'offered' and claimed['acknowledgement_token'] not in str(result)
    desktop.acknowledge(owner, claimed['id'], claimed['acknowledgement_token'])
    assert not recovery_request(server, 'owner_reminder_snapshot', user=owner)['items']

    def reject(_):
        raise PermissionError('invalid_peer')

    monkeypatch.setattr(server, '_local_peer_uid', reject)
    with pytest.raises(RuntimeError):
        recovery_request(server, 'owner_reminder_snapshot', user=owner)
