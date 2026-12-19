"""Exercise a separate reminder via authenticated, disposable owner IPC."""
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor

import pytest

from test_commitment_recovery import NOW, _schedule
from test_dojo_commitment_recovery import Clock, Provider, ScheduledTaskStore, _worker, home, router


def test_review_creates_one_independent_reminder_after_explicit_choice(tmp_path):
    path, owner = home(tmp_path)
    clock, model = Clock(), Provider()
    clock.instant = NOW
    store = ScheduledTaskStore(str(path))
    _schedule(store, owner, schedule_kind='once', rrule=None, run_at=(NOW - timedelta(days=1)).isoformat())
    _schedule(store, owner, name='Still recurring')

    def launch():
        return _worker(tmp_path, router(model), clock, lambda *a, **k: None)

    def schedules(queue):
        with queue._connect() as conn:
            return [tuple(row) for row in conn.execute('SELECT * FROM v2_scheduled_tasks ORDER BY scheduled_task_id')]

    with launch() as (client, queue):
        before = schedules(queue)
        items = client.request('owner_commitment_review')['items']
        item, = [row for row in items if row['can_create_reminder']]
        assert item['attention'] == 'history'
        recurring, = [row for row in items if row['title'] == 'Still recurring']
        assert not recurring['can_create_reminder'] and 'reminder_request_id' not in recurring
        request = dict(id=item['id'], version=item['version'], request_id=item['reminder_request_id'],
                       message='Check the pantry', due_at=(NOW + timedelta(days=1)).isoformat())
        for invalid in ({'version': 'changed'}, {'request_id': '0' * 32}, {'due_at': NOW.isoformat()},
                        {'due_at': '2028-01-01T12:00'}, {'owner': owner},
                        {'id': recurring['id'], 'version': recurring['version']}):
            with pytest.raises(RuntimeError):
                client.request('owner_commitment_reminder', **{**request, **invalid})
        assert not client.request('owner_reminder_list')['reminders']
        assert schedules(queue) == before

        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(lambda _: client.request('owner_commitment_reminder', **request), range(3)))
        assert results[0] == results[1] == results[2]

    with launch() as (client, queue):
        # Reopening after a lost reply uses the same request ID. Never replay the original.
        reopened, = [i for i in client.request('owner_commitment_review')['items'] if i['id'] == item['id']]
        assert reopened['attention'] == 'history' and not reopened['can_create_reminder']
        assert reopened['visibility_version'] == item['visibility_version']
        receipt = client.request('owner_reminder_lookup', request_id=reopened['reminder_request_id'])['reminder']
        assert receipt == dict(results[0], message=request['message'])
        assert receipt['due_at'] == request['due_at'] and receipt['state'] == 'pending'
        with pytest.raises(RuntimeError):
            client.request('owner_commitment_reminder', **dict(request, message='Competing draft'))
        assert len(client.request('owner_reminder_list')['reminders']) == 1
        assert schedules(queue) == before
        with queue._connect() as conn:
            assert conn.execute('SELECT count(*) FROM v2_outbox').fetchone()[0] == 0
    assert not model.calls
