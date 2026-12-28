"""Phase 2. Real local owner sockets and SQLite. No network or household data."""
import json
import socket
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import pytest

from alphonse.agent_v2 import agenda, reminder_watch
from alphonse.agent_v2.automations import EventAutomationStore
from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.projects import ProjectStore
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.core.scheduled_tasks import ScheduledTaskStore
from test_dojo_reminder_watch import home, notice, ready

SHARED = {'include_personal': False}
PERSONAL = {'include_personal': True}
WEEK = {'start_day': '2026-12-27', 'end_day': '2027-01-03'}
VIEWS = [('household', SHARED), ('household', PERSONAL), ('work', {}), ('agenda', WEEK)]


@pytest.fixture
def family(home, tmp_path):
    daemon = home.server.daemon
    runtime = daemon.runtime
    db = home.queue.db_path
    runtime.project_store = ProjectStore(db)
    runtime.schedule_store = ScheduledTaskStore(db)
    runtime.question_store = SQLiteQuestionStore(db)
    runtime.user_store.set_timezone('UTC', home.owner)
    daemon.event_store = EventAutomationStore(db)
    member = runtime.user_store.create_user(display_name='Ren', role='member')
    project = runtime.project_store.create_project(name='Garden', root_path=tmp_path / 'garden',
                                                  visibility='shared', owner_user_id=member.user_id)
    runtime.project_store.add_member(project.project_id, home.owner)
    home.runtime = runtime
    home.project = project.project_id
    home.member = member.user_id
    return home


def task(family, name, *, member=False, project=''):
    item = TaskState(task_id=name, user=family.member if member else family.owner, goal=name,
                     project_id=project, metadata={'private': 'PRIVATE METADATA'})
    family.runtime.question_store.save_task_checkpoint(item, status='running')
    return item


def schedule(family, name='Bring seeds'):
    return family.runtime.schedule_store.create_task(
        name=name, schedule_kind='once', run_at='2026-12-29T10:00:00+00:00',
        now=datetime(2026, 12, 26, tzinfo=timezone.utc), owner_user_id=family.owner,
        project_id=family.project, prompt='PRIVATE PROMPT')


@contextmanager
def watch(family, name, scope, user=None):
    assert family.client.request('ping', watch=name) == dict(family.client.ping(), view_watch=1)
    with socket.socket(socket.AF_UNIX) as connection:
        connection.settimeout(5)
        connection.connect(family.path)
        params = dict(user=user or family.owner, view=name, scope=scope)
        connection.sendall((json.dumps(dict(version=1, method='watch_view', params=params)) + '\n').encode())
        with connection.makefile('rb') as stream:
            yield stream


def snapshot(family, frame, name, scope):
    params = dict(user=family.owner, view=name, scope=scope, generation=frame['generation'])
    response = family.client.request('desktop_view_snapshot', **params)
    for key in params:
        assert response[key] == params[key]
    assert response['revision'] >= frame['revision']
    assert 'PRIVATE METADATA' not in str(response) and 'PRIVATE PROMPT' not in str(response)
    return response['data']


def test_s3a_shared_personal_and_work_membership(family, monkeypatch):
    monkeypatch.setattr(reminder_watch, '_HEARTBEAT', .35)
    task(family, 'Member private', member=True)
    task(family, 'Water plants', member=True, project=family.project)
    with (watch(family, 'household', SHARED) as shared, watch(family, 'household', PERSONAL) as personal,
          watch(family, 'work', {}) as work):
        a, b, c = [notice(reader, 'ready') for reader in (shared, personal, work)]
        assert len({x['generation'] for x in (a, b, c)}) == 3
        assert snapshot(family, a, 'household', SHARED)['projects'][0]['name'] == 'Garden'
        assert snapshot(family, b, 'household', PERSONAL)['tasks'] == []
        assert [i['goal'] for i in snapshot(family, c, 'work', {})['work_items']] == ['Water plants']
        task(family, 'Private errand')
        assert notice(shared, 'heartbeat')['revision'] == a['revision']
        assert 'Private errand' not in str(snapshot(family, a, 'household', SHARED))
        assert 'Private errand' in str(snapshot(family, notice(personal, 'changed'), 'household', PERSONAL))
        assert 'Private errand' in str(snapshot(family, notice(work, 'changed'), 'work', {}))
        assert family.runtime.project_store.remove_member(family.project, family.owner)
        for reader, name, scope in [(shared, 'household', SHARED), (personal, 'household', PERSONAL), (work, 'work', {})]:
            data = snapshot(family, notice(reader, 'changed'), name, scope)
            assert not data['projects'] and 'Water plants' not in str(data)


@pytest.mark.parametrize('name,scope', VIEWS)
def test_s5a_identity_scope_and_rollback(family, name, scope, monkeypatch):
    with watch(family, name, scope, family.member) as stream:
        assert json.loads(stream.readline()) == {'kind': 'denied'}
    with watch(family, name, scope) as stream:
        start = notice(stream, 'ready')
        data = snapshot(family, start, name, scope)
        with pytest.raises(RuntimeError):
            snapshot(family, start, 'work' if name != 'work' else 'household', {} if name != 'work' else SHARED)
        with pytest.raises(RuntimeError):
            family.client.request('owner_reminder_watch_snapshot', user=family.owner, generation=start['generation'])
        if name == 'household':
            with pytest.raises(RuntimeError):
                snapshot(family, start, name, PERSONAL if scope == SHARED else SHARED)
        if name == 'agenda':
            with pytest.raises(RuntimeError):
                snapshot(family, start, name, dict(scope, end_day='2027-01-04'))
        with family.queue._connect() as conn:
            conn.execute('UPDATE v2_users SET is_active=0 WHERE user_id=?', (family.owner,))
        assert json.loads(stream.readline()) == {'kind': 'denied'}
        assert stream.readline() == b''
        with pytest.raises(RuntimeError):
            snapshot(family, start, name, scope)
    with family.queue._connect() as conn:
        conn.execute('UPDATE v2_users SET is_active=1 WHERE user_id=?', (family.owner,))
    monkeypatch.setenv(f'ALPHONSE_V2_{name.upper()}_WATCH', '0')
    assert family.client.request('ping', watch=name) == family.client.ping()
    assert family.client.request('ping', watch='reminders')['reminder_watch'] == 1
    method = {'work': 'work_dashboard', 'household': 'household_overview', 'agenda': 'agenda'}[name]
    if name == 'household':
        from alphonse.agent_v2.daemon import V2Daemon
        family.server.daemon.household_overview = V2Daemon.household_overview.__get__(family.server.daemon)
    legacy = family.client.request(method, actor_user_id=family.owner, **scope)
    for item in (data, legacy):
        item.pop('generated_at', None)
    if name == 'agenda':
        assert legacy.pop('calendar_source_status') == 'unavailable'
        assert 'calendar_source_status' not in data
    assert legacy == data


@pytest.mark.parametrize('name,scope', [('household', {'include_personal': 1}), ('work', {'owner': 'other'}),
                                         ('agenda', dict(WEEK, end_day='2028-01-03'))])
def test_s5a_invalid_scope(family, name, scope):
    with watch(family, name, scope) as stream:
        assert json.loads(stream.readline()) == {'kind': 'denied'}


@pytest.mark.parametrize('name,scope', VIEWS)
def test_s2_dropped_notice_external_writer_and_restart(family, name, scope, monkeypatch):
    monkeypatch.setattr(reminder_watch, '_HEARTBEAT', .3)
    original = reminder_watch._send
    dropped = []

    def lose(connection, **frame):
        if frame['kind'] == 'changed' and not dropped:
            dropped.append(frame)
            return
        original(connection, **frame)

    monkeypatch.setattr(reminder_watch, '_send', lose)
    schedule(family)
    with watch(family, name, scope) as stream:
        start = notice(stream, 'ready')
        before = snapshot(family, start, name, scope)
        with sqlite3.connect(family.queue.db_path) as conn:
            conn.execute('DELETE FROM v2_project_members WHERE user_id=?', (family.owner,))
        repaired = notice(stream, 'heartbeat')
        assert repaired['revision'] == dropped[0]['revision'] == start['revision'] + 1
        new = snapshot(family, repaired, name, scope)
        assert ('Bring seeds' if name == 'agenda' else 'Garden') in str(before)
        assert 'Garden' not in str(new) and 'Bring seeds' not in str(new)
    family.server.stop()
    assert family.server.wait_quiescent(3)
    family.server.start()
    with watch(family, name, scope) as stream:
        restored = notice(stream, 'ready')
        assert restored['revision'] == start['revision'] and restored['generation'] != start['generation']
        assert 'Garden' not in str(snapshot(family, restored, name, scope))
        with pytest.raises(RuntimeError):
            snapshot(family, start, name, scope)


def test_s3a_question_expiry_does_not_mutate_work(family):
    store = family.runtime.question_store
    item = task(family, 'Buy seeds')
    question = store.create_question(task=item, question='Which shop?', respondent_user_id=family.owner)
    expires = datetime.now(timezone.utc) + timedelta(seconds=.85)
    with family.queue._connect() as conn:
        conn.execute('UPDATE v2_questions SET expires_at=? WHERE question_id=?', (expires.isoformat(), question.question_id))
    with watch(family, 'household', PERSONAL) as personal, watch(family, 'work', {}) as work:
        for stream, name, scope in [(personal, 'household', PERSONAL), (work, 'work', {})]:
            assert 'Buy seeds' in str(snapshot(family, notice(stream, 'ready'), name, scope))
        for stream, name, scope in [(personal, 'household', PERSONAL), (work, 'work', {})]:
            data = snapshot(family, notice(stream, 'changed'), name, scope)
            assert 'Buy seeds' not in str(data) and 'Which shop?' not in str(data)
            assert 0 <= (datetime.now(timezone.utc) - expires).total_seconds() < 1
        assert store.get_question(question.question_id).status == 'pending'
        with family.queue._connect() as conn:
            assert conn.execute('SELECT status FROM v2_task_checkpoints WHERE task_id=?',
                                (item.task_id,)).fetchone()[0] == 'waiting_user'


def test_s3a_local_schedule_changes_never_read_calendar(family, monkeypatch):
    observations = []
    monkeypatch.setattr(agenda, '_calendar_source_status', lambda *args: 'connected')

    def calendar(*args):
        observations.append(1)
        return {'calendar_events': [{'title': 'Private appointment'}]}

    monkeypatch.setattr(agenda, '_calendar_events', calendar)
    with watch(family, 'agenda', WEEK) as stream:
        start = notice(stream, 'ready')
        assert not snapshot(family, start, 'agenda', WEEK)['items']
        schedule(family)
        current = snapshot(family, notice(stream, 'changed'), 'agenda', WEEK)
        assert current['items'][0]['name'] == 'Bring seeds' and 'calendar_events' not in current
        assert not observations
        for actor, scope in [(family.member, WEEK), (family.owner, dict(WEEK, start_day='2025-01-01'))]:
            with pytest.raises(RuntimeError):
                family.client.request('desktop_calendar_overlay', actor_user_id=actor, **scope)
        assert not observations
        overlay = family.client.request('desktop_calendar_overlay', actor_user_id=family.owner, **WEEK)
        assert len(observations) == 1 and 'items' not in overlay
        assert overlay['calendar_events'][0]['title'] == 'Private appointment'
        assert overlay['owner_scope'] == [family.owner]


def test_s3a_household_local_midnight_without_write(family, monkeypatch):
    from alphonse.agent_v2 import household

    family.runtime.user_store.set_timezone('America/Chicago', family.owner)
    schedule(family)
    start = time.monotonic()

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            elapsed = time.monotonic() - start
            return (datetime(2026, 12, 29, 6, tzinfo=timezone.utc)
                    + timedelta(seconds=elapsed - .8)).astimezone(tz)

    monkeypatch.setattr(household, 'datetime', Clock)
    monkeypatch.setattr(reminder_watch, 'datetime', Clock)
    with watch(family, 'household', PERSONAL) as stream:
        before = snapshot(family, notice(stream, 'ready'), 'household', PERSONAL)
        assert before['day'] == '2026-12-28' and not before['plans']
        after = snapshot(family, notice(stream, 'changed'), 'household', PERSONAL)
        assert after['day'] == '2026-12-29' and after['plans'][0]['name'] == 'Bring seeds'
        assert time.monotonic() - start < 2


def test_s5a_reminder_series_capability_for_work(family):
    from test_dojo_reminder_watch import add, read, subscribe

    add(family)
    with subscribe(family) as stream:
        row = read(family, notice(stream, 'ready'))['items'][0]
        assert row.pop('series_id') is None
        assert [row] == family.client.request('owner_reminder_snapshot', user=family.owner)['items']


def test_s3a_delegated_schedule_expires_without_sweep(family, ready):
    from contextlib import ExitStack
    from test_owner_reminder_snapshot import create
    from alphonse.agent_v2.daemon import V2Daemon

    daemon = family.server.daemon
    daemon.household_overview = V2Daemon.household_overview.__get__(daemon)
    due, key, grant = create(ready)
    # Keep the due time and current day together even just before UTC midnight.
    if due.hour == 0:
        family.runtime.user_store.set_timezone('Asia/Tokyo', family.owner)
    week = dict(start_day=(due.date() - timedelta(days=1)).isoformat(),
                end_day=(due.date() + timedelta(days=2)).isoformat())
    views = [('household', PERSONAL, 'household_overview'), ('work', {}, 'work_dashboard'), ('agenda', week, 'agenda')]
    deadline = datetime.fromisoformat(grant['expires_at'])
    expires = time.monotonic() + 1.2
    family.queue._owner_schedule_clock = lambda: deadline + timedelta(seconds=time.monotonic() - expires)
    with ExitStack() as stack:
        streams = [stack.enter_context(watch(family, name, scope)) for name, scope, _ in views]
        for stream, (name, scope, legacy) in zip(streams, views):
            frame = notice(stream, 'ready')
            response = family.client.request('desktop_view_snapshot', user=family.owner, view=name, scope=scope,
                                             generation=frame['generation'])
            assert key in str(response['data']) and response['expires_at'] == grant['expires_at']
            prior = family.client.request(legacy, actor_user_id=family.owner, **scope)
            assert key in str(prior) and prior['expires_at'] == grant['expires_at']
        for stream, (name, scope, legacy) in zip(streams, views):
            changed = notice(stream, 'changed')
            assert key not in str(snapshot(family, changed, name, scope))
            assert 0 <= time.monotonic() - expires < 1
            assert key not in str(family.client.request(legacy, actor_user_id=family.owner, **scope))
    with family.queue._connect() as conn:
        assert conn.execute('SELECT status FROM v2_scheduled_tasks WHERE scheduled_task_id=?', (key,)).fetchone()[0] == 'active'


def test_s3a_standing_grant_has_no_deadline(family, ready, monkeypatch):
    import test_owner_reminder_snapshot
    from test_owner_reminder_grants import allow

    monkeypatch.setattr(test_owner_reminder_snapshot, 'allow', lambda queue, *_: allow(queue))
    _, key, _ = test_owner_reminder_snapshot.create(ready)
    with watch(family, 'work', {}) as stream:
        frame = notice(stream, 'ready')
        response = family.client.request('desktop_view_snapshot', user=family.owner, view='work', scope={},
                                         generation=frame['generation'])
        assert key in str(response['data']['schedules']) and 'expires_at' not in response
