"""Disposable direct Desktop reminder checks with a separately driven clock."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Event
from uuid import uuid4

import pytest

from alphonse.agent_v2.owner_desktop_reminders import OwnerDesktopReminders
from alphonse.agent_v2.users import V2UserStore


FRIDAY = datetime(2026, 3, 6, 12, tzinfo=timezone.utc)
MONDAY = datetime(2026, 3, 9, 11, tzinfo=timezone.utc)


@pytest.fixture
def household(tmp_path):
    path = tmp_path / 'fixture.sqlite'
    users = V2UserStore(path)
    owner = users.onboard(display_name='Fixture', users_root=tmp_path / 'users').user_id
    users.set_timezone('America/New_York', owner)
    return owner, OwnerDesktopReminders(path), users


def create(store, owner, **changes):
    data = dict(message='Recycling', local_time='07:00', weekdays=[0, 2, 4],
                request_id='a' * 32, now=FRIDAY - timedelta(minutes=1))
    return store.create_series(owner, **{**data, **changes})


def test_weekend_restart_dst_and_lost_offer(household):
    owner, store, _ = household
    receipt = create(store, owner)
    assert receipt['due_at'] == FRIDAY.isoformat()
    assert create(store, owner, now=MONDAY) == receipt
    with pytest.raises(ValueError, match='conflict'):
        store.create(owner, 'Recycling', receipt['due_at'], 'a' * 32, now=FRIDAY - timedelta(minutes=1))
    with pytest.raises(ValueError, match='conflict'):
        store.lookup(owner, 'a' * 32)
    with pytest.raises(ValueError, match='conflict'):
        create(store, owner, message='Different')
    with ThreadPoolExecutor(max_workers=3) as pool:
        blocked = Event()
        busy = pool.submit(blocked.wait, 4)
        try:
            claims = [pool.submit(store.take_due, owner, now=FRIDAY) for _ in range(2)]
            results = [f.result(timeout=2)['reminder'] for f in claims]
            assert not busy.done() and results.count(None) == 1
        finally:
            blocked.set()
    offered = next(item for item in results if item)
    assert offered['message'] == 'Recycling' and offered['id'] == receipt['id']
    restored = OwnerDesktopReminders(store.path)
    assert restored.take_due(owner, now=MONDAY - timedelta(seconds=1))['reminder'] is None
    old, next_item = restored.list_open(owner)
    assert old['state'] == 'offered' and next_item['due_at'] == MONDAY.isoformat()
    monday = restored.take_due(owner, now=MONDAY)['reminder']
    assert monday['message'] == 'Recycling' and monday['id'] == next_item['id']
    assert restored.take_due(owner, now=MONDAY)['reminder'] is None
    assert restored.acknowledge(owner, monday['id'], monday['acknowledgement_token']) == {'status': 'client_acknowledged'}
    restored.resolve_unconfirmed(owner, offered['id'])
    assert restored.list_open(owner)[0]['due_at'] == (MONDAY + timedelta(days=2)).isoformat()


def test_missed_days_coalesced_across_restart(household):
    owner, store, _ = household
    create(store, owner)
    store = OwnerDesktopReminders(store.path)
    due = store.take_due(owner, now=MONDAY + timedelta(minutes=3))['reminder']
    assert due['due_at'] == MONDAY.isoformat()
    assert store.take_due(owner, now=MONDAY + timedelta(days=1))['reminder'] is None
    assert store.take_due(owner, now=MONDAY + timedelta(days=12))['reminder'] is None


def test_controls_stale_edits_and_owner_isolation(household):
    owner, store, users = household
    now = FRIDAY - timedelta(minutes=1)
    create(store, owner)

    def current():
        [row] = store.list_open(owner)
        return row

    def change(action, **values):
        args = owner, current()['id'], action, values, uuid4().hex
        assert store.control(*args, now=now) == store.control(*args, now=now) == {'status': 'updated'}
        with pytest.raises(ValueError):
            store.control(*args[:-1], uuid4().hex, now=now)

    with pytest.raises(PermissionError):
        store.control('other', current()['id'], 'cancel_series', {}, uuid4().hex)
    with pytest.raises(ValueError):
        store.cancel(owner, current()['id'])
    change('skip')
    assert current()['due_at'] == MONDAY.isoformat()
    change('snooze', minutes=10)
    assert current()['due_at'] == (MONDAY + timedelta(minutes=10)).isoformat()
    change('pause')
    assert current()['paused']
    now = MONDAY + timedelta(hours=2)
    assert store.take_due(owner, now=now)['reminder'] is None
    change('resume')
    assert current()['due_at'] == (MONDAY + timedelta(days=2)).isoformat()
    change('edit_series', message='Walk', weekdays=[1, 3], local_time='08:00')
    assert current()['due_at'] == (MONDAY + timedelta(days=1, hours=1)).isoformat()
    change('edit', message='Different', due_at='2026-03-10T14:00:00Z')
    assert current()['message'] == 'Different' and current()['series_message'] == 'Walk'
    now = datetime(2026, 3, 10, 14, tzinfo=timezone.utc)
    change('snooze', minutes=10)
    assert store.take_due(owner, now=now)['reminder'] is None
    offered = store.take_due(owner, now=now + timedelta(minutes=10))['reminder']
    assert offered['message'] == 'Different'
    store.acknowledge(owner, offered['id'], offered['acknowledgement_token'])
    assert current()['message'] == 'Walk'
    assert current()['due_at'] == '2026-03-12T12:00:00+00:00'
    users.update_user(owner, is_active=False)
    with pytest.raises(PermissionError):
        store.take_due(owner, now=now + timedelta(days=2))
    users.update_user(owner, is_active=True)
    change('cancel_series')
    assert store.list_open(owner) == []
    assert store.take_due(owner, now=now + timedelta(days=2))['reminder'] is None


def test_snooze_after_offer_and_idempotent_recovery(household):
    owner, store, _ = household
    create(store, owner)
    offered = store.take_due(owner, now=FRIDAY)['reminder']
    request = owner, offered['id'], 'snooze', {'minutes': 5}, uuid4().hex
    store.control(*request, now=FRIDAY)
    store = OwnerDesktopReminders(store.path)
    store.control(*request, now=FRIDAY + timedelta(minutes=1))
    assert len(store.list_open(owner)) == 2
    due = FRIDAY + timedelta(minutes=5)
    assert store.take_due(owner, now=due)['reminder']['message'] == 'Recycling'
    assert store.take_due(owner, now=due)['reminder'] is None


@pytest.mark.parametrize('weekdays', [[], [True], [0, 0], [7], 'daily'])
def test_invalid_recurrence_never_becomes_a_one_time_reminder(household, weekdays):
    owner, store, _ = household
    with pytest.raises(ValueError):
        create(store, owner, weekdays=weekdays)
    assert store.list_open(owner) == []


def test_gap_and_fold_follow_scheduler_policy(household):
    owner, store, _ = household
    assert create(store, owner, weekdays=[6], local_time='02:30')['due_at'] == '2026-03-15T06:30:00+00:00'
    before_fold = datetime(2026, 11, 1, 4, tzinfo=timezone.utc)
    due = create(store, owner, weekdays=[6], local_time='01:30', now=before_fold, request_id='d' * 32)
    assert due['due_at'] == '2026-11-01T05:30:00+00:00'
    first = before_fold + timedelta(minutes=90)
    assert store.take_due(owner, now=first)['reminder']['id'] == due['id']
    assert store.take_due(owner, now=first + timedelta(hours=1))['reminder'] is None


def test_control_cannot_take_a_one_time_save_id(household):
    owner, store, _ = household
    key = 'b' * 32
    receipt = store.create(owner, 'Bread', MONDAY.isoformat(), key, now=FRIDAY)
    with pytest.raises(ValueError, match='conflict'):
        store.control(owner, receipt['id'], 'snooze', {'minutes': 5}, key, now=FRIDAY)
    assert store.create(owner, 'Bread', MONDAY.isoformat(), key, now=FRIDAY) == receipt


@pytest.mark.parametrize('day,local,after,expected', [
    (15, '09:00', '2026-12-15T14:00', '2027-01-15T14:00'),
    (31, '07:00', '2027-01-31T12:00', '2027-03-31T11:00'),
    (29, '07:00', '2027-02-01T00:00', '2027-03-29T11:00'),
    (-1, '07:00', '2027-02-01T00:00', '2027-02-28T12:00'),
    (-1, '07:00', '2028-02-01T00:00', '2028-02-29T12:00'),
    (29, '07:00', '2028-02-01T00:00', '2028-02-29T12:00'),
    (8, '02:30', '2026-03-01T00:00', '2026-04-08T06:30'),
    (1, '01:30', '2026-11-01T04:00', '2026-11-01T05:30'),
    (1, '01:30', '2026-11-01T05:45', '2026-12-01T06:30'),
])
def test_monthly_preview_matches_saved_date(household, day, local, after, expected):
    owner, store, _ = household
    now = datetime.fromisoformat(after + 'Z')
    preview = store.preview_monthly(owner, None, local, day, now=now)
    assert preview == {'due_at': expected + ':00+00:00', 'timezone': 'America/New_York'}
    receipt = create(store, owner, local_time=local, weekdays=[], month_day=day, now=now, preview=preview)
    [saved] = store.list_open(owner)
    assert saved['month_day'] == day and saved['weekdays'] == []
    assert saved['due_at'] == receipt['due_at'] == preview['due_at']


@pytest.mark.parametrize('day,weekdays', [(0, []), (-2, []), ('15', []), (True, []), (32, []), (2, [0])])
def test_reject_invalid_or_ambiguous_monthly(household, day, weekdays):
    owner, store, _ = household
    with pytest.raises(ValueError):
        create(store, owner, month_day=day, weekdays=weekdays)
    assert not store.list_open(owner)


def test_monthly_legacy_conversion_rollback_and_retry(household):
    from alphonse.agent_v2.database import connect_database

    owner, store, _ = household
    args = dict(owner=owner, message='Statement', request_id='e' * 32, month_day=-1, weekdays=[],
                zone='Asia/Tokyo', local_time='09:00', now=FRIDAY)
    with pytest.raises(InterruptedError), connect_database(store.path) as conn:
        conn.execute('BEGIN IMMEDIATE')
        store.create_series_locked(conn, **args)
        raise InterruptedError
    assert not store.list_open(owner)
    with connect_database(store.path) as conn:
        conn.execute('BEGIN IMMEDIATE')
        receipt = store.create_series_locked(conn, **args)
        assert store.create_series_locked(conn, **args) == receipt
    [saved] = store.list_open(owner)
    assert saved['timezone'] == 'Asia/Tokyo' and saved['due_at'] == '2026-03-31T00:00:00+00:00'


def test_monthly_lifecycle_revocation_missed_concurrent_rollback(household):
    owner, store, users = household
    now = datetime.fromisoformat('2026-01-01T00:00Z')
    preview = store.preview_monthly(owner, None, '07:00', -1, now=now)
    due = datetime.fromisoformat(preview['due_at'])
    args = dict(weekdays=[], month_day=-1, preview=preview)
    with pytest.raises(ValueError, match='preview_changed'):
        create(store, owner, now=due, **args)
    users.set_timezone('America/Chicago', owner)
    with pytest.raises(ValueError, match='preview_changed'):
        create(store, owner, now=now, **args)
    users.set_timezone('America/New_York', owner)
    first = create(store, owner, now=now, **args)
    users.set_timezone('America/Chicago', owner)
    store = OwnerDesktopReminders(store.path)
    users.update_user(owner, is_active=False)
    with pytest.raises(PermissionError):
        store.take_due(owner, now=due)
    with pytest.raises(PermissionError):
        store.preview_monthly(owner, None, '07:00', -1, now=due)
    users.update_user(owner, is_active=True)
    late = datetime.fromisoformat('2026-04-30T11:02Z')
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: store.take_due(owner, now=late)['reminder'], range(2)))
    [offer] = [r for r in results if r]
    assert offer['due_at'] == '2026-04-30T11:00:00+00:00' and first['id'] != offer['id']
    store = OwnerDesktopReminders(store.path)
    previous, item = store.list_open(owner)
    assert previous['state'] == 'offered' and item['due_at'] == '2026-05-31T11:00:00+00:00'
    assert item['timezone'] == 'America/New_York'
    assert not store.take_due(owner, now=late)['reminder']
    # Editing after a clock rollback cannot re-arm the unconfirmed April slot.
    preview = store.preview_monthly(owner, item['id'], '07:00', -1, now=now)
    assert preview['due_at'] == item['due_at']
    values = dict(message='New', weekdays=[], local_time='07:00')
    with pytest.raises(ValueError):
        store.control(owner, item['id'], 'edit_series', {**values, 'weekdays': [0]}, uuid4().hex, now=now)
    with pytest.raises(ValueError, match='preview_changed'):
        store.control(owner, item['id'], 'edit_series', {**values, 'month_day': 5, 'preview': preview}, uuid4().hex, now=now)
    values.update(month_day=5, preview=store.preview_monthly(owner, item['id'], '07:00', 5, now=now))
    store.control(owner, item['id'], 'edit_series', values, uuid4().hex, now=now)
    _, new = store.list_open(owner)
    assert new['month_day'] == 5 and new['due_at'] == '2026-05-05T11:00:00+00:00'
    assert not store.take_due(owner, now=late)['reminder']
    with pytest.raises(ValueError):
        store.control(owner, item['id'], 'cancel_series', {}, uuid4().hex, now=late)
    store.control(owner, new['id'], 'cancel_series', {}, uuid4().hex, now=late)
    assert not store.take_due(owner, now=datetime.fromisoformat(new['due_at']))['reminder']
    assert store.list_open(owner) == [previous]


def test_existing_weekly_install_can_be_read_then_upgraded(household):
    from alphonse.agent_v2.database import connect_database
    from alphonse.agent_v2.desktop_reminder_series import open_rows

    owner, store, _ = household
    weekly = create(store, owner)
    with connect_database(store.path) as conn:
        conn.execute("ALTER TABLE owner_reminder_series DROP COLUMN month_day")
        [item] = open_rows(conn, owner)
        assert item['weekdays'] == [0, 2, 4] and 'month_day' not in item
        assert 'month_day' not in [row[1] for row in conn.execute("PRAGMA table_info(owner_reminder_series)")]
    upgraded = OwnerDesktopReminders(store.path)
    assert upgraded.take_due(owner, now=FRIDAY)['reminder']['id'] == weekly['id']
    create(upgraded, owner, weekdays=[], month_day=-1, request_id='b' * 32)
    _, next_weekly, monthly = upgraded.list_open(owner)
    assert next_weekly['weekdays'] == [0, 2, 4] and monthly['month_day'] == -1
