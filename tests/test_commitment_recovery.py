"""Invented upgraded households. All recovery decisions are local transactions."""
from datetime import datetime, timedelta, timezone
import json
import sqlite3

import pytest

from alphonse.agent_v2.commitment_recovery import (
    desktop_inventory, inventory, receipt, resolve, set_attention, set_visibility,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_origin import stage_due_occurrence_locked
from alphonse.agent_v2.core.io import ChannelAddress
from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
from alphonse.agent_v2.core.scheduled_tasks import ScheduledTaskStore
from alphonse.agent_v2.users import V2UserStore
from test_owner_schedule_origin import fixture as desktop_schedule
from test_owner_telegram_ingress import fixture as telegram, update


NOW = datetime(2027, 2, 13, tzinfo=timezone.utc)
MONTHLY = 'FREQ=MONTHLY;BYMONTHDAY=15;BYHOUR=9;BYMINUTE=0;BYSECOND=0'


@pytest.fixture
def home(tmp_path):
    path = tmp_path / 'synthetic.sqlite'
    owner = V2UserStore(path).onboard(display_name='Synthetic owner', users_root=tmp_path / 'users')
    outbox, schedules = SQLiteOutboundStore(path), ScheduledTaskStore(str(path))
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    yield conn, owner.user_id, outbox, schedules
    conn.close()


def _notice(store, user, route='tui', **kw):
    return store.enqueue(address=ChannelAddress(route, 'tui', user, alphonse_user_id=user),
                         message='Private synthetic body', audience_user_id=user, **kw).outbox_message_id


def _schedule(store, owner, **overrides):
    values = dict(owner_user_id=owner, name='Synthetic schedule', description='Review the budget',
                  prompt='Private synthetic prompt', schedule_kind='rrule', rrule=MONTHLY,
                  timezone_name='America/Mexico_City', now=NOW - timedelta(days=40), delivery_mode='direct',
                  origin_channel=ChannelAddress('desktop', 'desktop', owner, alphonse_user_id=owner).to_dict())
    return store.create_task(**{**values, **overrides}).scheduled_task_id


def _request(item, action):
    return dict(id=item['id'], version=item['version'], action=action, request_id='b' * 32)


def _visibility(items):
    return [dict(id=item['id'], visibility_version=item['visibility_version']) for item in items]


def test_clear_history_retains_protected_records_and_never_silences_new_risk(home):
    conn, owner, outbox, schedules = home
    _notice(outbox, owner, task_id='linked')
    _notice(outbox, 'local')
    _schedule(schedules, owner, project_id='revoked')
    paused = _schedule(schedules, owner, enabled=False)
    conn.execute('BEGIN IMMEDIATE')
    before = inventory(conn, owner, now=NOW)
    items = desktop_inventory(conn, owner, now=NOW)['items']
    assert len(items) == 4
    assert all(item['attention'] == 'history' and not item['cleared'] for item in items)
    assert 'Private' not in json.dumps(items)
    assert not conn.execute("SELECT 1 FROM sqlite_master WHERE name='owner_commitment_visibility'").fetchone()
    request = _visibility(items)
    with pytest.raises(ValueError, match='forbidden'):
        set_visibility(conn, 'member', action='clear', items=request, now=NOW)
    set_visibility(conn, owner, action='clear', items=request, now=NOW)
    assert inventory(conn, owner, now=NOW) == before
    conn.execute("UPDATE v2_scheduled_tasks SET updated_at=?", (NOW.isoformat(),))
    hidden = desktop_inventory(conn, owner, now=NOW)['items']
    assert all(item['cleared'] for item in hidden)
    conn.execute("UPDATE v2_scheduled_tasks SET status='active' WHERE scheduled_task_id=?", (paused,))
    rows = desktop_inventory(conn, owner, now=NOW)['items']
    active, = [item for item in rows if item['attention'] == 'active']
    assert active['schedule_id'] == paused and 'cleared' not in active and 'visibility_version' not in active
    for action in ('clear', 'restore'):
        with pytest.raises(ValueError, match='changed'):
            set_visibility(conn, owner, action=action, items=_visibility(hidden), now=NOW)
    assert desktop_inventory(conn, owner, now=NOW)['items'] == rows
    conn.execute("UPDATE v2_users SET is_active=0 WHERE user_id=?", (owner,))
    with pytest.raises(ValueError, match='forbidden'):
        set_visibility(conn, owner, action='restore', items=_visibility(hidden[:1]), now=NOW)


def test_clear_history_is_atomic_and_rejects_old_clear_after_undo(home):
    conn, owner, outbox, _ = home
    _notice(outbox, owner)
    _notice(outbox, owner, task_id='linked')
    conn.execute('BEGIN IMMEDIATE')
    items = desktop_inventory(conn, owner)['items']
    request = _visibility(items)
    set_visibility(conn, owner, action='clear', items=request)
    hidden = desktop_inventory(conn, owner)['items']
    conn.execute("""CREATE TEMP TRIGGER skip_second BEFORE UPDATE ON owner_commitment_visibility
        WHEN (SELECT COUNT(*) FROM owner_commitment_visibility WHERE cleared_key='')=1
        BEGIN SELECT RAISE(IGNORE); END""")
    with pytest.raises(ValueError, match='changed'):
        set_visibility(conn, owner, action='restore', items=_visibility(hidden))
    assert desktop_inventory(conn, owner)['items'] == hidden
    conn.execute('DROP TRIGGER skip_second')
    set_visibility(conn, owner, action='restore', items=_visibility(hidden))
    restored = desktop_inventory(conn, owner)['items']
    assert not any(row['cleared'] for row in restored)
    with pytest.raises(ValueError, match='changed'):
        set_visibility(conn, owner, action='clear', items=request)
    assert desktop_inventory(conn, owner)['items'] == restored


def test_fresh_read_only_repeatable_scans(home):
    conn, owner, _, _ = home
    conn.execute('PRAGMA query_only=1')
    conn.execute('BEGIN')
    for _ in range(2):
        assert inventory(conn, owner) == dict(items=[], history=[],
            outbound_counts=dict(pending=0, claimed=0, retry_wait=0),
            counts=dict(due=0, pending=0, legacy=0, uncertain=0, resolved=0))
    with pytest.raises(ValueError, match='forbidden'):
        inventory(conn, 'local')


def test_ambiguous_protected_and_current_messages_preserved(home):
    conn, owner, outbox, _ = home
    _notice(outbox, owner, 'desktop')
    _notice(outbox, owner, task_id='sensitive')
    _notice(outbox, 'local')
    _notice(outbox, 'member')
    unknown = _notice(outbox, owner)
    conn.execute("UPDATE v2_outbox SET status='unconfirmed',attempt_count=1 WHERE outbox_message_id=?", (unknown,))
    report = inventory(conn, owner)
    assert report['counts'] == dict(legacy=1, uncertain=2, resolved=0, pending=1, due=0)
    assert {i['reason'] for i in report['items']} == {'delivery_unknown', 'unverified_recipient', 'linked_record'}
    assert 'Private' not in json.dumps(report)
    for item in report['items']:
        assert item['actions'] == []
        with pytest.raises(ValueError, match='forbidden'):
            resolve(conn, owner, **_request(item, 'archive'))
    assert conn.execute('SELECT count(*) FROM v2_outbox').fetchone()[0] == 5


def test_archive_keeps_notice_and_cannot_be_claimed_or_replayed(home):
    conn, owner, outbox, _ = home
    _notice(outbox, owner)
    conn.execute('BEGIN IMMEDIATE')
    item, = inventory(conn, owner)['items']
    request = _request(item, 'archive')
    result = resolve(conn, owner, **request)
    assert result['status'] == 'archived'
    conn.commit()
    assert outbox.claim_next(lease_owner='synthetic') is None
    conn.execute('BEGIN IMMEDIATE')
    assert resolve(conn, owner, **request) == receipt(conn, owner, **request) == result
    assert inventory(conn, owner)['history'] == [result]
    assert tuple(conn.execute('SELECT integration_id,attempt_count,message FROM v2_outbox').fetchone()) == (
        'retired_tui', 0, 'Private synthetic body')
    with pytest.raises(ValueError, match='changed'):
        resolve(conn, owner, **{**request, 'action': 'cancel'})
    conn.execute('UPDATE v2_users SET is_active=0 WHERE user_id=?', (owner,))
    assert receipt(conn, owner, **request) is None
    with pytest.raises(ValueError, match='forbidden'):
        resolve(conn, owner, **request)


def test_cancel_paused_and_reject_unscoped_or_unsupported_replacement(home):
    conn, owner, _, schedules = home
    paused = _schedule(schedules, owner, enabled=False)
    unsupported = _schedule(schedules, owner, rrule=MONTHLY + ';COUNT=4')
    linked = _schedule(schedules, owner, project_id='revoked')
    _schedule(schedules, 'local')
    _schedule(schedules, 'member')
    conn.execute('BEGIN IMMEDIATE')
    items = inventory(conn, owner, now=NOW)['items']
    assert len(items) == 4 and linked not in json.dumps(items)
    assert 'Private' not in json.dumps(items)
    assert sum(bool(item['actions']) for item in items) == 2
    by_id = {item['schedule_id']: item for item in items}
    assert by_id[unsupported]['reason'] == 'unsupported_recurrence'
    item = by_id[paused]
    assert item['impact'] == 'paused' and item['actions'] == ['cancel']
    with pytest.raises(ValueError, match='forbidden'):
        resolve(conn, owner, now=NOW, **_request(item, 'replace'))
    assert resolve(conn, owner, now=NOW, **_request(item, 'cancel'))['status'] == 'cancelled'
    assert conn.execute('SELECT count(*) FROM v2_scheduled_tasks').fetchone()[0] == 5


def test_stale_decision_after_changed_route_or_slot(home):
    conn, owner, _, schedules = home
    _schedule(schedules, owner)
    conn.execute('BEGIN IMMEDIATE')
    item, = inventory(conn, owner, now=NOW)['items']
    request = _request(item, 'replace')
    with pytest.raises(ValueError, match='changed'):
        resolve(conn, owner, now=NOW + timedelta(days=4), **request)
    conn.execute("UPDATE v2_scheduled_tasks SET origin_channel_json='{}'")
    with pytest.raises(ValueError, match='changed'):
        resolve(conn, owner, now=NOW, **request)
    assert conn.execute("SELECT status FROM v2_scheduled_tasks").fetchone()[0] == 'active'


def test_atomic_replacement_survives_interruption_and_duplicate_request(home):
    conn, owner, _, schedules = home
    sid = _schedule(schedules, owner)
    conn.execute('BEGIN IMMEDIATE')
    item, = inventory(conn, owner, now=NOW)['items']
    request = _request(item, 'replace')
    assert item['replacement']['next_run_at'] == '2027-02-15T15:00:00+00:00'
    conn.execute("""CREATE TEMP TRIGGER fail_retirement BEFORE UPDATE ON v2_scheduled_tasks
        BEGIN SELECT RAISE(ABORT,'interrupted'); END""")
    with pytest.raises(sqlite3.IntegrityError, match='interrupted'):
        resolve(conn, owner, now=NOW, **request)
    assert not conn.execute("SELECT 1 FROM sqlite_master WHERE name='owner_reminder_series'").fetchone()
    assert inventory(conn, owner, now=NOW)['items'] == [item]
    conn.execute('DROP TRIGGER fail_retirement')
    result = resolve(conn, owner, now=NOW, **request)
    conn.commit()
    conn.execute('BEGIN IMMEDIATE')
    assert resolve(conn, owner, now=NOW + timedelta(days=40), **request) == result
    assert result['status'] == 'replaced'
    assert result['next_run_at'] == item['replacement']['next_run_at']
    assert inventory(conn, owner, now=NOW)['history'] == [result]
    assert tuple(conn.execute('SELECT id,timezone,month_day,message FROM owner_reminder_series').fetchone()) == (
        result['successor_id'], 'America/Mexico_City', 15, 'Reminder: Review the budget')
    assert conn.execute("SELECT count(*) FROM owner_desktop_reminders WHERE state='pending'").fetchone()[0] == 1
    assert schedules.get_task(sid).status == 'cancelled'


@pytest.mark.parametrize('desktop_schedule', ['once', 'daily'], indirect=True)
def test_due_claim_and_expired_lease_are_distinct(desktop_schedule):
    queue, record, due = desktop_schedule
    with queue._connect() as conn:
        owner = record.owner_user_id
        conn.execute('BEGIN IMMEDIATE')
        assert inventory(conn, owner, now=due)['counts']['due'] == 1
        mid = stage_due_occurrence_locked(conn, record.scheduled_task_id, now=due)
        assert inventory(conn, owner, now=due)['counts']['due'] == 0
        assert not inventory(conn, owner, now=due)['items']
        conn.execute("UPDATE v2_inbound_messages SET status='processing',lease_expires_at=? WHERE message_id=?",
                     ((due + timedelta(seconds=5)).isoformat(), mid))
        assert not inventory(conn, owner, now=due)['items']
        item, = inventory(conn, owner, now=due + timedelta(seconds=6))['items']
        assert item['reason'] == 'execution_unknown' and item['actions'] == []
        assert conn.execute('SELECT count(*) FROM v2_owner_schedule_occurrences').fetchone()[0] == 1


def test_reverse_delivery_links_preserve_uncertainty(home):
    conn, owner, outbox, schedules = home
    sid = _schedule(schedules, owner)
    _notice(outbox, owner, metadata={'scheduled_task_id': sid})
    conn.execute('BEGIN IMMEDIATE')
    report = inventory(conn, owner, now=NOW)
    assert len(report['items']) == 2
    assert all(i['reason'] == 'linked_record' and not i['actions'] and not i['private_review_eligible']
               for i in report['items'])
    conn.execute("UPDATE v2_outbox SET status='delivered'")
    current, = inventory(conn, owner, now=NOW)['items']
    assert current['reason'] == 'linked_record' and current['actions'] == []


def test_disabled_routes_and_contradictory_claims_are_review_only(home):
    conn, owner, outbox, _ = home
    conn.execute("CREATE TABLE v2_integrations(integration_id TEXT, provider_key TEXT, enabled INTEGER)")
    conn.executemany("INSERT INTO v2_integrations VALUES(?, 'telegram', ?)", [('online', 1), ('offline', 0)])
    conn.commit()
    for key in ('online', 'offline', 'deleted'):
        outbox.enqueue(address=ChannelAddress(key, 'telegram', 'target', alphonse_user_id=owner),
                       message='Sensitive', audience_user_id=owner)
    _notice(outbox, owner, 'desktop')
    pending = _notice(outbox, owner, 'desktop')
    conn.execute("UPDATE v2_outbox SET claimed_at=? WHERE outbox_message_id=?", (NOW.isoformat(), pending))
    conn.execute("UPDATE v2_outbox SET status='retry_wait' WHERE integration_id='offline'")
    data = inventory(conn, owner, now=NOW)
    assert data['counts']['pending'] == 2
    assert sorted(x['reason'] for x in data['items']) == ['delivery_unknown', 'route_unavailable', 'route_unavailable']
    assert all(not x['actions'] and not x['private_review_eligible'] for x in data['items'])
    assert 'Sensitive' not in json.dumps(data)


def test_current_outbound_counts_exclude_expired_claims(home):
    conn, owner, outbox, _ = home
    live, expired, retry = [_notice(outbox, owner, 'desktop') for _ in range(3)]
    for mid, delta in ((live, 30), (expired, -30)):
        conn.execute("""UPDATE v2_outbox SET status='claimed',lease_owner='worker',attempt_count=1,
            lease_expires_at=? WHERE outbox_message_id=?""", ((NOW + timedelta(seconds=delta)).isoformat(), mid))
    conn.execute("UPDATE v2_outbox SET status='retry_wait',attempt_count=1 WHERE outbox_message_id=?", (retry,))
    report = inventory(conn, owner, now=NOW)
    assert report['outbound_counts'] == dict(pending=0, claimed=1, retry_wait=1)
    assert report['counts']['pending'] == 2
    item, = report['items']
    assert item['reason'] == 'delivery_unknown' and item['actions'] == []


@pytest.mark.parametrize("restore_history", [False, True])
def test_telegram_attempt_and_acceptance_do_not_prove_acknowledgement(telegram, restore_history):
    from types import SimpleNamespace
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_origin import create_schedule_origin_locked
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_delivery import ensure_schema, stage_locked
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_ingress import enqueue_telegram_owner
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_reminders import _due_reply_locked
    from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER

    queue, user = telegram
    schedules = ScheduledTaskStore(queue.db_path)
    source = enqueue_telegram_owner(queue, integration_id='telegram-test', update=update('Private goal'))
    owner = user.user_id
    task = SimpleNamespace(message_id=source, user=owner, goal='Private goal')
    due = NOW + timedelta(hours=1)
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        ensure_schema(conn)
        record = schedules.create_task(owner_user_id=owner, name='Synthetic Telegram reminder', prompt=task.goal,
            schedule_kind='once', run_at=due.isoformat(), delivery_mode='direct', job_kind=OWNER_TELEGRAM_REMINDER,
            payload={'message': 'Private message'}, idempotency_key='owner-schedule:' + source, now=NOW, connection=conn)
        create_schedule_origin_locked(conn, task, record)
        sid = record.scheduled_task_id
        expected = _due_reply_locked(conn, sid, due)
        stage_locked(conn, expected, verify=lambda db, reply: reply == _due_reply_locked(db, sid, due))
        assert inventory(conn, owner, now=due)['counts']['due'] == 1
        for state, acknowledgement, reason in [('started_unconfirmed', '', 'delivery_unknown'),
                                                ('provider_accepted', 'token', 'provider_accepted')]:
            conn.execute('UPDATE v2_owner_telegram_replies SET status=?,reply_provider_message_id=? WHERE message_id=?',
                         (state, acknowledgement, sid))
            report = inventory(conn, owner, now=due)
            assert report['counts']['due'] == 0 and 'Private' not in json.dumps(report)
            item, = report['items']
            assert item['reason'] == reason and item['actions'] == []
            assert item['private_review_eligible'] == (state == 'started_unconfirmed')
        if not restore_history:
            conn.execute('UPDATE v2_user_addresses SET is_active=0')
            blocked, = inventory(conn, owner, now=due)['items']
            assert blocked['reason'] == 'unverified_origin' and not blocked['private_review_eligible']
            assert 'Synthetic Telegram reminder' not in json.dumps(blocked)
            return
        assert item['attention'] == 'history'

    # Resume the regular worker after acceptance but before saving history.
    from alphonse.agent_v2.conversations import SQLiteConversationStore
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_reminders import deliver_due_reminders
    queue._owner_schedule_clock = lambda: due
    conversation = SQLiteConversationStore(queue.db_path)
    for _ in range(2):
        deliver_due_reminders(queue, conversation, integration_id='telegram-test',
                              send=lambda **kw: pytest.fail('unexpected repeat send'), stopping=lambda: False)
    assert schedules.get_task(sid).status == 'completed'
    with queue._connect() as conn:
        conn.execute('BEGIN')
        assert inventory(conn, owner, now=due)['items'] == []
        assert conn.execute("SELECT count(*) FROM v2_conversation_events WHERE source_message_id=?",
                            (f'outbound:scheduled:{sid}',)).fetchone()[0] == 1


def test_attention_survives_restart_and_undo_preserves_the_household(home):
    conn, owner, outbox, schedules = home
    _schedule(schedules, owner)
    _notice(outbox, owner)
    conn.execute('BEGIN IMMEDIATE')
    notice, warning = inventory(conn, owner, now=NOW)['items']
    assert warning['attention'] == 'active' and warning['dismissible']
    assert notice['attention'] == 'history' and not notice['dismissible']
    with pytest.raises(ValueError, match='forbidden'):
        set_attention(conn, owner, now=NOW, **_request(notice, 'dismiss'))
    resolve(conn, owner, now=NOW, **_request(notice, 'archive'))
    with pytest.raises(ValueError, match='changed'):
        set_attention(conn, owner, now=NOW, **_request(warning, 'dismiss'))

    def records(db):
        return [line for line in db.iterdump() if 'owner_commitment_attention' not in line]

    before = records(conn)
    request = {**_request(warning, 'dismiss'), 'request_id': 'a' * 32}
    result = set_attention(conn, owner, now=NOW, **request)
    assert result == dict(id=warning['id'], action='dismiss', attention='dismissed')
    conn.commit()  # Lost reply after commit
    with sqlite3.connect(conn.execute('PRAGMA database_list').fetchone()[2]) as restarted:
        restarted.row_factory = sqlite3.Row
        restarted.execute('BEGIN IMMEDIATE')
        assert set_attention(restarted, owner, now=NOW, **request) == result
        dismissed, = inventory(restarted, owner, now=NOW)['items']
        assert dismissed['attention'] == 'dismissed' and not dismissed['private_review_eligible']
        assert not dismissed['dismissible'] and dismissed['actions'] == warning['actions']
        assert dismissed['version'] != warning['version']
        with pytest.raises(ValueError, match='changed'):
            resolve(restarted, owner, now=NOW, **{**_request(warning, 'cancel'), 'request_id': 'c' * 32})
        undo = {**_request(dismissed, 'restore'), 'request_id': 'c' * 32}
        assert set_attention(restarted, owner, now=NOW, **undo)['attention'] == 'active'
        # An old request ID retrieves its receipt without reversing the undo.
        assert set_attention(restarted, owner, now=NOW, **request) == result
        with pytest.raises(ValueError, match='changed'):
            set_attention(restarted, owner, now=NOW, **{**request, 'request_id': 'd' * 32})
        active, = inventory(restarted, owner, now=NOW)['items']
        assert active['attention'] == 'active' and active['private_review_eligible']
        assert active['attention_key'] == warning['attention_key']
        assert records(restarted) == before


def test_material_changes_resurface_but_bookkeeping_and_preview_updates_do_not(home):
    conn, owner, _, schedules = home
    _schedule(schedules, owner)
    conn.execute('BEGIN IMMEDIATE')
    item, = inventory(conn, owner, now=NOW)['items']
    set_attention(conn, owner, now=NOW, **_request(item, 'dismiss'))
    later = NOW + timedelta(days=4)
    conn.execute("UPDATE v2_scheduled_tasks SET name='Renamed',updated_at=?", (later.isoformat(),))
    old, = inventory(conn, owner, now=later)['items']
    assert old['replacement'] != item['replacement']
    assert old['attention_key'] == item['attention_key'] and old['attention'] == 'dismissed'
    conn.execute('UPDATE v2_scheduled_tasks SET next_run_at=?', (item['replacement']['next_run_at'],))
    new, = inventory(conn, owner, now=later)['items']
    assert new['attention_key'] != old['attention_key'] and new['attention'] == 'active'
    with pytest.raises(ValueError, match='changed'):
        set_attention(conn, owner, now=later, **{**_request(old, 'restore'), 'request_id': 'e' * 32})


def test_route_fault_remains_broken_and_new_attempt_can_warn_again(home):
    conn, owner, outbox, _ = home
    outbox.enqueue(address=ChannelAddress('offline', 'telegram', 'target', alphonse_user_id=owner),
                   message='Sensitive', audience_user_id=owner)
    conn.execute('BEGIN IMMEDIATE')
    warning, = inventory(conn, owner, now=NOW)['items']
    assert warning['reason'] == 'route_unavailable' and not warning['actions'] and warning['dismissible']
    set_attention(conn, owner, now=NOW, **_request(warning, 'dismiss'))
    report = inventory(conn, owner, now=NOW)
    quiet, = report['items']
    assert not report['history'] and report['counts']['pending'] == 0
    assert quiet['reason'] == 'route_unavailable' and quiet['attention'] == 'dismissed'
    conn.execute("UPDATE v2_outbox SET status='unconfirmed',attempt_count=1")
    uncertain, = inventory(conn, owner, now=NOW)['items']
    assert uncertain['reason'] == 'delivery_unknown' and uncertain['attention'] == 'active'
    assert 'Sensitive' not in json.dumps(uncertain)


def test_dismissal_requires_current_owner_and_verified_write(home):
    conn, owner, _, schedules = home
    _schedule(schedules, owner)
    conn.execute('BEGIN IMMEDIATE')
    item, = inventory(conn, owner, now=NOW)['items']
    request = _request(item, 'dismiss')
    with pytest.raises(ValueError, match='forbidden'):
        set_attention(conn, 'member', now=NOW, **request)
    set_attention(conn, owner, now=NOW, **request)
    conn.execute("UPDATE v2_users SET is_active=0")
    assert receipt(conn, owner, **request) is None
    with pytest.raises(ValueError, match='forbidden'):
        set_attention(conn, owner, now=NOW, **request)
    conn.execute("UPDATE v2_users SET is_active=1")
    quiet, = inventory(conn, owner, now=NOW)['items']
    restore = {**_request(quiet, 'restore'), 'request_id': 'f' * 32}
    conn.execute("""CREATE TEMP TRIGGER fail_save BEFORE INSERT ON owner_commitment_attention
        BEGIN SELECT RAISE(IGNORE); END""")
    with pytest.raises(ValueError, match='changed'):
        set_attention(conn, owner, now=NOW, **restore)
    assert receipt(conn, owner, **restore) is None
    assert inventory(conn, owner, now=NOW)['items'] == [quiet]


def test_concurrent_writers_cannot_overrule_an_attention_decision(home):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    conn, owner, _, schedules = home
    _schedule(schedules, owner)
    conn.execute('BEGIN')
    item, = inventory(conn, owner, now=NOW)['items']
    path = conn.execute('PRAGMA database_list').fetchone()[2]
    conn.commit()
    ready = Barrier(3)

    def submit(key):
        with sqlite3.connect(path) as db:
            db.row_factory = sqlite3.Row
            ready.wait(timeout=5)
            db.execute('BEGIN IMMEDIATE')
            try:
                return set_attention(db, owner, now=NOW, **{**_request(item, 'dismiss'),
                                                            'request_id': key * 32})['attention']
            except ValueError as error:
                return str(error)

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert sorted(pool.map(submit, 'abc')) == ['dismissed', 'recovery_changed', 'recovery_changed']
    assert conn.execute('SELECT count(*) FROM owner_commitment_attention').fetchone()[0] == 1


def test_only_retired_past_private_one_time_reminders_are_quiet_by_default(home):
    conn, owner, _, schedules = home
    for offset in (-1, 1):
        _schedule(schedules, owner, schedule_kind='once', rrule='',
                  run_at=(NOW + timedelta(days=offset)).isoformat())
    conn.execute('BEGIN')
    items = sorted(inventory(conn, owner, now=NOW)['items'], key=lambda item: item['due_at'])
    past, future = items
    assert past['attention'] == 'history' and past['can_create_reminder'] and past['reminder_request_id']
    assert not past['private_review_eligible'] and not past['dismissible']
    assert future['attention'] == 'active' and not future['can_create_reminder']


def test_quiet_interruption_requires_verified_marker_and_no_outstanding_effect(desktop_schedule):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_recovery import record_uncertain_schedule
    from alphonse.agent_v2.core.intelligence.task_state import TaskState
    from alphonse.agent_v2.core.messages.queue import MessageSelector

    queue, record, due = desktop_schedule
    queue._owner_schedule_clock = lambda: due
    owner = record.owner_user_id
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        mid = stage_due_occurrence_locked(conn, record.scheduled_task_id, now=due)
    acquired = queue.claim_next(selector=MessageSelector(message_id=mid), lease_owner='synthetic', lease_seconds=180)
    task = TaskState.from_message(acquired.message, message_id=mid)
    task.task_id = mid
    record_uncertain_schedule(queue, acquired.claim_receipt, task)
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        now = due + timedelta(days=1)
        active, = inventory(conn, owner, now=now)['items']
        assert active['dismissible'] and not active['can_create_reminder']
        conn.execute('UPDATE v2_inbound_messages SET lease_expires_at=? WHERE message_id=?',
                     ((datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(), mid))
        quiet, = inventory(conn, owner, now=now)['items']
        assert quiet['reason'] == 'execution_unknown' and quiet['attention'] == 'history'
        assert quiet['can_create_reminder'] and not quiet['private_review_eligible']
        conn.execute('CREATE TABLE v2_owner_mcp_effect_fences(message_id,owner_id,reservation_id,resolution)')
        conn.execute("INSERT INTO v2_owner_mcp_effect_fences VALUES (?,?,'sample',NULL)", (mid, owner))
        open_risk, = inventory(conn, owner, now=now)['items']
        assert open_risk['attention'] == 'active' and not open_risk['can_create_reminder']
