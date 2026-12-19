"""Owner review of commitments. Scanning never initializes stores or dispatches work.

Callers authenticate the local owner and hold a transaction on one database
(BEGIN IMMEDIATE for decisions). Versions bind the decision to the observed
evidence, including the exact next local occurrence. They grant no authority.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import re
import sqlite3
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .core.intelligence.simple_loop.owner_schedule_origin import (
    _daily_slot, verified_occurrence_locked, verified_schedule_origin_locked, verified_telegram_schedule_destination_locked,
)
from .core.intelligence.simple_loop.owner_telegram_reminders import _due_reply_locked
from .core.io.outbox import (
    _legacy_tui_opaque_response, _legacy_tui_review_token, _legacy_tui_unlinked_safe_row,
    _require_legacy_tui_admin,
)
from .core.scheduled_tasks import OWNER_TELEGRAM_REMINDER
from .desktop_reminder_series import next_slot
from .owner_desktop_reminders import OwnerDesktopReminders


def _authorize(conn, owner):
    if not conn.in_transaction or not isinstance(owner, str):
        raise ValueError('recovery_unavailable')
    try:
        _require_legacy_tui_admin(conn, owner)
    except (ValueError, sqlite3.Error):
        raise ValueError('recovery_forbidden') from None


def _digest(*values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _time(value):
    try:
        stamp = datetime.fromisoformat(value)
        return stamp.astimezone(timezone.utc) if stamp.tzinfo else None
    except (TypeError, ValueError, OverflowError):
        return None


def _stamp(value):
    stamp = _time(value)
    return stamp.isoformat() if stamp else None


def _object(value):
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else None
    except (ValueError, TypeError, RecursionError):
        return None


def _preview(row, kind, key, title, state, reason, impact, channel, attempts, *,
             events=(), actions=(), schedule_id=None, replacement=None, evidence=(), private=False,
             risk=(), can_create_reminder=False):
    created = _stamp(row['created_at']) or ''
    last_at, last = max([(created, 'created'), (_stamp(row['updated_at']) or '', 'updated'),
                         *((_stamp(at) or '', event) for at, event in events)], key=lambda pair: pair[0])
    item = dict(id=_digest(kind, key), kind=kind, title=title, state=state, reason=reason, impact=impact,
                channel=channel, created_at=created, last_event_at=last_at, last_event=last,
                due_at=_stamp(row['next_run_at']) if schedule_id else None,
                timezone=row['timezone'] if schedule_id else None, schedule_id=schedule_id,
                attempts=attempts, actions=list(actions), replacement=replacement)
    item['private_review_eligible'] = bool(private and impact in ('missed', 'at_risk') and reason in (
        'legacy_worker', 'unsupported_recurrence', 'failed_execution', 'delivery_unknown', 'execution_unknown'))
    item['version'] = _digest(item, dict(row), evidence)
    # The preview must reject stale writes even on small edits. A saved
    # dismissal, however, survives bookkeeping, new titles and recalculated
    # replacement dates. Only a change in the underlying risk reopens it.
    item['attention_key'] = _digest(item['id'], reason, impact, channel, item['due_at'],
                                    attempts, row['status'], risk)
    item['can_create_reminder'] = can_create_reminder
    return item


def _notice(row, owner, now, linked, routes):
    retired = row['integration_id'] == 'tui'
    local = row['integration_id'] in ('desktop', 'tui')
    targeted = owner != 'local' and row['audience_user_id'] == owner and (
        row['channel_target'] == owner if local else bool(row['channel_target']))
    metadata = _object(row['metadata_json'])
    safe = (not linked and row['provider_key'] == 'tui' and
            (_legacy_tui_unlinked_safe_row(row, metadata) or _legacy_tui_opaque_response(row, metadata)))
    lease = _time(row['lease_expires_at'])
    live = row['status'] == 'claimed' and row['lease_owner'] and lease and lease > now
    receipt = row['provider_message_id'] or row['delivered_at']
    held = row['lease_owner'] or row['lease_expires_at']
    route_available = local or (row['integration_id'], row['provider_key']) in routes
    contradictory = row['status'] == 'pending' and bool(row['claimed_at'])
    if not retired and targeted and not receipt and (live or (
            route_available and not held and not contradictory and row['status'] in ('pending', 'retry_wait'))):
        return None  # Current work remains with its worker, including retries.
    attempted = (row['status'] != 'pending' or row['attempt_count'] or row['claimed_at'] or receipt
                 or row['last_error'] or row['next_attempt_at'] or row['lease_owner'] or row['lease_expires_at'])
    actions = []
    if not targeted:
        reason = 'unverified_recipient'
    elif not route_available and row['status'] in ('pending', 'retry_wait') and not receipt:
        reason = 'route_unavailable'
    elif attempted:
        reason = 'delivery_unknown'
    elif not safe:
        reason = 'linked_record'
    else:
        reason = 'retired_route'
        actions.append('archive')
    title = 'Retired notification' if retired else 'Outbound notification'
    if retired and targeted and safe and row['kind'] == 'identity_resolution':
        title = 'Retired sign-in notice'
    channel = 'Legacy' if retired else {'desktop': 'Desktop', 'telegram': 'Telegram'}.get(
        row['provider_key'], 'Unknown')
    if row['integration_id'] == 'desktop':
        channel = 'Desktop'
    return _preview(row, 'notice', row['outbox_message_id'], title,
                    'legacy' if retired and not attempted and targeted else 'uncertain', reason,
                    'history' if retired else 'at_risk', channel, row['attempt_count'],
                    events=[(row['claimed_at'], 'attempted')], actions=actions, evidence=linked,
                    risk=(row['integration_id'], row['provider_key'], row['channel_target'], bool(receipt)))


def _owner_route(channel, owner):
    """Only copy a single, explicitly owner-addressed Desktop reminder."""
    if not channel or owner == 'local' or channel.get('reminder_recipient_user_id', owner) != owner:
        return False
    addresses = channel.get('delivery_channels', [channel])
    if not isinstance(addresses, list) or len(addresses) != 1 or not isinstance(addresses[0], dict):
        return False
    address = addresses[0]
    return (address.get('integration_id') == 'desktop' and address.get('provider_key') in ('desktop', 'tui')
            and address.get('channel_target') == owner and address.get('alphonse_user_id') == owner
            and channel.get('alphonse_user_id', owner) == owner
            and channel.get('channel_target', owner) == owner and channel.get('integration_id', 'desktop') == 'desktop'
            and not any(address.get(field) for field in ('provider_user_id', 'thread_id'))
            and channel.get('reminder_recipient_integration_id') in (None, '', 'desktop'))


def _monthly(row, rule, now):
    # Never silently remove an end date, exception, cadence, second slot or
    # start constraint. More complex rules remain available for manual review.
    if set(rule) != {'kind', 'rrule'} or not isinstance(rule['rrule'], str) or not row['timezone'].strip():
        return None
    fields = {}
    for part in rule['rrule'].split(';'):
        name, _, value = part.partition('=')
        if name in fields or not value:
            return None
        fields[name] = value
    if (fields.pop('FREQ', '') != 'MONTHLY' or fields.pop('INTERVAL', '1') != '1'
            or fields.pop('BYSECOND', '0') != '0' or set(fields) != {'BYMONTHDAY', 'BYHOUR', 'BYMINUTE'}
            or not re.fullmatch('-1|[0-9]{1,2}', fields['BYMONTHDAY'])
            or not all(re.fullmatch('[0-9]{1,2}', fields[key]) for key in ('BYHOUR', 'BYMINUTE'))):
        return None
    day = int(fields['BYMONTHDAY'])
    local_time = f"{int(fields['BYHOUR']):02}:{int(fields['BYMINUTE']):02}"
    message = 'Reminder: ' + (row['description'] or row['name']).strip()
    if len(message) > 500:
        return None
    try:
        zone = ZoneInfo(row['timezone'])
        prior = _time(row['next_run_at'])
        if not prior:
            return None
        local = prior.astimezone(zone)
        if (local.strftime('%H:%M') != local_time or local.second or local.fold
                or (local.day != day if day != -1 else (local + timedelta(days=1)).day != 1)):
            return None
        due = next_slot(local_time, [], row['timezone'], now, month_day=day)
    except (ValueError, ZoneInfoNotFoundError, OverflowError):
        return None
    if not due or _time(due) < prior:
        return None
    return dict(day=day, local_time=local_time, timezone=row['timezone'], next_run_at=due, message=message)


class _Scan:
    def __init__(self, conn, owner, now):
        _authorize(conn, owner)
        self.conn, self.owner = conn, owner
        self.now = now or datetime.now(timezone.utc)
        if not self.now.tzinfo:
            raise ValueError('recovery_unavailable')
        self.tables = {row[0] for row in conn.execute("SELECT name FROM main.sqlite_master WHERE type='table'")}
        self.counts = dict(legacy=0, uncertain=0, pending=0, due=0, resolved=0)
        self.outbound_counts = dict(pending=0, claimed=0, retry_wait=0)

    def rows(self, table, where, *args, columns='*'):
        if table not in self.tables:
            return []
        return [dict(row) for row in self.conn.execute(f'SELECT {columns} FROM main.{table} WHERE {where}', args)]

    def items(self):
        decisions = {r['item_id']: r for r in self.rows(
            'owner_commitment_attention', 'owner_id=? ORDER BY seq', self.owner,
            columns='item_id, attention_key, request_id, action')}
        for item, row in self._records():
            prior = decisions.get(item['id'])
            item['attention_key'] = _digest(self.owner, item['attention_key'])
            active = item['private_review_eligible'] or (
                item['impact'] == 'at_risk' and item['reason'] in ('route_unavailable', 'delivery_unknown'))
            item['attention'] = 'active' if active else 'history'
            if prior:
                # After Undo a stale client still cannot dismiss the
                # restored warning using a preview from before the change.
                item['version'] = _digest(item['version'], prior['request_id'])
                if active and prior['attention_key'] == item['attention_key'] and prior['action'] == 'dismiss':
                    item['attention'] = 'dismissed'
                    item['private_review_eligible'] = False
            item['dismissible'] = item['attention'] == 'active'
            if item['can_create_reminder']:
                rid = _digest('review-reminder', self.owner, item['id'], item['due_at'])[:32]
                item['reminder_request_id'] = rid
                item['can_create_reminder'] = not self.rows('owner_desktop_reminders',
                    'owner_id=? AND request_id=?', self.owner, rid, columns='id')
            yield item, row

    def _records(self):
        owner = self.owner
        routes = {(r['integration_id'], r['provider_key']) for r in self.rows(
            'v2_integrations', 'enabled=1', columns='integration_id, provider_key')}
        reverse_links = {r['response_outbox_id'] for r in self.rows('v2_scheduled_task_executions',
                        "response_outbox_id!=''", columns='response_outbox_id')}
        for row in self.rows('v2_outbox', """status!='delivered' AND integration_id!='retired_tui'
                  AND (audience_user_id=? OR (integration_id='tui' AND
                      (channel_target=? OR (audience_user_id IN ('','local') AND channel_target IN ('','local')))))
                  ORDER BY created_at,outbox_message_id""", owner, owner):
            item = _notice(row, owner, self.now, row['outbox_message_id'] in reverse_links, routes)
            if item:
                yield item, row
            else:
                self.counts['pending'] += 1
                self.outbound_counts[row['status']] += 1
        for row in self.rows('v2_scheduled_tasks', """owner_user_id IN (?, 'local')
                  AND status IN ('active','paused','failed') AND job_kind IN ('prompt',?)
                  ORDER BY created_at,scheduled_task_id""", owner, OWNER_TELEGRAM_REMINDER):
            item = self.schedule(row)
            if item:
                yield item, row

    def schedule(self, row):
        sid, owner = row['scheduled_task_id'], self.owner
        due = _time(row['next_run_at'])
        paused = row['status'] == 'paused'
        impact = 'paused' if paused else 'at_risk'
        project = row['project_id']
        allowed = not project or self.rows('v2_projects',
            "project_id=? AND owner_user_id=? AND status='active' AND archived_at IS NULL", project, owner)
        if row['owner_user_id'] != owner or not allowed:
            return _preview(row, 'schedule', sid, 'Protected schedule', 'uncertain',
                            'linked_record' if project else 'unverified_recipient', impact, 'Unknown', 0)
        origins = self.rows('v2_owner_schedule_origins', 'scheduled_task_id=?', sid)
        direct = row['job_kind'] == OWNER_TELEGRAM_REMINDER
        rule = _object(row['schedule_json']) or {}
        channel = _object(row['origin_channel_json'])
        executions = self.rows('v2_scheduled_task_executions', 'scheduled_task_id=? ORDER BY id', sid)
        occurrences = self.rows('v2_owner_schedule_occurrences', "schedule_id=? AND state='queued'", sid)
        replies = self.rows('v2_owner_telegram_replies', 'message_id=?', sid)
        actions, replacement, private = [], None, False
        events = [(r['finished_at'] or r['started_at'], 'executed') for r in executions]
        attempts = sum(max(1, r['attempt_count']) for r in executions)
        evidence = [origins, executions, occurrences, replies]
        risk = [rule, [(r['message_id'], r['due_at']) for r in occurrences], [r['status'] for r in replies]]
        past_once = (due is not None and due < self.now and row['status'] == 'active'
                     and rule == {'kind': 'once', 'run_at': row['next_run_at']})
        can_create = False
        state, route = 'uncertain', 'Legacy'
        title = 'Schedule'
        if origins or direct or occurrences or row['idempotency_key'].startswith('owner-schedule:'):
            telegram = direct or self.rows('v2_owner_schedule_telegram_origins', 'scheduled_task_id=?', sid)
            route = 'Telegram' if telegram else 'Desktop'
            valid = origins and (verified_telegram_schedule_destination_locked(self.conn, sid)
                                 if telegram else verified_schedule_origin_locked(self.conn, sid))
            private = bool(valid and not project and not executions and
                           all(r['owner_id'] == owner for r in occurrences + replies))
            if private:
                title = row['name']
            if not valid:
                reason = 'unverified_origin'
            elif replies and not self.pending_reply(sid, replies[0], due, direct):
                reason, attempts = 'delivery_unknown', 1
                if private and direct and replies[0]['status'] == 'provider_accepted' and replies[0]['reply_provider_message_id']:
                    reason = 'provider_accepted'
            elif row['status'] == 'failed':
                reason = 'failed_execution'
            elif occurrences:
                reason = 'execution_unknown'
                for occ in occurrences:
                    interrupted, fenced = self.interrupted(occ, events, evidence, risk)
                    if interrupted or occ['due_at'] != row['next_run_at']:
                        can_create = (private and past_once and fenced and len(occurrences) == 1
                                      and not replies and not self.linked_notice(sid)
                                      and not self.linked_notice(occ['message_id']))
                        break
                else:
                    return None  # Already queued. Count once in the inbound queue.
                attempts += int(any(event == 'worker_claimed' and at for at, event in events))
            elif paused:
                return None
            elif (due and ((rule.get('kind') == 'once' and rule.get('run_at') == row['next_run_at'])
                           or (not direct and _daily_slot(row, rule)))):
                self.counts['due'] += int(due <= self.now)
                return None
            else:
                reason = 'unverified_origin'
        elif replies or any(r['status'] not in ('completed', 'delivered', 'cancelled') for r in executions):
            reason = 'execution_unknown'
        elif row['status'] == 'failed':
            reason = 'failed_execution'
        elif project or executions or row['last_run_at'] or row['job_version'] != 1 or self.linked_notice(sid):
            reason = 'linked_record'
        elif not _owner_route(channel, owner):
            reason = 'unverified_recipient'
        else:
            private = True
            state, reason, title = 'legacy', 'legacy_worker', row['name']
            if not paused and due and due <= self.now:
                impact = 'missed'
            actions.append('cancel')
            can_create = past_once and row['delivery_mode'] == 'direct'
            if not paused and rule.get('kind') == 'rrule':
                if row['delivery_mode'] == 'direct':
                    replacement = _monthly(row, rule, self.now)
                if replacement:
                    actions.append('replace')
                else:
                    reason = 'unsupported_recurrence'
        return _preview(row, 'schedule', sid, title, state, reason, 'history' if can_create else impact, route, attempts,
                        schedule_id=sid, replacement=replacement, events=events, actions=actions,
                        evidence=evidence, private=private, risk=risk, can_create_reminder=can_create)

    def pending_reply(self, sid, reply, due, direct):
        if not direct or not due or reply['status'] != 'pending' or reply['reply_provider_message_id']:
            return False
        expected = _due_reply_locked(self.conn, sid, self.now)
        return bool(expected and all(reply[key] == value for key, value in expected.items()))

    def linked_notice(self, sid):
        # A retired worker could have committed an outbox entry before writing
        # its execution receipt. Even a delivered entry prevents conversion.
        return 'v2_outbox' in self.tables and self.conn.execute("""SELECT 1 FROM main.v2_outbox
            WHERE task_id=? OR (CASE WHEN json_valid(metadata_json)
            THEN json_extract(metadata_json,'$.scheduled_task_id') END)=? LIMIT 1""", (sid, sid)).fetchone()

    def interrupted(self, occurrence, events, evidence, risk):
        mid, owner = occurrence['message_id'], self.owner
        queue = self.rows('v2_inbound_messages', 'message_id=? AND user_id=?', mid, owner,
                          columns='status,lease_expires_at,processing_at,attempt_count,claim_generation')
        markers = self.rows('v2_owner_schedule_attention', 'message_id=? AND owner_id=?', mid, owner)
        checkpoints = self.rows('v2_task_checkpoints', 'task_id=? AND owner_id=?', mid, owner, columns='task_id')
        deliveries = self.rows('v2_owner_scheduled_deliveries', 'message_id=? AND owner_id=?', mid, owner,
                               columns='kind')
        effects = self.rows('v2_owner_mcp_effect_fences', 'message_id=? AND owner_id=? AND resolution IS NULL',
                            mid, owner, columns='reservation_id')
        replies = self.rows('v2_owner_telegram_replies', 'message_id=? AND owner_id=?', mid, owner, columns='status')
        evidence.extend([queue, markers, checkpoints, deliveries, effects, replies])
        risk.extend([[(q['status'], q['attempt_count']) for q in queue], deliveries, effects, replies])
        events.extend((m['recorded_at'], 'attention') for m in markers)
        events.extend((q['processing_at'], 'worker_claimed') for q in queue)
        if (occurrence['owner_id'] != owner or not queue
                or not verified_occurrence_locked(self.conn, mid, now=self.now)):
            return True, False
        if queue[0]['status'] == 'processing':
            lease = _time(queue[0]['lease_expires_at'])
            # A marker records the worker stopping under its claim. The
            # occurrence prevents restaging. Also require an expired lease
            # on the host clock and no outstanding effect or delivery.
            fenced = bool(markers and queue[0]['claim_generation'] and lease
                          and lease <= min(self.now, datetime.now(timezone.utc))
                          and not (checkpoints or deliveries or effects or replies))
            return bool(markers or not lease or lease <= self.now), fenced
        return bool(markers or queue[0]['status'] != 'pending' or checkpoints or deliveries or effects or replies), False


def inventory(conn, owner, *, now=None):
    return _inventory(_Scan(conn, owner, now))


def _inventory(scan):
    items = []
    for item, _ in scan.items():
        scan.counts[item['state']] += 1
        items.append(item)
    history = [json.loads(row['result']) for row in scan.rows(
        'owner_commitment_resolutions', 'owner_id=? ORDER BY resolved_at DESC, request_id', scan.owner)]
    scan.counts['resolved'] = len(history)
    return dict(items=items, counts=scan.counts, outbound_counts=scan.outbound_counts, history=history)


def desktop_inventory(conn, owner, *, now=None):
    """Keep Desktop list preferences out of the model and the worker's view."""
    scan = _Scan(conn, owner, now)
    report = _inventory(scan)
    visibility = {r['item_id']: r for r in scan.rows(
        'owner_commitment_visibility', 'owner_id=?', owner, columns='item_id, cleared_key, revision')}
    for item in report['items']:
        if item['attention'] != 'history':
            continue
        # Bookkeeping updates do not undo a clear. A stale preview,
        # including one from before a clear/restore cycle, cannot write.
        prior = visibility.get(item['id'])
        item['cleared'] = bool(prior and prior['cleared_key'] == item['attention_key'])
        # Saving a separate reminder must leave the original preview valid
        # while Desktop reads the new reminder's receipt.
        item['visibility_version'] = _digest(item['attention_key'], item['version'], prior['revision'] if prior else 0)
    return report


def set_visibility(conn, owner, *, action, items, now=None):
    """Move exactly the observed history rows in or out of this owner's cleared list."""
    if action not in ('clear', 'restore') or not isinstance(items, list) or not items:
        raise ValueError('recovery_payload_denied')
    requested = {}
    for entry in items:
        if (not isinstance(entry, dict) or set(entry) != {'id', 'visibility_version'}
                or not all(isinstance(v, str) and re.fullmatch(r'[a-f0-9]{64}', v) for v in entry.values())
                or entry['id'] in requested):
            raise ValueError('recovery_payload_denied')
        requested[entry['id']] = entry['visibility_version']

    clear = action == 'clear'
    changes = [(owner, row['id'], row['attention_key'] if clear else '')
               for row in desktop_inventory(conn, owner, now=now)['items']
               if row['attention'] == 'history' and row['cleared'] != clear
               and requested.get(row['id']) == row['visibility_version']]
    if len(changes) != len(requested):
        raise ValueError('recovery_changed')

    conn.execute('SAVEPOINT commitment_visibility')
    try:
        conn.execute("""CREATE TABLE IF NOT EXISTS main.owner_commitment_visibility (
            owner_id TEXT NOT NULL, item_id TEXT NOT NULL, cleared_key TEXT NOT NULL,
            revision INTEGER NOT NULL, PRIMARY KEY(owner_id,item_id)) STRICT""")
        written = conn.executemany("""INSERT INTO main.owner_commitment_visibility
            (owner_id,item_id,cleared_key,revision) VALUES (?,?,?,1)
            ON CONFLICT(owner_id,item_id) DO UPDATE SET
                cleared_key=excluded.cleared_key, revision=revision+1""", changes)
        _authorize(conn, owner)
        if written.rowcount != len(changes):
            raise ValueError('recovery_changed')
    except BaseException:
        conn.execute('ROLLBACK TO commitment_visibility')
        raise
    finally:
        conn.execute('RELEASE commitment_visibility')
    return dict(action=action, ids=list(requested))


def receipt(conn, owner, *, id, version, action, request_id):
    """Only the exact original owner and decision can recover a committed result."""
    try:
        _authorize(conn, owner)
    except ValueError:
        return None
    if action in ('dismiss', 'restore'):
        if not conn.execute("""SELECT 1 FROM main.sqlite_master WHERE type='table'
                AND name='owner_commitment_attention'""").fetchone():
            return None
        record = conn.execute("""SELECT 1 FROM main.owner_commitment_attention
            WHERE owner_id=? AND request_id=? AND item_id=? AND version=? AND action=?""",
            (owner, request_id, id, version, action)).fetchone()
        return dict(id=id, action=action, attention='dismissed' if action == 'dismiss' else 'active') if record else None
    if not conn.execute("SELECT 1 FROM main.sqlite_master WHERE type='table' AND name='owner_commitment_resolutions'").fetchone():
        return None
    record = conn.execute("""SELECT result FROM main.owner_commitment_resolutions
        WHERE owner_id=? AND request_id=? AND item_id=? AND version=? AND action=?""",
        (owner, request_id, id, version, action)).fetchone()
    return json.loads(record[0]) if record else None


def _archive(conn, owner, row, stamp):
    metadata = _object(row['metadata_json'])
    metadata['legacy_tui_retirement'] = dict(owner_id=owner, original_integration_id='tui',
        action='owner_archived_without_resending', previous_status=row['status'],
        delivery_certainty='not_attempted', reviewed_row_sha256=_legacy_tui_review_token(row), resolved_at=stamp)
    return conn.execute("""UPDATE main.v2_outbox SET integration_id='retired_tui',metadata_json=?,updated_at=?
        WHERE outbox_message_id=? AND integration_id='tui' AND audience_user_id=? AND channel_target=?
        AND status='pending' AND attempt_count=0""",
        (json.dumps(metadata), stamp, row['outbox_message_id'], owner, owner)).rowcount


def _replace(conn, owner, spec, request_id, now):
    # Scope the command key to the old record. A pre-existing unrelated series
    # must never serve as proof of a replacement, even for identical messages.
    created = OwnerDesktopReminders.create_series_locked(conn, owner, spec['message'], spec['local_time'],
        [], request_id, now=now, month_day=spec['day'], zone=spec['timezone'],
        preview={'timezone': spec['timezone'], 'due_at': spec['next_run_at']})
    verified = conn.execute("""SELECT 1 FROM main.owner_reminder_series s
        JOIN main.owner_desktop_reminders r ON r.id=s.current_id AND r.owner_id=s.owner_id
        JOIN main.owner_reminder_occurrences o ON o.id=r.id AND o.series_id=s.id
        WHERE s.owner_id=? AND s.id=? AND r.id=? AND r.request_id=? AND s.paused=0
        AND s.slot=? AND r.due_at=s.slot AND o.slot=s.slot AND o.disposition=''
        AND s.timezone=? AND s.local_time=? AND s.month_day=? AND s.weekdays='[]'
        AND r.message=s.message AND s.message=? AND r.state='pending'""",
        (owner, created['series_id'], created['id'], request_id, spec['next_run_at'], spec['timezone'],
         spec['local_time'], spec['day'], spec['message'])).fetchone()
    if not verified:
        raise ValueError('recovery_changed')
    return created['series_id']


def _decision(scan, id, version, action, request_id, allowed):
    if (not all(isinstance(s, str) and re.fullmatch(r'[a-f0-9]{64}', s) for s in (id, version))
            or not isinstance(request_id, str) or not re.fullmatch(r'[a-f0-9]{32}', request_id)
            or action not in allowed):
        raise ValueError('recovery_unavailable')
    prior = receipt(scan.conn, scan.owner, id=id, version=version, action=action, request_id=request_id)
    if prior:
        return prior, None, None
    if any(scan.rows(table, 'owner_id=? AND request_id=?', scan.owner, request_id)
           for table in ('owner_commitment_resolutions', 'owner_commitment_attention')):
        raise ValueError('recovery_changed')
    selected = next(((i, row) for i, row in scan.items() if i['id'] == id), None)
    if not selected or selected[0]['version'] != version:
        raise ValueError('recovery_changed')
    return None, *selected


def set_attention(conn, owner, *, id, version, action, request_id, now=None):
    """Record only this person's decision about this risk. No work is dispatched."""
    scan = _Scan(conn, owner, now)
    prior, item, _ = _decision(scan, id, version, action, request_id, ('dismiss', 'restore'))
    if prior:
        return prior
    if item['attention'] != ('active' if action == 'dismiss' else 'dismissed'):
        raise ValueError('recovery_forbidden')
    conn.execute('SAVEPOINT commitment_attention')
    try:
        conn.execute("""CREATE TABLE IF NOT EXISTS main.owner_commitment_attention (
            seq INTEGER PRIMARY KEY, owner_id TEXT NOT NULL, request_id TEXT NOT NULL,
            item_id TEXT NOT NULL, version TEXT NOT NULL, attention_key TEXT NOT NULL,
            action TEXT NOT NULL CHECK(action IN ('dismiss','restore')), recorded_at TEXT NOT NULL,
            UNIQUE(owner_id,request_id)) STRICT""")
        conn.execute("""INSERT INTO main.owner_commitment_attention
            (owner_id,request_id,item_id,version,attention_key,action,recorded_at) VALUES (?,?,?,?,?,?,?)""",
            (owner, request_id, id, version, item['attention_key'], action, scan.now.astimezone(timezone.utc).isoformat()))
        _authorize(conn, owner)
        result = receipt(conn, owner, id=id, version=version, action=action, request_id=request_id)
        if not result:
            raise ValueError('recovery_changed')
    except BaseException:
        conn.execute('ROLLBACK TO commitment_attention')
        raise
    finally:
        conn.execute('RELEASE commitment_attention')
    return result


def resolve(conn, owner, *, id, version, action, request_id, now=None):
    """Recheck eligibility under the caller's lock. A failure leaves both ledgers intact."""
    scan = _Scan(conn, owner, now)
    prior, item, row = _decision(scan, id, version, action, request_id, ('archive', 'cancel', 'replace'))
    if prior:
        return prior
    if action not in item['actions']:
        raise ValueError('recovery_forbidden')
    stamp = scan.now.astimezone(timezone.utc).isoformat()
    result = dict(id=id, action=action, title=item['title'], resolved_at=stamp,
                  status={'cancel': 'cancelled', 'replace': 'replaced', 'archive': 'archived'}[action],
                  successor_id=None, next_run_at=None)
    conn.execute('SAVEPOINT owner_commitment_recovery')
    try:
        if action == 'archive':
            changed = _archive(conn, owner, row, stamp)
        else:
            if action == 'replace':
                successor = _replace(conn, owner, item['replacement'], _digest(id, request_id)[:32], scan.now)
                result.update(successor_id=successor, next_run_at=item['replacement']['next_run_at'])
            changed = conn.execute("""UPDATE main.v2_scheduled_tasks SET status='cancelled',updated_at=?
                WHERE scheduled_task_id=? AND owner_user_id=? AND project_id='' AND status IN ('active','paused')""",
                (stamp, item['schedule_id'], owner)).rowcount
        if changed != 1:
            raise ValueError('recovery_changed')
        conn.execute("""CREATE TABLE IF NOT EXISTS main.owner_commitment_resolutions (
            owner_id TEXT NOT NULL, request_id TEXT NOT NULL, item_id TEXT NOT NULL, version TEXT NOT NULL,
            action TEXT NOT NULL, resolved_at TEXT NOT NULL, result TEXT NOT NULL,
            PRIMARY KEY(owner_id,request_id), UNIQUE(owner_id,item_id)) STRICT""")
        conn.execute('INSERT INTO main.owner_commitment_resolutions VALUES (?,?,?,?,?,?,?)',
                     (owner, request_id, id, version, action, stamp, json.dumps(result)))
        _authorize(conn, owner)
    except BaseException:
        conn.execute('ROLLBACK TO owner_commitment_recovery')
        raise
    finally:
        conn.execute('RELEASE owner_commitment_recovery')
    return result
