"""Protected original-turn diagnostic and Settings recovery records."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import re

from alphonse.agent_v2.accounts import GMAIL_CONTENT_OPERATION, account_grant_is_live
from alphonse.agent_v2.integrations.gmail import ALL_MAIL
from alphonse.agent_v2.services.project_check_worker import CheckStopped

from .integration_diagnostics import is_fresh, model_projection, receipt, valid_receipt


_UNAVAILABLE = 'integration_diagnostic_action_unavailable'


def initialize(queue):
    with queue._connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS v2_owner_integration_recovery (
            diagnostic_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, message_id TEXT NOT NULL,
            kind TEXT NOT NULL, connection_id TEXT NOT NULL, state TEXT NOT NULL,
            maintenance_id TEXT UNIQUE, maintenance_json TEXT, after_json TEXT,
            result_json TEXT, run_id TEXT
        ) STRICT""")
        conn.execute("""CREATE INDEX IF NOT EXISTS idx_owner_integration_recovery_turn
            ON v2_owner_integration_recovery (owner_id, message_id)""")


def _has_store(conn):
    return conn.execute("""SELECT 1 FROM sqlite_master
        WHERE type='table' AND name='v2_owner_integration_recovery'""").fetchone() is not None


def _now():
    return datetime.now(timezone.utc)


def _saved_payload(conn, owner, message_id):
    from .owner_atomic_checkpoint import _finalized_owner_reply, observation_digest
    from .owner_gmail import OWNER_GMAIL_TOOL_ID

    try:
        finalized = _finalized_owner_reply(conn, message_id, owner=owner)
        if finalized is None or finalized[0].status != 'completed':
            return None
        for binding in reversed(tuple(finalized[1].values())):
            if binding.get('actor') != owner or binding.get('tool_id') != OWNER_GMAIL_TOOL_ID:
                continue
            value = binding.get('gmail_observation')
            if (isinstance(value, dict) and valid_receipt(value.get('diagnostic'))
                    and binding.get('observation_sha256') == observation_digest(value)):
                return value
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    return None


def _valid_diagnostic(conn, owner, payload, *, historical=False):
    from .owner_gmail import valid_gmail_diagnostic_locked

    return (isinstance(payload, dict)
            and valid_gmail_diagnostic_locked(conn, owner, payload, now=_now(), allow_historical=historical))


def _target(payload):
    return payload.get('diagnostic_binding') or payload.get('authority') or {}


def _account(conn, owner, connection_id):
    row = conn.execute("""SELECT connection_json, credential_generation, enabled
        FROM v2_integrations WHERE integration_id=? AND provider_key='google'""", (connection_id,)).fetchone()
    if row is None or row['enabled'] != 1:
        return None
    config = json.loads(row['connection_json'])
    if config.get('owner_user_id') != owner or 'mail_read' not in config.get('capabilities', ()):
        return None
    return dict(connection_revision=config['revision'], credential_generation=row['credential_generation'],
                connected=config['status'] == 'connected')


def _grant(conn, owner, connection_id, grant_id):
    if not grant_id:
        return None
    row = conn.execute("""SELECT definition FROM v2_account_grants
        WHERE grant_id=? AND connection_id=?""", (grant_id, connection_id)).fetchone()
    if row is None:
        return None
    grant = json.loads(row['definition'])
    if (grant.get('grantor_user_id') != owner or grant.get('beneficiary_user_id') != owner
            or grant.get('recipient_user_ids') not in ([], [owner]) or grant.get('project_id') is not None
            or grant.get('operations') not in (['mail_read'], [GMAIL_CONTENT_OPERATION])
            or not {'INBOX', ALL_MAIL}.intersection(grant.get('resources', ()))
            or not account_grant_is_live(grant, _now())):
        return None
    return grant


def _recovery_row(conn, owner, action_id):
    return conn.execute("""SELECT * FROM v2_owner_integration_recovery
        WHERE owner_id=? AND (diagnostic_id=? OR maintenance_id=?)""",
                        (owner, action_id, action_id)).fetchone()


def _origin(conn, owner, row):
    source = _saved_payload(conn, owner, row['message_id'])
    if (source is None or source['diagnostic']['receipt_id'] != row['diagnostic_id']
            or source['diagnostic'].get('action') != row['kind']
            or _target(source).get('connection_id') != row['connection_id']):
        raise PermissionError(_UNAVAILABLE)
    return source


def _checked_maintenance(conn, owner, row, *, historical=False):
    value = json.loads(row['maintenance_json'] or 'null')
    now = _now()
    if (not valid_receipt(value) or datetime.fromisoformat(value['attempted_at']) > now
            or (not historical and not is_fresh(value, now=now))):
        return None
    after = json.loads(row['after_json'])
    account = _account(conn, owner, row['connection_id'])
    if account != after['account']:
        return None
    grant_id = after.get('grant_id')
    grant = _grant(conn, owner, row['connection_id'], grant_id)
    if grant_id and (grant is None or grant['revision'] != after['grant_revision']):
        return None
    return value


def projection_locked(conn, owner, message_id, *, run_id=None, historical=False):
    """Only finalized, presently authorized evidence may produce an action."""
    payload = _saved_payload(conn, owner, message_id)
    if payload is None:
        return None
    value = payload['diagnostic']
    result = model_projection(payload) if _valid_diagnostic(conn, owner, payload, historical=historical) else None
    action_is_current = result is not None and is_fresh(value, now=_now()) and value.get('action')
    row = _recovery_row(conn, owner, value['receipt_id']) if _has_store(conn) else None
    if row is None:
        if action_is_current:
            result['action'] = {'kind': value['action'], 'id': value['receipt_id']}
        return result
    try:
        _origin(conn, owner, row)
        maintenance = _checked_maintenance(conn, owner, row, historical=historical)
        maintenance_is_current = maintenance is not None and is_fresh(maintenance, now=_now())
        probe = json.loads(row['result_json'] or 'null')
        verified_probe = _valid_diagnostic(conn, owner, probe, historical=historical)
    except (KeyError, PermissionError, TypeError, ValueError):
        return None
    if not result and not maintenance and not verified_probe:
        return None
    # Once maintenance is confirmed, keep the original attempt on the same
    # turn as a dated observation. Its blocker may already have been resolved.
    result = result or model_projection(payload)
    if maintenance:
        result['maintenance'] = dict(maintenance, kind=row['kind'], completed_at=maintenance['attempted_at'])
    if row['state'] == 'ready' and maintenance_is_current:
        result['action'] = {'kind': 'recheck', 'id': maintenance['receipt_id'],
                            'expires_at': maintenance['expires_at']}
    elif row['state'] == 'settings' and action_is_current:
        result['action'] = {'kind': value['action'], 'id': value['receipt_id']}
    elif row['state'] == 'checking' and maintenance:
        result['recheck_status'] = 'checking' if run_id == row['run_id'] and maintenance_is_current else 'interrupted'
        if result['recheck_status'] == 'checking':
            result['action'] = {'kind': 'recheck', 'id': maintenance['receipt_id'],
                                'expires_at': maintenance['expires_at']}
    elif row['state'] == 'complete' and verified_probe:
        result['recheck_status'] = 'complete'
        result['recheck'] = model_projection(probe)
    elif row['state'] in {'failed', 'cancelled'} and maintenance:
        result['recheck_status'] = row['state']
    return result


def for_desktop_history(queue, *, owner, events, run_id):
    ids = [(event.event_id, event.source_message_id.removeprefix('outbound:owner:')) for event in events
           if event.owner_user_id == owner and event.role == 'assistant' and event.source == 'desktop'
           and event.visibility == 'private' and re.fullmatch(r'outbound:owner:[0-9a-f]{32}', event.source_message_id)]
    if not ids:
        return {}
    with queue._connect() as conn:
        conn.execute('BEGIN')
        return {event_id: value for event_id, message_id in ids
                if (value := projection_locked(conn, owner, message_id, run_id=run_id, historical=True)) is not None}


def recent_diagnostics_locked(conn, owner, *, project_id, current_message_id, limit=6):
    """Safe prior facts for the claim-authenticated conversation context."""
    rows = conn.execute("""SELECT e.source_message_id FROM v2_conversation_events e
        JOIN v2_task_checkpoints c ON c.owner_id=e.owner_user_id
            AND e.source_message_id GLOB 'outbound:owner:*'
            AND c.task_id=substr(e.source_message_id,length('outbound:owner:')+1)
        WHERE e.owner_user_id=? AND e.project_id=? AND e.source='desktop' AND e.role='assistant'
          AND e.visibility='private' AND e.shared_with='[]'
          AND instr(c.task_state_json, '"diagnostic"') > 0
          AND e.sequence < (SELECT sequence FROM v2_conversation_events
            WHERE owner_user_id=? AND source_message_id=?)
        ORDER BY e.sequence DESC LIMIT ?""", (owner, project_id or '', owner, f'inbound:{current_message_id}', limit))
    result, seen = [], set()
    for row in rows:
        value = projection_locked(conn, owner, row['source_message_id'].removeprefix('outbound:owner:'), historical=True)
        if value is None:
            continue
        for fact in (value, value.get('maintenance'), value.get('recheck')):
            if fact is not None and fact['receipt_id'] not in seen:
                seen.add(fact['receipt_id'])
                result.append({key: field for key, field in fact.items() if key not in
                               {'count', 'action', 'maintenance', 'recheck', 'recheck_status'}})
        if len(result) >= limit:
            break
    return result[:limit]


def open_settings(queue, owner, action_id):
    """Resolve a receipt to one account in the authenticated Settings surface."""
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        row = _recovery_row(conn, owner, action_id)
        if row is None:
            # Find the reference only in this owner's committed private evidence.
            hit = conn.execute("""SELECT task_id FROM v2_task_checkpoints WHERE owner_id=?
                AND EXISTS (SELECT 1 FROM json_each(task_state_json, '$.metadata.owner_read_observations') o
                    WHERE json_extract(o.value, '$.gmail_observation.diagnostic.receipt_id')=?)
                LIMIT 2""", (owner, action_id)).fetchall()
            if len(hit) != 1:
                raise PermissionError(_UNAVAILABLE)
            message_id = hit[0]['task_id']
            payload = _saved_payload(conn, owner, message_id)
            if not _valid_diagnostic(conn, owner, payload):
                raise PermissionError(_UNAVAILABLE)
            value = payload['diagnostic']
            connection_id = _target(payload).get('connection_id')
            if (value['receipt_id'] != action_id or not value.get('action')
                    or not connection_id or _account(conn, owner, connection_id) is None):
                raise PermissionError(_UNAVAILABLE)
            conn.execute("""INSERT INTO v2_owner_integration_recovery
                (diagnostic_id, owner_id, message_id, kind, connection_id, state)
                VALUES (?,?,?,?,?,'settings')""", (action_id, owner, message_id, value['action'], connection_id))
            return {'status': 'settings', 'connection_id': connection_id}
        payload = _origin(conn, owner, row)
        if action_id != row['diagnostic_id'] or row['state'] != 'settings' or not _valid_diagnostic(conn, owner, payload):
            raise PermissionError(_UNAVAILABLE)
        return {'status': 'settings', 'connection_id': row['connection_id']}


def begin_maintenance(queue, owner, action_id, method, values):
    """Reserve the one Settings action before any local write or OAuth call."""
    operations = {'grant_access': 'save_grant', 'renew_access': 'refresh_gmail_access', 'reconnect': 'begin'}
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        row = _recovery_row(conn, owner, action_id)
        if (row is None or row['diagnostic_id'] != action_id or row['state'] != 'settings'
                or operations[row['kind']] != method or row['connection_id'] != values.get('connection_id')):
            raise PermissionError(_UNAVAILABLE)
        payload = _origin(conn, owner, row)
        if not _valid_diagnostic(conn, owner, payload):
            raise PermissionError(_UNAVAILABLE)
        target = _target(payload)
        revision = target['connection_revision']
        grant_action = row['kind'] == 'grant_access'
        if grant_action:
            if (values.get('resources') != ['INBOX']
                    or values.get('operations') not in (['mail_read'], [GMAIL_CONTENT_OPERATION])
                    or values.get('expected_connection_revision', revision) != revision):
                raise PermissionError(_UNAVAILABLE)
            values['expected_connection_revision'] = revision
        elif revision != values.get('expected_revision'):
            raise PermissionError(_UNAVAILABLE)
        if row['kind'] == 'renew_access':
            # The displayed account may have overlapping grants. The receipt
            # already identifies the authorization that the probe used.
            values['grant_id'] = target['grant_id']
            values['grant_revision'] = target['grant_revision']
        if row['kind'] == 'reconnect' and (values.get('provider') != 'google'
                or values.get('capabilities') != ['mail_read']):
            raise PermissionError(_UNAVAILABLE)
        conn.execute("""UPDATE v2_owner_integration_recovery SET state='maintaining'
            WHERE owner_id=? AND diagnostic_id=?""", (owner, action_id))


def guard_reconnect(queue, owner, action_id):
    with queue._connect() as conn:
        conn.execute('BEGIN')
        row = _recovery_row(conn, owner, action_id)
        if row is None or row['state'] != 'maintaining' or row['kind'] != 'reconnect':
            raise PermissionError(_UNAVAILABLE)
        source = _origin(conn, owner, row)
        target = _target(source)
        account = _account(conn, owner, row['connection_id'])
        grant = _grant(conn, owner, row['connection_id'], target.get('grant_id'))
        if (not is_fresh(source['diagnostic'], now=_now()) or account is None or grant is None
                or account['credential_generation'] != target['credential_generation']
                or account['connection_revision'] not in {target['connection_revision'], target['connection_revision'] + 1}
                or grant['revision'] != target.get('grant_revision')):
            raise PermissionError(_UNAVAILABLE)


def finish_maintenance(queue, owner, action_id, *, confirmed, grant_id=None):
    """Verify the saved prerequisite before allowing a recheck on this turn."""
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        row = _recovery_row(conn, owner, action_id)
        if row is None or row['diagnostic_id'] != action_id or row['state'] != 'maintaining':
            return
        try:
            source = _origin(conn, owner, row)
        except PermissionError:
            confirmed = False
        account = _account(conn, owner, row['connection_id']) if confirmed else None
        if not account or not account['connected']:
            conn.execute("""UPDATE v2_owner_integration_recovery SET state='failed'
                WHERE owner_id=? AND diagnostic_id=?""", (owner, action_id))
            return
        target = _target(source)
        if row['kind'] != 'grant_access':
            grant_id = target.get('grant_id')
        grant = _grant(conn, owner, row['connection_id'], grant_id)
        grant_changed = row['kind'] == 'grant_access' and grant is not None
        credential_changed = (row['kind'] != 'grant_access'
                              and account['credential_generation'] == target['credential_generation'] + 1
                              and grant is not None and grant['revision'] == target.get('grant_revision'))
        if not (grant_changed or credential_changed):
            conn.execute("""UPDATE v2_owner_integration_recovery SET state='failed'
                WHERE owner_id=? AND diagnostic_id=?""", (owner, action_id))
            return
        before = source['diagnostic']
        maintenance = receipt(provider=before['provider'], capability=before['capability'], unit=before['unit'],
                              phase='settings', disposition='maintenance_confirmed', configured='yes',
                              authorization='granted' if grant is not None else 'unknown',
                              change='grant' if grant_changed else 'credential')
        after = dict(account=account)
        if grant is not None:
            after.update(grant_id=grant_id, grant_revision=grant['revision'])
        conn.execute("""UPDATE v2_owner_integration_recovery SET state='ready', maintenance_id=?,
            maintenance_json=?, after_json=? WHERE owner_id=? AND diagnostic_id=?""",
            (maintenance['receipt_id'], json.dumps(maintenance), json.dumps(after), owner, action_id))


def _recheck_row(conn, owner, action_id):
    row = _recovery_row(conn, owner, action_id)
    if row is None or row['maintenance_id'] != action_id:
        raise PermissionError(_UNAVAILABLE)
    _origin(conn, owner, row)
    if _checked_maintenance(conn, owner, row) is None:
        raise PermissionError(_UNAVAILABLE)
    return row


def run_action(runtime, owner, action_id, *, run_id, accepting):
    from .owner_gmail import probe_owner_gmail

    queue = runtime.queue
    if not accepting() or not re.fullmatch(r'[0-9a-f]{32}', action_id):
        raise PermissionError(_UNAVAILABLE)
    databases = (runtime.user_store.db_path, runtime.integration_store.db_path)
    if not queue.experimental_claim_fencing or any(not os.path.samefile(queue.db_path, path) for path in databases):
        raise PermissionError(_UNAVAILABLE)
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        match = _recovery_row(conn, owner, action_id)
        if match is not None and match['maintenance_id'] == action_id:
            row = _recheck_row(conn, owner, action_id)
            if row['state'] in {'complete', 'checking'}:
                status = row['state']
                if status == 'checking' and row['run_id'] != run_id:
                    status = 'interrupted'
                return {'status': status}
            if row['state'] != 'ready':
                raise PermissionError(_UNAVAILABLE)
            origin = _origin(conn, owner, row)['diagnostic']
            conn.execute("""UPDATE v2_owner_integration_recovery SET state='checking',run_id=?
                WHERE owner_id=? AND maintenance_id=?""", (run_id, owner, action_id))
        else:
            row = None
    if row is None:
        return open_settings(queue, owner, action_id)

    def authorize(db):
        current = _recheck_row(db, owner, action_id)
        if not accepting() or current['state'] != 'checking' or current['run_id'] != run_id:
            raise CheckStopped('cancelled', _UNAVAILABLE)

    def guard():
        with queue._connect() as db:
            db.execute('BEGIN')
            authorize(db)

    try:
        guard()
        result = probe_owner_gmail(runtime.owner_gmail_service, runtime.owner_gmail_search_service, owner,
                                  guard=guard, unit=origin['unit'], expected_connection_id=row['connection_id'])
        with queue._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            authorize(conn)
            if not _valid_diagnostic(conn, owner, result):
                raise PermissionError(_UNAVAILABLE)
            conn.execute("""UPDATE v2_owner_integration_recovery SET state='complete',result_json=?
                WHERE owner_id=? AND maintenance_id=?""", (json.dumps(result), owner, action_id))
        return {'status': 'complete'}
    except Exception:
        # Never rerun a reserved provider operation after an uncertain outcome.
        # Retain cancellation separately and avoid persisting exception text.
        with queue._connect() as conn:
            conn.execute("""UPDATE v2_owner_integration_recovery SET state='failed'
                WHERE owner_id=? AND maintenance_id=? AND state='checking' AND run_id=?""",
                         (owner, action_id, run_id))
        return {'status': 'failed'}


def cancel(queue, owner, action_id):
    if not re.fullmatch(r'[0-9a-f]{32}', action_id):
        raise PermissionError(_UNAVAILABLE)
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        row = _recovery_row(conn, owner, action_id)
        if row is None or (row['state'] not in {'checking', 'ready', 'settings'}
                           and not (row['state'] == 'maintaining' and row['kind'] == 'reconnect')):
            raise PermissionError(_UNAVAILABLE)
        _origin(conn, owner, row)
        conn.execute("""UPDATE v2_owner_integration_recovery SET state='cancelled'
            WHERE owner_id=? AND diagnostic_id=?""", (owner, row['diagnostic_id']))
    return {'status': 'cancelled'}
