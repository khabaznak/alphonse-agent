"""Private Gmail acquisition checkpoints for safe between-page handoffs."""

from base64 import b64decode, b64encode
from datetime import datetime, timezone
import json
import sqlite3

from alphonse.agent_v2.core.messages.claim_fence import ClaimFenceUnavailable
from alphonse.agent_v2.core.messages.experimental_claim_checkpoint import _claim_digest
from alphonse.agent_v2.core.messages.sqlite_queue import _row_to_message
from alphonse.agent_v2.integrations.acquisition import SourceRecord
from alphonse.agent_v2.integrations.gmail import GmailWindowProgress
from alphonse.agent_v2.services.project_check_worker import CheckStopped

from .owner_atomic_checkpoint import _decision_digest
from .owner_claim_continuity import _expired_checkpoint, _has_other_work, _rebind
from .owner_gmail_search import OWNER_GMAIL_SEARCH_TOOL_ID, _binding, gmail_search_arguments
from .single_loop_candidate import CandidateState
from .single_loop_checkpoint import CheckpointConflict, SCHEMA_VERSION, STATE_KEY
from .task_budget import TaskBudget

_TABLE = 'v2_owner_gmail_acquisitions'
_MAX_JOURNAL_BYTES = 8 * 1024 * 1024
_COUNTERS = ('counts', 'rejections', 'coverage_gaps', 'provider_omissions')
DISPOSITION_KEY = 'owner_gmail_review_disposition'
ACCESS_CHANGED = 'gmail_review_access_changed'
STOPPED = 'gmail_review_stopped'
INTERRUPTED = 'gmail_review_interrupted'
GMAIL_REVIEW_DISPOSITIONS = frozenset({ACCESS_CHANGED, STOPPED, INTERRUPTED})


def _table_exists(conn):
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (_TABLE,)).fetchone() is not None


def _install(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS v2_owner_gmail_acquisitions (
        message_id TEXT PRIMARY KEY REFERENCES v2_inbound_messages(message_id) ON DELETE CASCADE,
        owner_id TEXT NOT NULL, reservation_id TEXT NOT NULL, claim_digest TEXT NOT NULL,
        stage TEXT NOT NULL CHECK (stage IN ('active','between_pages','paused')),
        envelope TEXT NOT NULL, envelope_sha256 TEXT NOT NULL
    ) STRICT""")


def _saved(conn, message_id):
    return conn.execute('SELECT * FROM v2_owner_gmail_acquisitions WHERE message_id=?',
                        (message_id,)).fetchone() if _table_exists(conn) else None


def _bound_envelope(row, raw, state, claim):
    pending = raw['metadata'].get('owner_read_pending_action')
    if (row is None or not isinstance(pending, dict) or pending.get('tool_id') != OWNER_GMAIL_SEARCH_TOOL_ID
            or pending.get('kind') != 'tool' or pending.get('reservation_id') != state.inflight
            or row['reservation_id'] != state.inflight or row['owner_id'] != state.actor
            or row['claim_digest'] != claim or pending.get('claim_digest') != claim):
        raise CheckpointConflict('gmail_acquisition_binding_unavailable')
    envelope = json.loads(row['envelope'])
    if (row['envelope_sha256'] != _decision_digest(envelope)
            or envelope['arguments_sha256'] != _decision_digest(pending['arguments'])
            or envelope['observations_sha256'] != _decision_digest(raw['metadata']['owner_read_observations'])
            or envelope['evidence_refs'] != state.evidence_sources):
        raise CheckpointConflict('gmail_acquisition_binding_unavailable')
    return envelope, pending['arguments']


def _same_grant(conn, actor, arguments, envelope):
    _, _, label = gmail_search_arguments(arguments)
    return _binding(conn, actor, label)[0] == envelope['authority']


def _current_grant(conn, actor, arguments, envelope):
    if not _same_grant(conn, actor, arguments, envelope):
        raise CheckpointConflict('gmail_acquisition_grant_changed')


def _time(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError('gmail_acquisition_time_invalid')
    return parsed.astimezone(timezone.utc)


def _restore_progress(data, diagnostics):
    for name in _COUNTERS:
        getattr(diagnostics, name).update(data['diagnostics'][name])
    return GmailWindowProgress(
        tuple(SourceRecord(resource=item['resource'], source_id=item['source_id'], version=item['version'],
                           source_timestamp=item['source_timestamp'], mime=b64decode(item['mime'], validate=True),
                           preview_only=True) for item in data['records']),
        frozenset(data['seen']), frozenset(data['followed_tokens']), data['next_page'],
        data['query_marker'], data['covered'])


class OwnerGmailAcquisition:
    """Retain page progress without exposing a cursor to any task projection."""

    def __init__(self, checkpoint, *, cancelled):
        self.checkpoint = checkpoint
        self.cancelled = cancelled
        self.claim = _claim_digest(checkpoint.receipt)

    def _active(self, conn, arguments):
        checkpoint = self.checkpoint
        _, raw, state, budget = checkpoint._load(conn, checkpoint.version)
        checkpoint._check_gmail_batch_parent(raw, state, budget, arguments)
        now = int(checkpoint.clock().timestamp() * 1000)
        remaining = budget.remaining_elapsed_ms(now)
        if (budget.usage()['unknown_usage'] or not budget.within_work_limits()
                or (remaining is not None and remaining <= 0)):
            raise CheckpointConflict('gmail_acquisition_budget_unavailable')
        return raw, state

    def resume_arguments(self):
        with self.checkpoint._transaction() as conn:
            _, raw, state, _ = self.checkpoint._load(conn, self.checkpoint.version)
            row = _saved(conn, state.task_id)
            envelope, arguments = _bound_envelope(row, raw, state, self.claim)
            if row['stage'] != 'between_pages' or envelope['progress'] is None:
                raise CheckpointConflict('gmail_acquisition_not_resumable')
            self._active(conn, arguments)
            _current_grant(conn, state.actor, arguments, envelope)
            return arguments

    def restore_window(self, arguments, authority, diagnostics):
        with self.checkpoint._transaction() as conn:
            raw, state = self._active(conn, arguments)
            row = _saved(conn, state.task_id)
            if row is None:
                return None
            envelope, saved_arguments = _bound_envelope(row, raw, state, self.claim)
            _current_grant(conn, state.actor, arguments, envelope)
            if (row['stage'] != 'between_pages' or saved_arguments != arguments
                    or envelope['authority'] != authority or envelope['progress'] is None):
                raise CheckpointConflict('gmail_acquisition_not_resumable')
            return (_time(envelope['since']), _time(envelope['until']), _time(envelope['deadline']),
                    _restore_progress(envelope['progress'], diagnostics))

    def open(self, arguments, authority, since, until, deadline):
        if self.cancelled():
            raise CheckpointConflict('gmail_acquisition_cancelled')
        with self.checkpoint._transaction() as conn:
            raw, state = self._active(conn, arguments)
            _install(conn)
            envelope = dict(authority=authority, since=since.isoformat(), until=until.isoformat(),
                deadline=deadline.isoformat(), arguments_sha256=_decision_digest(arguments),
                observations_sha256=_decision_digest(raw['metadata']['owner_read_observations']),
                evidence_refs=state.evidence_sources, progress=None)
            _current_grant(conn, state.actor, arguments, envelope)
            conn.execute("""INSERT INTO v2_owner_gmail_acquisitions VALUES (?, ?, ?, ?, 'active', ?, ?)""",
                (state.task_id, state.actor, state.inflight, self.claim, json.dumps(envelope),
                 _decision_digest(envelope)))

    def before_io(self, arguments):
        if self.cancelled():
            raise CheckpointConflict('gmail_acquisition_cancelled')
        with self.checkpoint._transaction() as conn:
            raw, state = self._active(conn, arguments)
            row = _saved(conn, state.task_id)
            envelope, _ = _bound_envelope(row, raw, state, self.claim)
            _current_grant(conn, state.actor, arguments, envelope)
            if _time(envelope['deadline']) <= self.checkpoint.clock():
                raise CheckStopped('partial', 'gmail_deadline')
            if row['stage'] == 'paused':
                raise CheckpointConflict('gmail_acquisition_not_resumable')
            conn.execute("UPDATE v2_owner_gmail_acquisitions SET stage='active' WHERE message_id=?", (state.task_id,))

    def save_page(self, arguments, progress, diagnostics):
        if self.cancelled():
            raise CheckpointConflict('gmail_acquisition_cancelled')
        with self.checkpoint._transaction() as conn:
            raw, state = self._active(conn, arguments)
            row = _saved(conn, state.task_id)
            envelope, _ = _bound_envelope(row, raw, state, self.claim)
            _current_grant(conn, state.actor, arguments, envelope)
            if row['stage'] != 'active' or any(not item.preview_only for item in progress.records):
                raise CheckpointConflict('gmail_acquisition_not_resumable')
            envelope['progress'] = {
                'records': [dict(resource=item.resource, source_id=item.source_id, version=item.version,
                                 source_timestamp=item.source_timestamp, mime=b64encode(item.mime).decode('ascii'))
                            for item in progress.records],
                'seen': sorted(progress.seen), 'followed_tokens': sorted(progress.followed_tokens),
                'next_page': progress.next_page, 'query_marker': progress.query_marker, 'covered': progress.covered,
                'diagnostics': {name: dict(getattr(diagnostics, name)) for name in _COUNTERS},
            }
            encoded = json.dumps(envelope, ensure_ascii=False)
            if len(encoded.encode('utf-8')) > _MAX_JOURNAL_BYTES:
                return
            conn.execute("""UPDATE v2_owner_gmail_acquisitions SET stage='between_pages',envelope=?,envelope_sha256=?
                WHERE message_id=?""", (encoded, _decision_digest(envelope), state.task_id))

    def pause(self, arguments):
        try:
            with self.checkpoint._transaction() as conn:
                raw, state = self._active(conn, arguments)
                row = _saved(conn, state.task_id)
                envelope, _ = _bound_envelope(row, raw, state, self.claim)
                _current_grant(conn, state.actor, arguments, envelope)
                if row['stage'] != 'between_pages' or _time(envelope['deadline']) <= self.checkpoint.clock():
                    return False
                conn.execute("UPDATE v2_owner_gmail_acquisitions SET stage='paused' WHERE message_id=?", (state.task_id,))
            return True
        except (ClaimFenceUnavailable, KeyError, TypeError, ValueError, sqlite3.Error):
            return False

    def record_access_change(self) -> bool:
        """Seal a verified loss of the active acquisition's original scope."""
        try:
            result = None
            with self.checkpoint._transaction() as conn:
                row, raw, state, budget = self.checkpoint._load(conn, self.checkpoint.version)
                envelope, arguments = _bound_envelope(_saved(conn, state.task_id), raw, state, self.claim)
                if not _same_grant(conn, state.actor, arguments, envelope):
                    result = _record_disposition(
                        conn, self.checkpoint.store, row, raw, state, budget, envelope, ACCESS_CHANGED)
            if result is not None:
                self.checkpoint.version = result.version
                return True
        except (ClaimFenceUnavailable, AttributeError, KeyError, TypeError, ValueError, sqlite3.Error):
            pass
        return False


def _disposition_state(raw, message_id, actor):
    metadata = raw['metadata']
    checkpoint = metadata[STATE_KEY]
    state = CandidateState.restore(checkpoint['state'])
    budget = TaskBudget.from_dict(checkpoint['budget'])
    pending = metadata.get('owner_read_pending_action')
    reservation = budget.to_dict()['reservations'].get(state.inflight, {})
    if (type(checkpoint.get('schema_version')) is not int or checkpoint['schema_version'] != SCHEMA_VERSION
            or state.task_id != message_id or state.actor != actor or state.response
            or state.status not in ('running', 'blocked', 'cancelled')
            or 'owner_read_selected_draft' in metadata or not state.inflight
            or not isinstance(pending, dict) or set(pending) != {
                'kind', 'tool_id', 'arguments', 'reservation_id', 'claim_digest'}
            or pending['kind'] != 'tool' or pending['tool_id'] != OWNER_GMAIL_SEARCH_TOOL_ID
            or pending['reservation_id'] != state.inflight or not isinstance(pending['claim_digest'], str)
            or not isinstance(pending['arguments'], dict)
            or reservation.get('kind') != 'tool' or reservation.get('status') != 'reserved'):
        raise CheckpointConflict('gmail_disposition_binding_unavailable')
    return state, budget, pending


def _cancelled_locked(conn, message_id, actor):
    has_veto = conn.execute("""SELECT 1 FROM sqlite_master
        WHERE name='v2_owner_continuation_cancellations' AND type='table'""").fetchone()
    return bool(has_veto and conn.execute("""SELECT 1 FROM v2_owner_continuation_cancellations
        WHERE message_id=? AND owner_id=?""", (message_id, actor)).fetchone())


def _record_disposition(conn, store, row, raw, state, budget, envelope, reason):
    metadata = raw['metadata']
    marker = {'reason': reason, 'pending_sha256': _decision_digest(metadata['owner_read_pending_action'])}
    if reason == ACCESS_CHANGED:
        marker['connection_id'] = envelope['authority']['connection_id']
    metadata[DISPOSITION_KEY] = marker
    result = store._write(conn, row, raw, state, budget)
    clear_gmail_acquisition_locked(conn, state.task_id)
    return result


def record_gmail_stop_locked(conn, checkpoint):
    """Seal a targeted owner Stop after the same transaction records its veto."""
    claim = checkpoint.receipt
    journal = _saved(conn, claim.message_id)
    if journal is None or not _cancelled_locked(conn, claim.message_id, claim.user_id):
        return
    try:
        row = checkpoint.store._row(conn, claim.message_id)
        raw = checkpoint.store._validate_identity(row, claim.message_id, claim.user_id, row['version'])
        state, budget, _ = _disposition_state(raw, claim.message_id, claim.user_id)
        envelope, _ = _bound_envelope(journal, raw, state, _claim_digest(claim))
    except (AttributeError, KeyError, TypeError, ValueError):
        # An unverifiable Gmail attempt must not prevent a known owner Stop.
        return
    _record_disposition(conn, checkpoint.store, row, raw, state, budget, envelope, STOPPED)


def _gmail_settings_available(conn, actor, connection_id):
    row = conn.execute("""SELECT connection_json FROM v2_integrations
        WHERE integration_id=? AND provider_key='google' AND enabled=1 AND revocation_pending=0
          AND credential_deletion_pending=0""", (connection_id,)).fetchone()
    if row is None:
        return False
    connection = json.loads(row['connection_json'])
    return connection.get('owner_user_id') == actor and 'mail_read' in connection.get('capabilities', ())


def gmail_disposition_report(conn, raw):
    """Project a checked outcome without any Gmail findings or replay control."""
    try:
        marker = raw['metadata'].get(DISPOSITION_KEY)
        if not isinstance(marker, dict) or marker.get('reason') not in GMAIL_REVIEW_DISPOSITIONS:
            return None
        reason = marker['reason']
        state, _, pending = _disposition_state(raw, raw['message_id'], raw['user'])
        expected_keys = {'reason', 'pending_sha256'}
        if reason == ACCESS_CHANGED:
            expected_keys.add('connection_id')
        if (set(marker) != expected_keys or marker['pending_sha256'] != _decision_digest(pending)
                or (reason == STOPPED and not _cancelled_locked(conn, state.task_id, state.actor))
                or _saved(conn, state.task_id) is not None):
            return None
        settings = reason == ACCESS_CHANGED and _gmail_settings_available(conn, state.actor, marker['connection_id'])
        return {'kind': 'partial', 'interruption': reason, 'scope_unverified': True,
                'rows': [], 'open_checks': 0, 'open_criteria': [], 'unresolved_action': False,
                'next_action': 'open_gmail_settings' if settings else None}
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def clear_gmail_acquisition_locked(conn, message_id):
    if _table_exists(conn):
        conn.execute('DELETE FROM v2_owner_gmail_acquisitions WHERE message_id=?', (message_id,))


def recover_gmail_acquisition(queue, store, *, lease_owner, clock):
    """Only a daemon holding the database instance lock can adopt a handoff."""
    with queue._connect() as conn:
        if not _table_exists(conn):
            return None
        candidates = conn.execute("""SELECT g.message_id FROM v2_owner_gmail_acquisitions g
            JOIN v2_inbound_messages q ON q.message_id=g.message_id AND q.user_id=g.owner_id
            WHERE q.status='processing' AND q.lease_owner<>?
            ORDER BY q.sequence""", (lease_owner,)).fetchall()
    for item in candidates:
        message_id = item['message_id']
        try:
            with queue._connect() as conn:
                conn.execute('BEGIN IMMEDIATE')
                now = clock()
                current = _expired_checkpoint(queue, store, conn, message_id, now,
                                              allow_live=True, inspect_cancelled=True)
                if current is None:
                    continue
                prior, row, old, task, raw = current
                state, budget, _ = _disposition_state(raw, task.message_id, task.user)
                journal = _saved(conn, message_id)
                envelope, arguments = _bound_envelope(journal, raw, state, _claim_digest(old.claim_receipt))
                if _cancelled_locked(conn, task.message_id, task.user):
                    _record_disposition(conn, store, row, raw, state, budget, envelope, STOPPED)
                    continue
                if not _same_grant(conn, state.actor, arguments, envelope):
                    _record_disposition(conn, store, row, raw, state, budget, envelope, ACCESS_CHANGED)
                    continue
                if journal['stage'] != 'paused':
                    _record_disposition(conn, store, row, raw, state, budget, envelope, INTERRUPTED)
                    continue
                state, budget = store._decode(raw, message_id, task.user)
                if (not envelope['progress'] or budget.usage()['unknown_usage']
                        or 'owner_gmail_batch_model' in raw['metadata'] or _has_other_work(conn, message_id)):
                    continue
                claim = _rebind(conn, prior, task, lease_owner, now)
                digest = _claim_digest(claim)
                raw['metadata']['owner_read_pending_action']['claim_digest'] = digest
                conn.execute("""UPDATE v2_owner_gmail_acquisitions SET claim_digest=?,stage='between_pages'
                    WHERE message_id=?""", (digest, message_id))
                updated = store._write(conn, row, raw, state, budget)
                queued = conn.execute('SELECT * FROM v2_inbound_messages WHERE message_id=?', (message_id,)).fetchone()
                return _row_to_message(queued, include_claim=True), updated.version
        except (ClaimFenceUnavailable, AttributeError, KeyError, TypeError, ValueError, sqlite3.Error):
            continue
    return None
