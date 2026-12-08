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
from .single_loop_checkpoint import CheckpointConflict

_TABLE = 'v2_owner_gmail_acquisitions'
_MAX_JOURNAL_BYTES = 8 * 1024 * 1024
_COUNTERS = ('counts', 'rejections', 'coverage_gaps', 'provider_omissions')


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


def _current_grant(conn, actor, arguments, envelope):
    _, _, label = gmail_search_arguments(arguments)
    if _binding(conn, actor, label)[0] != envelope['authority']:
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
            WHERE g.stage='paused' AND q.status='processing' AND q.lease_owner<>?
            ORDER BY q.sequence""", (lease_owner,)).fetchall()
    for item in candidates:
        message_id = item['message_id']
        try:
            with queue._connect() as conn:
                conn.execute('BEGIN IMMEDIATE')
                now = clock()
                current = _expired_checkpoint(queue, store, conn, message_id, now, allow_live=True)
                if current is None or _has_other_work(conn, message_id):
                    continue
                prior, row, old, task, raw = current
                state, budget = store._decode(raw, message_id, task.user)
                pending = budget.to_dict()['reservations'].get(state.inflight, {})
                journal = _saved(conn, message_id)
                envelope, _ = _bound_envelope(journal, raw, state, _claim_digest(old.claim_receipt))
                if (journal['stage'] != 'paused' or not envelope['progress'] or pending.get('kind') != 'tool'
                        or pending.get('status') != 'reserved' or budget.usage()['unknown_usage']
                        or 'owner_gmail_batch_model' in raw['metadata']):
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
