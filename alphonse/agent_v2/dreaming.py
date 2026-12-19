"""Owner-only background reviews. Only the owner daemon's single worker advances cursors."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
import hashlib
import json
import os
import sqlite3
import uuid
from zoneinfo import ZoneInfo

from . import dream_schedule, dream_study
from .conversations import _event
from .core.memory.contracts import conversation_item
from .core.memory.knowledge import KnowledgeRecord, KnowledgeStore, SOURCE_BINDING_VERSION


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _schema(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS v2_dream_policy(
        owner TEXT PRIMARY KEY REFERENCES v2_users(user_id) ON DELETE CASCADE,
        config TEXT NOT NULL, activated TEXT NOT NULL, progress TEXT NOT NULL, status TEXT NOT NULL
    ) STRICT""")
    conn.execute("""CREATE TABLE IF NOT EXISTS v2_dream_offers(
        id TEXT PRIMARY KEY, owner TEXT NOT NULL REFERENCES v2_dream_policy(owner) ON DELETE CASCADE,
        start TEXT NOT NULL, finish TEXT NOT NULL, digest TEXT NOT NULL,
        proposal TEXT NOT NULL, dismissed INTEGER NOT NULL DEFAULT 0
    ) STRICT""")
    # An offer can draw on any part of the review, including uncited context.
    for operation in ('DELETE', 'UPDATE'):
        conn.execute(f"""CREATE TRIGGER IF NOT EXISTS dream_event_{operation}
            AFTER {operation} ON v2_conversation_events BEGIN
            DELETE FROM v2_dream_offers WHERE owner=OLD.owner_user_id
              AND OLD.created_at >= start AND OLD.created_at < finish;
            END""")


def _owner(conn):
    row = conn.execute("""SELECT u.user_id, COALESCE(t.timezone,z.value,'UTC')
        FROM v2_users u JOIN v2_user_settings a ON a.key='admin_user_id' AND a.value=u.user_id
        LEFT JOIN v2_user_timezones t ON t.user_id=u.user_id
        LEFT JOIN v2_user_settings z ON z.key='timezone'
        WHERE u.is_active=1 AND u.role IN ('admin','owner')""").fetchone()
    if row is None:
        raise PermissionError('dream_owner_unavailable')
    return tuple(row)


class CoverageUnavailable(Exception):
    """A missing operational snapshot cannot be reported as a quiet review."""


def _commitments(conn, owner, start, finish, now):
    from .commitment_recovery import inventory
    try:
        rows = inventory(conn, owner, now=now)['items']
        records = {}
        zone = ZoneInfo(_owner(conn)[1])
        for item in rows:
            # Never export names, instructions, actual IDs, proposed messages,
            # project records, local aliases or unverified destinations.
            if not item['private_review_eligible']:
                continue
            # A newly missed run can belong to a much older schedule.
            at = datetime.fromisoformat(item['due_at'] if item['impact'] == 'missed' else item['last_event_at'])
            if datetime.fromisoformat(start) <= at < datetime.fromisoformat(finish):
                # A future occurrence of the same schedule is new evidence.
                # Keep the ledger identity private and ignore incidental refreshes.
                key = 'risk:' + _digest([owner, item['attention_key']])
                text = (f"{item['channel']} {item['kind']} · {item['reason'].replace('_', ' ')}"
                        f" · {item['impact'].replace('_', ' ')}")
                if item['replacement']:
                    text += ' · monthly Desktop replacement available for review'
                day = at.astimezone(zone).replace(hour=0, minute=0, second=0, microsecond=0)
                records[key] = dict(id=key, role='commitment', date=day.isoformat(), text=text)
        return records
    except (sqlite3.Error, ValueError, TypeError, KeyError) as exc:
        raise CoverageUnavailable from exc


def _evidence(conn, owner, start, finish, now):
    # Exclude assistant output, provider snapshots, imported and shared history.
    consent = conn.execute('SELECT config FROM v2_dream_policy WHERE owner=?', (owner,)).fetchone()
    policy = json.loads(consent[0]) if consent else {}
    records = (_commitments(conn, owner, start, finish, now)
               if policy.get('enabled') and policy.get('commitments') is True else {})
    items = {}
    for row in conn.execute("""SELECT * FROM v2_conversation_events WHERE owner_user_id=?
            AND role='user' AND speaker_id=? AND provenance='recorded' AND visibility='private'
            AND shared_with='[]' AND source IN ('desktop','telegram')
            AND created_at>=? AND created_at<? ORDER BY created_at,sequence""",
            (owner, owner, start, finish)):
        event = _event(row)
        item = conversation_item(event, owner)
        if item and event.observed_at == event.created_at:
            key = item.source.source_id
            items[key] = item
            records[key] = dict(id=key, date=event.created_at, text=item.content, role='user')
    if not items or not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_knowledge'").fetchone():
        return records
    for row in conn.execute("SELECT * FROM memory_knowledge WHERE owner=? AND status='active'", (owner,)):
        note = KnowledgeRecord.from_dict(json.loads(row['payload']))
        if (note.access.owner_user_id != owner or note.access.visibility != 'private'
                or note.source_binding_version != SOURCE_BINDING_VERSION or note.dependencies
                or note.basis != 'user_report' or json.loads(row['conflicts'])
                or not datetime.fromisoformat(start) <= datetime.fromisoformat(note.recorded_at) < datetime.fromisoformat(finish)
                or (note.valid_from and datetime.fromisoformat(note.valid_from) > now)
                or (note.valid_until and datetime.fromisoformat(note.valid_until) <= now)
                or not KnowledgeStore._sources_available(note, owner, lambda ref, _: items.get(ref.source_id))):
            continue
        key = 'memory:' + note.memory_id
        records[key] = dict(id=key, date=note.recorded_at, text=note.content, role='memory')
    return records


def _offers(conn, owner, now, *, visible_only=False, selected=None, cited=None):
    snapshots = {}
    for row in conn.execute("SELECT * FROM v2_dream_offers WHERE owner=? ORDER BY rowid DESC", (owner,)).fetchall():
        if (visible_only and row['dismissed']) or (selected is not None and row['id'] != selected):
            continue
        bounds = row['start'], row['finish']
        if bounds not in snapshots:
            records = _evidence(conn, owner, *bounds, now)
            snapshots[bounds] = records, _digest(records)
        records, digest = snapshots[bounds]
        proposal = json.loads(row['proposal'])
        citation_digest = proposal.pop('_citation_digest', None)
        if row['digest'] != digest:
            # Withdraw the whole draft, which may contain uncited context.
            # Keep only source references for still-current dismissed suggestions.
            # Clearing one warning must not invite a repeat about another.
            if row['dismissed']:
                sources = proposal['source_ids']
                if sources and citation_digest == _digest([records.get(k) for k in sources]):
                    if cited is not None:
                        cited.update(sources)
                    if row['digest']:
                        conn.execute("UPDATE v2_dream_offers SET digest='', proposal=? WHERE id=?",
                                     (json.dumps(dict(source_ids=sources, _citation_digest=citation_digest)), row['id']))
                    continue
            conn.execute('DELETE FROM v2_dream_offers WHERE id=?', (row['id'],))
            continue
        # A new owner statement could be a correction. Withhold pending
        # offers until the next review, but keep deliberate dismissals.
        if not row['dismissed'] and conn.execute(
                """SELECT 1 FROM v2_conversation_events WHERE owner_user_id=? AND role='user'
                AND source IN ('desktop','telegram') AND visibility='private' AND created_at>=? LIMIT 1""",
                (owner, row['finish'])).fetchone():
            conn.execute('DELETE FROM v2_dream_offers WHERE id=?', (row['id'],))
            continue
        yield row, proposal, records


class Dreaming:
    def __init__(self, runtime, clock=lambda: datetime.now(UTC)):
        self.runtime = runtime
        self.clock = clock
        self.worker = dream_schedule.DreamWorker(self.tick)

    def _connect(self):
        path = self.runtime.queue.db_path
        if path == ':memory:' or not all(os.path.samefile(path, store.db_path)
                for store in (self.runtime.user_store, self.runtime.conversation_store)):
            raise PermissionError('dream_storage_unavailable')
        return self.runtime.queue._connect()

    def request(self, method, params):
        if not isinstance(params, dict):
            raise ValueError('dream_payload_invalid')
        with self._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            owner, zone = _owner(conn)
            _schema(conn)
            row = conn.execute('SELECT * FROM v2_dream_policy WHERE owner=?', (owner,)).fetchone()
            policy = json.loads(row['config']) if row else dict(enabled=False, revision=0,
                scopes=[dict(frequency='daily', days=1), dict(frequency='weekly', days=7)],
                start='22:00', end='06:00', idle=True, windowed=True)
            provider = dream_study.provider(self.runtime)
            status = row['status'] if row else 'Off'
            active = policy['enabled'] and policy.get('provider') == provider and policy.get('timezone') == zone
            if policy['enabled'] and not active:
                status = 'Paused. The model or time zone changed. Review and save to resume.'
            if method == 'set_dream_settings':
                data = params.copy()
                consent = data.pop('provider', None)
                data = dream_schedule.validate(data)
                if data['revision'] != policy['revision'] or (data['enabled'] and (not provider or provider != consent)):
                    raise ValueError('dream_settings_changed')
                policy = dict(data, revision=data['revision'] + 1, provider=provider, timezone=zone)
                status = 'Waiting for the next scheduled review.' if data['enabled'] else 'Off'
                conn.execute('DELETE FROM v2_dream_offers WHERE owner=?', (owner,))
                conn.execute("""INSERT INTO v2_dream_policy VALUES(?,?,?,'{}',?)
                    ON CONFLICT(owner) DO UPDATE SET config=excluded.config,activated=excluded.activated,
                    progress='{}', status=excluded.status""", (owner, json.dumps(policy), self.clock().isoformat(), status))
            elif method == 'get_dream_settings' and not params:
                pass
            elif method == 'list_dream_suggestions' and not params:
                items = []
                if active:
                    for offer, proposal, evidence in _offers(conn, owner, self.clock(), visible_only=True):
                        if not offer['dismissed']:
                            sources = [dict(date=datetime.fromisoformat(evidence[k]['date']).astimezone(
                                            ZoneInfo(zone)).date().isoformat(), text=evidence[k]['text'])
                                       for k in proposal.pop('source_ids')]
                            items.append(dict(proposal, id=offer['id'], sources=sources))
                return {'items': items}
            elif method == 'dream_suggestion' and active and set(params) == {'id','action'}:
                action = params['action']
                for offer, proposal, evidence in _offers(conn, owner, self.clock(), selected=params['id']):
                    if offer['id'] != params['id'] or bool(offer['dismissed']) != (action == 'undo'):
                        continue
                    if action in ('undo', 'dismiss'):
                        if action == 'dismiss':
                            proposal['_citation_digest'] = _digest([evidence[k] for k in proposal['source_ids']])
                        conn.execute('UPDATE v2_dream_offers SET dismissed=?, proposal=? WHERE id=?',
                                     (int(action == 'dismiss'), json.dumps(proposal), offer['id']))
                    elif action not in ('draft', 'validate'):
                        raise ValueError('dream_action_invalid')
                    return {'ok': True}
                raise ValueError('dream_offer_withdrawn')
            else:
                raise ValueError('dream_payload_invalid')
            paused = policy['enabled'] and (policy['provider'] != provider or policy['timezone'] != zone)
            return dict(policy, provider=provider, timezone=zone, status=status, paused=paused)

    def _allowed(self, conn, owner, policy):
        if self.worker.stopped or _owner(conn) != (owner, policy['timezone']):
            return False
        row = conn.execute('SELECT config FROM v2_dream_policy WHERE owner=?', (owner,)).fetchone()
        if not row or json.loads(row[0]) != policy or dream_study.provider(self.runtime) != policy['provider']:
            return False
        # A parked lease or completed draft awaiting pickup isn't foreground
        # execution. Never reclaim or acknowledge either from this worker.
        busy = conn.execute("""SELECT 1 FROM sqlite_master WHERE type='table'
            AND name='v2_trusted_owner_ingress'""").fetchone() and conn.execute("""
            SELECT 1 FROM v2_inbound_messages q JOIN v2_trusted_owner_ingress o USING(message_id)
            LEFT JOIN v2_task_checkpoints c ON c.task_id=q.message_id AND c.owner_id=q.user_id
            WHERE q.status='pending' OR (q.status='processing'
                AND COALESCE(julianday(q.lease_expires_at) > julianday(?), 1)
                AND NOT COALESCE(CASE WHEN json_valid(c.task_state_json) THEN
                    json_type(c.task_state_json,'$.metadata.owner_read_ready_handoff')='object'
                    AND json_extract(c.task_state_json,'$.metadata.single_loop_checkpoint.state.status')='completed'
                END, 0)) LIMIT 1""", (self.clock().isoformat(),)).fetchone()
        return dream_schedule.eligible(policy, self.clock(), not busy)

    def tick(self):
        try:
            return self._tick()
        except CoverageUnavailable:
            with self._connect() as conn:
                conn.execute("""UPDATE v2_dream_policy SET status='Review incomplete. Commitment evidence unavailable.'
                    WHERE owner=? AND json_extract(config,'$.commitments')=1 AND json_extract(config,'$.enabled')=1""",
                    (_owner(conn)[0],))

    def _tick(self):
        now = self.clock()
        with self._connect() as conn:
            conn.execute('BEGIN')
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='v2_dream_policy'").fetchone():
                return
            row = conn.execute("""SELECT * FROM v2_dream_policy WHERE owner=(
                SELECT value FROM v2_user_settings WHERE key='admin_user_id')""").fetchone()
            if not row:
                return
            owner = row['owner']
            policy = json.loads(row['config'])
            if not policy['enabled'] or not self._allowed(conn, owner, policy):
                return
            progress = json.loads(row['progress'])
            pending = {}
            for i, scope in enumerate(policy['scopes']):
                due = dream_schedule.due(policy, scope['frequency'], datetime.fromisoformat(row['activated']), now)
                if due and progress.get(str(i)) != due.isoformat():
                    pending.setdefault(scope['days'], {})[str(i)] = due.isoformat()
            if not pending:
                return
            # One complete snapshot per tick. Broader simultaneous reviews go first.
            days = max(pending)
            start, finish = (now - timedelta(days=days)).isoformat(), now.isoformat()
            evidence = _evidence(conn, owner, start, finish, now)
            prior, existing, cited = [], set(), set()
            for _, proposal, records in _offers(conn, owner, now, cited=cited):
                existing.add(proposal['draft'].strip().casefold())
                cited.update(proposal['source_ids'])
                # Never transmit older out-of-scope context to suppress an idea.
                if records.keys() <= evidence.keys():
                    prior.append(proposal)
            digest = _digest(evidence)
            unchanged = progress.get('snapshot') == digest

        # Recheck the source snapshot at dispatch. The transport also polls
        # this callback during inference, so keep subsequent checks cheap.
        dispatched = False
        expected_progress = row['progress']

        def allowed():
            nonlocal dispatched, expected_progress
            with self._connect() as current:
                current.execute('BEGIN' if dispatched else 'BEGIN IMMEDIATE')
                if not self._allowed(current, owner, policy):
                    return False
                if not dispatched:
                    at = self.clock()
                    if _evidence(current, owner, start, at.isoformat(), at) != evidence:
                        return False
                    # Reserve this occurrence before crossing the provider boundary.
                    # Interrupted calls may already have consumed subscription usage.
                    reserved = json.dumps({**progress, **pending[days]})
                    changed = current.execute("""UPDATE v2_dream_policy SET progress=?,status=?
                        WHERE owner=? AND progress=?""", (reserved,
                        f'Review started at {finish[:16]} UTC. If interrupted, the next review runs on schedule.',
                        owner, expected_progress))
                    if not changed.rowcount:
                        return False
                    expected_progress = reserved
                    dispatched = True
                return True

        usage = {}
        try:
            proposals = [] if unchanged else dream_study.study(self.runtime, list(evidence.values()), prior, allowed=allowed, usage=usage)
        except ValueError as exc:
            if str(exc) == 'dream_cancelled':
                if dispatched:
                    with self._connect() as conn:
                        conn.execute("""UPDATE v2_dream_policy SET status=?
                            WHERE owner=? AND config=? AND progress=?""", (
                            f'Review interrupted at {finish[:16]} UTC. Usage may be incomplete. Resuming next scheduled review.',
                            owner, row['config'], expected_progress))
                return
            proposals = None
        with self._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            if not self._allowed(conn, owner, policy):
                return
            current = conn.execute('SELECT progress FROM v2_dream_policy WHERE owner=?', (owner,)).fetchone()
            if current[0] != expected_progress:
                return
            at = self.clock()
            progress.update(pending[days])
            if _evidence(conn, owner, start, at.isoformat(), at) != evidence:
                status = 'History changed during review. Discarded the result until the next scheduled review.'
            elif proposals is None:
                status = 'Review incomplete. Check the model or shorten the lookback. Retrying at the next scheduled review.'
            else:
                progress['snapshot'] = digest
                count = 0
                for proposal in proposals:
                    key = proposal['draft'].strip().casefold()
                    if key in existing or set(proposal['source_ids']) <= cited:
                        continue
                    existing.add(key)
                    conn.execute("""INSERT INTO v2_dream_offers(id,owner,start,finish,digest,proposal)
                        VALUES(?,?,?,?,?,?)""", (uuid.uuid4().hex, owner, start, finish,
                        digest, json.dumps(proposal)))
                    count += 1
                status = f'Reviewed {len(evidence)} records over {days}d. New suggestions: {count}.'
                if unchanged:
                    status = f'No changes in the {days}d review. Reused the last result.'
            calls = usage.get('calls', 0)
            status += f" {finish[:16]} UTC · {calls} model call{'s' if calls != 1 else ''}"
            if 'input_tokens' in usage and 'output_tokens' in usage:
                status += f" · {usage['input_tokens'] + usage['output_tokens']} tokens"
            conn.execute('UPDATE v2_dream_policy SET progress=?,status=? WHERE owner=?',
                         (json.dumps(progress), status, owner))
