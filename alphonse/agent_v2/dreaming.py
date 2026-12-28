"""Owner-only background reviews. Only the owner daemon's single worker advances cursors."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
import hashlib
import json
import os
import sqlite3
import uuid
from zoneinfo import ZoneInfo

from . import dream_schedule, dream_study, dream_access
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


def _evidence(conn, owner, start, finish, now, *, desktop_only=False):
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
        if desktop_only and row["source"] != "desktop":
            continue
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


def _retired_review(policy):
    # A scope without its Google binding could broaden Desktop-only
    # evidence. Never reinterpret the old grant or silently resume it.
    return any('semantic' in scope for scope in policy['scopes'])


def _bindings(policy):
    return {k: v for scope in policy['scopes'] for k, v in scope.get('integrations', {}).items()}


def _current(bindings, catalog):
    return all(catalog.get(k) == v for k, v in bindings.items())


def _invalidate(conn, owner, policy, catalog):
    # Preserve the visible selection for repair, but never silently reactivate
    # an observed withdrawn grant if an older credential is restored.
    changed = False
    for scope in policy['scopes']:
        grants = scope.get('integrations', {})
        for source, key in grants.items():
            if key != 'revoked' and catalog.get(source) != key:
                grants[source] = 'revoked'
                changed = True
    if changed:
        policy['revision'] += 1
        conn.execute("""UPDATE v2_dream_policy SET config=?,status='Connection changed. Review Dreaming settings.'
                        WHERE owner=?""", (json.dumps(policy), owner))


def _purge_external(conn, owner, now, catalog):
    """Keep dated integration observations for at most one daily review cycle.

    Purge on the first worker tick or IPC access after expiry or disconnection.
    Keep only opaque suppression keys for dismissed proposals after expiry.
    """
    rows = conn.execute("""SELECT id,finish,proposal,dismissed FROM v2_dream_offers
        WHERE owner=? AND json_type(proposal,'$._access')='object'""", (owner,)).fetchall()
    for row in rows:
        proposal = json.loads(row['proposal'])
        revoked = not _current(proposal['_access'], catalog)
        if not revoked and '_suppressed' in proposal:
            continue
        if revoked or now >= datetime.fromisoformat(row['finish']) + timedelta(days=1):
            if not revoked and row['dismissed']:
                keys = dict(_access=proposal['_access'], _suppressed=_digest(proposal['draft'].strip().casefold()),
                            source_ids=proposal['source_ids'])
                conn.execute('UPDATE v2_dream_offers SET proposal=? WHERE id=?',
                             (json.dumps(keys), row['id']))
            else:
                conn.execute('DELETE FROM v2_dream_offers WHERE id=?', (row['id'],))


def _offers(conn, owner, now, *, catalog, visible_only=False, selected=None, cited=None):
    snapshots = {}
    for row in conn.execute("SELECT * FROM v2_dream_offers WHERE owner=? ORDER BY rowid DESC", (owner,)).fetchall():
        if (visible_only and row['dismissed']) or (selected is not None and row['id'] != selected):
            continue
        proposal = json.loads(row['proposal'])
        if '_suppressed' in proposal:
            if cited is not None:
                cited.update(proposal['source_ids'])
            continue
        access = proposal.get('_access', {})
        if not _current(access, catalog):
            conn.execute('DELETE FROM v2_dream_offers WHERE id=?', (row['id'],))
            continue
        bounds = row['start'], row['finish'], bool(access)
        if bounds not in snapshots:
            records = _evidence(conn, owner, *bounds[:2], now, desktop_only=bool(access))
            snapshots[bounds] = records, _digest(records)
        records, digest = snapshots[bounds]
        records = {**records, **proposal.get('_citations', {})}
        citation_digest = proposal.pop('_citation_digest', None)
        if row['digest'] != digest:
            # Withdraw the whole draft, which may contain uncited context.
            # Keep only source references for still-current dismissed suggestions.
            # Clearing one warning must not invite a repeat about another.
            if row['dismissed'] and not access:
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


def _explore(runtime, owner, bindings, start, finish, local, prior, allowed, usage, outcomes, check_dispatch):
    """Choose a single targeted read at a time. No provider receives another provider's query."""
    evidence = dict(local)
    deferred = {}
    remaining = set(bindings)
    while remaining and evidence:
        check_dispatch()
        choice = dream_study.choose(runtime, evidence, prior, remaining, outcomes, allowed, usage)
        if choice is None:
            break
        source, query, lead = choice
        remaining.remove(source)
        if source in dream_access.GOOGLE:
            deferred[source] = (query, lead)
            continue
        check_dispatch()
        try:
            rows, complete = dream_access.read(runtime, owner, source, bindings[source],
                                                start, finish, query, allowed)
        except Exception:
            if not allowed():
                raise ValueError('dream_cancelled') from None
            rows, complete = [], False
        if not allowed():
            raise ValueError('dream_cancelled')
        for row in rows:
            # A provider's opaque IDs never enter inference, logs or citations.
            at = datetime.fromisoformat(row['date'])
            if at.utcoffset() is None:
                raise ValueError('dream_source_invalid')
            key = source + ':' + _digest([owner, bindings[source], row['id'], row['text'], row['date']])
            evidence[key] = dict(id=key, role=source, date=row['date'], text=row['text'])
        outcomes[source] = dict(matches=len(rows), complete=complete)
    return evidence, deferred


def _local_checks(runtime, owner, bindings, start, finish, zone, deferred, proposals, allowed, check_dispatch):
    """Only after the last inference call. Never attach results to a persisted proposal."""
    checks = {}
    for source, (query, lead) in deferred.items():
        if not any(lead in offer['source_ids'] for offer in proposals):
            continue
        check_dispatch()
        try:
            rows, complete = dream_access.read(runtime, owner, source, bindings[source],
                                               start, finish, query, allowed)
            count = len(rows)
        except Exception:
            count, complete = 0, False
        check_dispatch()
        label = 'Inbox subjects' if source == 'gmail' else 'past event titles'
        text = f'Matching {label} · {count}' + ('' if complete else ' (incomplete)')
        if not complete and not count:
            text = f'{label} · Check unavailable (incomplete)'
        checks[source] = (lead, dict(source='Gmail' if source == 'gmail' else 'Google Calendar',
                                     date=finish.astimezone(ZoneInfo(zone)).date().isoformat(),
                                     text=text))
    return checks


def _report(policy, progress, occurrences, message):
    """Retain the latest outcome for each scope when several are due together."""
    reports = progress.setdefault('reports', {})
    for index in occurrences:
        scope = policy['scopes'][int(index)]
        reports[index] = f"{scope['frequency'].capitalize()} ({scope['days']}d) · {message}"
    return ' | '.join(reports[k] for k in sorted(reports))


class Dreaming:
    def __init__(self, runtime, clock=lambda: datetime.now(UTC)):
        self.runtime = runtime
        self._local_sources = {}
        self._private = {}
        self.clock = clock
        self.worker = dream_schedule.DreamWorker(self.tick)

    def _clean_private(self, conn, owner, policy, catalog):
        for key, (stamp, saved, start, finish, digest, _) in list(self._private.items()):
            now = self.clock()
            if (stamp != owner or saved != policy or now >= finish + timedelta(days=1)
                    or not _current(_bindings(policy), catalog)
                    or policy.get('provider') != dream_study.provider(self.runtime)
                    or policy.get('timezone') != _owner(conn)[1]
                    or _digest(_evidence(conn, owner, start, now.isoformat(), now, desktop_only=True)) != digest):
                self._private.pop(key, None)

    def _clean_sources(self, conn):
        if self._local_sources:
            live = {r[0] for r in conn.execute('SELECT id FROM v2_dream_offers WHERE dismissed=0')}
            for key in self._local_sources.keys() - live:
                del self._local_sources[key]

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
            settings = method in ('get_dream_settings', 'set_dream_settings')
            catalog = (dream_access.catalog(self.runtime, owner, connection=conn)
                       if settings or _bindings(policy) else {})
            self._clean_private(conn, owner, policy, catalog)
            legacy = _retired_review(policy)
            pending = policy.get('pending_consent', False) and not legacy
            if _bindings(policy):
                _purge_external(conn, owner, self.clock(), catalog)
                self._clean_sources(conn)
                if method != 'set_dream_settings':
                    _invalidate(conn, owner, policy, catalog)
                    if not _current(_bindings(policy), catalog):
                        status = 'Connection changed. Review Dreaming settings.'
            active = not legacy and policy['enabled'] and policy.get('provider') == provider and policy.get('timezone') == zone
            if policy['enabled'] and not active:
                status = 'Paused. The model or time zone changed. Review and save to resume.'
            if method == 'dream_consent':
                approve = params.get('approve')
                bindings = _bindings(policy)
                hosted = any(s.get('google_reasoning') for s in policy['scopes'])
                counts = any(not s.get('google_reasoning') and dream_access.GOOGLE.intersection(s.get('integrations', {}))
                             for s in policy['scopes'])
                if (not active or not pending or not bindings or type(approve) is not bool
                        or type(params.get('revision')) is not int or params['revision'] != policy['revision']
                        or set(params) - {'revision', 'approve', 'google_local_only', 'household_permission', 'google_reasoning'}
                        or (approve and 'home_assistant' in bindings and params.get('household_permission') is not True)
                        or (approve and not _current(bindings, catalog))
                        or (approve and counts and params.get('google_local_only') is not True)
                        or (approve and hosted and (params.get('google_reasoning') is not True
                                                     or not dream_access.reasoning_available()))
                        or ('google_reasoning' in params and not (approve and hosted))):
                    raise ValueError('dream_consent_invalid')
                if not approve:
                    for scope in policy['scopes']:
                        scope.pop('integrations', None)
                        scope.pop('google_reasoning', None)
                policy.update(pending_consent=False, revision=policy['revision'] + 1)
                conn.execute("""UPDATE v2_dream_policy SET config=?, activated=?, progress='{}',
                    status='Waiting for the next scheduled review.' WHERE owner=?""",
                    (json.dumps(policy), self.clock().isoformat(), owner))
                return {'ok': True}
            if method == 'set_dream_settings':
                data = params.copy()
                consent = data.pop('provider', None)
                data = dream_schedule.validate(data)
                if data['revision'] != policy['revision'] or (data['enabled'] and (not provider or provider != consent)):
                    raise ValueError('dream_settings_changed')
                if any(not _current(scope.get('integrations', {}), catalog) for scope in data['scopes']):
                    raise ValueError('dream_connection_changed')
                legacy = False
                pending = bool(_bindings(data))
                policy = dict(data, revision=data['revision'] + 1, provider=provider, timezone=zone,
                              pending_consent=pending)
                status = 'Waiting for the next scheduled review.' if data['enabled'] else 'Off'
                conn.execute('DELETE FROM v2_dream_offers WHERE owner=?', (owner,))
                self._local_sources.clear()
                self._private.clear()
                conn.execute("""INSERT INTO v2_dream_policy VALUES(?,?,?,'{}',?)
                    ON CONFLICT(owner) DO UPDATE SET config=excluded.config,activated=excluded.activated,
                    progress='{}', status=excluded.status""", (owner, json.dumps(policy), self.clock().isoformat(), status))
            elif method == 'get_dream_settings' and not params:
                pass
            elif method == 'list_dream_suggestions' and not params:
                items = []
                if active and pending and _current(_bindings(policy), catalog):
                    consent = dict(revision=policy['revision'], provider=provider, scopes=policy['scopes'])
                    if any(s.get('google_reasoning') for s in policy['scopes']):
                        consent.update({key: policy[key] for key in ("start", "end", "idle", "windowed", "timezone")})
                        labels = dream_access.google_accounts(self.runtime, owner, connection=conn)
                        consent['google_accounts'] = {k: v for k, v in labels.items() if k in _bindings(policy)}
                    return dict(items=[], consent=consent)
                if active:
                    items.extend(entry[-1] for entry in self._private.values())
                    for offer, proposal, evidence in _offers(conn, owner, self.clock(), catalog=catalog, visible_only=True):
                        if not offer['dismissed']:
                            refs = proposal['source_ids']
                            sources = [dict(date=datetime.fromisoformat(evidence[k]['date']).astimezone(
                                            ZoneInfo(zone)).date().isoformat(), text=evidence[k]['text'])
                                       for k in refs]
                            for citation, key in zip(sources, refs):
                                if key in proposal.get('_citations', {}):
                                    citation['source'] = {'gmail': 'Gmail', 'calendar': 'Google Calendar',
                                        'outlook': 'Outlook', 'home_assistant': 'Home Assistant'}[evidence[key]['role']]
                            sources.extend(self._local_sources.get(offer['id'], ()))
                            items.append(dict(id=offer['id'], sources=sources, title=proposal['title'],
                                              reason=proposal['reason'], draft=proposal['draft']))
                return {'items': items}
            elif method == 'dream_suggestion' and active and set(params) == {'id','action'}:
                action = params['action']
                if action == 'dismiss' and isinstance(params['id'], str) and self._private.pop(params['id'], None):
                    return {'ok': True}
                for offer, proposal, evidence in _offers(conn, owner, self.clock(), catalog=catalog, selected=params['id']):
                    if offer['id'] != params['id'] or bool(offer['dismissed']) != (action == 'undo'):
                        continue
                    if action in ('undo', 'dismiss'):
                        if action == 'dismiss':
                            self._local_sources.pop(offer['id'], None)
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
            if legacy:
                # Present an editable replacement without changing the stored
                # policy until the owner explicitly saves it.
                for scope in policy['scopes']:
                    if 'semantic' in scope:
                        del scope['semantic']
                        grants = scope.get('integrations', {})
                        for source in dream_access.GOOGLE:
                            grants.pop(source, None)
                        if not grants:
                            scope.pop('integrations', None)
                        scope.pop('google_reasoning', None)
                status = 'Paused. Review the updated scopes and save to resume.'
            return dict(policy, **({'semantic_removed': True} if legacy else {}),
                        provider=provider, timezone=zone, status=status, paused=paused or legacy,
                        integrations=catalog, integration_reasons=dream_access.reasons(catalog),
                        pending_consent=pending and not paused and _current(_bindings(policy), catalog))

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
            if _retired_review(policy):
                return
            catalog = dream_access.catalog(self.runtime, owner, connection=conn) if _bindings(policy) else {}
            self._clean_private(conn, owner, policy, catalog)
            if _bindings(policy):
                _purge_external(conn, owner, now, catalog)
                self._clean_sources(conn)
                _invalidate(conn, owner, policy, catalog)
            if not policy['enabled'] or policy.get('pending_consent') or not self._allowed(conn, owner, policy):
                return
            progress = json.loads(row['progress'])
            pending = {}
            for i, scope in enumerate(policy['scopes']):
                due = dream_schedule.due(policy, scope['frequency'], datetime.fromisoformat(row['activated']), now)
                if due and progress.get(str(i)) != due.isoformat():
                    group = (scope['days'], tuple(sorted(scope.get('integrations', {}).items())),
                             scope.get('google_reasoning', False))
                    pending.setdefault(group, {})[str(i)] = due.isoformat()
            if not pending:
                return
            # One complete snapshot per tick. Broader simultaneous reviews go first.
            group = max(pending)
            days, selected, hosted = group
            bindings = dict(selected)
            if not _current(bindings, catalog):
                progress.update(pending[group])
                notice = _report(policy, progress, pending[group], 'Connection changed. Review Dreaming settings.')
                conn.execute("""UPDATE v2_dream_policy SET progress=?,status=? WHERE owner=? AND config=?""",
                             (json.dumps(progress), notice, owner, row['config']))
                return
            start, finish = (now - timedelta(days=days)).isoformat(), now.isoformat()
            evidence = _evidence(conn, owner, start, finish, now, desktop_only=bool(bindings))
            prior, cited = [], set()
            existing = {r[0] for r in conn.execute("""SELECT json_extract(proposal,'$._suppressed')
                FROM v2_dream_offers WHERE owner=? AND json_type(proposal,'$._suppressed')='text'""", (owner,))}
            for _, proposal, records in _offers(conn, owner, now, catalog=catalog, cited=cited):
                existing.add(_digest(proposal['draft'].strip().casefold()))
                cited.update(proposal['source_ids'])
                # Never transmit older out-of-scope context to suppress an idea.
                if not proposal.get('_access') and records.keys() <= evidence.keys():
                    prior.append(proposal)
            digest = _digest(evidence)
            unchanged = not bindings and progress.get('snapshot') == digest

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
                if bindings and not _current(bindings, dream_access.catalog(self.runtime, owner, connection=current)):
                    return False
                if not dispatched:
                    at = self.clock()
                    if _evidence(current, owner, start, at.isoformat(), at, desktop_only=bool(bindings)) != evidence:
                        return False
                    # Reserve this occurrence before crossing the provider boundary.
                    # Interrupted calls may already have consumed subscription usage.
                    progress.update(pending[group])
                    started = _report(policy, progress, pending[group],
                        f'Review started at {finish[:16]} UTC. If interrupted, the next review runs on schedule.')
                    reserved = json.dumps(progress)
                    changed = current.execute("""UPDATE v2_dream_policy SET progress=?,status=?
                        WHERE owner=? AND progress=?""", (reserved,
                        started, owner, expected_progress))
                    if not changed.rowcount:
                        return False
                    expected_progress = reserved
                    dispatched = True
                return True

        def check_dispatch():
            # Check local corrections again at each new model/provider boundary.
            if not allowed():
                raise ValueError('dream_cancelled')
            with self._connect() as current:
                current.execute('BEGIN')
                at = self.clock()
                if _evidence(current, owner, start, at.isoformat(), at, desktop_only=True) != evidence:
                    raise ValueError('dream_cancelled')

        usage, outcomes, checks, private = {}, {}, {}, []
        try:
            # Never pass cloud-approved Google rows through ordinary planning,
            # persistent offers, drafts or prior-offer suppression.
            planning = {k: v for k, v in bindings.items() if not hosted or k not in dream_access.GOOGLE}
            explored, deferred = _explore(self.runtime, owner, planning, datetime.fromisoformat(start), now,
                                evidence, prior, allowed, usage, outcomes, check_dispatch)
            if bindings and explored:
                check_dispatch()
            proposals = [] if unchanged else dream_study.study(
                self.runtime, list(explored.values()), prior, allowed=allowed, usage=usage, outcomes=outcomes if bindings else None)
            candidates = [p for p in proposals if _digest(p['draft'].strip().casefold()) not in existing
                          and not set(p['source_ids']) <= cited]
            if hosted:
                rows = []
                for source in sorted(dream_access.GOOGLE.intersection(bindings)):
                    check_dispatch()
                    try:
                        batch, complete = dream_access.review(self.runtime, owner, source, bindings[source],
                                                              datetime.fromisoformat(start), now, allowed)
                    except Exception:
                        batch, complete = [], False
                    check_dispatch()
                    outcomes[source] = dict(complete=complete)
                    rows.extend(batch)
                if rows:
                    check_dispatch()
                    private = dream_study.google_insights(self.runtime, rows, explored, now, policy['timezone'],
                                                          outcomes, allowed, usage)
                    check_dispatch()
            checks = _local_checks(self.runtime, owner, bindings, datetime.fromisoformat(start), now,
                                       policy['timezone'], deferred, candidates, allowed, check_dispatch)
        except ValueError as exc:
            if str(exc) == 'dream_cancelled':
                if dispatched:
                    with self._connect() as conn:
                        notice = _report(policy, progress, pending[group],
                            f"Review interrupted at {finish[:16]} UTC after {usage.get('calls', 0)} model calls. "
                            "Usage may be incomplete. Resuming next scheduled review.")
                        conn.execute("""UPDATE v2_dream_policy SET progress=?,status=?
                            WHERE owner=? AND config=? AND progress=?""", (
                            json.dumps(progress), notice, owner, row['config'], expected_progress))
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
            progress.update(pending[group])
            if bindings and not _current(bindings, dream_access.catalog(self.runtime, owner, connection=conn)):
                status = 'Connection changed. Review Dreaming settings.'
            elif _evidence(conn, owner, start, at.isoformat(), at, desktop_only=bool(bindings)) != evidence:
                status = 'History changed during review. Discarded the result until the next scheduled review.'
            elif proposals is None:
                status = 'Review incomplete. Check the model or shorten the lookback. Retrying at the next scheduled review.'
            else:
                if not bindings:
                    progress['snapshot'] = digest
                for item in private:
                    self._private[item['id']] = (owner, policy, start, now, digest, item)
                count = 0
                for proposal in candidates:
                    if bindings:
                        proposal['_access'] = bindings
                        proposal['_citations'] = {k: explored[k] for k in proposal['source_ids'] if k not in evidence}
                    offer_id = uuid.uuid4().hex
                    local = [item for lead, item in checks.values() if lead in proposal['source_ids']]
                    if local:
                        self._local_sources[offer_id] = local
                    conn.execute("""INSERT INTO v2_dream_offers(id,owner,start,finish,digest,proposal)
                        VALUES(?,?,?,?,?,?)""", (offer_id, owner, start, finish,
                        digest, json.dumps(proposal)))
                    count += 1
                status = f'Reviewed {len(explored)} records over {days}d. New suggestions: {count}.'
                if hosted:
                    status = f'Completed a private review over {days}d. Check Conversation for suggestions.'
                if unchanged:
                    status = f'No changes in the {days}d review. Reused the last result.'
            if bindings:
                sources = [name + (' (incomplete)' if not outcome['complete'] else '')
                           for name, outcome in outcomes.items()]
                status += ' Sources attempted: ' + (', '.join([*sources, *checks]) or 'none') + '.'
            calls = usage.get('calls', 0)
            status += f" {finish[:16]} UTC · {calls} model call{'s' if calls != 1 else ''}"
            if 'input_tokens' in usage and 'output_tokens' in usage:
                status += f" · {usage['input_tokens'] + usage['output_tokens']} tokens"
            status = _report(policy, progress, pending[group], status)
            conn.execute('UPDATE v2_dream_policy SET progress=?,status=? WHERE owner=?',
                         (json.dumps(progress), status, owner))
