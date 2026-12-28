"""Opt-in owner Dreaming reads. Search terms stay local and never select a remote operation."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from email import policy
from email.parser import BytesHeaderParser, BytesParser
from hashlib import sha256
import json
import os
import sqlite3
import unicodedata
from uuid import uuid4
from zoneinfo import ZoneInfo

from .accounts import AccountHandle, AccountSession, GMAIL_CONTENT_OPERATION
from .core.intelligence.simple_loop import owner_calendar, owner_gmail_search, owner_outlook
from .integrations.acquisition import CursorExpired, ReadLimits
from .integrations.gmail import (
    GMAIL_LABEL_SEARCH_MAX, GMAIL_LABEL_SEARCH_MAX_PAGES, GmailHTTPError, GmailReadContext,
    GmailSearchDiagnostics, GmailTransport, _WINDOW_PREVIEW_CHARS,
)
from .integrations.home_assistant_context import ASSIST_SNAPSHOT_URI, entity_evidence, valid_entity_evidence
from .services.project_check_worker import CheckStopped

_SERVICES = {
    'gmail': 'owner_gmail_search_service', 'calendar': 'owner_calendar_service',
    'outlook': 'owner_outlook_service', 'home_assistant': 'mcp_management',
}
_HOME_READS = (ASSIST_SNAPSHOT_URI, 'homeassistant__GetLiveContext', 'GetLiveContext')
_UNAVAILABLE = (AttributeError, KeyError, TypeError, ValueError, OSError, sqlite3.Error, CheckStopped,
                GmailHTTPError, CursorExpired)


def _fingerprint(owner, source, authority):
    # As for monitors, automatic access-token rotation is not an account or
    # permission change. Reconnecting, changing the grant or endpoint is.
    scope = {key: value for key, value in authority.items() if key != 'credential_generation'}
    return sha256(json.dumps([owner, source, scope], sort_keys=True).encode()).hexdigest()


def _authority(runtime, conn, owner, source):
    service = getattr(runtime, _SERVICES[source], None)
    if service is None:
        return None
    if source == 'home_assistant':
        tools = [t for t in service.approved_tools_locked(conn, owner)
                 if t['read_only'] is True and t['name'] in _HOME_READS]
        if len({t['server_id'] for t in tools}) != 1:
            return None
        tool = min(tools, key=lambda t: _HOME_READS.index(t['name']))
        args = dict(server_id=tool['server_id'], revision=tool['revision'], tool_name=tool['name'])
        endpoint = service.effect_endpoint_digest_locked(conn, owner, **args, read_only=True)
        return dict(args, endpoint=endpoint, disclosure='lights_on_count_v1') if endpoint else None

    path = conn.execute('PRAGMA database_list').fetchone()[2]
    if not path or not os.path.samefile(path, service.accounts.integrations.db_path):
        return None
    if source == 'gmail':
        # Only the managed transport has a preview-only window mode.
        if not isinstance(service.adapter.transport, GmailTransport):
            return None
        return owner_gmail_search._binding(conn, owner)[0]
    if source == 'calendar':
        return owner_calendar._binding(conn, owner)[0]
    return owner_outlook._binding(conn, owner, service.clock())[0]


def _bindings(runtime, owner, connection=None):
    if connection is None:
        with runtime.queue._connect() as conn:
            conn.execute('BEGIN')
            return _bindings(runtime, owner, conn)
    path = connection.execute('PRAGMA database_list').fetchone()[2]
    if (not connection.in_transaction or not path or not os.path.samefile(path, runtime.queue.db_path)
            or not connection.execute("""SELECT 1 FROM v2_users u JOIN v2_user_settings s
                ON s.key='admin_user_id' AND s.value=u.user_id
                WHERE u.user_id=? AND u.is_active=1 AND u.role IN ('owner','admin')""", (owner,)).fetchone()):
        return {}
    result = {}
    for source in _SERVICES:
        try:
            binding = _authority(runtime, connection, owner, source)
            if binding:
                result[source] = binding
        except _UNAVAILABLE:
            # One disconnected or not-yet-configured service does not block others.
            continue
    return result


def catalog(runtime, owner, *, connection=None):
    """Current opaque consent keys, using only local grants in one transaction."""
    return {k: _fingerprint(owner, k, v) for k, v in _bindings(runtime, owner, connection).items()}


def _key(text):
    return ''.join(c for c in unicodedata.normalize('NFKD', text.casefold()) if not unicodedata.combining(c))


def _row(source, at, text):
    stamp = at.astimezone(UTC).isoformat()
    key = sha256(json.dumps([stamp, text]).encode()).hexdigest()
    return dict(id=f'{source}:{key}', role=source, date=stamp, text=text)


def _gmail(service, owner, authority, start, finish, term, guard):
    # Use the same managed Inbox discovery as the owner reader. No body
    # reader, interactive approvals, deepening or model-generated provider query.
    grant = service._ready_binding(owner, 'INBOX', authority, guard=guard)
    handle = AccountHandle(grant['connection_id'], '', grant['grant_id'], grant['connection_revision'],
                           grant['grant_revision'], 'google', GMAIL_CONTENT_OPERATION, ('INBOX',), (owner,))
    ctx = GmailReadContext(AccountSession(owner), handle,
        datetime.now(UTC) + timedelta(seconds=owner_gmail_search.GMAIL_SEARCH_SECONDS),
        ReadLimits(GMAIL_LABEL_SEARCH_MAX_PAGES, GMAIL_LABEL_SEARCH_MAX, owner_gmail_search.MAX_SEARCH_BYTES),
        guard=guard, window_review=True)
    # search_label automatically enriches previews with bodies. Use only
    # its underlying scoped discovery operation and the existing page budget.
    diagnostics = GmailSearchDiagnostics()
    state = {'size': ctx.limits.items}
    seen, tokens = set(), set()
    budget = [ctx.limits.bytes]
    records = []
    complete = True
    for _ in range(ctx.limits.pages):
        batch, token, covered, marker = service.adapter._mcp_page(
            ctx, 'INBOX', '', (start, finish), budget, operation=GMAIL_CONTENT_OPERATION,
            state=state, diagnostics=diagnostics, seen=seen, followed_tokens=tokens,
            owner_search=True, window_review=True)
        records.extend(batch)
        complete &= covered
        if diagnostics.stopped_reason or not token:
            break
        tokens.add(token)
        state.update(page=token, query_marker=marker)
    else:
        complete = False
    rows = []
    for record in records:
        at = datetime.fromisoformat(record.source_timestamp)
        if not record.preview_only or record.resource != 'INBOX' or not start <= at < finish:
            complete = False
            continue
        # The adapter constructs preview-only MIME locally from minimal
        # metadata. Its sole text part is the snippet, never a message body.
        parser = BytesParser if term is None else BytesHeaderParser
        preview = parser(policy=policy.default).parsebytes(record.mime)
        subject = ' '.join(str(preview.get('Subject', '')).split())
        if term is None:
            snippet = ' '.join(preview.get_content().split())
            if max(len(subject), len(snippet)) >= _WINDOW_PREVIEW_CHARS:
                complete = False
            text = ' · '.join(filter(None, (subject, snippet)))
            rows.append(_row('gmail', at, text.strip()))
        elif term in _key(subject):
            rows.append(_row('gmail', at, 'Gmail Inbox subject · ' + subject))
    return rows, complete


def _calendar(service, owner, start, finish, term, guard):
    rows, complete = [], True
    end = finish
    # Stay within the owner reader's window size. Overlap at boundaries
    # cannot duplicate events because each start belongs to just one interval.
    while end > start:
        begin = max(start, end - timedelta(days=owner_calendar.MAX_ABSOLUTE_DAYS))
        result = service._managed_window(owner, (begin, end), started=datetime.now(UTC), guard=guard)
        if result.get('reason') == 'approval_required':
            # Never continue an unattended run through an interactive challenge.
            return [], False
        if result['status'] not in ('complete', 'partial'):
            return rows, False
        complete &= result['status'] == 'complete'
        for event in result['events']:
            at = datetime.fromisoformat(event['start'])
            if event['all_day']:
                at = at.replace(tzinfo=ZoneInfo(result['timezone']))
            if not begin <= at < end:
                continue
            if term is None:
                if event['title'].endswith('…'):
                    complete = False
                rows.append(_row('calendar', at, event['title']))
            elif term in _key(event['title']):
                rows.append(_row('calendar', at, 'Google Calendar event title · ' + event['title']))
        end = begin
    return rows, complete


def _home(service, owner, authority, term, guard):
    args = {k: authority[k] for k in ('server_id', 'revision', 'tool_name')}
    raw = service.call_read(owner, **args, arguments={}, guard=guard)
    lookup = entity_evidence(raw, query=term)
    # Never infer a count from a truncated inventory. Names, IDs and areas
    # are local selectors only, including when an alias contains instructions.
    if not valid_entity_evidence(lookup) or lookup['coverage'] != 'complete':
        return [], False
    states = [
        entity.get('state') for entity in lookup['entities']
        if entity.get('domain') == 'light'
        and any(term in _key(entity.get(k, '')) for k in ('names', 'entity_id', 'areas'))
    ]
    if not states:
        return [], True
    if any(state not in ('on', 'off') for state in states):
        return [], False
    text = f"Home Assistant matching lights currently on · {states.count('on')}"
    return [_row('home_assistant', datetime.now(UTC), text)], True


def read(runtime, owner, source, binding, start, finish, query, allowed):
    """Read one fixed capability. Google keyword matches are for local counting only."""
    if (source not in _SERVICES or not isinstance(query, str) or not query.isprintable()
            or len(query) > owner_gmail_search.MAX_QUERY or (source != 'outlook' and not query.strip())
            or start.utcoffset() is None or finish.utcoffset() is None
            or not timedelta() < finish - start <= timedelta(days=365)):
        raise ValueError('dream_source_invalid')
    term = _key(query.strip())
    if source != 'outlook' and not any(c.isalnum() for c in term):
        raise ValueError('dream_source_invalid')

    return _read(runtime, owner, source, binding, start, finish, term, allowed)


def review_rows(runtime, owner, source, grant, start, finish, allowed):
    """Prepare only the permitted preview fields for an approved Dreaming scope."""
    if (source not in ('gmail', 'calendar') or start.utcoffset() is None or finish.utcoffset() is None
            or not timedelta() < finish - start <= timedelta(days=365)):
        raise ValueError('dream_source_invalid')
    rows, complete = _read(runtime, owner, source, grant, start, finish, None, allowed)
    # Reuse the owner evidence budget. A shorter scope can recover omitted
    # records. Batch-local IDs handle equal timestamps and identical subjects.
    remaining = owner_gmail_search.MAX_GMAIL_MODEL_EVIDENCE_BYTES
    selected = []
    for row in sorted(rows, key=lambda r: r['date'], reverse=True):
        text = ' '.join(''.join(c if c.isprintable() else ' ' for c in row['text']).split())
        if not text:
            complete = False
            continue
        item = dict(row, id=uuid4().hex, text=text)
        remaining -= len(json.dumps(item, ensure_ascii=False).encode('utf-8'))
        if remaining < 0:
            complete = False
            break
        selected.append(item)
    if not allowed():
        raise ValueError('dream_cancelled')
    return selected, complete


def _read(runtime, owner, source, binding, start, finish, term, allowed):
    def guard():
        if not allowed():
            raise ValueError('dream_cancelled')
        authority = _bindings(runtime, owner).get(source)
        if not authority or _fingerprint(owner, source, authority) != binding:
            raise ValueError('dream_cancelled')
        return authority

    authority = guard()
    service = getattr(runtime, _SERVICES[source])
    try:
        if source == 'gmail':
            rows, complete = _gmail(service, owner, authority, start, finish, term, guard)
        elif source == 'calendar':
            rows, complete = _calendar(service, owner, start, finish, term, guard)
        elif source == 'home_assistant':
            rows, complete = _home(service, owner, authority, term, guard)
        else:
            result = service.observe(owner, guard=guard)
            complete = result['status'] == 'complete'
            rows = [_row(source, datetime.fromisoformat(result['observed_at']),
                         f"Outlook Inbox current unread count · {result['count']}")] if complete else []
    except _UNAVAILABLE:
        guard()
        return [], False
    guard()
    # Gmail already tracks message IDs and Calendar partitions by start.
    # Equal timestamps and titles can belong to different records. Local
    # counts need no model budget. Review rows apply one after sanitizing.
    if source in ('gmail', 'calendar'):
        return rows, bool(complete)
    # Reuse the owner evidence budget per provider. A partial result cannot
    # establish absence. The owner can narrow the scope on the next review.
    unique = {}
    remaining = owner_gmail_search.MAX_GMAIL_MODEL_EVIDENCE_BYTES
    for row in sorted(rows, key=lambda item: item['date'], reverse=True):
        if row['id'] in unique:
            continue
        remaining -= len(json.dumps(row, ensure_ascii=False).encode())
        if remaining < 0:
            complete = False
            break
        unique[row['id']] = row
    return list(unique.values()), bool(complete)
