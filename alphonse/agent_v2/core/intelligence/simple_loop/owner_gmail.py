"""One owner-scoped Gmail INBOX count with offline pickup reauthorization."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
import re
import sqlite3
from typing import Any

from alphonse.agent_v2.accounts import AccountSession, GMAIL_CONTENT_OPERATION
from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.tools.registry import ToolDefinition
from alphonse.agent_v2.integrations.gmail import ALL_MAIL, SCOPE
from alphonse.agent_v2.integrations.gmail_unread import GmailUnreadService
from alphonse.agent_v2.integrations.oauth import OAuthError
from alphonse.agent_v2.services.project_check_worker import CheckStopped
from .integration_diagnostics import automatic_maintenance_matches, is_fresh, receipt, valid_receipt
from .owner_direct_claim import verify_owner_execution_claim
from .owner_status_followup import GMAIL_INBOX, INDEPENDENT_CHECKS, check_schema, independent_checks

OWNER_GMAIL_TOOL_ID = 'native.owner_gmail_unread'
_FAILURE_MESSAGES = {
    'inbox_access_required': ('I couldn’t check Gmail. In Settings → Integrations → Gmail, grant Inbox access '
                              'for unread counts.'),
    'account_ambiguous': ('I couldn’t check Gmail because multiple Gmail accounts have Inbox access. '
                          'Keep Inbox access enabled for the account you want to use.'),
    'renewal_required': ('I couldn’t check Gmail. In Settings → Integrations → Gmail, refresh access or '
                         'reconnect your account, then try again.'),
    'reconnect_required': ('I couldn’t check Gmail. Reconnect your Gmail account in Settings → Integrations '
                           'and try again.'),
    'read_unavailable': ('I couldn’t verify the Gmail Inbox unread count. Check the account and Inbox '
                         'access in Settings → Integrations and try again.'),
}
_SCHEMA = {'type': 'object', 'properties': {
    INDEPENDENT_CHECKS: check_schema(GMAIL_INBOX),
    'unit': {'type': 'string', 'enum': ['messages', 'threads'], 'default': 'messages',
             'description': 'Count unread messages by default; use threads only when asked about conversations or threads.'},
}, 'additionalProperties': False}


def owner_gmail_unit(arguments: Any) -> str:
    """Validate the count unit without accepting model-supplied authority."""
    if (not isinstance(arguments, dict) or set(arguments) - {'unit', INDEPENDENT_CHECKS}
            or arguments.get('unit', 'messages') not in ('messages', 'threads')):
        raise ValueError('owner_gmail_arguments_invalid')
    independent_checks(arguments, source=GMAIL_INBOX)
    return arguments.get('unit', 'messages')


class _NoRefreshOAuth:
    def __init__(self, service):
        self.service, self.accounts = service, service.accounts

    def token(self, session, *, authorization):
        return self.service.token_without_refresh(session, authorization=authorization)


def _failure(reason: str, *, authority=None) -> dict[str, Any]:
    result = {'schema_version': 1, 'status': 'unavailable', 'provider': 'gmail', 'reason': reason}
    if authority is not None:
        from .owner_atomic_checkpoint import observation_digest

        result['failure_scope_sha256'] = observation_digest(authority)
    return result


def _gmail_diagnostic(payload):
    diagnostic = payload.get('diagnostic') if isinstance(payload, dict) else None
    if valid_receipt(diagnostic) and (diagnostic['provider'], diagnostic['capability']) == ('gmail', 'inbox_unread'):
        return diagnostic
    return None


def owner_gmail_failure_message(payload: Any) -> str | None:
    if (not isinstance(payload, dict)
            or set(payload) - {'failure_scope_sha256', 'diagnostic', 'diagnostic_binding', 'automatic_maintenance'}
                != {'schema_version', 'status', 'provider', 'reason'}
            or ('failure_scope_sha256' in payload and (not isinstance(payload['failure_scope_sha256'], str)
                or not re.fullmatch(r'[0-9a-f]{64}', payload['failure_scope_sha256'])))
            or type(payload['schema_version']) is not int or payload['schema_version'] != 1
            or payload['status'] != 'unavailable' or payload['provider'] != 'gmail'
            or not isinstance(payload['reason'], str)):
        return None
    if 'automatic_maintenance' in payload and not automatic_maintenance_matches(payload):
        return None
    if 'diagnostic' in payload or 'diagnostic_binding' in payload:
        diagnostic = _gmail_diagnostic(payload)
        if (diagnostic is None or diagnostic['disposition'] in {'verified', 'maintenance_confirmed'}
                or ('action' in diagnostic and 'diagnostic_binding' not in payload)):
            return None
    return _FAILURE_MESSAGES.get(payload['reason'])


def saved_gmail_failure_receipt(arguments, payload):
    """Shape-only validation for independent withdrawal of saved failure evidence."""
    diagnostic = _gmail_diagnostic(payload)
    if diagnostic is None or owner_gmail_failure_message(payload) is None:
        return False
    try:
        if diagnostic['unit'] != owner_gmail_unit(arguments):
            return False
        binding = payload.get('diagnostic_binding')
        if binding is None:
            return diagnostic['phase'] == 'preflight' and 'action' not in diagnostic
        if not isinstance(binding, dict):
            return False
        if diagnostic['disposition'] == 'missing_grant':
            return (set(binding) == _CONNECTION_KEYS and isinstance(binding['connection_id'], str)
                    and bool(binding['connection_id'])
                    and all(type(binding[key]) is int and binding[key] >= 1
                            for key in ('connection_revision', 'credential_generation')))
        if binding.get('operation') == GMAIL_CONTENT_OPERATION:
            return valid_gmail_receipt_scope(binding, {'operation', 'resource'}) and binding['resource'] == 'INBOX'
        return valid_gmail_receipt_scope(binding, {'resource'}) and binding['resource'] in ('INBOX', ALL_MAIL)
    except (KeyError, TypeError, ValueError):
        return False


def _probe_receipt(unit, **facts):
    return receipt(provider='gmail', capability='inbox_unread', unit=unit, **facts)


_PROBE_FAILURES = {
    'gmail_access_expired': ('renewal_required', 'renewal_required', 'granted', 'expired'),
    'gmail_reauth_required': ('reconnect_required', 'reconnect_required', 'granted', 'reconnect_required'),
    'gmail_read_denied': ('read_unavailable', 'denied', 'denied', 'current'),
    'gmail_provider_approval_denied': ('read_unavailable', 'denied', 'denied', 'current'),
    'gmail_authorization_unavailable': ('read_unavailable', 'denied', 'denied', 'unknown'),
    'gmail_credential_busy': ('read_unavailable', 'credential_busy', 'granted', 'busy'),
    'gmail_renewal_temporarily_unavailable': ('read_unavailable', 'transport_failed', 'granted', 'expired'),
    'gmail_renewal_unconfirmed': ('read_unavailable', 'unknown', 'granted', 'unknown'),
    'gmail_provider_rate_limit': ('read_unavailable', 'rate_limited', 'granted', 'current'),
    'gmail_throttled_or_unavailable': ('read_unavailable', 'transport_failed', 'granted', 'current'),
    'gmail_transport_unavailable': ('read_unavailable', 'transport_failed', 'granted', 'current'),
    'gmail_count_response_incomplete': ('read_unavailable', 'incomplete', 'granted', 'current'),
    'gmail_response_invalid': ('read_unavailable', 'incomplete', 'granted', 'current'),
    'gmail_response_budget': ('read_unavailable', 'incomplete', 'granted', 'current'),
}


def label_count_observation(accounts, actor, binding, unit, result):
    """Seal only allowlisted count facts. Account authority is host evidence."""
    attempt = dict(attempted_at=result['attempted_at'], phase=result['phase'], contact=result['contact'],
                   configured='yes')
    if result['status'] == 'complete':
        diagnostic = _probe_receipt(unit, disposition='verified', authorization='granted', credential='current',
                                    count=result['count'], **attempt)
        return {'schema_version': 1, 'status': 'complete', 'provider': 'gmail', 'label_id': 'INBOX',
                'unit': unit, 'count': result['count'], 'observed_at': result['observed_at'],
                'authority': binding, 'diagnostic': diagnostic}
    legacy, disposition, authorization, credential = _PROBE_FAILURES.get(
        result['reason'], ('read_unavailable', 'unknown', 'granted', 'unknown'))
    if result['phase'] != 'provider' and result['phase'] != 'verification' and credential == 'current':
        credential = 'unknown'
    action = None
    if disposition in {'renewal_required', 'reconnect_required'}:
        candidate = 'renew_access' if disposition == 'renewal_required' else 'reconnect'
        with accounts.integrations._connect() as conn:
            if _supported_action_locked(conn, actor, binding, candidate):
                action = candidate
    return {**_failure(legacy, authority=binding), 'diagnostic_binding': binding,
            'diagnostic': _probe_receipt(unit, disposition=disposition, authorization=authorization,
                                         credential=credential, action=action, **attempt)}


class OwnerGmailService:
    """Read-only label probe with scoped host credential maintenance."""
    def __init__(self, accounts, oauth_factory, *, transport=None, clock=None):
        self.accounts = accounts
        self.oauth_factory = oauth_factory
        self.reader = GmailUnreadService(accounts, lambda session: _NoRefreshOAuth(oauth_factory(session)),
                                         transport=transport, clock=clock)

    def binding(self, actor: str) -> dict[str, Any]:
        candidates = self.reader._candidates(AccountSession(actor), 'INBOX', None)
        accounts = {row[0].integration_id for row in candidates}
        if not accounts:
            raise PermissionError('owner_gmail_account_unavailable')
        if len(accounts) > 1:
            raise PermissionError('owner_gmail_account_ambiguous')
        record, grant, resource = sorted(candidates, key=lambda row: (row[2] == ALL_MAIL, row[1]['grant_id']))[0]
        return {'connection_id': record.integration_id, 'connection_revision': record.connection['revision'],
                'credential_generation': record.credential_generation,
                'grant_id': grant['grant_id'], 'grant_revision': grant['revision'], 'resource': resource}

    def observe(self, actor: str, *, guard, unit: str = 'messages', expected_connection_id=None) -> dict[str, Any]:
        guard()
        try:
            before = self.binding(actor)
        except PermissionError as exc:
            guard()
            if exc.args == ('owner_gmail_account_unavailable',):
                return _failure('inbox_access_required')
            if exc.args == ('owner_gmail_account_ambiguous',):
                return _preflight_observation(self.accounts, actor, unit, ambiguous=True)
            raise
        if expected_connection_id is not None and before['connection_id'] != expected_connection_id:
            return _preflight_observation(self.accounts, actor, unit, first_choice_changed=True)

        def recheck():
            guard()
            if self.binding(actor) != before:
                raise CheckStopped('blocked', 'owner_gmail_authority_changed')
        recheck()
        result = self.reader.count(AccountSession(actor), label_id='INBOX', unit=unit,
                                   guard=recheck, diagnostic_facts=True)
        recheck()
        if result['status'] == 'complete' and (result.get('connection_id') != before['connection_id']
                or result.get('label_id') != 'INBOX' or result.get('unit') != unit):
            raise ValueError('owner_gmail_unavailable')
        if 'attempted_at' not in result:
            known = _PROBE_FAILURES.get(result.get('reason'))
            if known is not None:
                return _failure(known[0], authority=before)
            return _preflight_observation(self.accounts, actor, unit, first_choice_changed=True)
        return label_count_observation(self.accounts, actor, before, unit, result)


def _probe_owner_gmail(service, search_service, actor, *, guard, unit, expected_connection_id, context):
    """Check Inbox with existing authority after a host-authorized entry point."""
    options = {} if expected_connection_id is None else {'expected_connection_id': expected_connection_id}
    result = service.observe(actor, guard=guard, unit=unit, **options)
    if result.get('reason') == 'inbox_access_required' and 'diagnostic' not in result:
        from .owner_gmail_search import OwnerGmailSearchService, count_with_inbox_content_grant
        if isinstance(search_service, OwnerGmailSearchService):
            result = count_with_inbox_content_grant(actor, unit, service=search_service, guard=guard,
                context=context, otherwise=result, expected_connection_id=expected_connection_id)
        if result.get('reason') == 'inbox_access_required' and 'diagnostic' not in result:
            guard()
            result = _preflight_observation(service.accounts, actor, unit,
                                            expected_connection_id=expected_connection_id)
    return result



def probe_owner_gmail(service, search_service, actor, *, guard, unit='messages', expected_connection_id=None,
                     context=None, renew=False):
    options = dict(guard=guard, unit=unit, expected_connection_id=expected_connection_id, context=context)
    result = _probe_owner_gmail(service, search_service, actor, **options)
    diagnostic = _gmail_diagnostic(result)
    binding = result.get('diagnostic_binding')
    if (not renew or diagnostic is None or diagnostic['phase'] != 'credential'
            or diagnostic['contact'] != 'no' or diagnostic['disposition'] not in {'renewal_required', 'credential_busy'}
            or not isinstance(binding, dict)):
        return result

    session = AccountSession(actor)
    # This is account maintenance on the owner's own connection. An Inbox
    # share alone never authorizes changes to another owner's credentials.
    record = service.accounts.integrations.get(binding['connection_id'])
    if record is None or record.connection.get('owner_user_id') != actor:
        return result
    oauth = service.oauth_factory(session)

    def renewal_guard():
        guard()
        current = (search_service.binding(actor)[0] if binding.get('operation') == GMAIL_CONTENT_OPERATION
                   else service.binding(actor))
        if (current is None or current['credential_generation'] < binding['credential_generation']
                or any(current.get(key) != binding[key] for key in
                       ('connection_id', 'connection_revision', 'grant_id', 'grant_revision'))):
            raise CheckStopped('blocked', 'owner_gmail_authority_changed')

    try:
        generation = oauth.renew_gmail_inbox(session, binding, guard=guard, before_exchange=renewal_guard)
    except OAuthError as exc:
        guard()
        code = exc.args[0] if exc.args else ''
        if code == 'oauth_reauth_required':
            return _preflight_observation(service.accounts, actor, unit)
        reason = {'oauth_provider_unavailable': 'gmail_renewal_temporarily_unavailable',
                  'oauth_operation_in_progress': 'gmail_credential_busy'}.get(code, 'gmail_renewal_unconfirmed')
        return label_count_observation(service.accounts, actor, binding, unit, dict(
            status='unknown', reason=reason, phase='credential', contact='no',
            attempted_at=diagnostic['attempted_at']))
    except PermissionError:
        guard()
        return _preflight_observation(service.accounts, actor, unit)
    if generation < binding['credential_generation']:
        raise CheckStopped('blocked', 'owner_gmail_authority_changed')
    # Preserve the exact original authorization while allowing only the
    # confirmed credential generation to change. The adapter guards each read.
    if binding.get('operation') == GMAIL_CONTENT_OPERATION:
        from .owner_gmail_search import count_with_inbox_content_grant

        updated = count_with_inbox_content_grant(actor, unit, service=search_service, guard=renewal_guard,
            context=context, otherwise=result, expected_connection_id=binding['connection_id'])
    else:
        updated = service.observe(actor, guard=renewal_guard, unit=unit,
                                  expected_connection_id=binding['connection_id'])
    observed = _gmail_diagnostic(updated)
    if generation > binding['credential_generation'] and observed is not None:
        updated['automatic_maintenance'] = _probe_receipt(
            unit, phase='credential', disposition='maintenance_confirmed', configured='yes',
            authorization='granted', credential='current', contact='no', change='credential',
            attempted_at=diagnostic['attempted_at'])
    return updated


def _authorized(actor: str, context: Any) -> bool:
    task = getattr(context, 'task', None)
    queue = getattr(context, 'messages', None)
    cancelled = getattr(context, 'cancellation_checker', None)
    return bool(actor and actor == getattr(task, 'user', None) and type(queue) is SQLiteMessageQueue
                and callable(cancelled) and cancelled() is False and getattr(task, 'status', '') != 'cancelled'
                and verify_owner_execution_claim(queue, getattr(context, 'claim_receipt', None), task))


def execute_owner_gmail(arguments: dict[str, Any], *, context: Any) -> dict[str, Any]:
    actor = str(getattr(getattr(context, 'task', None), 'user', '') or '')
    service = getattr(context, 'owner_gmail_service', None)
    unit = owner_gmail_unit(arguments)
    if (not isinstance(service, OwnerGmailService) or not _authorized(actor, context)
            or INDEPENDENT_CHECKS in arguments and not context.messages.verify_trusted_local_owner_claim(
                context.claim_receipt, context.task)):
        raise PermissionError('owner_gmail_unavailable')
    # Refuse before provider I/O if pickup cannot later fence this exact
    # account authority within the same claim-bound database transaction.
    try:
        if (not os.path.samefile(context.messages.db_path, service.accounts.integrations.db_path)
                or not os.path.samefile(context.messages.db_path, service.accounts.users.db_path)):
            raise PermissionError('owner_gmail_unavailable')
    except OSError:
        raise PermissionError('owner_gmail_unavailable') from None
    def guard():
        if not _authorized(actor, context):
            raise CheckStopped('cancelled', 'owner_gmail_claim_unavailable')
    desktop = context.messages.verify_trusted_local_owner_claim(context.claim_receipt, context.task)
    search_service = (getattr(context, 'owner_gmail_search_service', None)
                      if desktop and context.task.project_id in ('', None) else None)
    return probe_owner_gmail(service, search_service, actor, guard=guard, unit=unit, context=context, renew=desktop)


def valid_gmail_receipt_scope(authority, fields):
    return (isinstance(authority, dict)
            and set(authority) == {'connection_id', 'connection_revision', 'credential_generation',
                                   'grant_id', 'grant_revision', *fields}
            and all(type(authority[key]) is int and authority[key] >= 1
                    for key in ('connection_revision', 'credential_generation', 'grant_revision'))
            and all(isinstance(authority[key], str) and bool(authority[key])
                    for key in ('connection_id', 'grant_id')))


def saved_gmail_count_receipt(arguments, payload):
    try:
        if (not isinstance(payload, dict) or set(payload) - {'diagnostic', 'automatic_maintenance'} != {'schema_version', 'status', 'provider',
                    'label_id', 'unit', 'count', 'observed_at', 'authority'}
                or type(payload['schema_version']) is not int or payload['schema_version'] != 1
                or payload['status'] != 'complete' or payload['provider'] != 'gmail'
                or payload['label_id'] != 'INBOX' or payload['unit'] != owner_gmail_unit(arguments)
                or type(payload['count']) is not int or payload['count'] < 0
                or not isinstance(payload['observed_at'], str)):
            return False
        if 'automatic_maintenance' in payload and not automatic_maintenance_matches(payload):
            return False
        observed = datetime.fromisoformat(payload['observed_at'])
        if observed.tzinfo is None or observed > datetime.now(timezone.utc):
            return False
        if 'diagnostic' in payload:
            diagnostic = _gmail_diagnostic(payload)
            if (diagnostic is None or diagnostic['disposition'] != 'verified'
                    or diagnostic['unit'] != payload['unit'] or diagnostic['count'] != payload['count']
                    or datetime.fromisoformat(diagnostic['attempted_at']) > observed):
                return False
        authority = payload['authority']
        if valid_gmail_receipt_scope(authority, {'resource', 'operation'}):
            return authority['resource'] == 'INBOX' and authority['operation'] == GMAIL_CONTENT_OPERATION
        return (valid_gmail_receipt_scope(authority, {'resource'})
                and authority['resource'] in ('INBOX', ALL_MAIL))
    except (TypeError, ValueError):
        return False


def render_gmail_count_fact(payload):
    unit = 'thread' if payload['unit'] == 'threads' else 'message'
    if payload['count'] != 1:
        unit += 's'
    return f"Gmail INBOX unread {unit}: {payload['count']} (as of {payload['observed_at']})."


def render_gmail_count(payload):
    return render_gmail_count_fact(payload) + ' This response covers the inbox count only.'


def valid_gmail_count_history(conn, actor, arguments, payload, *, presented_at):
    if not saved_gmail_count_receipt(arguments, payload) or datetime.fromisoformat(payload['observed_at']) > presented_at:
        return False
    authority = payload['authority']
    if authority.get('operation') == GMAIL_CONTENT_OPERATION:
        from .owner_gmail_search import _binding

        current, _ = _binding(conn, actor)
        return current is not None and authority == {**current, 'resource': 'INBOX', 'operation': GMAIL_CONTENT_OPERATION}
    return gmail_authority_locked(conn, actor) == authority


def valid_owner_gmail(actor: str, arguments: dict[str, Any], payload: dict[str, Any], *, context: Any) -> bool:
    """Recheck authority and freshness without recontacting Gmail or refreshing credentials."""
    try:
        service = getattr(context, 'owner_gmail_service', None)
        if not isinstance(service, OwnerGmailService) or not _authorized(actor, context):
            return False
        if 'diagnostic' in payload:
            diagnostic = _gmail_diagnostic(payload)
            if diagnostic is None or diagnostic['unit'] != owner_gmail_unit(arguments):
                return False
            with service.accounts.integrations._connect() as conn:
                if not valid_gmail_diagnostic_locked(conn, actor, payload):
                    return False
        if owner_gmail_failure_message(payload) is not None:
            owner_gmail_unit(arguments)
            return _authorized(actor, context)
        if not saved_gmail_count_receipt(arguments, payload):
            return False
        observed = datetime.fromisoformat(payload['observed_at'])
        if datetime.now(timezone.utc) - observed > timedelta(minutes=5):
            return False
        authority = payload['authority']
        if isinstance(authority, dict) and authority.get('operation') == GMAIL_CONTENT_OPERATION:
            from .owner_gmail_search import valid_content_grant_count
            return valid_content_grant_count(actor, authority, context=context)
        return service.binding(actor) == authority and _authorized(actor, context)
    except Exception:
        return False


def valid_owner_gmail_locked(conn: Any, actor: str, payload: dict[str, Any], *, context: Any,
                            desktop_pickup: bool = False) -> bool:
    """Fence the DB-backed grant and connection in the owner pickup transaction.

    Credential-vault state is external to SQLite and is checked immediately
    before this transaction by valid_owner_gmail, not locked by this method.
    """
    try:
        service = context.owner_gmail_service
        queue = context.messages
        if (not isinstance(service, OwnerGmailService) or type(queue) is not SQLiteMessageQueue
                or not os.path.samefile(queue.db_path, service.accounts.integrations.db_path)
                or not os.path.samefile(queue.db_path, service.accounts.users.db_path)):
            return False
        actor_row = conn.execute('SELECT is_active FROM v2_users WHERE user_id=?', (actor,)).fetchone()
        if actor_row is None or actor_row['is_active'] != 1:
            return False
        if 'diagnostic' in payload and not valid_gmail_diagnostic_locked(conn, actor, payload):
            return False
        if owner_gmail_failure_message(payload) is not None:
            return True
        if (not isinstance(payload, dict) or payload.get('status') != 'complete'
                or payload.get('provider') != 'gmail' or payload.get('label_id') != 'INBOX'
                or payload.get('unit') not in ('messages', 'threads') or type(payload.get('count')) is not int
                or payload['count'] < 0 or not isinstance(payload.get('authority'), dict)):
            return False
        authority = payload['authority']
        observed = datetime.fromisoformat(payload['observed_at'])
        now = datetime.now(timezone.utc)
        if observed.tzinfo is None or not timedelta(0) <= now - observed <= timedelta(minutes=5):
            return False
        if authority.get('operation') == GMAIL_CONTENT_OPERATION:
            from .owner_gmail_search import valid_content_grant_count_locked
            return desktop_pickup and valid_content_grant_count_locked(conn, actor, authority, context=context)
        if (set(authority) != {'connection_id', 'connection_revision', 'credential_generation',
                               'grant_id', 'grant_revision', 'resource'}
                or any(type(authority.get(key)) is not int or authority[key] < 1
                       for key in ('connection_revision', 'credential_generation', 'grant_revision'))
                or any(not isinstance(authority.get(key), str) or not authority[key]
                       for key in ('connection_id', 'grant_id', 'resource'))):
            return False
        return gmail_authority_locked(conn, actor, now=now) == authority
    except Exception:
        return False


def _direct_grants_locked(conn, actor, *, now=None, state=('connected', 'healthy')):
    """Read live Inbox-count grants from the current database view."""
    try:
        now = now or datetime.now(timezone.utc)
        eligible = []
        rows = conn.execute('''SELECT g.grant_id,g.connection_id,g.revision,g.definition,
            i.provider_key,i.enabled,i.connection_json,i.credential_ref,i.credential_generation,
            i.revocation_pending,i.credential_deletion_pending
            FROM v2_account_grants g JOIN v2_integrations i ON i.integration_id=g.connection_id''').fetchall()
        for row in rows:
            try:
                grant, connection = json.loads(row['definition']), json.loads(row['connection_json'])
                if (grant.get('beneficiary_user_id') != actor or grant.get('project_id') is not None
                        or grant.get('revoked_at') or grant.get('schema_version') != 1
                        or grant.get('grant_id') != row['grant_id'] or grant.get('connection_id') != row['connection_id']
                        or type(grant.get('revision')) is not int or grant['revision'] != row['revision']
                        or not isinstance(grant.get('operations'), list) or not isinstance(grant.get('resources'), list)
                        or 'mail_read' not in grant.get('operations', [])
                        or row['provider_key'] != 'google' or row['enabled'] != 1
                        or not row['credential_ref'] or row['credential_generation'] < 1
                        or row['revocation_pending'] or row['credential_deletion_pending']
                        or connection.get('schema_version') != 1
                        or (connection.get('status'), connection.get('health_code')) != state
                        or type(connection.get('revision')) is not int or connection['revision'] < 1
                        or not isinstance(connection.get('capabilities'), list)
                        or not isinstance(connection.get('granted_scopes'), list)
                        or 'mail_read' not in connection.get('capabilities', [])
                        or SCOPE not in connection.get('granted_scopes', [])
                        or connection.get('owner_user_id') != grant.get('grantor_user_id')):
                    continue
                expires = datetime.fromisoformat(grant['expires_at'].replace('Z', '+00:00'))
                if expires.tzinfo is None or expires <= now:
                    continue
                owner = conn.execute('SELECT is_active FROM v2_users WHERE user_id=?',
                                     (connection['owner_user_id'],)).fetchone()
                if owner is None or owner['is_active'] != 1:
                    continue
                resources = grant.get('resources', [])
                resource = 'INBOX' if 'INBOX' in resources else ALL_MAIL if ALL_MAIL in resources else None
                if resource is None:
                    continue
                eligible.append({'connection_id': row['connection_id'], 'connection_revision': connection['revision'],
                                 'credential_generation': row['credential_generation'],
                                 'grant_id': row['grant_id'], 'grant_revision': grant['revision'], 'resource': resource})
            except Exception:
                return None
        return eligible
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def gmail_authority_locked(conn, actor, *, now=None):
    """Resolve the current Inbox count grant using the existing SQLite snapshot."""
    eligible = _direct_grants_locked(conn, actor, now=now)
    if not eligible or len({item['connection_id'] for item in eligible}) != 1:
        return None
    return min(eligible, key=lambda item: (item['resource'] == ALL_MAIL, item['grant_id']))


_CONNECTION_KEYS = {'connection_id', 'connection_revision', 'credential_generation'}
_HEALTHY = ('connected', 'healthy')
_RECONNECTING = ('reauth_required', 'consent_required')


def _owned_gmail_locked(conn, actor):
    """Exact Settings targets. Do not expose account identities from diagnostics."""
    targets = {}
    for row in conn.execute("""SELECT i.integration_id, i.connection_json, i.credential_generation, i.credential_ref
        FROM v2_integrations i JOIN v2_users u ON u.user_id=? AND u.is_active=1
        WHERE i.provider_key='google' AND i.enabled=1 AND i.revocation_pending=0
        AND i.credential_deletion_pending=0""", (actor,)):
        connection = json.loads(row['connection_json'])
        if (isinstance(connection, dict) and connection.get('owner_user_id') == actor
                and connection.get('schema_version') == 1
                and isinstance(connection.get('capabilities'), list) and 'mail_read' in connection['capabilities']
                and isinstance(connection.get('granted_scopes'), list) and SCOPE in connection['granted_scopes']
                and row['credential_ref']
                and type(connection.get('revision')) is int and connection['revision'] >= 1
                and row['credential_generation'] >= 1):
            targets[row['integration_id']] = (connection, {
                'connection_id': row['integration_id'], 'connection_revision': connection['revision'],
                'credential_generation': row['credential_generation'],
            })
    return targets


def _content_grants_locked(conn, actor, state):
    from .owner_gmail_search import _granted_bindings

    return [{**binding, 'resource': resource, 'operation': GMAIL_CONTENT_OPERATION}
            for resource, _, binding in _granted_bindings(conn, actor, connection_state=state)
            if resource == 'INBOX']


def _preflight_state(conn, actor, *, now=None):
    targets = _owned_gmail_locked(conn, actor)
    configured = 'yes' if targets else 'no'
    direct = _direct_grants_locked(conn, actor, now=now)
    if direct is None:
        return configured, 'unknown', None
    healthy_grants = direct + _content_grants_locked(conn, actor, _HEALTHY)
    if len({binding['connection_id'] for binding in direct}) > 1 or (
            not direct and len({binding['connection_id'] for binding in healthy_grants}) > 1):
        return configured, 'ambiguous', None
    if healthy_grants:
        return 'yes', 'unknown', None
    reconnecting = _direct_grants_locked(conn, actor, now=now, state=_RECONNECTING)
    if reconnecting is None:
        return configured, 'unknown', None
    reconnecting += _content_grants_locked(conn, actor, _RECONNECTING)
    if len({binding['connection_id'] for binding in reconnecting}) > 1:
        return configured, 'ambiguous', None
    if reconnecting:
        exact = min(reconnecting, key=lambda binding: (binding['resource'] == ALL_MAIL, binding['grant_id']))
        return 'yes', 'reconnect_required', exact
    if targets and all((connection['status'], connection['health_code']) == _HEALTHY
                       for connection, _ in targets.values()):
        return configured, 'missing_grant', next(iter(targets.values()))[1] if len(targets) == 1 else None
    return configured, 'unknown', None


def _supported_action_locked(conn, actor, binding, action):
    admin = conn.execute("""SELECT 1 FROM v2_users u JOIN v2_user_settings s
        ON s.key='admin_user_id' AND s.value=u.user_id
        WHERE u.user_id=? AND u.is_active=1 AND u.role IN ('owner', 'admin')""", (actor,)).fetchone()
    target = _owned_gmail_locked(conn, actor).get(binding['connection_id'])
    if admin is None or target is None:
        return False
    connection, current = target
    if current != {key: binding.get(key) for key in _CONNECTION_KEYS}:
        return False
    if action == 'grant_access':
        _, disposition, missing_target = _preflight_state(conn, actor)
        return disposition == 'missing_grant' and missing_target == binding
    if action == 'reconnect':
        return connection['capabilities'] == ['mail_read']
    if action != 'renew_access' or (connection['status'], connection['health_code']) != _HEALTHY:
        return False
    if binding.get('operation') == GMAIL_CONTENT_OPERATION:
        return binding in _content_grants_locked(conn, actor, _HEALTHY)
    if connection['capabilities'] != ['mail_read'] or binding.get('resource') != 'INBOX':
        return False
    row = conn.execute('SELECT definition FROM v2_account_grants WHERE grant_id=? AND revision=?',
                       (binding['grant_id'], binding['grant_revision'])).fetchone()
    return row is not None and json.loads(row['definition']).get('recipient_user_ids') == [actor]


def _preflight_observation(accounts, actor, unit, *, ambiguous=False, first_choice_changed=False,
                           expected_connection_id=None):
    with accounts.integrations._connect() as conn:
        configured, disposition, binding = _preflight_state(conn, actor)
        if ambiguous:
            disposition, binding = 'ambiguous', None
        elif first_choice_changed or (expected_connection_id is not None
                and (binding is None or binding['connection_id'] != expected_connection_id)):
            disposition, binding = 'unknown', None
        action = ({'missing_grant': 'grant_access', 'reconnect_required': 'reconnect'}.get(disposition)
                  if expected_connection_id is None else None)
        if action is not None and (binding is None or not _supported_action_locked(conn, actor, binding, action)):
            action = None
    authorization = {'missing_grant': 'missing', 'reconnect_required': 'granted'}.get(disposition, 'unknown')
    credential = 'reconnect_required' if disposition == 'reconnect_required' else 'unknown'
    result = _failure({'ambiguous': 'account_ambiguous', 'reconnect_required': 'reconnect_required',
                       'missing_grant': 'inbox_access_required'}.get(disposition, 'read_unavailable'))
    result['diagnostic'] = _probe_receipt(unit, phase='preflight', disposition=disposition, contact='no',
        configured=configured, authorization=authorization, credential=credential, action=action)
    if binding is not None:
        result['diagnostic_binding'] = binding
    return result


def valid_gmail_diagnostic_locked(conn, actor, payload, *, now=None, allow_historical=False):
    """Revalidate a checkpoint-sealed receipt before projection or delivery."""
    try:
        now = now or datetime.now(timezone.utc)
        diagnostic = _gmail_diagnostic(payload)
        active = conn.execute('SELECT 1 FROM v2_users WHERE user_id=? AND is_active=1', (actor,)).fetchone()
        if active is None or diagnostic is None:
            return False
        if allow_historical:
            if datetime.fromisoformat(diagnostic['attempted_at']) > now:
                return False
        elif not is_fresh(diagnostic, now=now):
            return False
        if diagnostic['disposition'] == 'verified':
            return valid_gmail_count_history(conn, actor, {'unit': diagnostic['unit']}, payload,
                                            presented_at=now)
        if not saved_gmail_failure_receipt({'unit': diagnostic['unit']}, payload):
            return False
        action = diagnostic.get('action')
        binding = payload.get('diagnostic_binding')
        if binding is not None and not isinstance(binding, dict):
            return False
        if diagnostic['phase'] == 'preflight':
            configured, disposition, expected = _preflight_state(conn, actor, now=now)
            if diagnostic['disposition'] == 'unknown':
                return binding is None and action is None
            if diagnostic['disposition'] != disposition or configured != diagnostic['configured'] or binding != expected:
                return False
        elif binding is None:
            return False
        elif binding.get('operation') == GMAIL_CONTENT_OPERATION:
            if binding not in _content_grants_locked(conn, actor, _HEALTHY):
                return False
        elif binding != gmail_authority_locked(conn, actor, now=now):
            return False
        return (allow_historical or action is None
                or (binding is not None and _supported_action_locked(conn, actor, binding, action)))
    except (KeyError, TypeError, ValueError, sqlite3.Error):
        return False


def valid_gmail_failure_history(conn, actor, payload, *, now=None):
    return (owner_gmail_failure_message(payload) is not None
            and valid_gmail_diagnostic_locked(conn, actor, payload, now=now))


def build_owner_gmail_tool_definition() -> ToolDefinition:
    descriptor = ToolDescriptor(OWNER_GMAIL_TOOL_ID, 'owner_gmail_unread', ToolKind.NATIVE,
        'Read the current unread message or thread count in the owner’s Gmail INBOX when exactly one authorized account exists. '
        'For an authorized Desktop check the host can renew the saved credential for the same grant. '
        'No message contents, new grants, account selection, or mailbox mutation. '
        'Report the observed time and which capability was verified.',
        _SCHEMA, ('mail_read',), ('native', 'gmail'), read_only=True)
    return ToolDefinition(descriptor, execute_owner_gmail, _SCHEMA, accepts_context=True)
