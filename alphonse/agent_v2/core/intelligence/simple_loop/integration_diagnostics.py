"""Versioned, content-free evidence for authorized integration checks."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import re
from uuid import uuid4

# Keep the existing Inbox verification window. Adapters can identify other
# bounded capabilities through an explicit registration here.
FRESHNESS = timedelta(minutes=5)
CAPABILITIES = {
    ('gmail', 'inbox_unread'): {'messages', 'threads'},
}
_ACTION_BY_DISPOSITION = {
    'missing_grant': 'grant_access',
    'renewal_required': 'renew_access',
    'reconnect_required': 'reconnect',
}
_PHASES = {'preflight', 'credential', 'provider', 'verification', 'settings'}
_DISPOSITIONS = {
    'verified', 'missing_grant', 'denied', 'renewal_required', 'reconnect_required',
    'ambiguous', 'credential_busy', 'rate_limited', 'transport_failed',
    'incomplete', 'unknown', 'maintenance_confirmed',
}
_FIELDS = {
    'version', 'receipt_id', 'provider', 'capability', 'unit', 'phase',
    'disposition', 'contact', 'configured', 'authorization', 'credential',
    'attempted_at', 'expires_at',
}
_TRI_STATE = {'yes', 'no', 'unknown'}


def _timestamp(value):
    if type(value) is not str:
        raise ValueError('integration_diagnostic_time_invalid')
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError('integration_diagnostic_time_invalid')
    return parsed


def valid_receipt(value) -> bool:
    if type(value) is not dict or not _FIELDS <= value.keys() <= _FIELDS | {'count', 'action', 'change'}:
        return False
    try:
        if (type(value['version']) is not int or value['version'] != 1
                or not re.fullmatch(r'[0-9a-f]{32}', value['receipt_id'])
                or value['unit'] not in CAPABILITIES.get((value['provider'], value['capability']), ())
                or value['phase'] not in _PHASES or value['disposition'] not in _DISPOSITIONS
                or value['contact'] not in _TRI_STATE or value['configured'] not in _TRI_STATE
                or value['authorization'] not in {'granted', 'missing', 'denied', 'unknown'}
                or value['credential'] not in {'current', 'expired', 'reconnect_required', 'busy', 'unknown'}
                or _timestamp(value['expires_at']) - _timestamp(value['attempted_at']) != FRESHNESS):
            return False
        disposition = value['disposition']
        if 'action' in value and (value['action'] != _ACTION_BY_DISPOSITION.get(disposition)
                                  or value['action'] is None or value['configured'] != 'yes'):
            return False
        if disposition == 'verified':
            return (value['phase'] == 'verification' and value['contact'] == 'yes'
                    and value['authorization'] == 'granted' and type(value.get('count')) is int
                    and value['count'] >= 0 and 'change' not in value)
        if disposition == 'maintenance_confirmed':
            return ('count' not in value and (
                value['phase'] == 'settings' and value.get('change') in {'credential', 'grant', 'unknown'}
                or value['phase'] == 'credential' and value.get('change') == 'credential'
                and value['credential'] == 'current' and value['authorization'] == 'granted'
                and value['configured'] == 'yes' and value['contact'] == 'no'))
        return value['phase'] != 'settings' and 'count' not in value and 'change' not in value
    except (TypeError, ValueError, OverflowError):
        return False


def receipt(*, provider, capability, unit, phase, disposition, contact='unknown',
            configured='unknown', authorization='unknown', credential='unknown',
            attempted_at=None, count=None, action=None, change=None):
    """Build a receipt from typed adapter facts. Protected authority is separate."""
    attempted = datetime.now(timezone.utc) if attempted_at is None else _timestamp(attempted_at)
    result = dict(version=1, receipt_id=uuid4().hex, provider=provider, capability=capability,
                  unit=unit, phase=phase, disposition=disposition, contact=contact,
                  configured=configured, authorization=authorization, credential=credential,
                  attempted_at=attempted.isoformat(), expires_at=(attempted + FRESHNESS).isoformat())
    result.update({key: value for key, value in dict(count=count, action=action, change=change).items()
                   if value is not None})
    if not valid_receipt(result):
        raise ValueError('integration_diagnostic_invalid')
    return result


def is_fresh(value, *, now):
    return valid_receipt(value) and _timestamp(value['attempted_at']) <= now <= _timestamp(value['expires_at'])


def model_projection(payload):
    """Project an authenticated execution result through a strict allowlist.

    This is a shape boundary. The caller must first validate provenance and
    current access wherever this is used for a history or delivery projection.
    """
    value = payload.get('diagnostic') if type(payload) is dict else None
    if not valid_receipt(value):
        return None
    result = {key: field for key, field in value.items() if key != 'action'}
    if automatic_maintenance_matches(payload):
        result['maintenance'] = payload['automatic_maintenance'].copy()
    return result


def automatic_maintenance_matches(payload):
    probe = payload.get('diagnostic')
    maintenance = payload.get('automatic_maintenance')
    return (valid_receipt(maintenance) and valid_receipt(probe)
            and maintenance['phase'] == 'credential'
            and maintenance['disposition'] == 'maintenance_confirmed'
            and all(maintenance[key] == probe[key] for key in ('provider', 'capability', 'unit'))
            and maintenance['receipt_id'] != probe['receipt_id']
            and _timestamp(maintenance['attempted_at']) <= _timestamp(probe['attempted_at']))
