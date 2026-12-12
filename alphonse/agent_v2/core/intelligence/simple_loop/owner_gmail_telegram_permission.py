"""Standing Gmail delivery consent, bound to an existing private Telegram chat."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import sqlite3

from alphonse.agent_v2.accounts import GMAIL_CONTENT_OPERATION, account_grant_is_live, exact_gmail_label_id
from .owner_telegram_ingress import _allowed, _digest


def _target_locked(conn, actor, integration_id, provider_user_id, chat_id):
    if (not isinstance(provider_user_id, str) or not provider_user_id.isascii()
            or not provider_user_id.isdecimal() or len(provider_user_id) > 19 or provider_user_id.startswith('0')
            or int(provider_user_id) >= 2**63):
        return None
    address = _allowed(conn, integration_id, provider_user_id, chat_id)
    if address is None or address['user_id'] != actor:
        return None
    return _digest(['gmail_telegram_delivery', actor, integration_id, provider_user_id, chat_id,
                    address['address_id'], address['address_updated_at'],
                    address['integration_updated_at'], address['credential_generation']])


def telegram_gmail_delivery_target_locked(conn, actor):
    """Offer one exact linked private destination to the authenticated Desktop owner."""
    try:
        rows = conn.execute('''SELECT integration_id, provider_user_id, channel_target
            FROM v2_user_addresses WHERE user_id=? AND provider_key='telegram' AND is_active=1''', (actor,))
        targets = [target for row in rows if (target := _target_locked(
            conn, actor, row['integration_id'], row['provider_user_id'], row['channel_target'])) is not None]
        return targets[0] if len(targets) == 1 else None
    except (KeyError, IndexError, TypeError, ValueError, sqlite3.Error):
        return None


def personal_gmail_content_grant(grant, actor):
    resources = grant.get('resources')
    return (grant.get('schema_version') == 1 and grant.get('grantor_user_id') == actor
            and grant.get('beneficiary_user_id') == actor and grant.get('recipient_user_ids') == [actor]
            and grant.get('project_id') is None and grant.get('operations') == [GMAIL_CONTENT_OPERATION]
            and isinstance(resources, list) and len(resources) == 1 and exact_gmail_label_id(resources[0]))


def telegram_gmail_delivery_allowed_locked(conn, origin, grant_id, grant_revision):
    """Recheck the independent delivery permission for an already verified origin."""
    try:
        actor = origin['owner_id']
        target = _target_locked(conn, actor, origin['integration_id'], origin['provider_user_id'], origin['chat_id'])
        if target is None:
            return False
        row = conn.execute('''SELECT g.definition, d.target, d.authorized_at, q.timestamp
            FROM v2_account_grants g JOIN v2_gmail_telegram_delivery d ON d.grant_id=g.grant_id
            JOIN v2_inbound_messages q ON q.message_id=? AND q.user_id=?
            WHERE g.grant_id=? AND g.revision=? AND d.grant_revision=g.revision''',
            (origin['message_id'], actor, grant_id, grant_revision)).fetchone()
        if row is None or row['target'] != target:
            return False
        grant = json.loads(row['definition'])
        authorized_at = datetime.fromisoformat(row['authorized_at'])
        queued_at = datetime.fromisoformat(row['timestamp'])
        return (personal_gmail_content_grant(grant, actor) and grant.get('grant_id') == grant_id
                and grant.get('revision') == grant_revision and authorized_at <= queued_at
                and account_grant_is_live(grant, datetime.now(timezone.utc)))
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, sqlite3.Error):
        return False
