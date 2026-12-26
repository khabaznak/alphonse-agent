"""Local image history. The originating private event owns its bytes.

Only authenticated image ingresses retain a copy. History requests receive
descriptors only. A separate current-access check precedes each byte read.
Never recover a missing image by fetching a remote URL or opening its name.
Deletion purges the live history copy, not backups, SQLite storage remnants,
provider copies or the separate in-flight queue used to process a request.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from uuid import uuid4

from .database import connect_database
from .integrations.credentials import CredentialError, CredentialVault, configured_backend
from .owner_media import MAX_FILES, MAX_MEDIA_BYTES

_IMAGES = {'image/jpeg', 'image/png', 'image/webp', 'image/gif'}


def _ensure_telegram_cleanup(conn):
    """Remove local copies atomically on actual loss of the private binding.

    Do not use freshness timestamps here. A display-name edit can change those
    without changing access to existing images.
    """
    # A retained generation prevents replaying an old opt-in after revocation.
    # Keep only the most recent revision for each mapping and pending cleanup.
    conn.execute("""CREATE TABLE IF NOT EXISTS v2_retired_image_keys (
        revision INTEGER PRIMARY KEY, address_id TEXT NOT NULL,
        grant_id TEXT NOT NULL, key_ref TEXT) STRICT""")
    conn.execute("""CREATE TRIGGER IF NOT EXISTS image_grant_retirement
        AFTER DELETE ON v2_telegram_image_grants BEGIN
            DELETE FROM v2_retired_image_keys WHERE address_id=OLD.address_id AND key_ref IS NULL;
            INSERT INTO v2_retired_image_keys(address_id,grant_id,key_ref)
            VALUES(OLD.address_id,OLD.grant_id,OLD.key_ref);
        END""")
    conn.execute("""CREATE TRIGGER IF NOT EXISTS image_grants_owner_deactivated
        AFTER UPDATE ON v2_users WHEN NEW.is_active=0 OR NEW.role NOT IN ('admin','owner')
        BEGIN DELETE FROM v2_telegram_image_grants WHERE owner_id=OLD.user_id; END""")
    conn.execute("""CREATE TRIGGER IF NOT EXISTS image_grants_owner_deleted
        AFTER DELETE ON v2_users
        BEGIN DELETE FROM v2_telegram_image_grants WHERE owner_id=OLD.user_id; END""")
    conn.execute("""CREATE TRIGGER IF NOT EXISTS image_grants_owner_changed
        AFTER UPDATE ON v2_user_settings WHEN OLD.key='admin_user_id' AND OLD.value!=NEW.value
        BEGIN DELETE FROM v2_telegram_image_grants WHERE owner_id=OLD.value; END""")
    for table, column, fields in (
        ('v2_user_addresses', 'address_id', (
            'address_id', 'user_id', 'integration_id', 'provider_key', 'provider_user_id',
            'channel_target', 'is_active')),
        ('v2_integrations', 'integration_id', (
            'integration_id', 'provider_key', 'credential_generation', 'enabled',
            'credential_deletion_pending', 'revocation_pending')),
    ):
        changed = ' OR '.join(f'NEW.{field} IS NOT OLD.{field}' for field in fields)
        for operation, predicate in (('DELETE', '1'), ('UPDATE', changed)):
            conn.execute(f"""CREATE TRIGGER IF NOT EXISTS image_grants_{table}_{operation}
                AFTER {operation} ON {table}
                WHEN OLD.provider_key='telegram' AND ({predicate})
                BEGIN
                    DELETE FROM v2_telegram_image_grants WHERE {column}=OLD.{column};
                END""")
    conn.execute("""CREATE TRIGGER IF NOT EXISTS image_grants_telegram_allowed_chats
        AFTER UPDATE OF config_json ON v2_integrations
        WHEN OLD.provider_key='telegram' AND NEW.config_json IS NOT OLD.config_json
        BEGIN
            DELETE FROM v2_telegram_image_grants WHERE integration_id=OLD.integration_id
                AND CASE
                    WHEN NOT json_valid(NEW.config_json) THEN 1
                    WHEN json_type(NEW.config_json)!='object' THEN 1
                    WHEN json_type(NEW.config_json, '$.allowed_chat_ids') IS NULL THEN 0
                    WHEN json_type(NEW.config_json, '$.allowed_chat_ids')!='array' THEN 1
                    WHEN json_array_length(NEW.config_json, '$.allowed_chat_ids')=0 THEN 0
                    ELSE NOT EXISTS (SELECT 1 FROM json_each(NEW.config_json, '$.allowed_chat_ids')
                        WHERE trim(CAST(value AS TEXT))=chat_id)
                END;
        END""")


def _exists(conn, table):
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()


def purge_unconsented_images(conn):
    """Discard pre-consent Telegram copies. No old image is grandfathered in."""
    if not _exists(conn, 'v2_owner_history_images'):
        return
    if not _exists(conn, 'v2_telegram_image_grants') or not any(
            r[1] == 'grant_id' for r in conn.execute('PRAGMA table_info(v2_owner_history_images)')):
        conn.execute("DELETE FROM v2_owner_history_images WHERE source='telegram'")
    else:
        conn.execute("""DELETE FROM v2_owner_history_images WHERE source='telegram'
            AND NOT EXISTS (SELECT 1 FROM v2_telegram_image_grants g
                WHERE g.grant_id=v2_owner_history_images.grant_id)""")


def _ensure_schema(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS v2_telegram_image_grants (
        grant_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, address_id TEXT NOT NULL UNIQUE,
        integration_id TEXT NOT NULL, chat_id TEXT NOT NULL, credential_generation INTEGER NOT NULL,
        enabled_at INTEGER NOT NULL, key_ref TEXT NOT NULL) STRICT""")
    conn.execute("""CREATE TABLE IF NOT EXISTS v2_owner_history_images (
        event_id TEXT NOT NULL REFERENCES v2_conversation_events(event_id) ON DELETE CASCADE,
        owner_id TEXT NOT NULL, source TEXT NOT NULL, message_id TEXT NOT NULL,
        position INTEGER NOT NULL, name TEXT NOT NULL, mime_type TEXT NOT NULL,
        sha256 TEXT NOT NULL, content BLOB NOT NULL,
        grant_id TEXT REFERENCES v2_telegram_image_grants(grant_id) ON DELETE CASCADE,
        PRIMARY KEY(event_id,position), CHECK((source='telegram')=(grant_id IS NOT NULL))) STRICT""")
    if not any(r[1] == 'grant_id' for r in conn.execute('PRAGMA table_info(v2_owner_history_images)')):
        purge_unconsented_images(conn)
        conn.execute("""ALTER TABLE v2_owner_history_images ADD COLUMN grant_id TEXT
            REFERENCES v2_telegram_image_grants(grant_id) ON DELETE CASCADE""")


def _binding(conn, owner):
    from .core.intelligence.simple_loop.owner_telegram_ingress import _allowed
    result = {}
    if not _exists(conn, 'v2_integrations'):
        return result
    last = {}
    if _exists(conn, 'v2_retired_image_keys'):
        last = dict(conn.execute("""SELECT address_id,grant_id FROM v2_retired_image_keys ORDER BY revision"""))
    for integration, chat in conn.execute("""SELECT integration_id,channel_target FROM v2_user_addresses
            WHERE user_id=? AND provider_key='telegram' AND is_active=1 AND channel_target=provider_user_id
            ORDER BY integration_id,channel_target""", (owner,)):
        binding = _allowed(conn, integration, chat, chat)
        if binding is None or binding['user_id'] != owner:
            continue
        grant = _grant(conn, owner, binding, integration, chat)
        # A stale settings page cannot authorize a replacement address or grant.
        version = [owner, integration, chat, binding['address_id'], binding['credential_generation'],
                   binding['address_updated_at'], binding['integration_updated_at'],
                   grant['grant_id'] if grant else last.get(binding['address_id'])]
        token = hashlib.sha256(json.dumps(version).encode()).hexdigest()
        result[token] = (binding, integration, chat, grant)
    return result


def _grant(conn, owner, binding, integration, chat):
    if not _exists(conn, 'v2_telegram_image_grants'):
        return None
    return conn.execute("""SELECT * FROM v2_telegram_image_grants WHERE owner_id=? AND address_id=?
        AND credential_generation=? AND integration_id=? AND chat_id=?""",
        (owner, binding['address_id'], binding['credential_generation'], integration, chat)).fetchone()


def _cipher(grant):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    creds = CredentialVault().get(grant['key_ref'], 'telegram-image:' + grant['grant_id'], 1)
    return AESGCM(base64.b64decode(creds['image_key'], validate=True))


def _retire_keys(db_path):
    """Try after revocation commits, including on the next visit after an unlink."""
    with connect_database(db_path) as conn:
        if not _exists(conn, 'v2_retired_image_keys'):
            return
        for row in conn.execute('SELECT * FROM v2_retired_image_keys WHERE key_ref IS NOT NULL').fetchall():
            try:
                # Never delete an unrelated vault item via a substituted reference.
                _cipher(row)
                CredentialVault().delete(row['key_ref'])
            except Exception:
                continue
            conn.execute("""UPDATE v2_retired_image_keys SET key_ref=NULL
                WHERE grant_id=? AND key_ref=?""", (row['grant_id'], row['key_ref']))


def image_permissions(db_path, owner, *, address_id=None, enabled=None):
    """Change only the current local owner's selected private chat. Default off."""
    from .core.intelligence.simple_loop.owner_recovery_triage import active_owner_id
    if (address_id is not None or enabled is not None) and (
            not isinstance(address_id, str) or type(enabled) is not bool):
        raise ValueError('owner_image_permission_invalid')
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        configured_backend()
        available = True
    except (ImportError, OSError, CredentialError):
        available = False
    with connect_database(db_path) as conn:
        conn.execute('BEGIN IMMEDIATE')
        if not owner or owner != active_owner_id(conn):
            raise PermissionError('owner_image_unavailable')
        purge_unconsented_images(conn)
        destinations = _binding(conn, owner)
        if address_id is not None:
            if address_id not in destinations:
                raise PermissionError('owner_image_permission_changed')
            binding, integration, chat, grant = destinations[address_id]
            if enabled and grant is None:
                if not available:
                    raise PermissionError('owner_image_key_unavailable')
                _ensure_schema(conn)
                _ensure_telegram_cleanup(conn)
                grant_id = uuid4().hex
                key_ref = CredentialVault().put('telegram-image:' + grant_id, 1, {
                    'image_key': base64.b64encode(AESGCM.generate_key(bit_length=256)).decode('ascii')})
                conn.execute("""INSERT INTO v2_telegram_image_grants VALUES (?,?,?,?,?,?,?,?)""",
                             (grant_id, owner, binding['address_id'], integration, chat,
                              binding['credential_generation'], int(time.time()), key_ref))
            elif not enabled and grant is not None:
                # FK cascade purges retained ciphertext without needing access to a key.
                conn.execute('DELETE FROM v2_telegram_image_grants WHERE grant_id=?', (grant['grant_id'],))
            destinations = _binding(conn, owner)
        chats = [dict(address_id=token, label=f'{integration} · private chat ending {chat[-4:]}',
                      enabled=grant is not None)
                 for token, (_, integration, chat, grant) in destinations.items()]
    if available:
        _retire_keys(db_path)
    return {'chats': chats, 'available': available}


def _aad(grant, event_id, message_id, position, mime, name):
    return json.dumps([grant['grant_id'], grant['owner_id'], grant['address_id'], grant['integration_id'],
                       grant['chat_id'], grant['credential_generation'], event_id, message_id, position,
                       mime, name], separators=(',', ':')).encode()


def retain_images(conn, event, manifest, *, telegram=None):
    """Image retention is optional and never grants permission to process a message."""
    images = [(i, item) for i, item in enumerate(manifest) if item['mime_type'] in _IMAGES]
    if not images:
        return
    grant = None
    if event.source == 'telegram':
        if telegram is None:
            return
        binding, integration, chat, sent_at = telegram
        grant = _grant(conn, event.owner_user_id, binding, integration, chat)
        # A backlog item sent before consent cannot be saved on a later poll.
        if grant is None or type(sent_at) is not int or sent_at <= grant['enabled_at']:
            return
    elif event.source == 'desktop':
        _ensure_schema(conn)
    else:
        return
    message_id = event.source_message_id.removeprefix('inbound:')
    for position, item in images:
        content = conn.execute("SELECT content FROM v2_owner_media WHERE message_id=? AND position=?",
                               (message_id, position)).fetchone()[0]
        if grant is not None:
            try:
                nonce = os.urandom(12)
                aad = _aad(grant, event.event_id, message_id, position, item['mime_type'], item['name'])
                content = nonce + _cipher(grant).encrypt(nonce, content, aad)
            except Exception:
                # No key, no secondary copy. The normal input queue still works.
                return
        conn.execute("""INSERT INTO v2_owner_history_images
            (event_id,owner_id,source,message_id,position,name,mime_type,sha256,content,grant_id)
            VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (event.event_id, event.owner_user_id, event.source, message_id, position, item['name'],
             item['mime_type'], item['sha256'], content, grant['grant_id'] if grant else None))


def _authorized_events(conn, owner, event_ids):
    """Batch history checks and reuse each current Telegram binding in this request."""
    from .core.intelligence.simple_loop.owner_telegram_ingress import _allowed

    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not {'v2_conversation_events', 'v2_users', 'v2_user_settings'} <= tables or not event_ids:
        return {}, tables
    events = {r['event_id']: r for r in conn.execute("""
        SELECT e.event_id, e.source, substr(e.source_message_id, 9) AS message_id
        FROM v2_conversation_events e
        JOIN v2_users u ON u.user_id=e.owner_user_id AND u.role IN ('owner','admin') AND u.is_active=1
        JOIN v2_user_settings s ON s.key='admin_user_id' AND s.value=u.user_id
        WHERE e.event_id IN (SELECT value FROM json_each(?)) AND e.owner_user_id=?
          AND e.source_message_id GLOB 'inbound:*' AND e.speaker_id=e.owner_user_id
          AND e.role='user' AND e.visibility='private' AND e.shared_with='[]'
          AND e.project_id='' AND e.provenance='recorded'""", (json.dumps(list(event_ids)), owner))}
    authorized = {}
    for source, table in [('desktop', 'v2_trusted_owner_ingress'), ('telegram', 'v2_owner_telegram_ingress')]:
        messages = [r['message_id'] for r in events.values() if r['source'] == source]
        if not messages or table not in tables:
            continue
        checked = {}
        for row in conn.execute(f"""SELECT * FROM {table}
                WHERE message_id IN (SELECT value FROM json_each(?)) AND owner_id=?""",
                (json.dumps(messages), owner)):
            event = events.get(row['history_event_id'])
            if event is None or event['source'] != source or event['message_id'] != row['message_id']:
                continue
            if source == 'telegram':
                if 'v2_telegram_image_grants' not in tables:
                    continue
                binding = (row['integration_id'], row['provider_user_id'], row['chat_id'])
                if binding not in checked:
                    checked[binding] = _allowed(conn, *binding)
                current = checked[binding]
                if (not current or current['user_id'] != owner or any(current[k] != row[k] for k in (
                        'address_id', 'credential_generation'))):
                    continue
                grant = _grant(conn, owner, current, binding[0], binding[2])
                if not grant:
                    continue
                event = dict(event, grant=grant)
            authorized[event['event_id']] = event
    return authorized, tables


def image_descriptors(conn, owner, event_ids):
    """No image bytes, filesystem paths or private service identifiers in the timeline."""
    authorized, tables = _authorized_events(conn, owner, event_ids)
    if not authorized:
        return {}
    result = {}
    if 'v2_owner_history_images' in tables and 'v2_telegram_image_grants' in tables:
        for row in conn.execute("""SELECT event_id, message_id, source, position, name, mime_type, grant_id
                FROM v2_owner_history_images WHERE owner_id=? AND event_id IN (SELECT value FROM json_each(?))
                ORDER BY position""", (owner, json.dumps(list(authorized)))):
            event = authorized[row['event_id']]
            if event['source'] == 'telegram' and row['grant_id'] != event['grant']['grant_id']:
                continue
            if row['message_id'] == event['message_id'] and row['source'] == event['source'] and row['mime_type'] in _IMAGES:
                result.setdefault(row['event_id'], []).append(dict(position=row['position'],
                    name=row['name'], mime_type=row['mime_type'], available=True))
    # Older versions discarded bytes when the queue row was consumed. Only
    # trust a recorded manifest, never a filename guessed from message text.
    older = {e['message_id']: eid for eid, e in authorized.items() if eid not in result}
    if older and 'v2_task_checkpoints' in tables:
        for row in conn.execute("""SELECT task_id, json_extract(task_state_json,'$.metadata.owner_media') AS media
                FROM v2_task_checkpoints WHERE owner_id=? AND task_id IN (SELECT value FROM json_each(?))
                AND json_valid(task_state_json)""", (owner, json.dumps(list(older)))):
            if not isinstance(row['media'], str):
                continue
            try:
                items = json.loads(row['media'])
            except ValueError:
                continue
            if not isinstance(items, list):
                continue
            for i, item in enumerate(items[:MAX_FILES]):
                if (isinstance(item, dict) and isinstance(item.get('mime_type'), str)
                        and item['mime_type'] in _IMAGES and isinstance(item.get('name'), str)
                        and '/' not in item['name'] and '\\' not in item['name']):
                    result.setdefault(older[row['task_id']], []).append(dict(position=i,
                        name=item['name'], mime_type=item['mime_type'], available=False))
    return result


def read_image(db_path, owner, event_id, position):
    """Recheck the current owner, private origin and event binding for every view."""
    if not isinstance(event_id, str) or type(position) is not int or not 0 <= position < MAX_FILES:
        raise PermissionError('owner_image_unavailable')
    with connect_database(db_path) as conn:
        conn.execute('BEGIN')
        authorized, tables = _authorized_events(conn, owner, [event_id])
        event = authorized.get(event_id)
        if event is None or not {'v2_owner_history_images', 'v2_telegram_image_grants'} <= tables:
            raise PermissionError('owner_image_unavailable')
        row = conn.execute("""SELECT mime_type, name, sha256, content, grant_id FROM v2_owner_history_images
            WHERE event_id=? AND position=? AND owner_id=? AND source=? AND message_id=?
            AND length(content) BETWEEN 1 AND ?""",
            (event_id, position, owner, event['source'], event['message_id'], MAX_MEDIA_BYTES + 28)).fetchone()
        if not row or row['mime_type'] not in _IMAGES:
            raise PermissionError('owner_image_unavailable')
        content = row['content']
        if event['source'] == 'telegram':
            grant = event['grant']
            if grant['grant_id'] != row['grant_id']:
                raise PermissionError('owner_image_unavailable')
            try:
                aad = _aad(grant, event_id, event['message_id'], position, row['mime_type'], row['name'])
                content = _cipher(grant).decrypt(content[:12], content[12:], aad)
            except Exception:
                raise PermissionError('owner_image_unavailable') from None
        if not 0 < len(content) <= MAX_MEDIA_BYTES or hashlib.sha256(content).hexdigest() != row['sha256']:
            raise PermissionError('owner_image_unavailable')
        return {'mime_type': row['mime_type'], 'data_base64': base64.b64encode(content).decode('ascii')}
