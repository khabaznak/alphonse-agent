"""Incremental Telegram owner polling with durable no-replay cutoff.

Only rejected attachment feedback is sent directly here. Use only with an authenticated Telegram
Bot API client constructed by trusted code. No caller input is authentication.
"""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
import mimetypes
import threading

from alphonse.agent_v2.integrations.telegram.runtime import TelegramHttpClient
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue

from .owner_telegram_ingress import _allowed, enqueue_telegram_owner, ensure_telegram_origin_schema


_ATTACHMENTS = {'voice', 'audio', 'photo', 'document', 'video', 'animation', 'video_note', 'sticker'}
_MEDIA_HELP = {
    'media_disabled': ('I did not open this attachment. Enable Telegram media in Desktop Settings → Tools '
                       'to process attachments with Codex, then resend it. Or send a text message.'),
    'media_unavailable': ('I could not read this attachment. I took no action. '
                          'Send a voice note, photo or supported file, or describe it in text.'),
    'media_too_large': 'I could not open this file. Send a smaller file or describe it in text.',
}


class _MediaRejected(ValueError):
    def __init__(self, reason, owner):
        self.reason, self.owner = reason, owner


def ensure_telegram_poll_schema(conn):
    conn.execute('''CREATE TABLE IF NOT EXISTS v2_owner_telegram_poll_state (
        integration_id TEXT PRIMARY KEY, activated_at_epoch INTEGER NOT NULL, next_offset INTEGER) STRICT''')
    conn.execute('''CREATE TABLE IF NOT EXISTS v2_owner_telegram_held_updates (
        integration_id TEXT NOT NULL, update_id INTEGER NOT NULL, reason TEXT NOT NULL,
        update_json TEXT NOT NULL, PRIMARY KEY(integration_id,update_id)) STRICT''')


class TelegramOwnerPoller:
    """Consume updates once; preserve pre-activation or unsupported updates.

    Progress is committed only after an update is durably held or enqueued.
    Re-fetch after a crash is harmless because ingress and holds are deduped.
    Telegram's offset acknowledges earlier updates, so never advance it ahead
    of local persistence. Held updates are never processed automatically.
    """

    def __init__(self, queue: SQLiteMessageQueue, integration_id: str, client, *, activated_at: datetime,
                 on_accepted=None, current=lambda: True):
        if (type(queue) is not SQLiteMessageQueue or not queue.experimental_claim_fencing
                or not isinstance(integration_id, str) or not integration_id.strip()
                or not isinstance(activated_at, datetime) or activated_at.tzinfo is None
                or activated_at.utcoffset() is None or not callable(getattr(client, 'get_updates', None))):
            raise ValueError('telegram_owner_poller_configuration_invalid')
        self.queue, self.integration_id, self.client = queue, integration_id.strip(), client
        self.on_accepted = on_accepted
        self.current = current
        self._poll_lock = threading.Lock()
        with queue._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            ensure_telegram_poll_schema(conn)
            ensure_telegram_origin_schema(conn)
            conn.execute('''INSERT OR IGNORE INTO v2_owner_telegram_poll_state
                (integration_id,activated_at_epoch,next_offset) VALUES (?,?,NULL)''',
                (self.integration_id, int(activated_at.timestamp())))

    def poll_once(self):
        # One poller instance must be owned by the daemon's single-instance
        # lifecycle. Concurrent callers on that instance cannot reorder updates.
        with self._poll_lock:
            return self._poll_once()

    def _enqueue_media(self, update):
        """Check private ownership before getFile, download and atomic admission."""
        from alphonse.agent_v2.owner_media import MAX_MEDIA_BYTES, media_settings

        msg = update['message']
        sender, chat = msg.get('from'), msg.get('chat')
        if (not isinstance(sender, dict) or sender.get('is_bot') is True or type(sender.get('id')) is not int
                or not isinstance(chat, dict) or chat.get('type') != 'private' or type(chat.get('id')) is not int
                or type(msg.get('message_id')) is not int):
            raise PermissionError('telegram_owner_identity_denied')
        chat_id = str(chat['id'])
        with self.queue._connect() as conn:
            row = _allowed(conn, self.integration_id, str(sender['id']), chat_id)
            if row is None:
                raise PermissionError('telegram_owner_identity_denied')
            owner = dict(row)
            previous = conn.execute("""SELECT message_id FROM v2_owner_telegram_ingress
                WHERE integration_id=? AND (update_id=? OR (chat_id=? AND provider_message_id=?))""",
                (self.integration_id, update['update_id'], chat_id, str(msg['message_id']))).fetchone()
            if previous:
                return previous['message_id']

        def authorize():
            with self.queue._connect() as conn:
                current = _allowed(conn, self.integration_id, str(sender['id']), chat_id)
            if current is None or dict(current) != owner or not self.current():
                raise PermissionError('telegram_owner_identity_denied')
            if not media_settings(self.queue.db_path)['telegram_media']:
                raise _MediaRejected('media_disabled', owner)

        authorize()
        try:
            if (len(msg.keys() & _ATTACHMENTS) != 1 or 'text' in msg
                    or not isinstance(msg.get('caption', ''), str)):
                raise ValueError
            descriptor, = TelegramHttpClient.describe_inbound(update)
            if descriptor.size_bytes > MAX_MEDIA_BYTES:
                raise _MediaRejected('media_too_large', owner)
            if descriptor.size_bytes < 0 or not descriptor.provider_file_id.strip():
                raise ValueError
            data = self.client.download(descriptor, max_bytes=MAX_MEDIA_BYTES, authorize=authorize)
            if len(data) > MAX_MEDIA_BYTES:
                raise _MediaRejected('media_too_large', owner)
        except (_MediaRejected, PermissionError):
            raise
        except Exception:
            # HTTP errors may contain the bot token or attachment details.
            raise _MediaRejected('media_unavailable', owner) from None
        authorize()
        item = msg.get(descriptor.kind)
        name = item.get('file_name') if isinstance(item, dict) else None
        mime = descriptor.mime_type.split(';')[0].strip().lower()
        if mime == 'application/octet-stream' and isinstance(name, str):
            mime = mimetypes.guess_type(name)[0] or mime
        suffix = {'audio/ogg': '.ogg', 'audio/mp4': '.m4a', 'audio/mpeg': '.mp3'}.get(
            mime, mimetypes.guess_extension(mime) or '')
        attachment = {
            'name': name or ('telegram-' + descriptor.kind + suffix),
            'mime_type': mime, 'data_base64': base64.b64encode(data).decode('ascii'),
            'kind': 'voice' if descriptor.kind == 'voice' and not any(
                key.startswith('forward_') or key in ('is_automatic_forward', 'via_bot')
                for key in msg) else 'file',
        }
        try:
            return enqueue_telegram_owner(self.queue, integration_id=self.integration_id, update=update,
                                          expected_owner=owner, attachment=attachment)
        except ValueError:
            raise _MediaRejected('media_unavailable', owner) from None

    def _poll_once(self):
        with self.queue._connect() as conn:
            row = conn.execute('SELECT * FROM v2_owner_telegram_poll_state WHERE integration_id=?',
                               (self.integration_id,)).fetchone()
        if row is None:
            raise RuntimeError('telegram_owner_poll_state_unavailable')
        offset, cutoff = row['next_offset'], row['activated_at_epoch']
        updates = self.client.get_updates(offset=offset, timeout=0)
        if not isinstance(updates, list) or any(not isinstance(item, dict) or type(item.get('update_id')) is not int
                                               or item['update_id'] < 0 for item in updates):
            raise ValueError('telegram_owner_updates_invalid')
        ordered = sorted(updates, key=lambda item: item['update_id'])
        queued, held = 0, 0
        for update in ordered:
            update_id = update['update_id']
            if offset is not None and update_id < offset:
                continue
            message = update.get('message')
            timestamp = message.get('date') if isinstance(message, dict) else None
            media = isinstance(message, dict) and bool(message.keys() & _ATTACHMENTS)
            if media:
                # A crash after the rejection marker but before the offset
                # commit may never turn a declined request into a new task.
                with self.queue._connect() as conn:
                    prior_hold = conn.execute('''SELECT 1 FROM v2_owner_telegram_held_updates
                        WHERE integration_id=? AND update_id=?''', (self.integration_id, update_id)).fetchone()
                if prior_hold:
                    held += 1
                    offset = self._advance(update_id)
                    continue
            reason = ''
            rejected = None
            # Telegram timestamps have one-second precision. An update in the
            # activation second might precede activation and must be held.
            if type(timestamp) is not int or timestamp <= cutoff:
                reason = 'before_activation_or_unknown_time'
            if not reason:
                try:
                    if media:
                        message_id = self._enqueue_media(update)
                    else:
                        message_id = enqueue_telegram_owner(self.queue, integration_id=self.integration_id, update=update)
                    if self.on_accepted is not None:
                        try:
                            self.on_accepted(message_id)
                        except Exception:
                            # Feedback must never change ingress or cause replay.
                            pass
                    queued += 1
                except _MediaRejected as exc:
                    reason, rejected = exc.reason, exc
                except (ValueError, PermissionError):
                    reason = 'unsupported_or_unauthorized'
            if reason:
                # Never retain content from unmapped senders or group chats.
                # Preserve held content only for the currently mapped owner.
                sender = message.get('from') if isinstance(message, dict) else None
                chat = message.get('chat') if isinstance(message, dict) else None
                owner_update = False
                if (isinstance(sender, dict) and type(sender.get('id')) is int
                        and isinstance(chat, dict) and type(chat.get('id')) is int and chat.get('type') == 'private'):
                    with self.queue._connect() as conn:
                        owner_update = _allowed(conn, self.integration_id, str(sender['id']), str(chat['id'])) is not None
                raw = json.dumps(update if owner_update and not media else {}, ensure_ascii=False, sort_keys=True, allow_nan=False)
                if len(raw.encode('utf-8')) > 1048576:
                    raise ValueError('telegram_owner_held_update_too_large')
                with self.queue._connect() as conn:
                    conn.execute('BEGIN IMMEDIATE')
                    prior = conn.execute('''SELECT update_json,reason FROM v2_owner_telegram_held_updates
                        WHERE integration_id=? AND update_id=?''', (self.integration_id, update_id)).fetchone()
                    if prior is not None and (prior['update_json'] != raw or prior['reason'] != reason):
                        raise ValueError('telegram_owner_held_update_conflict')
                    conn.execute('''INSERT OR IGNORE INTO v2_owner_telegram_held_updates
                        VALUES (?,?,?,?)''', (self.integration_id, update_id, reason, raw))
                # The durable hold is the one-shot attempt marker. Never
                # replay feedback if the provider acknowledgement is lost.
                if rejected and prior is None:
                    with self.queue._connect() as conn:
                        active = _allowed(conn, self.integration_id, str(sender['id']), str(chat['id']))
                    if active is not None and dict(active) == rejected.owner and self.current():
                        try:
                            self.client.send_message(chat_id=str(chat['id']), text=_MEDIA_HELP[reason])
                        except Exception:
                            pass
                held += 1
            offset = self._advance(update_id)
        return {'queued': queued, 'held': held, 'next_offset': offset}

    def _advance(self, update_id):
        with self.queue._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            # A stale concurrent poll cannot move the cursor backwards.
            conn.execute("""UPDATE v2_owner_telegram_poll_state SET next_offset=MAX(COALESCE(next_offset,0),?)
                WHERE integration_id=?""", (update_id + 1, self.integration_id))
        return update_id + 1
