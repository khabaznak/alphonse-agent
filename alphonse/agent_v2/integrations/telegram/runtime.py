"""Telegram integration runtime for Alphonse v2."""

from __future__ import annotations

import json
import secrets
import threading
import time
import mimetypes
from dataclasses import dataclass
from typing import Any, Callable
from urllib import parse, request

from alphonse.agent_v2.core.io import ChannelAddress
from alphonse.agent_v2.core.io import OutboundSelector
from alphonse.agent_v2.core.io import SQLiteOutboundStore
from alphonse.agent_v2.core.io import V2IdentityResolver
from alphonse.agent_v2.core.messages import CommunicationChannel
from alphonse.agent_v2.integrations.presence import PresenceCapabilities
from alphonse.agent_v2.integrations.presence import PresencePhase
from alphonse.agent_v2.integrations.presence import PresenceState
from alphonse.agent_v2.integrations.presence import PresenceProjector
from alphonse.agent_v2.integrations.store import IntegrationConfigRecord
from alphonse.agent_v2.services.project_sessions import ProjectInboundRouter
from alphonse.agent_v2.assets import AttachmentDescriptor, MAX_ATTACHMENT_BYTES


# https://core.telegram.org/bots/api#sendmessage and #senddocument
_MESSAGE_LIMIT = 4096
_CAPTION_LIMIT = 1024


@dataclass(frozen=True)
class TelegramRuntimeStats:
    updates_seen: int = 0
    messages_queued: int = 0
    unknown_users: int = 0
    outbox_delivered: int = 0
    outbox_failed: int = 0


class TelegramHttpClient:
    """Small Telegram Bot API client."""

    def __init__(self, *, bot_token: str, urlopen: Callable[..., Any] | None = None,
                 require_private_receipt: bool = False) -> None:
        token = str(bot_token or "").strip()
        if not token:
            raise ValueError("telegram_bot_token_required")
        self.bot_token = token
        self._urlopen = urlopen or request.urlopen
        self._require_private_receipt = require_private_receipt

    def get_updates(self, *, offset: int | None = None, timeout: int = 0) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "timeout": max(0, int(timeout)),
            "allowed_updates": json.dumps(["message", "edited_message"]),
        }
        if offset is not None:
            payload["offset"] = int(offset)
        result = self._post("getUpdates", payload)
        updates = result.get("result") if isinstance(result, dict) else []
        return [dict(item) for item in updates if isinstance(item, dict)] if isinstance(updates, list) else []

    def send_message(self, *, chat_id: str, text: str) -> str:
        # Keep one authorized reply, one provider call and one receipt. A
        # sequence of chunks could leave a partial answer after a lost ack.
        text = str(text)
        if len(text) <= _MESSAGE_LIMIT:
            result = self._post("sendMessage", {"chat_id": str(chat_id), "text": text})
        else:
            preview = text[:_CAPTION_LIMIT - 1]
            for separator in ("\n\n", "\n", " "):
                complete, _, _ = preview.rpartition(separator)
                if complete.strip():
                    preview = complete
                    break
            result = self._post_multipart(
                "sendDocument", {"chat_id": str(chat_id), "caption": preview.rstrip() + "…"},
                "document", text.encode("utf-8"), "Alphonse.txt",
            )
        return self._receipt(result, chat_id)

    def send_voice(self, *, chat_id: str, text: str, audio: bytes) -> str:
        """Keep the full approved answer as the caption of one voice message."""
        if not self._require_private_receipt or not audio or len(text) > _CAPTION_LIMIT:
            raise ValueError("telegram_voice_unavailable")
        result = self._post_multipart("sendVoice", {"chat_id": chat_id, "caption": text},
                                      "voice", audio, "Alphonse.m4a")
        message_id = self._receipt(result, chat_id)
        voice = result["result"].get("voice")
        if (not isinstance(voice, dict) or not isinstance(voice.get("file_id"), str)
                or not voice["file_id"].strip() or result["result"].get("caption") != text):
            raise RuntimeError("telegram_owner_reply_unconfirmed")
        return message_id

    def _receipt(self, result, chat_id):
        body = result.get("result") if isinstance(result, dict) else {}
        message_id = body.get("message_id") if isinstance(body, dict) else ""
        if self._require_private_receipt:
            # The owner ledger treats a returned ID as proof of acceptance.
            # A missing or conflicting receipt must leave that send uncertain.
            chat = body.get("chat") if isinstance(body, dict) else None
            if (result.get("ok") is not True or type(message_id) is not int or message_id <= 0
                    or not isinstance(chat, dict) or chat.get("type") != "private"
                    or type(chat.get("id")) is not int or str(chat["id"]) != str(chat_id)):
                raise RuntimeError("telegram_owner_reply_unconfirmed")
        return str(message_id or "").strip()

    @staticmethod
    def describe_inbound(raw: dict[str, Any]) -> list[AttachmentDescriptor]:
        message = raw.get("message") if isinstance(raw.get("message"), dict) else raw
        caption = str(message.get("caption") or "")
        entries: list[tuple[str, dict[str, Any]]] = []
        for key in ("voice", "audio", "document"):
            if isinstance(message.get(key), dict): entries.append((key, dict(message[key])))
        photos = message.get("photo")
        if isinstance(photos, list) and photos and isinstance(photos[-1], dict): entries.append(("photo", dict(photos[-1])))
        result: list[AttachmentDescriptor] = []
        for kind, item in entries:
            mime = str(item.get("mime_type") or ("image/jpeg" if kind == "photo" else "audio/ogg" if kind == "voice" else "application/octet-stream"))
            name = str(item.get("file_name") or f"telegram-{kind}-{item.get('file_id') or 'attachment'}")
            result.append(AttachmentDescriptor(name, mime, int(item.get("file_size") or 0), str(item.get("file_id") or ""), caption, kind))
        return result

    def download(self, descriptor: AttachmentDescriptor, *, max_bytes: int = MAX_ATTACHMENT_BYTES,
                 authorize: Callable[[], None] | None = None) -> bytes:
        result = self._post("getFile", {"file_id": descriptor.provider_file_id})
        body = result.get("result") if isinstance(result, dict) else {}
        path = str(body.get("file_path") or "") if isinstance(body, dict) else ""
        if not path: raise RuntimeError("telegram_file_path_missing")
        if (body.get("file_id", descriptor.provider_file_id) != descriptor.provider_file_id
                or int(body.get("file_size") or 0) > max_bytes):
            raise ValueError("telegram_file_invalid")
        if authorize:
            authorize()
        with self._urlopen(f"https://api.telegram.org/file/bot{self.bot_token}/{path}", timeout=30) as response:
            data = response.read(max_bytes + 1)
        if not data or len(data) > max_bytes or (descriptor.size_bytes and len(data) != descriptor.size_bytes):
            raise ValueError("telegram_file_invalid")
        return data

    def send_asset(self, *, chat_id: str, asset: Any, caption: str = "") -> str:
        mime = str(getattr(asset, "mime_type", "") or "")
        endpoint, field = ("sendPhoto", "photo") if mime.startswith("image/") else ("sendVoice", "voice") if mime == "audio/ogg" else ("sendDocument", "document")
        path = str(getattr(asset, "path", "") or "")
        with open(path, "rb") as handle: result = self._post_multipart(endpoint, {"chat_id": str(chat_id), "caption": str(caption or "")}, field, handle.read(), str(getattr(asset, "filename", "attachment")))
        body = result.get("result") if isinstance(result, dict) else {}; return str(body.get("message_id") or "") if isinstance(body, dict) else ""

    def _decode_response(self, endpoint: str, data: bytes) -> Any:
        if not self._require_private_receipt or endpoint not in ("sendMessage", "sendDocument", "sendVoice"):
            return json.loads(data.decode("utf-8", errors="ignore"))

        def unique_object(pairs):
            result = dict(pairs)
            if len(result) != len(pairs):
                raise ValueError("duplicate receipt field")
            return result

        try:
            # Do not repair corrupt bytes or let a later field replace a conflicting one.
            parsed = json.loads(data.decode("utf-8"), object_pairs_hook=unique_object)
            # Reject non-finite numbers and unpaired Unicode escapes anywhere in the response.
            json.dumps(parsed, allow_nan=False, ensure_ascii=False).encode("utf-8")
        except (ValueError, RecursionError):
            raise RuntimeError("telegram_owner_reply_unconfirmed") from None
        return parsed

    def _post_multipart(self, endpoint: str, fields: dict[str, str], field: str, content: bytes, name: str) -> dict[str, Any]:
        boundary = "----alphonse" + secrets.token_hex(16)
        parts: list[bytes] = []
        for key, value in fields.items(): parts.extend([f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n".encode()])
        mime = "audio/mp4" if endpoint == "sendVoice" and name == "Alphonse.m4a" else mimetypes.guess_type(name)[0] or "application/octet-stream"
        parts.extend([f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{name}\"\r\nContent-Type: {mime}\r\n\r\n".encode(), content, b"\r\n", f"--{boundary}--\r\n".encode()])
        req = request.Request(f"https://api.telegram.org/bot{self.bot_token}/{endpoint}", data=b"".join(parts), method="POST", headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with self._urlopen(req, timeout=30) as response:
            parsed = self._decode_response(endpoint, response.read())
        if not isinstance(parsed, dict) or not parsed.get("ok"): raise RuntimeError(f"telegram_{endpoint}_failed")
        return parsed

    def send_chat_action(self, *, chat_id: str, action: str = "typing") -> None:
        self._post("sendChatAction", {"chat_id": str(chat_id), "action": str(action or "typing")})

    def set_message_reaction(self, *, chat_id: str, message_id: str, emoji: str) -> None:
        reaction = [{"type": "emoji", "emoji": str(emoji)}] if str(emoji or "").strip() else []
        self._post(
            "setMessageReaction",
            {
                "chat_id": str(chat_id),
                "message_id": str(message_id),
                "reaction": json.dumps(reaction, ensure_ascii=False),
            },
        )

    def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"https://api.telegram.org/bot{self.bot_token}/{endpoint}"
        data = parse.urlencode(payload).encode("utf-8")
        req = request.Request(url, data=data, method="POST")
        with self._urlopen(req, timeout=10) as response:
            parsed = self._decode_response(endpoint, response.read())
        if not isinstance(parsed, dict) or not parsed.get("ok"):
            description = parsed.get("description") if isinstance(parsed, dict) else "invalid response"
            raise RuntimeError(f"telegram_{endpoint}_failed: {description}")
        return parsed


class TelegramIntegrationRuntime:
    """Optional bridge between Telegram and v2 queue/outbox."""

    def __init__(
        self,
        *,
        record: IntegrationConfigRecord,
        channel: CommunicationChannel,
        outbox: SQLiteOutboundStore,
        identity_resolver: V2IdentityResolver,
        owner_user_id: str = "local",
        http_client: TelegramHttpClient | None = None,
        on_message_queued: Callable[[], None] | None = None,
        on_outbox_delivered: Callable[[Any], None] | None = None,
        on_outbox_failed: Callable[[Any, str], None] | None = None,
        presence_projector: PresenceProjector | None = None,
        inbound_router: ProjectInboundRouter | None = None,
        access_request_store: Any | None = None,
        asset_store: Any | None = None,
        stt_settings_provider: Callable[[], Any] | None = None,
        transcribe_audio: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.record = record
        self.channel = channel
        self.outbox = outbox
        self.identity_resolver = identity_resolver
        self.owner_user_id = str(owner_user_id or "local").strip() or "local"
        config = normalize_telegram_config(record)
        self.poll_interval_sec = float(config["poll_interval_sec"])
        self.allowed_chat_ids = set(config["allowed_chat_ids"])
        self._last_update_id: int | None = None
        self._seen_update_ids: set[int] = set()
        self._running = False
        self._thread: threading.Thread | None = None
        self._stats = TelegramRuntimeStats()
        self.http_client = http_client or TelegramHttpClient(bot_token=str(record.secrets.get("bot_token") or ""))
        self._on_message_queued = on_message_queued
        self._on_outbox_delivered = on_outbox_delivered
        self._on_outbox_failed = on_outbox_failed
        self.presence_projector = presence_projector
        self.inbound_router = inbound_router
        self.access_request_store = access_request_store
        self.asset_store = asset_store
        # Resolve settings when each message arrives so a verification or
        # configuration change takes effect without restarting Telegram.
        self._stt_settings_provider = stt_settings_provider
        self._transcribe_audio = transcribe_audio or _transcribe_stt
        self.presence_adapter = TelegramPresenceAdapter(
            http_client=self.http_client,
            enabled=bool(config["presence_enabled"]),
            reactions_enabled=bool(config["presence_reactions_enabled"]),
            typing_enabled=bool(config["presence_typing_enabled"]),
        )

    @property
    def integration_id(self) -> str:
        return self.record.integration_id

    @property
    def stats(self) -> TelegramRuntimeStats:
        return self._stats

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)

    def poll_once(self) -> TelegramRuntimeStats:
        offset = (self._last_update_id + 1) if self._last_update_id is not None else None
        updates = self.http_client.get_updates(offset=offset, timeout=0)
        for update in updates:
            update_id = update.get("update_id")
            if isinstance(update_id, int):
                self._last_update_id = update_id if self._last_update_id is None else max(self._last_update_id, update_id)
            self.handle_update(update)
        self.drain_outbox_once()
        if self.presence_projector is not None:
            self.presence_projector.heartbeat()
        return self._stats

    def handle_update(self, update: dict[str, Any]) -> bool:
        update_id = update.get("update_id")
        if isinstance(update_id, int):
            if update_id in self._seen_update_ids:
                return False
            self._seen_update_ids.add(update_id)
        message = _telegram_message(update)
        if message is None:
            return False
        text = str(message.get("text") or message.get("caption") or "").strip()
        describe = getattr(self.http_client, "describe_inbound", None)
        descriptors = describe(message) if callable(describe) else []
        if not text and not descriptors:
            return False
        chat = message.get("chat") if isinstance(message.get("chat"), dict) else {}
        chat_id = str(chat.get("id") or message.get("chat_id") or "").strip()
        if not chat_id:
            return False
        from_user = message.get("from") if isinstance(message.get("from"), dict) else {}
        provider_user_id = str(from_user.get("id") or "").strip()
        provider_message_id = str(message.get("message_id") or update.get("update_id") or "").strip()
        reply_to = message.get("reply_to_message") if isinstance(message.get("reply_to_message"), dict) else {}
        reply_to_message_id = str(reply_to.get("message_id") or "").strip()
        thread_id = str(message.get("message_thread_id") or "").strip()
        self._stats = _replace_stats(self._stats, updates_seen=self._stats.updates_seen + 1)
        resolved = self.identity_resolver.resolve_inbound_user(
            integration_id=self.integration_id,
            provider_key="telegram",
            provider_user_id=provider_user_id,
        )
        if not resolved.resolved:
            self._record_access_request_if_private(
                chat=chat,
                chat_id=chat_id,
                from_user=from_user,
                provider_user_id=provider_user_id,
            )
            self._notify_owner_unresolved_user(
                provider_user_id=provider_user_id,
                chat_id=chat_id,
                reason=resolved.reason,
                update=update,
            )
            self._stats = _replace_stats(self._stats, unknown_users=self._stats.unknown_users + 1)
            return False
        if self.allowed_chat_ids and chat_id not in self.allowed_chat_ids:
            return False
        asset_ids: list[str] = []
        attachment_metadata: list[dict[str, Any]] = []
        transcripts: list[str] = []
        audio_transcription_unavailable = False
        audio_transcription_failed = False
        for descriptor in descriptors:
            attachment = dict(descriptor.__dict__)
            attachment["asset_id"] = ""
            attachment["ingestion_status"] = "not_registered"
            if self.asset_store is not None:
                try:
                    record = self.asset_store.register_bytes(owner_user_id=resolved.alphonse_user_id, descriptor=descriptor, content=self.http_client.download(descriptor), source="telegram")
                    asset_ids.append(record.asset_id)
                    attachment["asset_id"] = record.asset_id
                    attachment["ingestion_status"] = "registered"
                    if _is_audio_attachment(descriptor):
                        transcript = self._transcribe_attachment(record=record, attachment=attachment)
                        if transcript:
                            transcripts.append(transcript)
                        elif attachment.get("transcription_status") == "unavailable":
                            audio_transcription_unavailable = True
                        else:
                            audio_transcription_failed = True
                except Exception:
                    attachment["ingestion_status"] = "failed"
                    if _is_audio_attachment(descriptor):
                        attachment["transcription_status"] = "failed"
                        attachment["transcription_error"] = "The audio attachment could not be downloaded."
                        audio_transcription_failed = True
            elif _is_audio_attachment(descriptor):
                attachment["transcription_status"] = "unavailable"
                attachment["transcription_error"] = "Audio transcription needs the local asset store."
                audio_transcription_unavailable = True
            attachment_metadata.append(attachment)
        if not text:
            if transcripts:
                text = "\n\n".join(transcripts)
            elif any(_is_image_attachment(descriptor) for descriptor in descriptors):
                text = "Please analyze the attached image."
            elif any(_is_audio_attachment(descriptor) for descriptor in descriptors):
                if audio_transcription_unavailable:
                    text = "Tell the user that speech-to-text is not ready to transcribe the attached audio."
                elif audio_transcription_failed:
                    text = "Tell the user that the attached audio could not be transcribed."
                else:
                    text = "Tell the user that the attached audio could not be transcribed."
            else:
                text = "Please review the attached file."
        values = {
            "prompt": text,
            "user": resolved.alphonse_user_id,
            "integration_id": self.integration_id,
            "provider_key": "telegram",
            "provider_user_id": provider_user_id,
            "channel_target": chat_id,
            "provider_message_id": provider_message_id,
            "reply_to_provider_message_id": reply_to_message_id,
            "thread_id": thread_id,
            "metadata": {"provider_raw_message": dict(update), "asset_ids": asset_ids, "attachments": attachment_metadata},
            "correlation_id": f"{self.integration_id}:{provider_message_id}" if provider_message_id else "",
        }
        if self.inbound_router is not None:
            routed = self.inbound_router.ingest(**values)
            if routed.queued is not None:
                self._stats = _replace_stats(self._stats, messages_queued=self._stats.messages_queued + 1)
                self._notify_message_queued()
        else:
            self.channel.queue_message(**values)
            self._stats = _replace_stats(self._stats, messages_queued=self._stats.messages_queued + 1)
            self._notify_message_queued()
        return True

    def _transcribe_attachment(self, *, record: Any, attachment: dict[str, Any]) -> str:
        settings = self._stt_settings_provider() if self._stt_settings_provider is not None else None
        if settings is None or not bool(getattr(settings, "available", False)):
            attachment["transcription_status"] = "unavailable"
            attachment["transcription_error"] = "Speech-to-text is not enabled and verified."
            return ""
        try:
            result = self._transcribe_audio(settings, asset_path=str(getattr(record, "path", "") or ""))
        except Exception as exc:
            attachment["transcription_status"] = "failed"
            attachment["transcription_error"] = f"Speech-to-text failed: {type(exc).__name__}."
            return ""
        output = result.get("output") if isinstance(result, dict) else None
        transcript = str(output.get("text") or "").strip() if isinstance(output, dict) else ""
        if transcript:
            attachment["transcription_status"] = "transcribed"
            attachment["transcript"] = transcript
            segments = output.get("segments") if isinstance(output, dict) else None
            if isinstance(segments, list):
                attachment["transcription_segments"] = segments
            return transcript
        exception = result.get("exception") if isinstance(result, dict) else None
        message = str(exception.get("message") or "Speech-to-text returned no transcript.") if isinstance(exception, dict) else "Speech-to-text returned no transcript."
        attachment["transcription_status"] = "failed"
        attachment["transcription_error"] = message
        return ""

    def drain_outbox_once(self, *, limit: int = 20) -> TelegramRuntimeStats:
        selector = OutboundSelector(integration_id=self.integration_id, status="pending")
        for _ in range(max(1, int(limit))):
            outbound = self.outbox.claim_next(selector)
            if outbound is None:
                break
            try:
                asset_ids = outbound.metadata.get("asset_ids") if isinstance(outbound.metadata, dict) else []
                provider_message_id = self.http_client.send_message(
                    chat_id=outbound.channel_target,
                    text=outbound.message,
                )
                if asset_ids and self.asset_store is not None:
                    for asset_id in asset_ids if isinstance(asset_ids, list) else []:
                        asset = self.asset_store.system_get(str(asset_id))
                        if asset is None: raise RuntimeError("attachment_not_found")
                        provider_message_id = self.http_client.send_asset(chat_id=outbound.channel_target, asset=asset, caption="") or provider_message_id
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                self.outbox.mark_failed(outbound.outbox_message_id, error=error)
                updated = self.outbox.get(outbound.outbox_message_id)
                if self._on_outbox_failed is not None and updated is not None and updated.status in {"failed", "unconfirmed"}:
                    self._safe_delivery_callback(self._on_outbox_failed, outbound, error)
                self._stats = _replace_stats(self._stats, outbox_failed=self._stats.outbox_failed + 1)
                continue
            self.outbox.mark_delivered(outbound.outbox_message_id, provider_message_id=provider_message_id)
            if self._on_outbox_delivered is not None:
                self._safe_delivery_callback(self._on_outbox_delivered, outbound)
            self._stats = _replace_stats(self._stats, outbox_delivered=self._stats.outbox_delivered + 1)
        return self._stats

    def _run_loop(self) -> None:
        while self._running:
            try:
                self.poll_once()
            except Exception:
                pass
            time.sleep(max(0.1, self.poll_interval_sec))

    def _notify_owner_unresolved_user(
        self,
        *,
        provider_user_id: str,
        chat_id: str,
        reason: str,
        update: dict[str, Any],
    ) -> None:
        self.outbox.enqueue(
            address=ChannelAddress(
                integration_id="desktop",
                provider_key="tui",
                channel_target=self.owner_user_id,
                alphonse_user_id=self.owner_user_id,
                provider_user_id=self.owner_user_id,
            ),
            message=(
                "Telegram message ignored because the sender is not mapped to an Alphonse user: "
                f"provider_user_id={provider_user_id or 'unknown'}, chat_id={chat_id}, reason={reason or 'unknown'}."
            ),
            kind="identity_resolution",
            audience_user_id=self.owner_user_id,
            metadata={
                "provider_key": "telegram",
                "integration_id": self.integration_id,
                "provider_user_id": provider_user_id,
                "channel_target": chat_id,
                "reason": reason,
                "provider_raw_message": dict(update),
            },
        )

    def _record_access_request_if_private(
        self,
        *,
        chat: dict[str, Any],
        chat_id: str,
        from_user: dict[str, Any],
        provider_user_id: str,
    ) -> None:
        """Give private senders a safe approval path without admitting their message."""
        if self.access_request_store is None or str(chat.get("type") or "private") != "private" or not provider_user_id:
            return
        try:
            self.access_request_store.record_access_request(
                integration_id=self.integration_id,
                provider_key="telegram",
                provider_user_id=provider_user_id,
                channel_target=chat_id,
                display_name=_telegram_display_name(from_user),
            )
            self.http_client.send_message(
                chat_id=chat_id,
                text="Your request to talk to Alphonse has been sent to the administrator. Please wait for approval.",
            )
        except Exception:
            return

    def _notify_message_queued(self) -> None:
        if self._on_message_queued is None:
            return
        try:
            self._on_message_queued()
        except Exception:
            pass

    def _safe_delivery_callback(self, callback: Callable[..., None], *args: Any) -> None:
        try:
            callback(*args)
        except Exception:
            pass


def build_telegram_runtime(
    *,
    record: IntegrationConfigRecord,
    channel: CommunicationChannel,
    outbox: SQLiteOutboundStore,
    identity_resolver: V2IdentityResolver,
    owner_user_id: str = "local",
    on_message_queued: Callable[[], None] | None = None,
    on_outbox_delivered: Callable[[Any], None] | None = None,
    on_outbox_failed: Callable[[Any, str], None] | None = None,
    presence_projector: PresenceProjector | None = None,
    inbound_router: ProjectInboundRouter | None = None,
    access_request_store: Any | None = None,
    asset_store: Any | None = None,
    stt_settings_provider: Callable[[], Any] | None = None,
) -> TelegramIntegrationRuntime:
    return TelegramIntegrationRuntime(
        record=record,
        channel=channel,
        outbox=outbox,
        identity_resolver=identity_resolver,
        owner_user_id=owner_user_id,
        on_message_queued=on_message_queued,
        on_outbox_delivered=on_outbox_delivered,
        on_outbox_failed=on_outbox_failed,
        presence_projector=presence_projector,
        inbound_router=inbound_router,
        access_request_store=access_request_store,
        asset_store=asset_store,
        stt_settings_provider=stt_settings_provider,
    )


def normalize_telegram_config(record: IntegrationConfigRecord) -> dict[str, Any]:
    config = dict(record.config or {})
    allowed = _parse_allowed_chat_ids(config.get("allowed_chat_ids"))
    return {
        "poll_interval_sec": _parse_float(config.get("poll_interval_sec"), default=1.0),
        "allowed_chat_ids": sorted(allowed),
        "owner_user_id": str(config.get("owner_user_id") or "local").strip() or "local",
        "presence_enabled": _parse_bool(config.get("presence_enabled"), default=True),
        "presence_reactions_enabled": _parse_bool(config.get("presence_reactions_enabled"), default=True),
        "presence_typing_enabled": _parse_bool(config.get("presence_typing_enabled"), default=True),
    }


def _telegram_message(update: dict[str, Any]) -> dict[str, Any] | None:
    for key in ("message", "edited_message"):
        value = update.get(key)
        if isinstance(value, dict):
            return value
    return None


def _is_audio_attachment(descriptor: AttachmentDescriptor) -> bool:
    return descriptor.kind in {"audio", "voice"} or str(descriptor.mime_type or "").lower().startswith("audio/")


def _is_image_attachment(descriptor: AttachmentDescriptor) -> bool:
    return descriptor.kind == "photo" or str(descriptor.mime_type or "").lower().startswith("image/")


def _transcribe_stt(settings: Any, *, asset_path: str) -> dict[str, Any]:
    # Import lazily: loading the native registry while Telegram is being
    # registered creates an otherwise avoidable package import cycle.
    from alphonse.agent_v2.core.tools.registry.native.media import transcribe_stt

    return transcribe_stt(settings, asset_path=asset_path)


def _parse_allowed_chat_ids(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set)):
        return {str(item).strip() for item in value if str(item).strip()}
    return {entry.strip() for entry in str(value or "").split(",") if entry.strip()}


def _telegram_display_name(from_user: dict[str, Any]) -> str:
    parts = [str(from_user.get(key) or "").strip() for key in ("first_name", "last_name")]
    value = " ".join(part for part in parts if part)
    return value or str(from_user.get("username") or "").strip()


def _parse_float(value: Any, *, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _parse_bool(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in {"", "0", "false", "no", "off"}


class TelegramPresenceAdapter:
    """Maps generic presence phases to Telegram typing and reactions."""

    capabilities = PresenceCapabilities(transient_activity=True, reactions=True)
    _REACTIONS = {
        PresencePhase.ACKNOWLEDGED: "👀",
        PresencePhase.THINKING: "🤔",
        PresencePhase.EXECUTING: "⚡",
        PresencePhase.WAITING_USER: "❓",
        PresencePhase.DONE: "👍",
        PresencePhase.FAILED: "👎",
    }

    def __init__(
        self,
        *,
        http_client: TelegramHttpClient,
        enabled: bool = True,
        reactions_enabled: bool = True,
        typing_enabled: bool = True,
    ) -> None:
        self.http_client = http_client
        self.enabled = enabled
        self.reactions_enabled = reactions_enabled
        self.typing_enabled = typing_enabled

    def start(self, presence: PresenceState) -> None:
        self._project(presence)

    def update(self, presence: PresenceState) -> None:
        self._project(presence)

    def heartbeat(self, presence: PresenceState) -> None:
        if self.enabled and self.typing_enabled and presence.phase in _ACTIVE_PRESENCE_PHASES:
            self.http_client.send_chat_action(chat_id=presence.address.channel_target, action="typing")

    def stop(self, presence: PresenceState) -> None:
        return

    def _project(self, presence: PresenceState) -> None:
        if not self.enabled:
            return
        if self.typing_enabled and presence.phase in _ACTIVE_PRESENCE_PHASES:
            self.http_client.send_chat_action(chat_id=presence.address.channel_target, action="typing")
        if self.reactions_enabled and presence.provider_message_id:
            emoji = self._REACTIONS.get(presence.phase)
            if emoji:
                self.http_client.set_message_reaction(
                    chat_id=presence.address.channel_target,
                    message_id=presence.provider_message_id,
                    emoji=emoji,
                )


_ACTIVE_PRESENCE_PHASES = {
    PresencePhase.ACKNOWLEDGED,
    PresencePhase.THINKING,
    PresencePhase.EXECUTING,
}


def _replace_stats(stats: TelegramRuntimeStats, **updates: int) -> TelegramRuntimeStats:
    values = stats.__dict__.copy()
    values.update(updates)
    return TelegramRuntimeStats(**values)
