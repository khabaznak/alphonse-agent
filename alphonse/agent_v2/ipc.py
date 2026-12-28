"""Local Unix-socket protocol for v2 daemon clients."""

from __future__ import annotations

import json
import logging
import os
import re
import socket
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphonse.agent_v2.retention import storage_metrics
from uuid import uuid4


PROTOCOL_VERSION = 1
_MAX_IPC_HANDLERS = 32
_IPC_SOCKET_TIMEOUT_SECONDS = 5
logger = logging.getLogger(__name__)


def default_socket_path() -> Path:
    return Path(os.getenv("ALPHONSE_V2_SOCKET_PATH") or Path.home() / ".alphonse" / "v2-daemon.sock")


class V2DaemonClient:
    def __init__(self, socket_path: str | Path | None = None, *, timeout_sec: float = 2.0) -> None:
        self.socket_path = Path(socket_path) if socket_path is not None else default_socket_path()
        self.timeout_sec = max(0.1, float(timeout_sec))

    def request(self, method: str, **params: Any) -> dict[str, Any]:
        request_id = uuid4().hex
        payload = json.dumps(
            {"version": PROTOCOL_VERSION, "request_id": request_id, "method": str(method), "params": params},
            sort_keys=True,
        ) + "\n"
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(self.timeout_sec)
            connection.connect(str(self.socket_path))
            connection.sendall(payload.encode("utf-8"))
            data = _read_line(connection)
        response = json.loads(data)
        if not isinstance(response, dict):
            raise RuntimeError("daemon_invalid_response")
        if response.get("request_id") not in {None, request_id}:
            raise RuntimeError("daemon_request_id_mismatch")
        if not response.get("ok"):
            raise RuntimeError(str(response.get("error") or "daemon_request_failed"))
        return dict(response.get("result") or {})

    def ping(self) -> dict[str, Any]:
        return self.request("ping")

    def status(self) -> dict[str, Any]:
        return self.request("status")

    def runtime_identity(self) -> dict[str, Any]:
        return self.request("runtime_identity")

    def stop(self) -> dict[str, Any]:
        return self.request("stop")

    def trigger_killswitch(self, *, actor_user_id: str) -> dict[str, Any]:
        return self.request("trigger_killswitch", actor_user_id=actor_user_id)

    def queue_message(self, **message: Any) -> dict[str, Any]:
        return self.request("queue_message", **message)

    def publish_event(self, **event: Any) -> dict[str, Any]:
        return self.request("publish_event", **event)

    def events(self) -> list[dict[str, Any]]:
        result = self.request("events")
        events = result.get("events")
        return [dict(event) for event in events if isinstance(event, dict)] if isinstance(events, list) else []

    def desktop_poll(
        self,
        *,
        client_id: str,
        user: str,
        project_id: str = "",
        local_date: str = "",
        after_sequence: int = 0,
        after_ui_sequence: int = 0,
        daemon_id: str = "",
        client_capabilities: dict[str, Any] | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        return self.request(
            "desktop_poll",
            client_id=client_id,
            user=user,
            project_id=project_id,
            local_date=local_date,
            after_sequence=after_sequence,
            after_ui_sequence=after_ui_sequence,
            daemon_id=daemon_id,
            client_capabilities=dict(client_capabilities or {}),
            limit=limit,
        )

    def acknowledge_desktop_delivery(self, *, client_id: str, outbox_message_id: str,
                                     attempt_count: int | None = None) -> dict[str, Any]:
        params = {"client_id": client_id, "outbox_message_id": outbox_message_id}
        if attempt_count is not None:
            params["attempt_count"] = attempt_count
        return self.request("desktop_ack_delivery", **params)

    def desktop_conversation_history(self, *, user: str, project_id: str = "", local_date: str = "", limit: int = 100) -> dict[str, Any]:
        return self.request("desktop_conversation_history", user=user, project_id=project_id, local_date=local_date, limit=limit)

    def mark_desktop_project_seen(self, *, user: str, project_id: str, through_sequence: int | None = None) -> dict[str, Any]:
        return self.request(
            "desktop_mark_project_seen",
            user=user,
            project_id=project_id,
            through_sequence=through_sequence,
        )

    def mark_desktop_conversation_seen(self, *, user: str, local_date: str = "", through_sequence: int | None = None) -> dict[str, Any]:
        return self.request("desktop_mark_conversation_seen", user=user, local_date=local_date, through_sequence=through_sequence)

    def projects(self, *, user: str) -> dict[str, Any]:
        return self.request("projects", user=user)

    def create_project(self, *, user: str, name: str, description: str, root_path: str, visibility: str = "private") -> dict[str, Any]:
        return self.request(
            "create_project", user=user, name=name, description=description, root_path=root_path, visibility=visibility,
        )

    def manageable_projects(self, *, user: str, status: str = "") -> dict[str, Any]:
        return self.request("manageable_projects", user=user, status=status)

    def project_context(self, *, user: str, project_id: str) -> dict[str, Any]:
        return self.request("project_context", user=user, project_id=project_id)

    def save_project_context(self, *, user: str, project_id: str, content: str) -> dict[str, Any]:
        return self.request("save_project_context", user=user, project_id=project_id, content=content)

    def project_config(self, *, user: str, project_id: str) -> dict[str, Any]:
        return self.request("project_config", user=user, project_id=project_id)

    def save_project_config(self, *, user: str, project_id: str, config: dict[str, Any]) -> dict[str, Any]:
        return self.request("save_project_config", user=user, project_id=project_id, config=config)

    def select_project_session(self, **values: Any) -> dict[str, Any]:
        return self.request("select_project_session", **values)

    def active_project_session(self, **values: Any) -> dict[str, Any]:
        return self.request("active_project_session", **values)

    def memory_sessions(self, **values: Any) -> dict[str, Any]:
        return self.request("memory_sessions", **values)

    def create_memory_session(self, **values: Any) -> dict[str, Any]:
        return self.request("create_memory_session", **values)

    def select_memory_session(self, **values: Any) -> dict[str, Any]:
        return self.request("select_memory_session", **values)

    def close_memory_session(self, **values: Any) -> dict[str, Any]:
        return self.request("close_memory_session", **values)

    def pending_questions(self, *, user: str) -> dict[str, Any]:
        return self.request("pending_questions", user=user)

    def answer_question(self, *, user: str, question_id: str, text: str = "", payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.request("answer_question", user=user, question_id=question_id, text=text, payload=dict(payload or {}))

    def cancel_question(self, question_id: str, *, user: str) -> dict[str, Any]:
        return self.request("cancel_question", question_id=question_id, user=user)

    def a2ui_action(
        self,
        *,
        client_id: str,
        user: str,
        surface_id: str,
        source_component_id: str,
        action_name: str,
        context: dict[str, Any] | None = None,
        data_model: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.request(
            "a2ui_action",
            client_id=client_id,
            user=user,
            surface_id=surface_id,
            source_component_id=source_component_id,
            action_name=action_name,
            context=dict(context or {}),
            data_model=dict(data_model or {}),
        )

    def integrations(self) -> dict[str, Any]:
        return self.request("integrations")

    def save_telegram_integration(self, *, user: str, values: dict[str, Any]) -> dict[str, Any]:
        return self.request("save_telegram_integration", user=user, values=dict(values))

    def save_discord_integration(self, *, user: str, values: dict[str, Any]) -> dict[str, Any]:
        return self.request("save_discord_integration", user=user, values=dict(values))

    def restart_integrations(self) -> dict[str, Any]:
        return self.request("restart_integrations")

    def inference_settings(self) -> dict[str, Any]:
        return self.request("inference_settings")

    def inference_providers(self) -> dict[str, Any]:
        client = V2DaemonClient(self.socket_path, timeout_sec=max(self.timeout_sec, 6.0))
        return client.request("inference_providers")

    def inference_models(self, provider_key: str) -> dict[str, Any]:
        client = V2DaemonClient(self.socket_path, timeout_sec=max(self.timeout_sec, 6.0))
        return client.request("inference_models", provider_key=provider_key)

    def set_inference_settings(self, *, provider_key: str, model_id: str) -> dict[str, Any]:
        # Allow the login check, model turn, version lookup and settings write
        # to finish before the caller times out on a validation that may save.
        client = V2DaemonClient(self.socket_path, timeout_sec=max(self.timeout_sec, 85.0))
        return client.request("set_inference_settings", provider_key=provider_key, model_id=model_id)

    def system_one_settings(self, *, actor_user_id: str) -> dict[str, Any]:
        return self.request("system_one_settings", actor_user_id=actor_user_id)

    def save_system_one_settings(self, *, actor_user_id: str, values: dict[str, Any]) -> dict[str, Any]:
        client = V2DaemonClient(self.socket_path, timeout_sec=max(self.timeout_sec, 105.0))
        return client.request("save_system_one_settings", actor_user_id=actor_user_id, values=values)

    def web_tools_settings(self, *, actor_user_id: str) -> dict[str, Any]:
        return self.request("web_tools_settings", actor_user_id=actor_user_id)

    def code_mode_settings(self, *, actor_user_id: str) -> dict[str, Any]:
        return self.request("code_mode_settings", actor_user_id=actor_user_id)

    def save_code_mode_settings(self, *, actor_user_id: str, values: dict[str, Any], acknowledge_unsafe: bool = False) -> dict[str, Any]:
        return self.request("save_code_mode_settings", actor_user_id=actor_user_id, values=values, acknowledge_unsafe=acknowledge_unsafe)

    def verify_code_mode(self, *, actor_user_id: str) -> dict[str, Any]:
        return self.request("verify_code_mode", actor_user_id=actor_user_id)

    def save_web_tools_settings(self, *, actor_user_id: str, values: dict[str, Any]) -> dict[str, Any]:
        return self.request("save_web_tools_settings", actor_user_id=actor_user_id, values=values)

    def verify_web_tools(self, *, actor_user_id: str, kind: str) -> dict[str, Any]:
        return self.request("verify_web_tools", actor_user_id=actor_user_id, kind=kind)

    def media_tools_settings(self, *, actor_user_id: str) -> dict[str, Any]:
        return self.request("media_tools_settings", actor_user_id=actor_user_id)

    def save_media_tools_settings(self, *, actor_user_id: str, kind: str, values: dict[str, Any]) -> dict[str, Any]:
        return self.request("save_media_tools_settings", actor_user_id=actor_user_id, kind=kind, values=values)

    def verify_media_tools(self, *, actor_user_id: str, kind: str, sample: str = "") -> dict[str, Any]:
        return self.request("verify_media_tools", actor_user_id=actor_user_id, kind=kind, sample=sample)

    def verify_stt_recording(self, *, actor_user_id: str, audio_base64: str, mime_type: str, duration_ms: int) -> dict[str, Any]:
        return self.request("verify_stt_recording", actor_user_id=actor_user_id, audio_base64=audio_base64, mime_type=mime_type, duration_ms=duration_ms)

    def agent_config_documents(self) -> dict[str, Any]:
        return self.request("agent_config_documents")

    def read_agent_config(self, file_name: str) -> dict[str, Any]:
        return self.request("read_agent_config", file_name=file_name)

    def save_agent_config(self, *, file_name: str, content: str) -> dict[str, Any]:
        return self.request("save_agent_config", file_name=file_name, content=content)

    def skills(self, *, actor_user_id: str) -> dict[str, Any]:
        return self.request("skills", actor_user_id=actor_user_id)

    def install_skill(self, *, actor_user_id: str, source_directory: str) -> dict[str, Any]:
        return self.request("install_skill", actor_user_id=actor_user_id, source_directory=source_directory)

    def customize_skill(self, *, actor_user_id: str, skill_id: str) -> dict[str, Any]:
        return self.request("customize_skill", actor_user_id=actor_user_id, skill_id=skill_id)

    def replace_skill(self, *, actor_user_id: str, skill_id: str, source_directory: str, resolution: str = "") -> dict[str, Any]:
        return self.request("replace_skill", actor_user_id=actor_user_id, skill_id=skill_id, source_directory=source_directory, resolution=resolution)

    def delete_skill(self, *, actor_user_id: str, skill_id: str) -> dict[str, Any]:
        return self.request("delete_skill", actor_user_id=actor_user_id, skill_id=skill_id)

    def scheduled_tasks(self, **filters: Any) -> dict[str, Any]:
        return self.request("scheduled_tasks", **filters)

    def scheduled_executions(self, **filters: Any) -> dict[str, Any]:
        return self.request("scheduled_executions", **filters)

    def deliveries(self, **filters: Any) -> dict[str, Any]:
        return self.request("deliveries", **filters)

    def retry_occurrence(self, occurrence_key: str) -> dict[str, Any]:
        return self.request("retry_occurrence", occurrence_key=occurrence_key)

    def pause_schedule(self, scheduled_task_id: str) -> dict[str, Any]:
        return self.request("pause_schedule", scheduled_task_id=scheduled_task_id)

    def cancel_schedule(self, scheduled_task_id: str) -> dict[str, Any]:
        return self.request("cancel_schedule", scheduled_task_id=scheduled_task_id)

    def resume_schedule(self, scheduled_task_id: str, *, actor_user_id: str = "") -> dict[str, Any]:
        return self.request("resume_schedule", scheduled_task_id=scheduled_task_id, actor_user_id=actor_user_id)


class V2DaemonServer:
    def __init__(self, daemon: Any, socket_path: str | Path | None = None, *, experimental_owner_ingress: bool = False,
                 experimental_authority_ingress: bool = False) -> None:
        if type(experimental_owner_ingress) is not bool or type(experimental_authority_ingress) is not bool:
            raise ValueError('owner_ingress_configuration_invalid')
        self.experimental_owner_ingress = experimental_owner_ingress
        # Test-only wiring: this is NOT a protected Desktop authentication
        # boundary and must not enable host Bash or be set by IPC clients.
        self.experimental_authority_ingress = experimental_authority_ingress
        self.daemon = daemon
        self.socket_path = Path(socket_path) if socket_path is not None else default_socket_path()
        self._server: socket.socket | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._socket_identity: tuple[int, int] | None = None
        self._quiescence = threading.Condition()
        self._accepting_handlers = False
        self._listener_running = False
        self._handlers: set[threading.Thread] = set()
        from .reminder_watch import DesktopWatches
        self._desktop_watches = DesktopWatches(daemon, self._watch_owner, self._watch_source)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.socket_path.unlink()
        except FileNotFoundError:
            pass
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.bind(str(self.socket_path))
        bound_stat = self.socket_path.lstat()
        self._socket_identity = (bound_stat.st_dev, bound_stat.st_ino)
        os.chmod(self.socket_path, 0o600)
        self._server.listen(16)
        self._server.settimeout(0.5)
        self._stop.clear()
        with self._quiescence:
            self._accepting_handlers = True
            self._listener_running = True
            self._thread = threading.Thread(target=self._serve, name="alphonse-v2-ipc", daemon=True)
            try:
                self._thread.start()
            except Exception:
                self._accepting_handlers = False
                self._listener_running = False
                self._quiescence.notify_all()
                raise

    def stop(self) -> None:
        with self._quiescence:
            self._accepting_handlers = False
            self._quiescence.notify_all()
        self._desktop_watches.stop()
        if hasattr(self, '_oauth_loopback'):
            self._oauth_loopback.stop()
        mcp = getattr(getattr(self.daemon, 'runtime', None), 'mcp_management', None)
        if mcp is not None:
            mcp.stop()
        self._stop.set()
        if self._server is not None:
            self._server.close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5)
        # A server may be stopped without having bound this path, or another
        # owner may have replaced the socket since it was bound. Never remove
        # an endpoint that this instance did not create.
        identity = self._socket_identity
        self._socket_identity = None
        if identity is not None:
            try:
                current = self.socket_path.lstat()
                if (current.st_dev, current.st_ino) == identity:
                    self.socket_path.unlink()
            except FileNotFoundError:
                pass

    def is_serving(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    def wait_quiescent(self, timeout: float | None = None) -> bool:
        """Wait until the listener and all accepted IPC requests have exited."""
        deadline = None if timeout is None else time.monotonic() + max(0, timeout)
        with self._quiescence:
            done = self._quiescence.wait_for(
                lambda: not self._accepting_handlers and not self._listener_running and not self._handlers,
                timeout=timeout)
            oauth = getattr(self, '_oauth_loopback', None)
        if not done:
            return False
        mcp = getattr(getattr(self.daemon, 'runtime', None), 'mcp_management', None)
        for service in (oauth, mcp, self._desktop_watches):
            if service is not None and (not callable(getattr(service, 'wait_quiescent', None))
                    or not service.wait_quiescent(None if deadline is None else max(0, deadline - time.monotonic()))):
                return False
        return True

    def _serve(self) -> None:
        assert self._server is not None
        try:
            while not self._stop.is_set():
                try:
                    connection, _ = self._server.accept()
                except (TimeoutError, socket.timeout):
                    continue
                except OSError:
                    break
                with self._quiescence:
                    if not self._accepting_handlers or len(self._handlers) >= _MAX_IPC_HANDLERS:
                        connection.close()
                        continue
                    connection.settimeout(_IPC_SOCKET_TIMEOUT_SECONDS)
                    thread = threading.Thread(target=self._handle_tracked, args=(connection,), daemon=True)
                    self._handlers.add(thread)
                    try:
                        thread.start()
                    except RuntimeError:
                        self._handlers.remove(thread)
                        connection.close()
                        self._quiescence.notify_all()
                        logger.warning('Could not start an IPC request handler')
        finally:
            with self._quiescence:
                self._listener_running = False
                self._quiescence.notify_all()

    def _handle_tracked(self, connection: socket.socket) -> None:
        try:
            self._handle(connection)
        except OSError:
            # A client may close the socket before receiving its reply.
            pass
        finally:
            with self._quiescence:
                self._handlers.discard(threading.current_thread())
                self._quiescence.notify_all()

    def _handle(self, connection: socket.socket) -> None:
        with connection:
            request: Any = {}
            try:
                request = json.loads(_read_line(connection))
                if isinstance(request, dict) and request.get('method') == 'optional_management':
                    result = self._optional_management(connection, request)
                elif isinstance(request, dict) and request.get('method') == 'mcp_management':
                    result = self._mcp_management(connection, request)
                elif isinstance(request, dict) and request.get('method') == 'experimental_owner_ingress':
                    result = self._owner_ingress(connection, request)
                elif isinstance(request, dict) and request.get('method') == 'desktop_household_context':
                    result = self._desktop_household_context(connection, request)
                elif isinstance(request, dict) and request.get('method') in {
                        'experimental_owner_followup_add', 'experimental_owner_followup_list',
                        'experimental_owner_followup_remove', 'experimental_owner_composer_save',
                        'experimental_owner_composer_list', 'experimental_owner_composer_delete',
                        'experimental_owner_composer_reconcile', 'experimental_owner_steer_add',
                        'experimental_owner_steer_list', 'experimental_owner_steer_remove'}:
                    result = self._owner_followups(connection, request)
                elif isinstance(request, dict) and request.get('method') == 'experimental_owner_message_suggestion':
                    result = self._owner_message_suggestion(connection, request)
                elif isinstance(request, dict) and request.get('method') == 'experimental_owner_take_draft':
                    result = self._owner_take_draft(connection, request)
                elif isinstance(request, dict) and request.get('method') == 'experimental_owner_ack_draft':
                    result = self._owner_ack_draft(connection, request)
                elif isinstance(request, dict) and request.get('method') == 'experimental_owner_status':
                    result = self._owner_status(connection, request)
                elif isinstance(request, dict) and request.get('method') == 'experimental_owner_work_log':
                    result = self._owner_work_log(connection, request)
                elif isinstance(request, dict) and request.get('method') in {
                        'owner_gmail_approval_list', 'owner_gmail_approval_choose'}:
                    result = self._owner_gmail_approval(connection, request)
                elif isinstance(request, dict) and request.get('method') in {
                        'desktop_integration_diagnostic_action', 'desktop_integration_diagnostic_cancel'}:
                    result = self._owner_integration_diagnostic(connection, request)
                elif isinstance(request, dict) and request.get('method') == 'experimental_owner_cancel_schedule':
                    result = self._owner_cancel_schedule(connection, request)
                elif isinstance(request, dict) and request.get('method') == 'legacy_state_inventory':
                    result = self._legacy_state_inventory(connection, request)
                elif isinstance(request, dict) and request.get('method') == 'legacy_state_items':
                    result = self._legacy_state_items(connection, request)
                elif isinstance(request, dict) and request.get('method') in {
                        'experimental_owner_stop_readback', 'experimental_owner_stop_conversation'}:
                    result = self._owner_stop_work(connection, request)
                elif isinstance(request, dict) and request.get('method') == 'experimental_owner_abandon':
                    result = self._owner_abandon(connection, request)
                elif isinstance(request, dict) and request.get('method') == 'experimental_owner_recovery_list':
                    result = self._owner_recovery_list(connection, request)
                elif isinstance(request, dict) and request.get('method') == 'experimental_owner_recovery_triage':
                    result = self._owner_recovery_triage(connection, request)
                elif isinstance(request, dict) and request.get('method') in {'experimental_owner_continuation_list', 'experimental_owner_continuation_choose'}:
                    result = self._owner_continuation(connection, request)
                elif isinstance(request, dict) and request.get('method') in {
                        'owner_commitment_review', 'owner_commitment_resolve', 'owner_commitment_visibility',
                        'owner_commitment_attention', 'owner_commitment_reminder'}:
                    result = self._owner_commitments(connection, request)
                elif isinstance(request, dict) and request.get('method') in {
                        'get_dream_settings', 'set_dream_settings', 'list_dream_suggestions', 'dream_suggestion', 'dream_consent'}:
                    if (not self.experimental_owner_ingress or not self.daemon.experimental_owner_only
                            or request.get('version') != PROTOCOL_VERSION or not getattr(self.daemon, 'dreaming', None)):
                        raise PermissionError('dream_unavailable')
                    self._local_peer_uid(connection)
                    result = self.daemon.dreaming.request(request['method'], request.get('params'))
                elif isinstance(request, dict) and request.get('method') == 'experimental_owner_reminder_grants':
                    result = self._owner_reminder_grants(connection, request)
                elif isinstance(request, dict) and request.get('method') in {
                        'owner_media_settings', 'save_owner_media_settings', 'preview_owner_voice',
                        'owner_conversation_image', 'owner_image_permissions'}:
                    result = self._owner_media_settings(connection, request)
                elif isinstance(request, dict) and request.get('method') in {'get_owner_continuation_settings', 'set_owner_continuation_settings'}:
                    result = self._owner_continuation_settings(connection, request)
                elif isinstance(request, dict) and request.get('method') in {
                        'experimental_owner_questions', 'experimental_owner_dismiss_question'}:
                    result = self._owner_questions(connection, request)
                elif isinstance(request, dict) and request.get('method') in {
                        'owner_timer_list', 'owner_timer_get', 'owner_timer_start', 'owner_timer_control'}:
                    result = self._owner_timers(connection, request)
                elif isinstance(request, dict) and request.get('method') in {
                        'owner_reminder_create', 'owner_reminder_take', 'owner_reminder_ack',
                        'owner_reminder_series_create', 'owner_reminder_control', 'owner_reminder_monthly_preview',
                        'owner_reminder_list', 'owner_reminder_snapshot', 'owner_reminder_watch_snapshot',
                        'owner_reminder_cancel', 'owner_reminder_resolve', 'owner_reminder_lookup'}:
                    result = self._owner_reminders(connection, request)
                elif isinstance(request, dict) and request.get('method') in {
                        'owner_scheduled_results_list', 'owner_scheduled_result_ack'}:
                    result = self._owner_scheduled_delivery(connection, request)
                elif isinstance(request, dict) and request.get('method') in {'legacy_notification_list', 'legacy_notification_archive'}:
                    result = self._legacy_notification_review(connection, request)
                elif isinstance(request, dict) and request.get('method') in {'desktop_view_snapshot', 'desktop_calendar_overlay'}:
                    result = self._desktop_view_read(connection, request)
                elif isinstance(request, dict) and request.get('method') == 'agenda':
                    self._local_peer_uid(connection)
                    result = self._dispatch(request, agenda_peer_verified=True)
                elif isinstance(request, dict) and request.get('method') == 'work_dashboard':
                    self._local_peer_uid(connection)
                    result = self._dispatch(request, work_dashboard_peer_verified=True)
                elif (self.experimental_owner_ingress and getattr(self.daemon, 'experimental_owner_only', False) is True
                      and isinstance(request, dict) and request.get('method') == 'desktop_conversation_history'
                      and isinstance(request.get('params'), dict)
                      and request['params'].get('include_private_cards') is True):
                    self._local_peer_uid(connection)
                    actor = self.daemon.runtime.user_store.admin_user()
                    if actor is None or actor.user_id != request['params'].get('user'):
                        raise PermissionError('desktop_private_history_unavailable')
                    # A compatibility read can still contain protected cards.
                    # Capture the next authority change before building history.
                    from .desktop_views import history_deadline
                    with self.daemon.runtime.queue._connect() as conn:
                        deadline = history_deadline(conn, actor.user_id)
                    result = self._dispatch(request, desktop_private_verified=True)
                    if deadline is not None:
                        result['expires_at'] = deadline.isoformat()
                elif (self.experimental_owner_ingress and getattr(self.daemon, 'experimental_owner_only', False) is True
                      and isinstance(request, dict) and request.get('method') == 'desktop_poll'
                      and isinstance(request.get('params'), dict)
                      and (request['params'].get('include_owner_readback') is True
                           or request['params'].get('include_owner_waiting') is True)):
                    self._local_peer_uid(connection)
                    users = self.daemon.runtime.user_store
                    actor = users.admin_user()
                    if (actor is None or not actor.is_active or actor.role not in {'admin', 'owner'}
                            or actor.user_id != request['params'].get('user') or not users.is_admin(actor.user_id)):
                        reason = ('owner_readback_status_unavailable'
                                  if request['params'].get('include_owner_readback') is True
                                  else 'owner_waiting_status_unavailable')
                        raise PermissionError(reason)
                    # Sample before reading the legacy journals. A deletion
                    # racing the read must still invalidate the next poll.
                    capabilities = request['params'].get('client_capabilities')
                    watched = capabilities.get('watchedViews') if isinstance(capabilities, dict) else None
                    deletion = None
                    if request['params'].get('include_owner_waiting') is True and (
                            not isinstance(watched, list) or 'conversation' not in watched or 'activity' not in watched):
                        deletion = self.daemon.runtime.conversation_store.latest_deletion(owner_user_id=actor.user_id)
                    result = self._dispatch(request)
                    if deletion is not None:
                        result['conversation_deletion_revision'] = deletion
                    if request['params'].get('include_owner_readback') is True:
                        result['active_owner_readback_message_id'] = self.daemon.active_owner_readback_id(actor.user_id)
                    if request['params'].get('include_owner_waiting') is True:
                        result['active_owner_waiting_message_id'] = self.daemon.active_owner_waiting_id(actor.user_id)
                else:
                    result = self._dispatch(request)
                response = {"version": PROTOCOL_VERSION, "request_id": _request_id(request), "ok": True, "result": result}
            except Exception as exc:
                response = {
                    "version": PROTOCOL_VERSION,
                    "request_id": _request_id(request),
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            try:
                encoded = (json.dumps(response, sort_keys=True) + "\n").encode("utf-8")
            except (TypeError, ValueError, UnicodeError):
                # A malformed service result must not close the connection
                # without a protocol response or leak the malformed value.
                encoded = (json.dumps({"version": PROTOCOL_VERSION, "request_id": _request_id(request),
                    "ok": False, "error": "daemon_response_unavailable"}) + "\n").encode("utf-8")
            connection.sendall(encoded)

    def _owner_message_suggestion(self, connection, request):
        """Suggest only for the authenticated local owner's live request."""
        if not self.experimental_owner_ingress or getattr(self.daemon, 'experimental_owner_only', False) is not True:
            raise PermissionError('owner_suggestion_unavailable')
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        params = request.get('params')
        if not isinstance(params, dict) or set(params) != {'active_message_id', 'prompt'}:
            raise ValueError('owner_suggestion_payload_denied')
        message_id, prompt = params['active_message_id'], params['prompt']
        if (not isinstance(message_id, str) or re.fullmatch(r'[0-9a-f]{32}', message_id) is None
                or not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode('utf-8')) > 4096):
            raise ValueError('owner_suggestion_payload_denied')
        uid = self._local_peer_uid(connection)
        users, queue = self.daemon.runtime.user_store, self.daemon.runtime.queue
        owner = users.admin_user()
        if (owner is None or owner.is_active is not True or owner.role not in ('admin', 'owner')
                or not users.is_admin(owner.user_id) or not users.db_path or users.db_path == ':memory:'
                or os.path.realpath(str(users.db_path)) != os.path.realpath(str(queue.db_path))):
            raise PermissionError('owner_suggestion_unavailable')
        if self.daemon.owner_message_status(message_id) != 'pending':
            return {'suggestion': None}
        with queue._connect() as conn:
            row = conn.execute("""SELECT q.prompt FROM v2_inbound_messages q
                JOIN v2_trusted_owner_ingress o ON o.message_id=q.message_id
                WHERE q.message_id=? AND q.user_id=? AND o.owner_id=? AND o.peer_uid=?""",
                (message_id, owner.user_id, owner.user_id, uid)).fetchone()
        if row is None:
            return {'suggestion': None}
        from alphonse.agent_v2.owner_message_suggestion import suggest
        suggestion = suggest(self.daemon.runtime.system_one_settings_store.get(), active_request=row['prompt'], draft=prompt)
        if self.daemon.owner_message_status(message_id) != 'pending':
            suggestion = None
        return {'suggestion': suggestion}

    def _owner_followups(self, connection, request):
        """Manage held follow-ups; this endpoint never dispatches work."""
        if not self.experimental_owner_ingress or getattr(self.daemon, 'experimental_owner_only', False) is not True:
            raise PermissionError('owner_followup_unavailable')
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        method, params = request.get('method'), request.get('params')
        expected = {'experimental_owner_followup_add': {'active_message_id', 'prompt', 'request_id'},
                    'experimental_owner_followup_list': set(),
                    'experimental_owner_followup_remove': {'id'},
                    'experimental_owner_composer_save': {'id', 'active_message_id', 'prompt'},
                    'experimental_owner_composer_list': set(),
                    'experimental_owner_composer_delete': {'id'},
                    'experimental_owner_composer_reconcile': {'id'},
                    'experimental_owner_steer_add': {'active_message_id','request_id','prompt'},
                    'experimental_owner_steer_list': set(),
                    'experimental_owner_steer_remove': {'id'}}[method]
        if not isinstance(params, dict) or set(params) != expected:
            raise ValueError('owner_followup_payload_denied')
        uid = self._local_peer_uid(connection)
        users = self.daemon.runtime.user_store
        owner = users.admin_user()
        if (owner is None or owner.is_active is not True or owner.role not in ('admin', 'owner')
                or not users.is_admin(owner.user_id)):
            raise PermissionError('owner_followup_unavailable')
        queue = self.daemon.runtime.queue
        if (not users.db_path or users.db_path == ':memory:'
                or os.path.realpath(str(users.db_path)) != os.path.realpath(str(queue.db_path))):
            raise PermissionError('owner_followup_unavailable')
        from alphonse.agent_v2.owner_followups import OwnerFollowups
        if method.startswith('experimental_owner_steer_'):
            from alphonse.agent_v2.owner_steering import submit, list_steering, remove_steering
            if method == 'experimental_owner_steer_add':
                return submit(queue, owner=owner.user_id, peer_uid=uid, daemon_id=self.daemon.daemon_id,
                              message_id=params['active_message_id'], request_id=params['request_id'], content=params['prompt'])
            if method == 'experimental_owner_steer_remove':
                return remove_steering(queue, owner=owner.user_id, peer_uid=uid, steering_id=params['id'])
            result = list_steering(queue, owner=owner.user_id, peer_uid=uid)
            for item in result['items']:
                status = self.daemon.owner_message_status(item['active_message_id'])
                item['request_status'] = status
                if item['status'] == 'accepted' and status in {'failed', 'unavailable', 'abandoned', 'started_unconfirmed'}:
                    item['status'] = 'needs_attention'
            return result
        if method.startswith('experimental_owner_composer_'):
            from alphonse.agent_v2.owner_composer_drafts import OwnerComposerDrafts
            drafts = OwnerComposerDrafts(queue, owner.user_id, uid)
            if method == 'experimental_owner_composer_save':
                return drafts.save(params['id'], params['active_message_id'], params['prompt'])
            if method == 'experimental_owner_composer_reconcile':
                return drafts.reconcile(params['id'])
            if method == 'experimental_owner_composer_delete':
                return drafts.delete_draft(params['id'])
            return drafts.list_drafts()
        followups = OwnerFollowups(queue, owner.user_id, uid)
        if method == 'experimental_owner_followup_add':
            return followups.add(params['active_message_id'], params['prompt'], params['request_id'])
        if method == 'experimental_owner_followup_remove':
            return followups.remove(params['id'])
        result = followups.list()
        for item in result['items']:
            if item['status'] == 'queued' and item['predecessor_active']:
                status = self.daemon.owner_message_status(item['predecessor_message_id'])
                if status in {'failed', 'unavailable', 'abandoned', 'started_unconfirmed'}:
                    item['status'] = 'needs_attention'
            if item['status'] == 'released':
                status = self.daemon.owner_message_status(item['id'])
                item['request_status'] = status
                if status in {'failed', 'unavailable', 'abandoned', 'started_unconfirmed'}:
                    item['status'] = 'needs_attention'
        return result

    def _owner_timers(self, connection, request):
        from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue

        if (not self.experimental_owner_ingress or self.daemon.experimental_owner_only is not True
                or request.get('version') != PROTOCOL_VERSION):
            raise PermissionError('owner_timer_unavailable')
        self._local_peer_uid(connection)
        runtime = self.daemon.runtime
        timers = getattr(self.daemon, 'owner_timers', None)
        owner = runtime.user_store.admin_user()
        if (not timers or not owner or type(runtime.queue) is not SQLiteMessageQueue
                or runtime.queue.experimental_claim_fencing is not True
                or not os.path.samefile(runtime.queue.db_path, timers.engine.path)
                or not os.path.samefile(runtime.user_store.db_path, timers.engine.path)):
            raise PermissionError('owner_timer_unavailable')
        return timers.request(owner.user_id, request['method'], request.get('params'))

    def _reminder_queue(self):
        if not self.experimental_owner_ingress or getattr(self.daemon, 'experimental_owner_only', False) is not True:
            raise PermissionError('owner_reminder_unavailable')
        users = self.daemon.runtime.user_store
        from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
        queue = self.daemon.runtime.queue
        if (type(queue) is not SQLiteMessageQueue or queue.experimental_claim_fencing is not True
                or not users.db_path or users.db_path == ':memory:'
                or os.path.realpath(str(users.db_path)) != os.path.realpath(str(queue.db_path))):
            raise PermissionError('owner_reminder_unavailable')
        return queue

    def _owner_views_enabled(self):
        return self.experimental_owner_ingress and getattr(self.daemon, 'experimental_owner_only', False) is True

    def _watch_source(self, name):
        from .desktop_views import OWNER_VIEWS
        if name in OWNER_VIEWS:
            if not self._owner_views_enabled():
                raise PermissionError('desktop_view_denied')
            return self._reminder_queue()
        if name == 'reminders':
            return self._reminder_queue()
        users = self.daemon.runtime.user_store
        if not users.db_path or users.db_path == ':memory:':
            raise PermissionError('desktop_view_unavailable')
        return users

    def _watch_owner(self, connection, name):
        source = self._watch_source(name)
        self._local_peer_uid(connection)
        users = self.daemon.runtime.user_store
        owner = users.admin_user()
        if owner is None or owner.is_active is not True or owner.role not in ('admin', 'owner') or not users.is_admin(owner.user_id):
            raise PermissionError('owner_reminder_unavailable' if name == 'reminders' else 'desktop_view_denied')
        return owner, source

    def _desktop_view_read(self, connection, request):
        from .desktop_views import validate_scope
        params = request.get('params')
        if type(request.get('version')) is not int or request['version'] != PROTOCOL_VERSION or not isinstance(params, dict):
            raise ValueError('desktop_view_payload_denied')
        if request['method'] == 'desktop_calendar_overlay':
            from .agenda import desktop_calendar_overlay
            owner, _ = self._watch_owner(connection, 'agenda')
            if set(params) != {'actor_user_id', 'start_day', 'end_day'} or params['actor_user_id'] != owner.user_id:
                raise PermissionError('desktop_view_denied')
            scope = dict(start_day=params['start_day'], end_day=params['end_day'])
            validate_scope('agenda', scope)
            return desktop_calendar_overlay(self.daemon.runtime, owner.user_id, **scope,
                                            enabled=getattr(self.daemon, 'experimental_owner_only', False) is True)
        expected = {'user', 'view', 'scope', 'generation'}
        if params.get('view') == 'activity' and 'base_revision' in params:
            expected.add('base_revision')
            if type(params['base_revision']) is not int or not 0 < params['base_revision'] < 2**53:
                raise ValueError('desktop_view_payload_denied')
        if set(params) != expected:
            raise ValueError('desktop_view_payload_denied')
        name, scope = params['view'], params['scope']
        validate_scope(name, scope)
        owner, source = self._watch_owner(connection, name)
        if params['user'] != owner.user_id:
            raise PermissionError('desktop_view_denied')
        return self._desktop_watches.snapshot(source, owner.user_id, params['generation'], name, scope,
                                              base_revision=params.get('base_revision'))

    def _owner_reminders(self, connection, request):
        """Restrict reminder mutation and pickup to the trusted local owner."""
        if not self.experimental_owner_ingress or getattr(self.daemon, 'experimental_owner_only', False) is not True:
            raise PermissionError('owner_reminder_unavailable')
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        method, params = request.get('method'), request.get('params')
        expected = {'owner_reminder_create': {'message', 'due_at', 'request_id'},
                    'owner_reminder_monthly_preview': {'id', 'local_time', 'month_day'},
                    'owner_reminder_series_create': {'message', 'local_time', 'weekdays', 'request_id'},
                    'owner_reminder_control': {'id', 'action', 'values', 'request_id'},
                    'owner_reminder_take': set(), 'owner_reminder_ack': {'id', 'token'},
                    'owner_reminder_list': set(), 'owner_reminder_snapshot': {'user'},
                    'owner_reminder_watch_snapshot': {'user', 'generation'},
                    'owner_reminder_cancel': {'id'}, 'owner_reminder_resolve': {'id'},
                    'owner_reminder_lookup': {'request_id'}}[method]
        if isinstance(params, dict):
            if method == 'owner_reminder_list' and 'cursor' in params:
                expected.add('cursor')
            rule = params if method == 'owner_reminder_series_create' else (
                params.get('values') if method == 'owner_reminder_control' and params.get('action') == 'edit_series' else None)
            if isinstance(rule, dict) and 'month_day' in rule:
                if type(rule['month_day']) is not int or not isinstance(rule.get('preview'), dict):
                    raise ValueError('owner_reminder_payload_denied')
                if method == 'owner_reminder_series_create':
                    expected.update({'month_day', 'preview'})
        if not isinstance(params, dict) or set(params) != expected:
            raise ValueError('owner_reminder_payload_denied')
        owner, queue = self._watch_owner(connection, 'reminders')
        if method == 'owner_reminder_watch_snapshot':
            if params['user'] != owner.user_id:
                raise PermissionError('owner_reminder_unavailable')
            return self._desktop_watches.snapshot(queue, owner.user_id, params['generation'])
        if method == 'owner_reminder_snapshot':
            if params['user'] != owner.user_id:
                raise PermissionError('owner_reminder_unavailable')
            from alphonse.agent_v2.owner_reminder_snapshot import reminder_snapshot
            return reminder_snapshot(queue, owner.user_id)
        from alphonse.agent_v2.owner_desktop_reminders import OwnerDesktopReminders
        reminders = OwnerDesktopReminders(str(queue.db_path))
        if method == 'owner_reminder_monthly_preview':
            return reminders.preview_monthly(owner.user_id, params['id'], params['local_time'], params['month_day'])
        if method == 'owner_reminder_series_create':
            return reminders.create_series(owner.user_id, **params)
        if method == 'owner_reminder_control':
            return reminders.control(owner.user_id, params['id'], params['action'], params['values'], params['request_id'])
        if method == 'owner_reminder_create':
            return reminders.create(owner.user_id, params['message'], params['due_at'], params['request_id'])
        if method == 'owner_reminder_take':
            return reminders.take_due(owner.user_id)
        if method == 'owner_reminder_list':
            return reminders.list_page(owner.user_id, params.get('cursor'))
        if method == 'owner_reminder_cancel':
            return reminders.cancel(owner.user_id, params['id'])
        if method == 'owner_reminder_resolve':
            return reminders.resolve_unconfirmed(owner.user_id, params['id'])
        if method == 'owner_reminder_lookup':
            return reminders.lookup(owner.user_id, params['request_id'])
        return reminders.acknowledge(owner.user_id, params['id'], params['token'])

    def _owner_scheduled_delivery(self, connection, request):
        """Only the authenticated local owner can present/ack their results."""
        if not self.experimental_owner_ingress or getattr(self.daemon, 'experimental_owner_only', False) is not True:
            raise PermissionError('owner_scheduled_delivery_unavailable')
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        method, params = request.get('method'), request.get('params')
        expected = set() if method == 'owner_scheduled_results_list' else {'id'}
        if not isinstance(params, dict) or set(params) != expected:
            raise ValueError('owner_scheduled_delivery_payload_denied')
        self._local_peer_uid(connection)
        users = self.daemon.runtime.user_store
        owner = users.admin_user()
        if owner is None or owner.is_active is not True or owner.role not in ('admin', 'owner') or not users.is_admin(owner.user_id):
            raise PermissionError('owner_scheduled_delivery_unavailable')
        from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
        queue = self.daemon.runtime.queue
        if (type(queue) is not SQLiteMessageQueue or queue.experimental_claim_fencing is not True
                or not users.db_path or users.db_path == ':memory:'
                or os.path.realpath(str(users.db_path)) != os.path.realpath(str(queue.db_path))):
            raise PermissionError('owner_scheduled_delivery_unavailable')
        from alphonse.agent_v2.owner_scheduled_delivery import OwnerScheduledDelivery
        deliveries = OwnerScheduledDelivery(str(users.db_path))
        if method == 'owner_scheduled_results_list':
            return {'results': deliveries.list_pending(owner.user_id)}
        return deliveries.acknowledge(owner.user_id, params['id'])

    def _owner_reminder_grants(self, connection, request):
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_reminder_grants import manage_grants
        if (not self.experimental_owner_ingress or not self.daemon.experimental_owner_only
                or request.get('version') != PROTOCOL_VERSION):
            raise PermissionError('owner_reminder_grants_unavailable')
        self._local_peer_uid(connection)
        return manage_grants(self.daemon.runtime.queue, request.get('params'))

    def _owner_media_settings(self, connection, request):
        from alphonse.agent_v2.owner_media import MAX_FILES, media_settings
        if (not self.experimental_owner_ingress or not self.daemon.experimental_owner_only
                or request.get('version') != PROTOCOL_VERSION):
            raise PermissionError('owner_media_unavailable')
        self._local_peer_uid(connection)
        params = request.get('params')
        if not isinstance(params, dict):
            raise ValueError('owner_media_invalid')
        db_path = self.daemon.runtime.queue.db_path
        if request['method'] in {'preview_owner_voice', 'owner_conversation_image', 'owner_image_permissions'}:
            users = self.daemon.runtime.user_store
            owner = users.admin_user()
            if (not owner or not owner.is_active or not users.is_admin(owner.user_id)
                    or owner.role not in {'admin', 'owner'}):
                raise PermissionError('owner_media_unavailable')
            if request['method'] == 'owner_image_permissions':
                from alphonse.agent_v2.owner_image_history import image_permissions
                if params.get('user') != owner.user_id:
                    raise PermissionError('owner_media_unavailable')
                if set(params) == {'user'}:
                    return image_permissions(db_path, owner.user_id)
                if (set(params) != {'user', 'address_id', 'enabled'} or type(params['enabled']) is not bool
                        or not isinstance(params['address_id'], str) or not 0 < len(params['address_id']) <= 240):
                    raise ValueError('owner_media_invalid')
                return image_permissions(db_path, owner.user_id,
                                         address_id=params['address_id'], enabled=params['enabled'])
            if request['method'] == 'preview_owner_voice':
                from alphonse.agent_v2.owner_media import preview_voice
                if (set(params) != {'lang', 'voice'} or params['lang'] not in ('es', 'en')
                        or not isinstance(params['voice'], str)):
                    raise ValueError('owner_media_invalid')
                return preview_voice(params['lang'], params['voice'])
            from alphonse.agent_v2.owner_image_history import read_image
            if (set(params) != {'user', 'event_id', 'position'} or params['user'] != owner.user_id
                    or not isinstance(params['event_id'], str) or not 0 < len(params['event_id']) <= 240
                    or type(params['position']) is not int or not 0 <= params['position'] < MAX_FILES):
                raise PermissionError('owner_media_unavailable')
            return read_image(db_path, owner.user_id, params['event_id'], params['position'])
        save = request['method'] == 'save_owner_media_settings'
        required = {'telegram_media', 'telegram_voice'}
        if (save and set(params) not in (required, required | {'telegram_voices'})) or (not save and params):
            raise ValueError('owner_media_invalid')
        return media_settings(db_path, values=params if save else None, include_voices=True)

    def _owner_ingress(self, connection, request):
        if not self.experimental_owner_ingress:
            raise PermissionError('owner_ingress_unavailable')
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        params = request.get('params')
        allowed_fields = {'prompt', 'attachments', 'reply_to_message_id', 'failed_request_message_id',
                          'separate_conversation', 'max_tool_actions',
                          'require_pending_question', 'pending_question_text', 'pending_question_revision'}
        if self.experimental_authority_ingress:
            allowed_fields |= {'message_id', 'authority_request_id'}
        if (not isinstance(params, dict) or 'prompt' not in params
                or set(params) - allowed_fields):
            raise ValueError('owner_ingress_payload_denied')
        if 'attachments' in params and (not isinstance(params['attachments'], list)
                or not getattr(self.daemon, 'experimental_owner_only', False) or self.experimental_authority_ingress):
            raise ValueError('owner_media_invalid')
        if 'separate_conversation' in params and (params['separate_conversation'] is not True
                or self.experimental_authority_ingress
                or not getattr(self.daemon, 'experimental_owner_only', False)
                or {'reply_to_message_id', 'failed_request_message_id'} & params.keys()):
            raise ValueError('owner_separate_conversation_payload_denied')
        if 'max_tool_actions' in params and params['max_tool_actions'] is None:
            raise ValueError('owner_action_limit_invalid')
        binding = None
        if self.experimental_authority_ingress:
            if any(not isinstance(params.get(key), str) or re.fullmatch(r'[0-9a-f]{32}', params[key]) is None
                   for key in ('message_id', 'authority_request_id')):
                raise ValueError('owner_authority_binding_invalid')
            binding = (params['message_id'], params['authority_request_id'])
        if ('reply_to_message_id' in params and
                (not isinstance(params['reply_to_message_id'], str)
                 or re.fullmatch(r'[0-9a-f]{32}', params['reply_to_message_id']) is None)):
            raise ValueError('owner_question_context_unavailable')
        require_pending_question = params.get('require_pending_question', False)
        if (type(require_pending_question) is not bool
                or require_pending_question != ('pending_question_text' in params)
                or (require_pending_question and 'reply_to_message_id' not in params)):
            raise ValueError('owner_question_context_unavailable')
        if ('pending_question_revision' in params
                and (not require_pending_question or params['pending_question_revision'] is None)):
            raise ValueError('owner_question_context_unavailable')
        if ('failed_request_message_id' in params and
                (not isinstance(params['failed_request_message_id'], str)
                 or re.fullmatch(r'[0-9a-f]{32}', params['failed_request_message_id']) is None
                 or 'reply_to_message_id' in params)):
            raise ValueError('owner_failure_reference_unavailable')
        uid = self._local_peer_uid(connection)
        if (getattr(self.daemon, 'experimental_owner_only', False) is True
                and not self.daemon.owner_processing_ready()):
            raise RuntimeError('owner_worker_unavailable')
        from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
        queue = self.daemon.runtime.queue
        if type(queue) is not SQLiteMessageQueue:
            raise PermissionError('owner_ingress_unavailable')
        return queue.enqueue_trusted_local_owner(prompt=params['prompt'], peer_uid=uid,
                    attachments=params.get('attachments'),
                    reply_to_message_id=params.get('reply_to_message_id'),
                    require_pending_question=require_pending_question,
                    pending_question_text=params.get('pending_question_text'),
                    pending_question_revision=params.get('pending_question_revision'),
                    failed_request_message_id=params.get('failed_request_message_id'), return_receipt=True,
                    separate_conversation=params.get('separate_conversation', False),
                    max_tool_actions=params.get('max_tool_actions'), _authority_binding=binding)

    def _legacy_notification_review(self, connection, request):
        """Review legacy deliveries as the authenticated local owner only."""
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        params = request.get('params')
        method = request.get('method')
        expected = set() if method == 'legacy_notification_list' else {'message_id', 'review_token'}
        if not isinstance(params, dict) or set(params) != expected:
            raise ValueError('legacy_notification_payload_denied')
        self._local_peer_uid(connection)
        users = self.daemon.runtime.user_store
        owner = users.admin_user()
        if (owner is None or owner.is_active is not True or owner.role not in ('admin', 'owner')
                or not users.is_admin(owner.user_id)):
            raise PermissionError('legacy_notification_owner_unavailable')
        outbox = self.daemon.runtime.outbox
        if method == 'legacy_notification_list':
            return {'items': outbox.list_legacy_tui_owner_items(owner.user_id)}
        if not isinstance(params['message_id'], str) or not isinstance(params['review_token'], str):
            raise ValueError('legacy_notification_payload_denied')
        return outbox.archive_legacy_tui_owner_item(owner.user_id, params['message_id'], params['review_token'])

    def _owner_commitments(self, connection, request):
        from .commitment_recovery import desktop_inventory, resolve, set_attention, set_visibility
        from .review_reminder import create_from_review
        operation = {
            'owner_commitment_review': desktop_inventory,
            'owner_commitment_visibility': set_visibility,
            'owner_commitment_resolve': resolve,
            'owner_commitment_attention': set_attention,
            'owner_commitment_reminder': create_from_review,
        }[request['method']]
        write = operation is not desktop_inventory
        params = request.get('params')
        expected = {'id', 'version', 'action', 'request_id'} if write else set()
        if operation is create_from_review:
            expected = {'id', 'version', 'message', 'due_at', 'request_id'}
        if operation is set_visibility:
            expected = {'action', 'items'}
        if (not isinstance(params, dict) or set(params) != expected or
                (operation is not set_visibility and not all(isinstance(v, str) and v for v in params.values()))):
            raise ValueError('recovery_payload_denied')
        owner = self.daemon.runtime.user_store.admin_user()
        if owner is None:
            raise PermissionError('recovery_forbidden')
        runtime, queue, actor = self._legacy_state_database(connection, dict(
            request, params={'actor_user_id': owner.user_id}))
        if not os.path.samefile(queue.db_path, runtime.schedule_store.db_path):
            raise PermissionError('recovery_unavailable')
        with queue._connect() as conn:
            conn.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            now = queue._owner_schedule_clock()
            return operation(conn, actor, now=now, **params)

    def _legacy_state_inventory(self, connection, request):
        """Return bounded owner-only counts; never replay or change stored work."""
        runtime, queue, actor = self._legacy_state_database(connection, request)
        from alphonse.agent_v2.core.messages.legacy_state_inventory import inspect_legacy_state
        try:
            same_schedule_db = os.path.samefile(queue.db_path, runtime.schedule_store.db_path)
        except (AttributeError, OSError, TypeError, ValueError):
            same_schedule_db = False
        result = inspect_legacy_state(queue.db_path, expected_owner=actor,
                                      include_schedules=same_schedule_db)
        return {'status': 'available', 'inventory': result} if result is not None else {'status': 'unavailable'}

    def _legacy_state_items(self, connection, request):
        """Return bounded owner-only metadata; never change or resume work."""
        runtime, queue, actor = self._legacy_state_database(connection, request)
        from alphonse.agent_v2.core.messages.legacy_state_items import inspect_legacy_items
        try:
            same_schedule_db = os.path.samefile(queue.db_path, runtime.schedule_store.db_path)
        except (AttributeError, OSError, TypeError, ValueError):
            same_schedule_db = False
        result = inspect_legacy_items(queue.db_path, expected_owner=actor, include_schedules=same_schedule_db)
        return {'status': 'available', 'items': result} if result is not None else {'status': 'unavailable'}

    def _legacy_state_database(self, connection, request):
        if not self.experimental_owner_ingress or getattr(self.daemon, 'experimental_owner_only', False) is not True:
            raise PermissionError('legacy_state_inventory_unavailable')
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        params = request.get('params')
        if (not isinstance(params, dict) or set(params) != {'actor_user_id'}
                or not isinstance(params['actor_user_id'], str) or not params['actor_user_id'].strip()):
            raise ValueError('legacy_state_inventory_payload_denied')
        if self._local_peer_uid(connection) != os.getuid():
            raise PermissionError('legacy_state_inventory_unavailable')
        from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
        runtime = self.daemon.runtime
        queue = getattr(runtime, 'queue', None)
        try:
            if (type(queue) is not SQLiteMessageQueue or queue.experimental_claim_fencing is not True
                    or not queue.db_path or queue.db_path == ':memory:'
                    or any(not os.path.samefile(queue.db_path, store.db_path) for store in
                           (runtime.user_store, runtime.question_store, runtime.outbox))):
                raise ValueError
        except (AttributeError, OSError, TypeError, ValueError):
            raise PermissionError('legacy_state_inventory_unavailable') from None
        return runtime, queue, params['actor_user_id']

    def _owner_cancel_schedule(self, connection, request):
        if (not self.experimental_owner_ingress or getattr(self.daemon, 'experimental_owner_only', False) is not True
                or request.get('version') != PROTOCOL_VERSION):
            raise PermissionError('owner_schedule_cancel_unavailable')
        params = request.get('params')
        if (not isinstance(params, dict) or set(params) != {'scheduled_task_id'}
                or not isinstance(params['scheduled_task_id'], str) or not params['scheduled_task_id'].strip()):
            raise ValueError('owner_schedule_cancel_payload_denied')
        self._local_peer_uid(connection)
        actor = self.daemon.runtime.user_store.admin_user()
        if actor is None or not self.daemon.runtime.user_store.is_admin(actor.user_id):
            raise PermissionError('owner_schedule_cancel_unavailable')
        return self.daemon.cancel_owner_schedule(actor_user_id=actor.user_id,
                                                  scheduled_task_id=params['scheduled_task_id'])

    def _owner_status(self, connection, request):
        if not self.experimental_owner_ingress:
            raise PermissionError('owner_status_unavailable')
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        params = request.get('params')
        if not isinstance(params, dict) or set(params) not in (set(), {'message_id'}):
            raise ValueError('owner_status_payload_denied')
        self._local_peer_uid(connection)
        if not params:
            reason = self.daemon.owner_processing_blocking_reason()
            return {'owner_only': getattr(self.daemon, 'experimental_owner_only', False) is True,
                    'processing_ready': reason is None,
                    'continuation_available': reason is None and getattr(self.daemon, '_continuation_experimental_enabled', False) is True,
                    'blocking_reason': reason,
                    'paused_legacy_requests': self.daemon.owner_paused_legacy_requests()}
        return self.daemon.owner_message_status_payload(params['message_id'])

    def _owner_stop_work(self, connection, request):
        readback = request.get('method') == 'experimental_owner_stop_readback'
        unavailable = 'owner_readback_stop_unavailable' if readback else 'owner_conversation_stop_unavailable'
        if (not self.experimental_owner_ingress or request.get('version') != PROTOCOL_VERSION
                or not isinstance(request.get('params'), dict) or set(request['params']) != {'message_id'}
                or not readback and not getattr(self.daemon, 'experimental_owner_only', False)):
            raise ValueError(unavailable)
        self._local_peer_uid(connection)
        message_id = request['params']['message_id']
        owner = self.daemon.runtime.user_store.admin_user()
        if (not isinstance(message_id, str) or re.fullmatch(r'[0-9a-f]{32}', message_id) is None
                or owner is None or owner.is_active is not True or owner.role not in {'admin', 'owner'}):
            raise PermissionError(unavailable)
        stop = self.daemon.stop_owner_mcp_readback if readback else self.daemon.stop_owner_conversation
        return stop(message_id, owner.user_id)

    def _owner_recovery_list(self, connection, request):
        if not self.experimental_owner_ingress:
            raise PermissionError('owner_recovery_unavailable')
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        params = request.get('params')
        if not isinstance(params, dict) or (params and (set(params) != {'include_triage'} or params['include_triage'] is not True)):
            raise ValueError('owner_recovery_payload_denied')
        self._local_peer_uid(connection)
        if params:
            return {'items': self.daemon.owner_recovery_list(include_triage=True)}
        return {'items': self.daemon.owner_recovery_list()}

    def _owner_recovery_triage(self, connection, request):
        if not self.experimental_owner_ingress:
            raise PermissionError('owner_recovery_triage_unavailable')
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        params = request.get('params')
        if not isinstance(params, dict):
            raise ValueError('owner_recovery_triage_payload_denied')
        fields = {'message_ids', 'dismissed'}
        if params.get('dismissed') is True:
            fields.add('expected_statuses')
        if set(params) != fields:
            raise ValueError('owner_recovery_triage_payload_denied')
        self._local_peer_uid(connection)
        return self.daemon.triage_owner_recovery(params['message_ids'], params['dismissed'],
                                                expected_statuses=params.get('expected_statuses'))

    def _desktop_household_context(self, connection, request):
        if (not self.experimental_owner_ingress or not self.daemon.experimental_owner_only
                or request.get('version') != PROTOCOL_VERSION or not self._accepting_handlers):
            raise PermissionError('household_context_access_denied')
        self._local_peer_uid(connection)
        from .household_context_settings import desktop_household_context

        return desktop_household_context(self.daemon.runtime.user_store, request.get('params'))

    def _owner_work_log(self, connection, request):
        if not self.experimental_owner_ingress:
            raise PermissionError('owner_work_log_unavailable')
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        params = request.get('params')
        if not isinstance(params, dict) or set(params) != {'message_id'}:
            raise ValueError('owner_work_log_unavailable')
        self._local_peer_uid(connection)
        from .core.intelligence.simple_loop.owner_work_log import owner_work_log
        try:
            message_id = params['message_id']
            log = owner_work_log(self.daemon.runtime.queue, message_id,
                                 mcp_service=getattr(self.daemon.runtime, 'mcp_management', None))
            service = getattr(self.daemon.runtime, 'owner_gmail_search_service', None)
            if service is not None and log['status'] == 'running' and log['activity']['pending_tool']:
                review = service.review_progress(message_id)
                if review is not None:
                    log['gmail_review'] = review
            return log
        except Exception:
            # Do not expose database paths or checkpoint content over IPC.
            raise ValueError('owner_work_log_unavailable') from None

    def _owner_integration_diagnostic(self, connection, request):
        from alphonse.agent_v2.core.intelligence.simple_loop import owner_diagnostic_history

        if (not self.experimental_owner_ingress or not self.daemon.experimental_owner_only
                or request.get('version') != PROTOCOL_VERSION or not self._accepting_handlers):
            raise PermissionError('integration_diagnostic_action_unavailable')
        self._local_peer_uid(connection)
        params = request.get('params')
        owner = self.daemon.runtime.user_store.admin_user()
        if (not isinstance(params, dict) or set(params) != {'user', 'action_id'}
                or not isinstance(params['action_id'], str) or owner is None or not owner.is_active
                or owner.role not in {'owner', 'admin'} or owner.user_id != params['user']):
            raise PermissionError('integration_diagnostic_action_unavailable')
        if request['method'] == 'desktop_integration_diagnostic_cancel':
            return owner_diagnostic_history.cancel(self.daemon.runtime.queue, owner.user_id, params['action_id'])
        return owner_diagnostic_history.run_action(self.daemon.runtime, owner.user_id, params['action_id'],
            run_id=self.daemon.daemon_id, accepting=lambda: self._accepting_handlers)

    def _owner_gmail_approval(self, connection, request):
        if not self.experimental_owner_ingress or not self.daemon.experimental_owner_only:
            raise PermissionError('owner_gmail_approval_unavailable')
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        self._local_peer_uid(connection)
        owner = self.daemon.runtime.user_store.admin_user()
        service = self.daemon.runtime.owner_gmail_search_service
        if owner is None or not owner.is_active or owner.role not in ('owner', 'admin') or service is None:
            raise PermissionError('owner_gmail_approval_unavailable')
        params = request.get('params')
        if request['method'] == 'owner_gmail_approval_list':
            if params != {}:
                raise ValueError('owner_gmail_approval_payload_denied')
            return {'items': service.approvals.list(owner.user_id)}
        if (not isinstance(params, dict) or set(params) != {'approval_id', 'choice'}
                or not isinstance(params['approval_id'], str) or not re.fullmatch(r'[0-9a-f]{32}', params['approval_id'])
                or params['choice'] not in ('ALLOW_ONCE', 'ALLOW_TOOL_ALWAYS', 'DENY_ONCE')):
            raise ValueError('owner_gmail_approval_payload_denied')
        service.approvals.choose(owner.user_id, params['approval_id'], params['choice'])
        return {'status': 'accepted'}

    def _owner_continuation(self, connection, request):
        if (not self.experimental_owner_ingress or not getattr(self.daemon, 'experimental_owner_only', False)
                or not getattr(self.daemon, '_continuation_experimental_enabled', False)):
            raise PermissionError('owner_continuation_unavailable')
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        params = request.get('params')
        self._local_peer_uid(connection)
        if request.get('method') == 'experimental_owner_continuation_list':
            if params != {}:
                raise ValueError('owner_continuation_payload_denied')
            return {'items': self.daemon.owner_continuation_list()}
        if (not isinstance(params, dict) or set(params) != {'message_id', 'checkpoint_version', 'approve'}
                or not isinstance(params['message_id'], str)
                or type(params['checkpoint_version']) is not int or params['checkpoint_version'] < 1
                or type(params['approve']) is not bool):
            raise ValueError('owner_continuation_payload_denied')
        return self.daemon.owner_continuation_choose(params['message_id'], params['checkpoint_version'], params['approve'])

    def _owner_continuation_settings(self, connection, request):
        if not self.experimental_owner_ingress or not getattr(self.daemon, 'experimental_owner_only', False):
            raise PermissionError('owner_continuation_unavailable')
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        self._local_peer_uid(connection)
        params = request.get('params')
        if request.get('method') == 'get_owner_continuation_settings':
            if params != {}:
                raise ValueError('owner_continuation_payload_denied')
            return self.daemon.owner_continuation_settings()
        return self.daemon.set_owner_continuation_settings(params)

    def _owner_abandon(self, connection, request):
        if not self.experimental_owner_ingress:
            raise PermissionError('owner_abandon_unavailable')
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        params = request.get('params')
        if not isinstance(params, dict) or set(params) != {'message_id'}:
            raise ValueError('owner_abandon_payload_denied')
        self._local_peer_uid(connection)
        return self.daemon.abandon_owner_message(params['message_id'])

    def _owner_take_draft(self, connection, request):
        # The OS peer and server-held checkpoint identify authority; a client
        # cannot supply an actor, claim receipt, destination, or draft bytes.
        if not self.experimental_owner_ingress:
            raise PermissionError('owner_desktop_pickup_unavailable')
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        params = request.get('params')
        if not isinstance(params, dict) or set(params) != {'message_id'}:
            raise ValueError('owner_desktop_pickup_payload_denied')
        self._local_peer_uid(connection)
        from .core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerDesktopSourcesWithheld

        try:
            return self.daemon.take_owner_desktop_draft(params['message_id'])
        except OwnerDesktopSourcesWithheld:
            return self.daemon.owner_message_status_payload(params['message_id'])

    def _owner_questions(self, connection, request):
        if not self.experimental_owner_ingress:
            raise PermissionError('owner_question_context_unavailable')
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        params = request.get('params')
        self._local_peer_uid(connection)
        if request.get('method') == 'experimental_owner_questions' and params == {}:
            return {'questions': self.daemon.owner_delivered_questions()}
        if (request.get('method') == 'experimental_owner_dismiss_question' and isinstance(params, dict)
                and set(params) == {'message_id'} and isinstance(params['message_id'], str)):
            return self.daemon.dismiss_owner_delivered_question(params['message_id'])
        raise ValueError('owner_question_context_unavailable')

    def _owner_ack_draft(self, connection, request):
        if not self.experimental_owner_ingress:
            raise PermissionError('owner_desktop_ack_unavailable')
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        params = request.get('params')
        if not isinstance(params, dict) or set(params) != {'message_id', 'acknowledgement_token'}:
            raise ValueError('owner_desktop_ack_payload_denied')
        self._local_peer_uid(connection)
        from .core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerDesktopSourcesWithheld

        try:
            self.daemon.acknowledge_owner_desktop_draft(params['message_id'], params['acknowledgement_token'])
        except OwnerDesktopSourcesWithheld:
            return self.daemon.owner_message_status_payload(params['message_id'])
        return {'status': 'client_acknowledged'}

    @staticmethod
    def _local_peer_uid(connection):
        # The owner-only Unix socket and kernel peer identity authenticate the
        # local OS principal. Payload user/actor fields are never credentials.
        import struct
        if hasattr(connection, 'getpeereid'):
            uid, _ = connection.getpeereid()
        elif sys.platform == 'darwin':
            # CPython on macOS exposes LOCAL_PEERCRED but not getpeereid.
            # Use the OS getpeereid function rather than trusting a payload UID.
            import ctypes
            libc = ctypes.CDLL(None, use_errno=True)
            getpeereid = libc.getpeereid
            getpeereid.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]
            getpeereid.restype = ctypes.c_int
            peer_uid, peer_gid = ctypes.c_uint(), ctypes.c_uint()
            if getpeereid(connection.fileno(), ctypes.byref(peer_uid), ctypes.byref(peer_gid)) != 0:
                raise PermissionError('management_peer_auth_failed')
            uid = peer_uid.value
        elif hasattr(socket, 'SO_PEERCRED'):
            _, uid, _ = struct.unpack('3i', connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        else:
            raise PermissionError('management_peer_auth_unavailable')
        if uid != os.getuid():
            raise PermissionError('management_peer_denied')
        return uid

    def _mcp_management(self, connection, request):
        from alphonse.agent_v2.integrations.mcp_client import McpError

        self._local_peer_uid(connection)
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        params = request.get('params')
        if not isinstance(params, dict) or set(params) - {'action', 'values'}:
            raise ValueError('mcp_management_payload_invalid')
        action, values = params.get('action'), params.get('values', {})
        if not isinstance(action, str) or not isinstance(values, dict):
            raise ValueError('mcp_management_payload_invalid')
        runtime = self.daemon.runtime
        if getattr(self.daemon, 'experimental_owner_only', False):
            owner = runtime.user_store.admin_user()
            try:
                same_database = os.path.samefile(runtime.user_store.db_path, runtime.integration_store.db_path)
            except (OSError, TypeError, ValueError):
                same_database = False
            if owner is None or not same_database:
                raise PermissionError('mcp_admin_required')
            actor = owner.user_id
        else:
            actor = runtime.user
        service = runtime.mcp_management

        def guard():
            if not self._accepting_handlers:
                raise McpError('mcp_server_unavailable')

        guard()
        allowed = set(values)
        try:
            if action == 'list' and not values:
                return service.list(actor)
            if action == 'prepare' and {'endpoint'} <= allowed <= {'endpoint', 'display_name', 'server_id', 'bearer_token'}:
                return service.prepare(actor, **values, guard=guard)
            if allowed == {'draft_id'}:
                if action == 'status':
                    return service.status(actor, **values)
                if action == 'open_signin':
                    return service.open_signin(actor, **values, guard=guard)
                if action == 'cancel':
                    return service.cancel(actor, **values)
            if action == 'commit' and allowed == {'draft_id', 'tool_names'}:
                return service.commit(actor, **values, guard=guard)
            if action == 'refresh_tools' and allowed == {'server_id', 'revision'}:
                return service.refresh_tools(actor, **values, guard=guard)
            if ((action in {'pause', 'resume', 'remove'} and allowed == {'server_id', 'revision'})
                    or (action == 'update_tools'
                        and allowed == {'server_id', 'revision', 'tool_names'})):
                return service.change(actor, action, **values, guard=guard)
        except McpError:
            raise
        except PermissionError:
            raise PermissionError('mcp_admin_required') from None
        except Exception:
            # SQLite, networking and browser errors may contain private URLs.
            raise McpError('mcp_server_unavailable') from None
        raise ValueError('mcp_management_payload_invalid')

    def _optional_management(self, connection, request):
        from alphonse.agent_v2.accounts import (
            AccountSession, CALENDAR_WRITE_OPERATION, GMAIL_CONTENT_OPERATION, OUTLOOK_INBOX_OPERATION,
            OUTLOOK_INBOX_RESOURCE, exact_calendar_id, exact_gmail_label_id,
        )
        self._local_peer_uid(connection)
        params = request.get('params', {})
        if not isinstance(params, dict) or set(params) - {'action', 'values'}:
            raise ValueError('management_identity_payload_denied')
        if request.get('version') != PROTOCOL_VERSION:
            raise ValueError('daemon_protocol_version_unsupported')
        owner_only = getattr(self.daemon, 'experimental_owner_only', False) is True
        if owner_only:
            users = self.daemon.runtime.user_store
            try:
                if not os.path.samefile(users.db_path, self.daemon.runtime.integration_store.db_path):
                    raise PermissionError('management_owner_database_unavailable')
            except (OSError, AttributeError, TypeError, ValueError):
                raise PermissionError('management_owner_database_unavailable') from None
            owner = users.admin_user()
            if (owner is None or owner.is_active is not True or owner.role not in ('admin', 'owner')
                    or not users.is_admin(owner.user_id)):
                raise PermissionError('management_owner_unavailable')
            session = AccountSession(owner.user_id)
        else:
            session = AccountSession(self.daemon.runtime.user)
        action = params.get('action')
        values = params.get('values', {})
        if not isinstance(action, str) or not isinstance(values, dict):
            raise ValueError('management_values_invalid')
        if '_desktop_recovery' in values:
            raise ValueError('management_values_invalid')
        diagnostic_id = values.get('diagnostic_action_id')
        if 'diagnostic_action_id' in values:
            if (not isinstance(diagnostic_id, str) or not re.fullmatch(r'[0-9a-f]{32}', diagnostic_id)
                    or not owner_only or not self.experimental_owner_ingress
                    or action not in {'save_grant', 'refresh_gmail_access', 'begin'}):
                raise PermissionError('integration_diagnostic_action_unavailable')
            values = {key: value for key, value in values.items() if key != 'diagnostic_action_id'}
        if action in {'calendar_edit_propose', 'calendar_edit_reviews', 'calendar_edit_commit', 'calendar_edit_cancel',
                      'calendar_edit_receipts'}:
            if not owner_only:
                raise PermissionError('calendar_edit_owner_desktop_required')
            service = self.daemon.runtime.integration_management.calendar_edits

            def guard():
                if not self._accepting_handlers:
                    raise PermissionError('calendar_edit_daemon_stopping')

            guard()
            if action == 'calendar_edit_propose':
                expected = {'connection_id', 'grant_id', 'calendar_id', 'event_id', 'fields'}
                if not expected <= values.keys() <= expected | {'recurrence_scope', 'review_minutes'}:
                    raise ValueError('calendar_edit_payload_invalid')
                return service.propose(session, **values, guard=guard)
            if action == 'calendar_edit_reviews' and not values:
                return service.reviews(session)
            if action == 'calendar_edit_receipts' and set(values) == {'local_date'}:
                return service.receipts(session, **values)
            if action == 'calendar_edit_commit' and set(values) in ({'review_token'}, {'review_token', 'notification_level'}):
                return service.commit(session, **values, guard=guard)
            if action == 'calendar_edit_cancel' and set(values) == {'review_token'}:
                return service.cancel(session, **values)
            raise ValueError('calendar_edit_payload_invalid')
        operations = values.get('operations')
        outlook_grant = operations == [OUTLOOK_INBOX_OPERATION]
        outlook_begin = (values.get('provider') == 'microsoft'
                         and values.get('capabilities') == [OUTLOOK_INBOX_OPERATION])
        calendar_write_begin = (values.get('provider') == 'google'
                                and values.get('capabilities') == [CALENDAR_WRITE_OPERATION])
        attempt_action = action in {'oauth_attempt_status', 'cancel_oauth_attempt'}
        if owner_only:
            if action not in {'catalog', 'begin', 'save_grant', 'revoke_grant', 'pause', 'disconnect',
                              'retry_deletion', 'refresh_gmail_access', 'refresh_outlook_inbox_access', 'list_gmail_labels',
                              'oauth_attempt_status', 'cancel_oauth_attempt', 'set_gmail_telegram_delivery'}:
                raise PermissionError('owner_only_account_action_unavailable')
            if action == 'catalog' and values:
                raise ValueError('management_values_invalid')
            google_begin = (values.get('provider') == 'google'
                            and values.get('capabilities') in (['mail_read'], ['calendar_read']))
            if action == 'begin' and not (google_begin or calendar_write_begin or outlook_begin):
                raise PermissionError('owner_only_account_scope_unavailable')
            if action == 'save_grant':
                resources = values.get('resources')
                inbox = operations == ['mail_read'] and resources == ['INBOX']
                gmail_content = (operations == [GMAIL_CONTENT_OPERATION] and isinstance(resources, list)
                                 and len(resources) == 1 and exact_gmail_label_id(resources[0]))
                calendar = (operations in (['calendar_read'], [CALENDAR_WRITE_OPERATION]) and isinstance(resources, list)
                            and len(resources) == 1 and exact_calendar_id(resources[0]))
                outlook = outlook_grant and resources == [OUTLOOK_INBOX_RESOURCE]
                if (not (inbox or gmail_content or calendar or outlook) or values.get('beneficiary_user_id') != owner.user_id
                        or values.get('recipient_user_ids') != [owner.user_id] or values.get('project_id') is not None):
                    raise PermissionError('owner_only_account_scope_unavailable')
            if action == 'revoke_grant':
                grant_id = values.get('grant_id')
                with self.daemon.runtime.integration_store._connect() as db:
                    row = db.execute('SELECT connection_id FROM v2_account_grants WHERE grant_id=?', (grant_id,)).fetchone()
                grant_record = self.daemon.runtime.integration_store.get(row['connection_id']) if row is not None else None
                if (grant_record is None or not (grant_record.provider_key == 'google'
                        or (grant_record.provider_key == 'microsoft'
                            and grant_record.connection.get('capabilities') == [OUTLOOK_INBOX_OPERATION]))
                        or grant_record.connection.get('owner_user_id') != owner.user_id):
                    raise PermissionError('owner_only_account_scope_unavailable')
            if action in {'begin', 'save_grant', 'pause', 'disconnect', 'retry_deletion', 'list_gmail_labels'}:
                connection_id = values.get('connection_id')
                record = self.daemon.runtime.integration_store.get(connection_id) if isinstance(connection_id, str) else None
                if record is not None:
                    connection = record.connection
                    outlook_record = record.provider_key == 'microsoft' and (
                        connection.get('capabilities') == [OUTLOOK_INBOX_OPERATION]
                        or (connection.get('provider_subject', '').startswith('pending:')
                            and connection.get('capabilities') == []))
                    if (connection.get('owner_user_id') != owner.user_id
                            or (action == 'save_grant' and outlook_grant != outlook_record)
                            or (action == 'begin' and outlook_begin != outlook_record)
                            or (record.provider_key != 'google' and (not outlook_record or action == 'list_gmail_labels'))):
                        raise PermissionError('owner_only_account_scope_unavailable')
                if (action == 'begin' and record is not None and record.connection.get('capabilities')
                        and record.connection['capabilities'] != values.get('capabilities')):
                    # A narrow reconnect would silently replace broader consent.
                    raise PermissionError('owner_only_combined_account_reconnect_unavailable')
        oauth = self.daemon.optional_accounts(session)
        if attempt_action:
            if not owner_only or set(values) != {'provider', 'attempt_id'}:
                raise PermissionError('owner_only_account_scope_unavailable')
            return getattr(oauth, action)(session, **values)
        if owner_only and action == 'refresh_gmail_access' and diagnostic_id is None:
            return oauth.refresh_gmail_access(session, **values)
        if owner_only and action == 'refresh_outlook_inbox_access':
            return oauth.refresh_outlook_inbox_access(session, **values)
        management = self.daemon.runtime.integration_management
        management.oauth = oauth
        if action == 'begin':
            from alphonse.agent_v2.integrations.oauth_loopback import OAuthLoopback
            # A previously accepted request must not create a new callback
            # listener after shutdown has begun.
            with self._quiescence:
                if not self._accepting_handlers:
                    raise RuntimeError('daemon_stopping')
                if not hasattr(self, '_oauth_loopback'):
                    self._oauth_loopback = OAuthLoopback(oauth)
                self._oauth_loopback.start(values['provider'])
        # Callback exchange is accepted only by the loopback listener, never raw IPC.
        if action == 'complete':
            raise PermissionError('oauth_callback_transport_required')
        if diagnostic_id is not None:
            return self._diagnostic_maintenance(session, action, values, diagnostic_id, oauth)
        if owner_only and (action in {'list_gmail_labels', 'set_gmail_telegram_delivery'}
                or action == 'begin' and (outlook_begin or calendar_write_begin)
                or (action == 'save_grant' and (calendar or operations == [GMAIL_CONTENT_OPERATION] or outlook_grant))):
            return management.request(session, action, values, channel='owner_desktop')
        if owner_only and action == 'catalog':
            result = management.request(session, action, values, channel='owner_desktop')
            result['owner_gmail_setup_only'] = True
            result['owner_google_setup_only'] = True
            result['owner_gmail_content_setup'] = True
            result['owner_gmail_label_setup'] = True
            result['owner_outlook_inbox_setup'] = True
            supported = {'google': ('mail_read', 'calendar_read', CALENDAR_WRITE_OPERATION),
                         'microsoft': (OUTLOOK_INBOX_OPERATION,)}
            result['providers'] = [
                dict(provider=provider['provider'], capabilities=[
                    capability for capability in supported[provider['provider']] if capability in provider['capabilities']])
                for provider in result['providers']
                if set(supported.get(provider['provider'], ())).intersection(provider['capabilities'])
            ]
            result['connections'] = [
                item for item in result['connections']
                if item['provider'] == 'google' or (item['provider'] == 'microsoft'
                    and item.get('capabilities') in ([], [OUTLOOK_INBOX_OPERATION]))
            ]
            connection_ids = {item['connection_id'] for item in result['connections']}
            result['grants'] = [grant for grant in result['grants'] if grant['connection_id'] in connection_ids]
            return result
        return management.request(session, action, values)

    def _diagnostic_maintenance(self, session, action, values, action_id, oauth):
        from alphonse.agent_v2.core.intelligence.simple_loop import owner_diagnostic_history as diagnostics

        queue = self.daemon.runtime.queue
        owner = session.actor_user_id
        if (not self._accepting_handlers or not queue.experimental_claim_fencing
                or not os.path.samefile(queue.db_path, self.daemon.runtime.integration_store.db_path)):
            raise PermissionError('integration_diagnostic_action_unavailable')
        diagnostics.begin_maintenance(queue, owner, action_id, action, values)

        def settle(confirmed, grant_id=None):
            diagnostics.finish_maintenance(queue, owner, action_id, confirmed=confirmed, grant_id=grant_id)

        def guard():
            if not self._accepting_handlers:
                raise PermissionError('integration_diagnostic_action_unavailable')
            diagnostics.guard_reconnect(queue, owner, action_id)

        try:
            if action == 'begin':
                return oauth.begin(session, **values, _desktop_recovery=(guard, settle))
            if action == 'refresh_gmail_access':
                result = oauth.refresh_gmail_access(session, **values)
                settle(result.get('access_token_status') == 'current')
                return result
            result = self.daemon.runtime.integration_management.request(
                session, action, values, channel='owner_diagnostic')
            settle(True, result['grant_id'])
            return result
        except Exception:
            settle(False)
            raise

    def _dispatch(self, request: Any, *, agenda_peer_verified: bool = False,
                  desktop_private_verified: bool = False, work_dashboard_peer_verified: bool = False) -> dict[str, Any]:
        if not isinstance(request, dict):
            raise ValueError("daemon_request_object_required")
        version = request.get("version")
        if version is not None and int(version) != PROTOCOL_VERSION:
            raise ValueError(f"daemon_protocol_version_unsupported: {version}")
        method = str(request.get("method") or "").strip()
        params = request.get("params") if isinstance(request.get("params"), dict) else {}
        if (getattr(self.daemon, 'experimental_owner_only', False) is True
                and method in {'desktop_ack_delivery', 'answer_question', 'cancel_question', 'a2ui_action',
                               'publish_event', 'register_event_worker', 'create_event_automation',
                               'retry_occurrence', 'resume_schedule', 'approve_access_request',
                               'save_telegram_integration', 'save_discord_integration'}):
            raise RuntimeError('owner_only_operation_unavailable')
        if method == "ping":
            ready = {"service": "alphonse-v2-daemon", "status": "ready"}
            from .desktop_views import OWNER_VIEWS, watch_enabled
            if (set(params) == {"watch"} and watch_enabled(params["watch"])
                    and (params["watch"] not in OWNER_VIEWS or self._owner_views_enabled())):
                with self._quiescence:
                    if self._accepting_handlers:
                        self._desktop_watches.start(self.socket_path)
                        ready["reminder_watch" if params["watch"] == "reminders" else "view_watch"] = 1
            return ready
        if method == "runtime_identity":
            if params:
                raise ValueError('runtime_identity_payload_denied')
            return self.daemon.runtime_identity()
        if method == "get_trusted_local_bash_settings":
            if params:
                raise ValueError('trusted_local_bash_setting_invalid')
            return self.daemon.trusted_local_bash_settings()
        if method == "set_trusted_local_bash_settings":
            if set(params) != {'enabled'} or type(params['enabled']) is not bool:
                raise ValueError('trusted_local_bash_setting_invalid')
            return self.daemon.set_trusted_local_bash_settings(params['enabled'])
        if method == "status":
            runtime = self.daemon.runtime
            status_error = ""
            try:
                due_count = len(runtime.schedule_store.due_tasks())
            except Exception as exc:
                due_count = -1
                status_error = f"schedule_status: {type(exc).__name__}: {exc}"
            try:
                queue_size = runtime.queue.size()
            except Exception as exc:
                queue_size = -1
                status_error = status_error or f"queue_status: {type(exc).__name__}: {exc}"
            try:
                outbound_queue_size = len(runtime.outbox.list_pending(limit=1000))
            except Exception as exc:
                outbound_queue_size = -1
                status_error = status_error or f"outbox_status: {type(exc).__name__}: {exc}"
            queue_counts = getattr(runtime.queue, "status_counts", lambda: {})()
            outbox_counts = getattr(runtime.outbox, "status_counts", lambda: {})()
            recovery_counts = None
            if self.experimental_owner_ingress and getattr(self.daemon, 'experimental_owner_only', False) is True:
                from .commitment_recovery import inventory
                try:
                    owner = runtime.user_store.admin_user()
                    if owner and all(os.path.samefile(runtime.queue.db_path, store.db_path)
                                     for store in (runtime.user_store, runtime.schedule_store, runtime.outbox)):
                        with runtime.queue._connect() as conn:
                            conn.execute('BEGIN')
                            review = inventory(conn, owner.user_id, now=runtime.queue._owner_schedule_clock())
                            recovery_counts = review['counts']
                        outbound_queue_size = recovery_counts['pending']
                        due_count = recovery_counts['due']
                        outbox_counts = {**outbox_counts, **review['outbound_counts']}
                except Exception as exc:
                    status_error = status_error or f"commitment_status: {type(exc).__name__}"
            db_path = str(getattr(runtime.user_store, "db_path", ":memory:"))
            persistence = storage_metrics(db_path) if db_path != ":memory:" else {"database_path": ":memory:"}
            processor_thread = getattr(self.daemon, "_processor_thread", None)
            return {
                "service": "alphonse-v2-daemon",
                "daemon_id": getattr(self.daemon, "daemon_id", ""),
                "queue_size": queue_size,
                "outbound_queue_size": outbound_queue_size,
                "inbound_counts": dict(queue_counts) if isinstance(queue_counts, dict) else {},
                "outbound_counts": dict(outbox_counts) if isinstance(outbox_counts, dict) else {},
                "active_work": self.daemon.active_work(),
                "activity": self.daemon.activity_status(),
                "due_schedules": due_count,
                "commitment_counts": recovery_counts,
                "processor_alive": bool(processor_thread is not None and processor_thread.is_alive()),
                "last_processor_error": str(getattr(self.daemon, "_last_processor_error", "") or ""),
                "status_error": status_error,
                "scheduler": self.daemon.scheduler.stats.__dict__,
                "persistence": persistence,
                "intelligence_engine": runtime.intelligence_engine_settings_store.get().to_dict(),
            }
        if method == "stop":
            threading.Thread(target=self.daemon.stop, name="alphonse-v2-stop", daemon=True).start()
            return {"status": "stopping"}
        if method == "trigger_killswitch":
            return self.daemon.trigger_killswitch(
                actor_user_id=str(params.get("actor_user_id") or ""),
                source={"integration_id": "desktop", "provider_key": "desktop"},
            )
        if method == "decision_context":
            return self.daemon.decision_context(
                actor_user_id=str(params.get("actor_user_id") or ""),
                task_id=str(params.get("task_id") or ""),
                decision_id=str(params.get("decision_id") or ""),
                source_id=str(params.get("source_id") or ""),
            )
        if method == "events":
            return {"events": self.daemon.pop_activity_events()}
        if method == "desktop_poll":
            return self.daemon.poll_desktop(
                client_id=str(params.get("client_id") or "desktop"),
                user=str(params.get("user") or "local"),
                project_id=str(params.get("project_id") or ""),
                local_date=str(params.get("local_date") or ""),
                after_sequence=int(params.get("after_sequence") or 0),
                after_ui_sequence=int(params.get("after_ui_sequence") or 0),
                daemon_id=str(params.get("daemon_id") or ""),
                client_capabilities=params.get("client_capabilities") if isinstance(params.get("client_capabilities"), dict) else {},
                limit=int(params.get("limit") or 100),
            )
        if method == "desktop_widget_context":
            if set(params) - {"user", "widget_ids"} or not isinstance(params.get("user"), str):
                raise ValueError("desktop_widget_context_payload_denied")
            user = self.daemon._question_actor(params["user"])
            return {
                "daemon_id": self.daemon.daemon_id,
                "widget_context": self.daemon.desktop_widget_context(user, params.get("widget_ids")),
            }
        if method == "desktop_ack_delivery":
            return {
                "acknowledged": self.daemon.acknowledge_desktop_delivery(
                    client_id=str(params.get("client_id") or "desktop"),
                    outbox_message_id=str(params.get("outbox_message_id") or ""),
                    **({"attempt_count": params["attempt_count"]} if "attempt_count" in params else {}),
                )
            }
        if method == "desktop_conversation_history":
            return {
                "messages": self.daemon.desktop_conversation_history(
                    user=str(params.get("user") or "local"),
                    project_id=str(params.get("project_id") or ""),
                    local_date=str(params.get("local_date") or ""),
                    limit=int(params.get("limit") or 100),
                    **({'include_verified_private_cards': True} if desktop_private_verified else {}),
                ),
                **({'private_cards_checked': True} if desktop_private_verified else {}),
            }
        if method == "desktop_mark_project_seen":
            through = params.get("through_sequence")
            return self.daemon.mark_desktop_project_seen(
                user=str(params.get("user") or "local"),
                project_id=str(params.get("project_id") or ""),
                through_sequence=int(through) if through is not None else None,
            )
        if method == "desktop_mark_conversation_seen":
            through = params.get("through_sequence")
            return self.daemon.mark_desktop_project_seen(
                user=str(params.get("user") or "local"),
                local_date=str(params.get("local_date") or ""),
                through_sequence=int(through) if through is not None else None,
            )
        if method == "restart_integrations":
            self.daemon.restart_integrations()
            return {"status": "restarted"}
        if method == "inference_settings":
            return {"settings": self.daemon.runtime.inference_settings_store.get().to_dict()}
        if method == "inference_providers":
            from alphonse.agent_v2.inference_settings import inference_provider_descriptors
            from alphonse.agent_v2.inference_settings import provider_status

            return {
                "providers": [
                    provider_status(descriptor.provider_key)
                    for descriptor in inference_provider_descriptors()
                ]
            }
        if method == "inference_models":
            from alphonse.agent_v2.inference_settings import provider_status

            provider_key = str(params.get("provider_key") or "").strip()
            return provider_status(provider_key)
        if method == "set_inference_settings":
            settings = self.daemon.update_inference_settings(
                provider_key=str(params.get("provider_key") or ""),
                model_id=str(params.get("model_id") or ""),
            )
            return {"settings": settings}
        if method == "agent_config_documents":
            return {"documents": self.daemon.list_agent_config()}
        if method == "read_agent_config":
            return {"document": self.daemon.read_agent_config(str(params.get("file_name") or ""))}
        if method == "save_agent_config":
            return {
                "document": self.daemon.save_agent_config(
                    str(params.get("file_name") or ""),
                    str(params.get("content") or ""),
                )
            }
        if method == "onboarding_status":
            return self.daemon.onboarding_status()
        if method == "onboard":
            return self.daemon.onboard(display_name=str(params.get("display_name") or ""), workspace_root=str(params.get("workspace_root") or ""), users_root=str(params.get("users_root") or ""), import_v1=bool(params.get("import_v1")))
        if method == "current_user":
            return self.daemon.current_user()
        if method == "settings":
            return self.daemon.settings()
        if method == "save_settings":
            mirror = params.get("mirror_automation_messages_to_preferred_channel")
            return self.daemon.save_settings(
                actor_user_id=str(params.get("actor_user_id") or ""),
                workspace_root=str(params.get("workspace_root") or ""),
                timezone_name=str(params.get("timezone") or ""),
                mirror_automation_messages_to_preferred_channel=bool(mirror) if mirror is not None else None,
            )
        if method == "timezone_settings":
            return self.daemon.timezone_settings(actor_user_id=str(params.get("actor_user_id") or ""))
        if method == "save_timezone_settings":
            return self.daemon.save_timezone_settings(actor_user_id=str(params.get("actor_user_id") or ""), timezone_name=str(params.get("timezone") or ""))
        if method == "memory_settings":
            return {"settings": self.daemon.memory_settings(actor_user_id=str(params.get("actor_user_id") or ""))}
        if method == "save_memory_settings":
            return {"settings": self.daemon.save_memory_settings(actor_user_id=str(params.get("actor_user_id") or ""), values=dict(params.get("values") or {}))}
        if method == "system_one_settings":
            return {"settings": self.daemon.system_one_settings(actor_user_id=str(params.get("actor_user_id") or ""))}
        if method == "save_system_one_settings":
            return {"settings": self.daemon.save_system_one_settings(actor_user_id=str(params.get("actor_user_id") or ""), values=dict(params.get("values") or {}))}
        if method == "intelligence_engine_settings":
            return {"settings": self.daemon.intelligence_engine_settings(actor_user_id=str(params.get("actor_user_id") or ""))}
        if method == "save_intelligence_engine_settings":
            return {"settings": self.daemon.save_intelligence_engine_settings(actor_user_id=str(params.get("actor_user_id") or ""), values=dict(params.get("values") or {}))}
        if method == "legacy_skill_migration":
            location = params.get("location")
            if location is not None and not isinstance(location, dict):
                raise ValueError("legacy_location_invalid")
            return self.daemon.legacy_skill_migration(actor_user_id=str(params.get("actor_user_id") or ""), operation=str(params.get("operation") or "preview"), artifact_id=str(params.get("artifact_id") or ""), review_token=str(params.get("review_token") or ""), instructions=str(params.get("instructions") or ""), location=location)
        if method in {"artifacts", "relocate_artifact", "reconcile_artifacts", "update_artifact", "set_artifact_enabled", "delete_artifact", "unassigned_artifacts", "attach_artifact_to_skill"}:
            raise ValueError("artifact_catalog_retired: use legacy_skill_migration preview/apply/rollback; no files were changed")
        if method == "skills_overview":
            return self.daemon.list_skills_overview(actor_user_id=str(params.get("actor_user_id") or ""))
        if method == "skills":
            return self.daemon.list_skills_workspace(actor_user_id=str(params.get("actor_user_id") or ""), skill_id=str(params.get("skill_id") or ""))
        if method == "skill_appearance":
            return self.daemon.skill_appearance(actor_user_id=str(params.get("actor_user_id") or ""), skill_id=str(params.get("skill_id") or ""))
        if method == "set_skill_appearance":
            return self.daemon.set_skill_appearance(actor_user_id=str(params.get("actor_user_id") or ""), skill_id=str(params.get("skill_id") or ""), preset=str(params.get("preset") or ""))
        if method == "create_skill":
            return {"skill": self.daemon.create_skill(actor_user_id=str(params.get("actor_user_id") or ""), name=str(params.get("name") or ""), description=str(params.get("description") or ""), instructions=str(params.get("instructions") or ""))}
        if method == "update_skill":
            return {"skill": self.daemon.update_skill(actor_user_id=str(params.get("actor_user_id") or ""), skill_id=str(params.get("skill_id") or ""), description=str(params.get("description") or ""))}
        if method == "read_skill_file":
            return self.daemon.read_skill_file(actor_user_id=str(params.get("actor_user_id") or ""), skill_id=str(params.get("skill_id") or ""), path=str(params.get("path") or ""))
        if method == "customize_skill":
            return {"skill": self.daemon.customize_skill(actor_user_id=str(params.get("actor_user_id") or ""), skill_id=str(params.get("skill_id") or ""))}
        if method == "write_skill_file":
            return self.daemon.write_skill_file(actor_user_id=str(params.get("actor_user_id") or ""), skill_id=str(params.get("skill_id") or ""), path=str(params.get("path") or ""), content=str(params.get("content") or ""))
        if method == "delete_skill_file":
            return self.daemon.delete_skill_file(actor_user_id=str(params.get("actor_user_id") or ""), skill_id=str(params.get("skill_id") or ""), path=str(params.get("path") or ""))
        if method == "add_skill_file":
            return self.daemon.add_skill_file(actor_user_id=str(params.get("actor_user_id") or ""), skill_id=str(params.get("skill_id") or ""), source_path=str(params.get("source_path") or ""))
        if method == "install_skill":
            return {"skill": self.daemon.install_skill(actor_user_id=str(params.get("actor_user_id") or ""), source_directory=str(params.get("source_directory") or ""))}
        if method == "export_skill":
            return self.daemon.export_skill(actor_user_id=str(params.get("actor_user_id") or ""), skill_id=str(params.get("skill_id") or ""), destination_directory=str(params.get("destination_directory") or ""))
        if method == "replace_skill":
            return {"skill": self.daemon.replace_skill(actor_user_id=str(params.get("actor_user_id") or ""), skill_id=str(params.get("skill_id") or ""), source_directory=str(params.get("source_directory") or ""), resolution=str(params.get("resolution") or ""))}
        if method == "delete_skill":
            return self.daemon.delete_skill(actor_user_id=str(params.get("actor_user_id") or ""), skill_id=str(params.get("skill_id") or ""))
        if method == "web_tools_settings":
            return {"settings": self.daemon.web_tools_settings(actor_user_id=str(params.get("actor_user_id") or ""))}
        if method == "code_mode_settings":
            return {"settings": self.daemon.code_mode_settings(actor_user_id=str(params.get("actor_user_id") or ""))}
        if method == "save_code_mode_settings":
            return {"settings": self.daemon.save_code_mode_settings(actor_user_id=str(params.get("actor_user_id") or ""), values=dict(params.get("values") or {}), acknowledge_unsafe=bool(params.get("acknowledge_unsafe")))}
        if method == "verify_code_mode":
            return self.daemon.verify_code_mode(actor_user_id=str(params.get("actor_user_id") or ""))
        if method == "save_web_tools_settings":
            return {"settings": self.daemon.save_web_tools_settings(actor_user_id=str(params.get("actor_user_id") or ""), values=dict(params.get("values") or {}))}
        if method == "verify_web_tools":
            return {"result": self.daemon.verify_web_tools(actor_user_id=str(params.get("actor_user_id") or ""), kind=str(params.get("kind") or ""))}
        if method == "media_tools_settings":
            return {"settings": self.daemon.media_tools_settings(actor_user_id=str(params.get("actor_user_id") or ""))}
        if method == "save_media_tools_settings":
            return {"settings": self.daemon.save_media_tools_settings(actor_user_id=str(params.get("actor_user_id") or ""), kind=str(params.get("kind") or ""), values=dict(params.get("values") or {}))}
        if method == "verify_media_tools":
            return self.daemon.verify_media_tools(actor_user_id=str(params.get("actor_user_id") or ""), kind=str(params.get("kind") or ""), sample=str(params.get("sample") or ""))
        if method == "verify_stt_recording":
            return self.daemon.verify_stt_recording(
                actor_user_id=str(params.get("actor_user_id") or ""),
                audio_base64=str(params.get("audio_base64") or ""),
                mime_type=str(params.get("mime_type") or ""),
                duration_ms=int(params.get("duration_ms") or 0),
            )
        if method == "users":
            return {"users": self.daemon.list_users()}
        if method == "create_user":
            return {"user": self.daemon.create_user(display_name=str(params.get("display_name") or ""), role=str(params.get("role") or "member"))}
        if method == "update_user":
            return {"user": self.daemon.update_user(str(params.get("user_id") or ""), display_name=params.get("display_name"), role=params.get("role"), is_active=params.get("is_active"))}
        if method == "delete_user":
            return self.daemon.delete_user(str(params.get("user_id") or ""), confirmation=str(params.get("confirmation") or ""))
        if method == "user_context":
            return self.daemon.user_context(str(params.get("user_id") or ""))
        if method == "save_user_context":
            return self.daemon.save_user_context(str(params.get("user_id") or ""), str(params.get("content") or ""))
        if method == "bind_user_address":
            return {"address": self.daemon.bind_user_address(**dict(params))}
        if method == "remove_user_address":
            return {"removed": self.daemon.remove_user_address(str(params.get("address_id") or ""))}
        if method == "set_user_aliases":
            aliases = params.get("aliases") if isinstance(params.get("aliases"), list) else []
            return self.daemon.set_user_aliases(user_id=str(params.get("user_id") or ""), aliases=[str(item) for item in aliases])
        if method == "pending_access_requests":
            return {"requests": self.daemon.pending_access_requests()}
        if method == "approve_access_request":
            return self.daemon.approve_access_request(
                request_id=str(params.get("request_id") or ""),
                display_name=str(params.get("display_name") or ""),
                user_id=str(params.get("user_id") or ""),
            )
        if method == "reject_access_request":
            return {"request": self.daemon.reject_access_request(request_id=str(params.get("request_id") or ""))}
        if method == "projects":
            return {"projects": self.daemon.list_projects(user=str(params.get("user") or ""))}
        if method == "project_recent_files":
            return {
                "files": self.daemon.project_recent_files(
                    user=str(params.get("user") or ""),
                    project_id=str(params.get("project_id") or ""),
                    limit=int(params.get("limit") or 4),
                )
            }
        if method == "project_files":
            return {"files": self.daemon.project_files(user=str(params.get("user") or "local"), project_id=str(params.get("project_id") or ""))}
        if method == "remove_project_file":
            return self.daemon.remove_project_file(user=str(params.get("user") or "local"), project_id=str(params.get("project_id") or ""), name=str(params.get("name") or ""))
        if method == "copy_desktop_project_files":
            source_paths = params.get("source_paths") if isinstance(params.get("source_paths"), list) else []
            return {
                "files": self.daemon.copy_desktop_project_files(
                    user=str(params.get("user") or ""),
                    project_id=str(params.get("project_id") or ""),
                    source_paths=[str(item) for item in source_paths],
                )
            }
        if method == "household_overview":
            return self.daemon.household_overview(
                actor_user_id=str(params.get("actor_user_id") or ""),
                include_personal=params.get("include_personal") is True,
            )
        if method == "work_dashboard":
            from alphonse.agent_v2.work_dashboard import work_dashboard

            actor = params.get("actor_user_id")
            owner = self.daemon.runtime.user_store.admin_user()
            if (work_dashboard_peer_verified is not True or set(params) != {"actor_user_id"}
                    or not isinstance(actor, str) or owner is None or actor != owner.user_id):
                raise PermissionError("work_dashboard_actor_required")
            dashboard = work_dashboard(self.daemon.runtime, self.daemon.event_store, actor=actor)
            # Mirror _optional_management so Desktop never polls unsupported actions.
            dashboard["project_checks_available"] = getattr(self.daemon, "experimental_owner_only", False) is not True
            return dashboard
        if method == "work_items":
            return self.daemon.work_items(
                actor_user_id=str(params.get("actor_user_id") or ""),
                owner_user_id=str(params.get("owner_user_id") or ""),
                view=str(params.get("view") or "active"), project_id=str(params.get("project_id") or ""),
                limit=int(params.get("limit") or 50), offset=int(params.get("offset") or 0),
            )
        if method == "project_records":
            current = self.daemon.current_user().get("user")
            actor = str(current.get("user_id") or "") if isinstance(current, dict) else ""
            return self.daemon.project_records(
                actor_user_id=actor, owner_user_id=str(params.get("owner_user_id") or ""),
                project_id=str(params.get("project_id") or ""),
                schedules_offset=int(params.get("schedules_offset") or 0), executions_offset=int(params.get("executions_offset") or 0), todos_offset=int(params.get("todos_offset") or 0),
                limit=int(params.get("limit") or 50),
            )
        if method == "mutate_project_todo":
            current = self.daemon.current_user().get("user")
            actor = str(current.get("user_id") or "") if isinstance(current, dict) else ""
            return {"todo": self.daemon.mutate_project_todo(actor_user_id=actor, project_id=str(params.get("project_id") or ""),
                action=str(params.get("action") or ""), title=str(params.get("title") or ""),
                todo_id=str(params.get("todo_id") or ""), request_key=str(params.get("request_key") or ""))}
        if method == "manageable_projects":
            return {"projects": self.daemon.manageable_projects(user=str(params.get("user") or ""), status=str(params.get("status") or ""))}
        if method == "create_project":
            return {
                "project": self.daemon.create_project(
                    user=str(params.get("user") or "local"),
                    name=str(params.get("name") or ""),
                    description=str(params.get("description") or ""),
                    root_path=str(params.get("root_path") or ""),
                    visibility=str(params.get("visibility") or "private"),
                )
            }
        if method == "import_project":
            return {"project": self.daemon.import_project(user=str(params.get("user") or "local"), name=str(params.get("name") or ""), description=str(params.get("description") or ""), root_path=str(params.get("root_path") or ""), visibility=str(params.get("visibility") or "private"))}
        if method == "update_project":
            members = params.get("member_user_ids")
            return {"project": self.daemon.update_project(user=str(params.get("user") or "local"), project_id=str(params.get("project_id") or ""), name=str(params.get("name") or ""), description=str(params.get("description") or ""), visibility=str(params.get("visibility") or "private"), member_user_ids=[str(item) for item in members] if isinstance(members, list) else None)}
        if method == "set_project_status":
            return {"project": self.daemon.set_project_status(user=str(params.get("user") or "local"), project_id=str(params.get("project_id") or ""), status=str(params.get("status") or ""))}
        if method == "project_config":
            return {"config": self.daemon.project_config(user=str(params.get("user") or "local"), project_id=str(params.get("project_id") or ""))}
        if method == "save_project_config":
            config = params.get("config")
            return {"project": self.daemon.save_project_config(user=str(params.get("user") or "local"), project_id=str(params.get("project_id") or ""), config=config if isinstance(config, dict) else {})}
        if method == "archive_project":
            return {"project": self.daemon.archive_project(user=str(params.get("user") or "local"), project_id=str(params.get("project_id") or ""))}
        if method == "restore_project":
            return {"project": self.daemon.restore_project(user=str(params.get("user") or "local"), project_id=str(params.get("project_id") or ""))}
        if method == "delete_project":
            return self.daemon.delete_project(user=str(params.get("user") or "local"), project_id=str(params.get("project_id") or ""), confirmation=str(params.get("confirmation") or ""))
        if method == "project_members":
            return {"members": self.daemon.project_members(str(params.get("project_id") or ""))}
        if method == "add_project_member":
            self.daemon.add_project_member(str(params.get("project_id") or ""), str(params.get("user_id") or ""))
            return {"added": True}
        if method == "remove_project_member":
            return {"removed": self.daemon.remove_project_member(str(params.get("project_id") or ""), str(params.get("user_id") or ""))}
        if method == "project_context":
            return self.daemon.read_project_context(
                user=str(params.get("user") or "local"), project_id=str(params.get("project_id") or ""),
            )
        if method == "save_project_context":
            return {
                "project": self.daemon.save_project_context(
                    user=str(params.get("user") or "local"),
                    project_id=str(params.get("project_id") or ""),
                    content=str(params.get("content") or ""),
                )
            }
        if method == "select_project_session":
            return {
                "session": self.daemon.select_project_session(
                    user=str(params.get("user") or "local"),
                    integration_id=str(params.get("integration_id") or "desktop"),
                    channel_target=str(params.get("channel_target") or params.get("user") or "local"),
                    thread_id=str(params.get("thread_id") or ""),
                    project_id=str(params.get("project_id") or ""),
                )
            }
        if method == "active_project_session":
            return {
                "session": self.daemon.active_project_session(
                    user=str(params.get("user") or "local"),
                    integration_id=str(params.get("integration_id") or "desktop"),
                    channel_target=str(params.get("channel_target") or params.get("user") or "local"),
                    thread_id=str(params.get("thread_id") or ""),
                )
            }
        if method == "memory_sessions":
            common = {
                "user": str(params.get("user") or "local"), "project_id": str(params.get("project_id") or ""),
                "integration_id": str(params.get("integration_id") or "desktop"),
                "channel_target": str(params.get("channel_target") or params.get("user") or "local"),
                "thread_id": str(params.get("thread_id") or ""),
            }
            return {
                "sessions": self.daemon.list_memory_sessions(user=common["user"], project_id=common["project_id"], include_closed=bool(params.get("include_closed"))),
                "active_session": self.daemon.active_memory_session(**common),
            }
        if method in {"create_memory_session", "select_memory_session", "close_memory_session"}:
            common = {
                "user": str(params.get("user") or "local"), "project_id": str(params.get("project_id") or ""),
                "integration_id": str(params.get("integration_id") or "desktop"),
                "channel_target": str(params.get("channel_target") or params.get("user") or "local"),
                "thread_id": str(params.get("thread_id") or ""),
            }
            if method == "create_memory_session":
                return {"session": self.daemon.create_memory_session(name=str(params.get("name") or ""), **common)}
            if method == "select_memory_session":
                return {"session": self.daemon.select_memory_session(session_id=str(params.get("session_id") or ""), **common)}
            return {"session": self.daemon.close_memory_session(session_id=str(params.get("session_id") or ""), **common)}
        if method == "memory_migration_status":
            return {"migration": self.daemon.memory_migration_status(user=str(params.get("user") or "local"), project_id=str(params.get("project_id") or ""))}
        if method == "pending_questions":
            user = self.daemon._question_actor(str(params.get("user") or ""))
            return {"questions": [question.to_dict() for question in self.daemon.runtime.question_store.list_pending_for_respondent(user)]}
        if method == "answer_question":
            payload = params.get("payload") if isinstance(params.get("payload"), dict) else {}
            return self.daemon.answer_question(
                user=str(params.get("user") or "local"),
                question_id=str(params.get("question_id") or ""),
                text=str(params.get("text") or ""),
                payload=dict(payload),
            )
        if method == "cancel_question":
            return {"cancelled": self.daemon.cancel_question(str(params.get("question_id") or ""), user=str(params.get("user") or ""))}
        if method == "a2ui_action":
            return self.daemon.a2ui_action(
                client_id=str(params.get("client_id") or "desktop"),
                user=str(params.get("user") or "local"),
                surface_id=str(params.get("surface_id") or ""),
                source_component_id=str(params.get("source_component_id") or ""),
                action_name=str(params.get("action_name") or ""),
                context=params.get("context") if isinstance(params.get("context"), dict) else {},
                data_model=params.get("data_model") if isinstance(params.get("data_model"), dict) else {},
            )
        if method == "integrations":
            return {"integrations": self.daemon.list_integrations()}
        if method == "save_telegram_integration":
            values = params.get("values") if isinstance(params.get("values"), dict) else {}
            return {
                "integration": self.daemon.save_telegram_integration(
                    user=str(params.get("user") or "local"), values=dict(values),
                )
            }
        if method == "save_discord_integration":
            values = params.get("values") if isinstance(params.get("values"), dict) else {}
            return {
                "integration": self.daemon.save_discord_integration(
                    user=str(params.get("user") or "local"), values=dict(values),
                )
            }
        if method == "queue_message":
            if getattr(self.daemon, 'experimental_owner_only', False) is True:
                raise RuntimeError('owner_only_use_owner_conversation')
            integration_id = str(params.get("integration_id") or "desktop")
            provider_key = str(params.get("provider_key") or "desktop")
            user = str(params.get("user") or "")
            if provider_key == "tui" or integration_id in {"tui", "desktop"}:
                current = self.daemon.current_user().get("user")
                if isinstance(current, dict):
                    user = str(current.get("user_id") or "")
            return self.daemon.ingest_message(
                prompt=str(params.get("prompt") or ""),
                user=user,
                project_id=str(params.get("project_id") or ""),
                tag=str(params.get("tag") or ""),
                correlation_id=str(params.get("correlation_id") or ""),
                metadata=dict(params.get("metadata") or {}),
                integration_id=integration_id,
                provider_key=provider_key,
                provider_user_id=str(params.get("provider_user_id") or ""),
                channel_target=str(params.get("channel_target") or ""),
                provider_message_id=str(params.get("provider_message_id") or ""),
            )
        if method == "publish_event":
            return self.daemon.publish_event(**params)
        if method == "register_event_worker":
            return {"worker": self.daemon.register_event_worker(**params)}
        if method == "register_event_type":
            return {"event_type": self.daemon.register_event_type(**params)}
        if method == "create_event_automation":
            return {"automation": self.daemon.create_event_automation(**params)}
        if method == "automation_catalog":
            return self.daemon.automation_catalog()
        if method == "expand_automation_event":
            return {"event": self.daemon.expand_automation_event(str(params.get("event_key") or ""))}
        if method == "agenda":
            from alphonse.agent_v2.agenda import agenda
            return agenda(self.daemon.runtime, actor=str(params.get("actor_user_id") or ""),
                          start_day=str(params.get("start_day") or ""), end_day=str(params.get("end_day") or ""),
                          include_owner_calendar=agenda_peer_verified is True
                          and getattr(self.daemon, "experimental_owner_only", False) is True,
                          include_calendar_events=params.get("include_calendar_events") is True)
        if method == "scheduled_tasks":
            status = str(params.get("status") or "").strip() or None
            return {"tasks": self.daemon.scheduled_tasks(
                actor_user_id=str(params.get("actor_user_id") or params.get("user") or ""),
                owner_user_id=str(params.get("owner_user_id") or ""),
                status=status,
                limit=int(params.get("limit") or 100),
            )}
        if method == "scheduled_executions":
            scheduled_task_id = str(params.get("scheduled_task_id") or "").strip()
            if not scheduled_task_id:
                raise ValueError("scheduled_task_id_required")
            executions = self.daemon.scheduled_task_executions(
                actor_user_id=str(params.get("actor_user_id") or params.get("user") or ""),
                scheduled_task_id=scheduled_task_id,
                limit=int(params.get("limit") or 100),
            )
            return {"executions": executions}
        if method == "deliveries":
            from alphonse.agent_v2.core.io import OutboundSelector

            status = str(params.get("status") or "").strip() or None
            deliveries = self.daemon.runtime.outbox.list(
                OutboundSelector(
                    integration_id=str(params.get("integration_id") or "").strip() or None,
                    channel_target=str(params.get("channel_target") or "").strip() or None,
                    status=status,
                    correlation_id=str(params.get("correlation_id") or "").strip() or None,
                    audience_user_id=str(params.get("audience_user_id") or "").strip() or None,
                ),
                limit=int(params.get("limit") or 100),
            )
            return {"deliveries": [delivery.to_dict() for delivery in deliveries]}
        if method == "retry_occurrence":
            occurrence_key = str(params.get("occurrence_key") or "").strip()
            if not occurrence_key:
                raise ValueError("occurrence_key_required")
            ok = self.daemon.runtime.schedule_store.mark_occurrence_retry(
                occurrence_key,
                worker_id="",
                error="manual_retry",
                next_attempt_at=datetime.now(timezone.utc).isoformat(),
            )
            return {"status": "queued" if ok else "not_found", "occurrence_key": occurrence_key}
        if method == "pause_schedule":
            return {"task": self.daemon.pause_scheduled_task(actor_user_id=str(params.get("actor_user_id") or params.get("user") or ""), scheduled_task_id=str(params.get("scheduled_task_id") or ""))}
        if method == "resume_schedule":
            return {"task": self.daemon.resume_scheduled_task(actor_user_id=str(params.get("actor_user_id") or params.get("user") or ""), scheduled_task_id=str(params.get("scheduled_task_id") or ""))}
        if method == "cancel_schedule":
            return {"task": self.daemon.cancel_scheduled_task(actor_user_id=str(params.get("actor_user_id") or params.get("user") or ""), scheduled_task_id=str(params.get("scheduled_task_id") or ""))}
        if method == "update_scheduled_task":
            return {"task": self.daemon.update_scheduled_task(actor_user_id=str(params.get("actor_user_id") or params.get("user") or ""), scheduled_task_id=str(params.get("scheduled_task_id") or ""), name=str(params.get("name") or ""), prompt=str(params.get("prompt") or ""))}
        if method == "delete_scheduled_task":
            return {"deleted": self.daemon.delete_scheduled_task(actor_user_id=str(params.get("actor_user_id") or params.get("user") or ""), scheduled_task_id=str(params.get("scheduled_task_id") or ""))}
        raise ValueError(f"daemon_method_not_found: {method}")


def _read_line(connection: socket.socket) -> str:
    chunks: list[bytes] = []
    while True:
        chunk = connection.recv(4096)
        if not chunk:
            break
        chunks.append(chunk)
        if b"\n" in chunk:
            break
    return b"".join(chunks).split(b"\n", 1)[0].decode("utf-8")


def _request_id(request: Any) -> str:
    return str(request.get("request_id") or "") if isinstance(request, dict) else ""
