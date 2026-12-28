"""Foreground v2 daemon host."""

from __future__ import annotations

import signal
import json
import fcntl
import hashlib
import logging
import marshal
import mimetypes
import os
import re
import sqlite3
import stat
import shutil
import threading
import time
import traceback
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from alphonse.agent_v2.core.core import CoreUiEvent, CoreActivityEvent, ImprovementPhase, _task_progress_snapshot
from alphonse.agent_v2.core.core import LoopStepStatus
from alphonse.agent_v2.core.io import OutboundSelector
from alphonse.agent_v2.core.io import channel_address_from_metadata
from alphonse.agent_v2.core.io import SQLiteCommunicationThreadStore
from alphonse.agent_v2.core.io import upsert_provider_user_mapping
from alphonse.agent_v2.core.io import project_snapshot_to_outbox
from alphonse.agent_v2.core.io import SQLiteOutboundStore
from alphonse.agent_v2.core.messages import SQLiteMessageQueue
from alphonse.agent_v2.core.projects import ProjectStore
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.core.scheduled_tasks import ScheduledTaskStore
from alphonse.agent_v2.core.scheduled_tasks import schedule_summary
from alphonse.agent_v2.database import connect_database, default_database_path, transaction
from alphonse.agent_v2.integrations import SQLiteIntegrationStore
from alphonse.agent_v2.inference_settings import SQLiteInferenceSettingsStore
from alphonse.agent_v2.ipc import V2DaemonClient
from alphonse.agent_v2.ipc import V2DaemonServer
from alphonse.agent_v2.ipc import default_socket_path
from alphonse.agent_v2.runtime import V2RuntimeHost
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.runtime import start_runtime_integrations
from alphonse.agent_v2.runtime import stop_runtime_integrations
from alphonse.agent_v2.runtime import refresh_runtime_inference
from alphonse.agent_v2.runtime import refresh_runtime_identity_resolver
from alphonse.agent_v2.inference_settings import validate_and_save_inference_settings
from alphonse.agent_v2.services.project_sessions import ProjectSessionKey
from alphonse.agent_v2.services.project_sessions import SQLiteProjectSessionStore
from alphonse.agent_v2.agent_config import AgentConfigStore
from alphonse.agent_v2.interfaces.a2ui import ALPHONSE_DESKTOP_CATALOG_ID
from alphonse.agent_v2.interfaces.a2ui import A2UiAdapter
from alphonse.agent_v2.interfaces.a2ui import question_id_from_surface
from alphonse.agent_v2.interfaces.a2ui import surface_id_for_question
from alphonse.agent_v2.interfaces.ag_ui import AgUiAdapter
from alphonse.agent_v2.services.scheduled_worker import ScheduledTaskWorker
from alphonse.agent_v2.services.event_worker import EventDispatchWorker
from alphonse.agent_v2.services.killswitch import KillSwitchAuditStore
from alphonse.agent_v2.services.killswitch import KillSwitchCoordinator
from alphonse.agent_v2.users import V2UserStore
from alphonse.agent_v2.assets import AttachmentDescriptor
from alphonse.agent_v2.web_tools_settings import WebToolsSettings
from alphonse.agent_v2.code_mode_settings import CodeModeSettings
from alphonse.agent_v2.code_mode_settings import SQLiteCodeModeSettingsStore
from alphonse.agent_v2.memory_settings import MemorySettings
from alphonse.agent_v2.memory_settings import SQLiteMemorySettingsStore
from alphonse.agent_v2.intelligence_engine_settings import IntelligenceEngineSettings
from alphonse.agent_v2.intelligence_engine_settings import SQLiteIntelligenceEngineSettingsStore
from alphonse.agent_v2.memory_sessions import SQLiteMemorySessionStore
from alphonse.agent_v2.memory_sessions import MemorySessionBindingKey
from alphonse.agent_v2.web_tools_settings import SQLiteWebToolsSettingsStore
from alphonse.agent_v2.media_tools_settings import SQLiteMediaToolsSettingsStore
from alphonse.agent_v2.core.tools.registry.native.media import verify_stt, verify_stt_recording, verify_tts
from alphonse.agent_v2.runtime import refresh_runtime_web_tools
from alphonse.agent_v2.runtime import refresh_runtime_media_tools
from alphonse.agent_v2.runtime import refresh_runtime_artifacts
from alphonse.agent_v2.runtime import refresh_runtime_system_one
from alphonse.agent_v2.core.tools.registry.native.web import execute_web_fetch, execute_web_search
from alphonse.agent_v2.assets import SQLiteAssetStore
from alphonse.agent_v2.artifacts import SQLiteArtifactStore
from alphonse.agent_v2.conversations import SQLiteConversationStore, legacy_ledger_events
from alphonse.agent_v2.automations import EventAutomationStore
from alphonse.agent_v2.storage_migration import migrate_legacy_databases
from alphonse.agent_v2.workspace import copy_tree_missing
from alphonse.agent_v2.retention import prune_operational_data
from alphonse.agent_v2.system_one import SQLiteSystemOneSettingsStore
from alphonse.agent_v2.system_one import validate_and_save_system_one_settings


logger = logging.getLogger(__name__)


def _open_instance_lock(lock_path: Path) -> Any:
    """Open a regular single-link lock file without following a final symlink."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError('daemon_lock_file_invalid')
        return os.fdopen(fd, 'r+')
    except Exception:
        os.close(fd)
        raise


def _claim_single_instance_lock(daemon_id: str) -> Any:
    lock_path = default_socket_path().with_suffix(".lock")
    lock_file = _open_instance_lock(lock_path)
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_file.close()
        try:
            V2DaemonClient(default_socket_path(), timeout_sec=0.5).ping()
        except Exception as exc:
            raise RuntimeError("alphonse_v2_daemon_lock_held") from exc
        raise RuntimeError("alphonse_v2_daemon_already_running")
    except Exception:
        lock_file.close()
        raise
    return lock_file


def _claim_database_instance_lock(db_path: str, daemon_id: str) -> Any:
    """Exclude cooperating daemons using the same canonical database path.

    This is an advisory process lock, not a fence for old binaries, direct
    SQLite writers, hard-link aliases or other household stores.
    """
    if not isinstance(db_path, str) or not db_path or db_path == ':memory:':
        raise ValueError('daemon_database_lock_path_invalid')
    # Match connect_database(), which expands a leading tilde before opening
    # SQLite; otherwise two spellings of the same database could take locks
    # on different files in an embedded host.
    canonical = os.path.realpath(os.path.abspath(os.path.expanduser(db_path)))
    lock_path = Path(canonical + '.alphonse-daemon.lock')
    lock_file = _open_instance_lock(lock_path)
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_file.close()
        raise RuntimeError('alphonse_v2_database_lock_held') from None
    except Exception:
        lock_file.close()
        raise
    return lock_file


def _unlock_instance_file(lock_file: Any) -> None:
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    finally:
        lock_file.close()


def _owner_public_failure_code(error: object, *, cancelled: bool = False) -> str:
    """Map known failures to non-sensitive, actionable status categories.

    Unknown exception strings are deliberately never returned to the client.
    A failure status does not imply an in-flight claim or effect was settled.
    """
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_failure_diagnostics import public_failure_code
    return public_failure_code(error, cancelled=cancelled)


def _owner_action_unconfirmed(raw: object, *, message_id: str, actor: str, tool_id: str) -> bool:
    """Identify an actor-bound unresolved tool reservation without changing it.

    A reservation may have been made before dispatch. It establishes neither
    execution nor an effect, and this classification cannot authorize replay or
    reconciliation. Malformed or legacy state remains unavailable.
    """
    try:
        from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_candidate import CandidateState
        from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_checkpoint import SCHEMA_VERSION, STATE_KEY
        from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import TaskBudget
        if not isinstance(raw, dict) or not isinstance(raw.get('metadata'), dict):
            return False
        metadata = raw['metadata']
        envelope = metadata[STATE_KEY]
        if (not isinstance(envelope, dict) or type(envelope.get('schema_version')) is not int
                or envelope['schema_version'] != SCHEMA_VERSION):
            return False
        state = CandidateState.restore(envelope['state'])
        budget = TaskBudget.from_dict(envelope['budget'])
        pending = metadata['owner_read_pending_action']
        return bool(raw.get('task_id') == message_id and raw.get('message_id') == message_id
                    and raw.get('user') == actor and raw.get('intelligence_engine') == 'single_loop_experimental'
                    and type(raw.get('intelligence_schema_version')) is int and raw['intelligence_schema_version'] == 1
                    and state.task_id == message_id and state.actor == actor and state.status == 'running'
                    and isinstance(pending, dict)
                    and set(pending) == {'reservation_id', 'kind', 'tool_id', 'arguments', 'claim_digest'}
                    and pending.get('kind') == 'tool' and pending.get('tool_id') == tool_id
                    and isinstance(pending.get('arguments'), dict)
                    and isinstance(pending.get('claim_digest'), str)
                    and re.fullmatch(r'[0-9a-f]{64}', pending['claim_digest']) is not None
                    and isinstance(state.inflight, str) and bool(state.inflight)
                    and pending.get('reservation_id') == state.inflight
                    and budget.usage()['in_flight'] == [state.inflight])
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def _owner_bash_action_unconfirmed(raw: object, *, message_id: str, actor: str) -> bool:
    return _owner_action_unconfirmed(raw, message_id=message_id, actor=actor, tool_id='native.bash')


def _owner_mcp_action_unconfirmed(raw: object, *, message_id: str, actor: str, claim_digest: str) -> bool:
    from .core.intelligence.simple_loop.owner_mcp import WRITE_TOOL

    if not claim_digest or not _owner_action_unconfirmed(raw, message_id=message_id, actor=actor, tool_id=WRITE_TOOL):
        return False
    metadata = raw['metadata']
    pending = metadata['owner_read_pending_action']
    decision = metadata.get('owner_mcp_write_decision')
    return (isinstance(decision, dict)
            and set(decision) == {'reservation_id', 'claim_digest', 'decision_sha256', 'projection_sha256'}
            and isinstance(decision['reservation_id'], str) and bool(decision['reservation_id'])
            and all(isinstance(decision[key], str) and re.fullmatch(r'[0-9a-f]{64}', decision[key])
                    for key in ('decision_sha256', 'projection_sha256'))
            and pending['claim_digest'] == decision['claim_digest'] == claim_digest)


@dataclass
class _OwnerReadWait:
    message_id: str
    owner: str
    cancelled: Callable[[], bool]
    slot_available: bool = True


@dataclass
class V2Daemon:
    runtime: V2RuntimeHost
    poll_interval_sec: float = 0.05
    inbound_max_attempts: int | None = None
    event_store: EventAutomationStore | None = None
    daemon_id: str = ""
    experimental_owner_only: bool = False
    owner_telegram_enabled: bool = False
    owner_timers: Any | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._identity_started_at = datetime.now(timezone.utc).isoformat()
        schedule_db_path = str(getattr(self.runtime.schedule_store, "db_path", ":memory:"))
        self.event_store = self.event_store or (
            EventAutomationStore(":memory:")
            if schedule_db_path == ":memory:"
            else EventAutomationStore(schedule_db_path)
        )
        self.runtime.core.event_store = self.event_store
        self.runtime.core.scheduled_handoff_enabled = True
        self.daemon_id = str(self.daemon_id or "").strip() or f"daemon-{uuid4().hex[:12]}"
        if hasattr(self.runtime.queue, "lease_owner"):
            self.runtime.queue.lease_owner = self.daemon_id
        self._stop = threading.Event()
        self._processor_thread: threading.Thread | None = None
        self._owner_telegram_listener = None
        self._owner_telegram_reminder_thread: threading.Thread | None = None
        self._owner_monitor_thread: threading.Thread | None = None
        self._owner_mcp_readback_thread: threading.Thread | None = None
        self._owner_separate_thread: threading.Thread | None = None
        self._owner_read_gap_lock = threading.Lock()
        self._owner_read_gap: _OwnerReadWait | None = None
        self.monitor = None
        # This only exposes the local opt-in controls. New tasks checkpoint only
        # when the owner explicitly saves a continuation setting.
        self._continuation_experimental_enabled = True
        self._continuation_failed_reclaims: set[str] = set()
        self._memory_migration_thread: threading.Thread | None = None
        self._lock_file: Any | None = None
        self._database_lock_file: Any | None = None
        self._lifecycle_lock = threading.RLock()
        self._inference_settings_lock = threading.Lock()
        # Protect the whole daemon turn, including work done before core.step.
        # This is local exclusion, not a cross-process claim fence.
        self._run_once_lock = threading.Lock()
        self._optional_account_service = None
        self._stopped = False
        self._last_processor_error = ""
        self._active_work_lock = threading.RLock()
        self._active_work: dict[str, str] = {}
        self.kill_switch = KillSwitchCoordinator()
        self._owner_readback_cancel = KillSwitchCoordinator()
        self._owner_separate_cancel = KillSwitchCoordinator()
        audit_path = str(getattr(self.runtime.outbox, "db_path", ":memory:"))
        self.kill_switch_audit = KillSwitchAuditStore(audit_path)
        self.runtime.core.cancellation_checker = self.kill_switch.is_cancelled
        self.runtime.core.active_task_callback = self._activate_kill_switch_task
        self.runtime.inbound_router.kill_switch_handler = self._handle_kill_switch_command
        self.runtime.inbound_router.active_task_lookup = self.active_work
        self._activity_status: dict[str, str] = {"state": "idle", "updated_at": datetime.now(timezone.utc).isoformat()}
        self._event_lock = threading.RLock()
        from .desktop_activity import ChangeSignal
        self.desktop_session_signal = ChangeSignal()
        self._desktop_delivery_revisions: dict[str, int] = {}
        self._activity_event_sequence = 0
        self._legacy_activity_cursor = 0
        self._activity_event_journal: list[dict[str, Any]] = []
        self._ui_event_lock = threading.RLock()
        self._ui_event_sequence = 0
        self._ui_event_journal: list[dict[str, Any]] = []
        self._desktop_capabilities: dict[str, set[str]] = {}
        self._desktop_widget_refresh = threading.Lock()
        # Private process-local handoff; receipts are never accepted from IPC.
        self._owner_checkpoint_lock = threading.Lock()
        self._owner_checkpoints: dict[str, tuple[Any, Any]] = {}
        self._active_owner_readback = None
        self._owner_claim_clock = lambda: datetime.now(timezone.utc)
        self._owner_status_lock = threading.Lock()
        self._owner_statuses: dict[str, str] = {}
        self._owner_active_conversations: dict[str, tuple[Any, KillSwitchCoordinator]] = {}
        # Only fixed public reason codes are kept; raw errors can include
        # private source content and are never exposed through status IPC.
        self._owner_failure_codes: dict[str, str] = {}
        self._desktop_surfaces: dict[tuple[str, str, str], set[str]] = {}
        self._desktop_progress_surfaces: dict[tuple[str, str], set[str]] = {}
        self._desktop_progress_closures: dict[tuple[str, str], set[str]] = {}
        self._last_retention_at: datetime | None = None
        self._ag_ui = AgUiAdapter(question_store=self.runtime.question_store)
        self._a2ui = A2UiAdapter()
        from alphonse.agent_v2.services.project_check_worker import ProjectCheckDispatcher, ProjectCheckWorker
        self.project_check_dispatcher = (
            ProjectCheckDispatcher(self.runtime.schedule_store, self.runtime.project_checks)
            if self.runtime.project_checks is not None else None
        )
        from alphonse.agent_v2.integrations.graph_mail import GraphMailAdapter
        from alphonse.agent_v2.services.source_acquisition import SourceAcquisition
        from alphonse.agent_v2.system_one import build_system_one_provider
        from alphonse.agent_v2.integrations.google_calendar import CalendarAdapter
        from alphonse.agent_v2.integrations.gmail import GmailAdapter
        from alphonse.agent_v2.integrations.classroom import ClassroomAdapter
        classroom = ClassroomAdapter(self.optional_accounts)
        self.source_acquisition = (SourceAcquisition(self.project_check_dispatcher, self.event_store,
            adapters={('google', 'calendar_read'): CalendarAdapter(self.optional_accounts),
                      ('google', 'classroom_read'): classroom,
                      ('google', 'classroom_announcements_read'): classroom,
                      'google': GmailAdapter(self.optional_accounts),
                      'microsoft': GraphMailAdapter(self.optional_accounts)},
            clock=lambda: datetime.now(timezone.utc),
            triage_provider=lambda: build_system_one_provider(self.runtime.system_one_settings_store.get()))
            if self.project_check_dispatcher is not None else None)
        from alphonse.agent_v2.services.findings import FindingService
        self.findings = (FindingService(self.source_acquisition, self.runtime.outbox,
                        self.runtime.identity_resolver) if self.source_acquisition is not None else None)
        if self.source_acquisition is not None:
            self.source_acquisition.findings = self.findings
        self.runtime.integration_management.oauth_factory = self.optional_accounts
        if self.experimental_owner_only and self.runtime.owner_gmail_service is None:
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail import OwnerGmailService
            self.runtime.owner_gmail_service = OwnerGmailService(
                self.runtime.integration_management.accounts, self.optional_accounts)
        if self.experimental_owner_only and self.runtime.owner_outlook_service is None:
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_outlook import OwnerOutlookService
            self.runtime.owner_outlook_service = OwnerOutlookService(
                self.runtime.integration_management.accounts, self.optional_accounts)
        if self.experimental_owner_only and self.runtime.owner_calendar_service is None:
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_calendar import OwnerCalendarService
            self.runtime.owner_calendar_service = OwnerCalendarService(
                self.runtime.integration_management.accounts, self.optional_accounts)
        if self.experimental_owner_only and self.runtime.owner_gmail_search_service is None:
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_search import OwnerGmailSearchService
            self.runtime.owner_gmail_search_service = OwnerGmailSearchService(
                self.runtime.integration_management.accounts, self.optional_accounts)
        if self.experimental_owner_only and getattr(self.runtime.queue, 'db_path', None) not in (None, ':memory:'):
            from alphonse.agent_v2.dreaming import Dreaming
            self.dreaming = Dreaming(self.runtime)
            from alphonse.agent_v2.monitor import Monitor
            self.monitor = Monitor(self.runtime.queue, self.runtime.owner_gmail_search_service,
                lambda: self.runtime.core.inference, lambda: datetime.now(timezone.utc))
        if self.experimental_owner_only and getattr(self.runtime.queue, 'experimental_claim_fencing', False):
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_diagnostic_history import initialize

            initialize(self.runtime.queue)
        self.runtime.integration_management.dispatcher = self.project_check_dispatcher
        self.runtime.integration_management.findings = self.findings
        self.project_check_worker = (
            ProjectCheckWorker(self.project_check_dispatcher, adapter=self.source_acquisition,
                               on_results=self.source_acquisition.publish_ready)
            if self.source_acquisition is not None else None
        )
        self.scheduler = ScheduledTaskWorker(
            store=self.runtime.schedule_store,
            messages=self.runtime.queue,
            worker_id=self.daemon_id,
            project_check_handler=self.project_check_dispatcher,
            on_message_queued=lambda: None,
            on_direct_delivery=self._deliver_scheduled_reminder,
            on_failure=lambda occurrence, error: self._notify_scheduled_task_failure({
                "scheduled_task_id": occurrence.task.scheduled_task_id,
                "occurrence_key": occurrence.occurrence_key,
                "channel": dict(occurrence.task.origin_channel),
            }, error=error),
            memory_session_resolver=lambda project_id, identity, owner: self.runtime.memory_session_store.ensure_system(project_id=project_id, identity=identity, created_by_user_id=owner).session_id if project_id else "",
        )
        self.event_dispatcher = EventDispatchWorker(
            store=self.event_store, messages=self.runtime.queue,
            dispatch=self._enqueue_event_execution, worker_id=self.daemon_id,
        )
        self.ipc = V2DaemonServer(self)

    def runtime_identity(self) -> dict[str, Any]:
        """Describe the live worker and fingerprint selected loaded code objects.

        These fingerprints cover only three functions, include interpreter and
        compilation details, and are not an attestation of the whole build.
        Package metadata is a version label, not a Git revision.
        """
        from importlib.metadata import PackageNotFoundError, version
        from alphonse.agent_v2.core.intelligence.simple_loop import owner_read_processor
        from alphonse.agent_v2.core.intelligence.simple_loop import single_loop_candidate

        try:
            package_version = version('alphonse-agent')
        except PackageNotFoundError:
            package_version = None
        processor = getattr(getattr(self.runtime, 'processor', None), 'owner_read_candidate', None)
        thread = self._processor_thread
        alive = bool(thread is not None and thread.is_alive())
        is_owner_worker = (self.experimental_owner_only is True
                           and type(processor) is owner_read_processor.OwnerReadConversationProcessor
                           and getattr(processor.process, '__func__', None) is owner_read_processor.OwnerReadConversationProcessor.process
                           and owner_read_processor.run_candidate is single_loop_candidate.run_candidate
                           and getattr(self._owner_process_loop, '__func__', None) is V2Daemon._owner_process_loop)
        functions = {
            'owner_worker': getattr(self._owner_process_loop, '__func__', None),
            'owner_processor': getattr(getattr(processor, 'process', None), '__func__', None),
            'simple_loop_candidate': owner_read_processor.run_candidate,
        }
        fingerprints = {}
        for name, function in functions.items():
            code = getattr(function, '__code__', None)
            if code is not None:
                fingerprints[name] = hashlib.sha256(marshal.dumps(code)).hexdigest()
        # Report the loaded worker's configuration, not a guarantee that a
        # particular request is authorized, dispatchable, or protected from
        # same-user impersonation. Dojo container Bash is a different path.
        bash_flag = getattr(processor, '_owner_host_bash_enabled', None)
        unsafe_test = getattr(processor, '_allow_unprotected_host_bash_for_testing', None)
        trusted_local = getattr(processor, '_trusted_local_host_bash', None)
        authority = getattr(processor, '_experimental_owner_authority', None)
        if not is_owner_worker or type(bash_flag) is not bool:
            host_bash_mode = 'unverified'
        elif not bash_flag:
            host_bash_mode = 'disabled'
        elif trusted_local is True:
            host_bash_mode = 'trusted_local_unprotected'
        elif unsafe_test is True:
            host_bash_mode = 'experimental_unprotected'
        elif unsafe_test is False and authority is not None:
            host_bash_mode = 'experimental_authority_unverified'
        elif unsafe_test is False:
            host_bash_mode = 'blocked_missing_authority'
        else:
            host_bash_mode = 'unverified'
        telegram = getattr(self, '_owner_telegram_listener', None)
        telegram_thread = getattr(telegram, '_thread', None)
        telegram_status = ('disabled' if telegram is None else
            'error' if getattr(telegram, 'last_error', None) else
            'running' if telegram_thread is not None and telegram_thread.is_alive() else 'stopped')
        return {
            'daemon_id': self.daemon_id, 'pid': os.getpid(), 'instance_created_at_utc': self._identity_started_at,
            'distribution_version': package_version, 'source_revision': None,
            'python_version': sys.version.split()[0],
            'worker_alive': alive, 'owner_only': self.experimental_owner_only is True,
            'loop': 'simple_loop' if is_owner_worker else 'unknown',
            'loop_status': 'configured_worker_alive' if is_owner_worker and alive else
                           'configured_worker_not_alive' if is_owner_worker else 'unverified',
            'owner_host_bash_mode': host_bash_mode,
            'owner_telegram_status': telegram_status,
            'loaded_code_sha256': fingerprints,
            'identity_scope': 'Selected loaded function code only; not a complete build fingerprint or proof of executed tasks.',
        }

    def trusted_local_bash_settings(self) -> dict[str, Any]:
        """Report the persisted development preference and the live worker state."""
        enabled = _read_trusted_local_bash_preference()
        identity = self.runtime_identity()
        active = None
        if identity['loop_status'] == 'configured_worker_alive':
            mode = identity['owner_host_bash_mode']
            if mode == 'trusted_local_unprotected':
                active = True
            elif mode in {'disabled', 'blocked_missing_authority'}:
                active = False
        return {'enabled': enabled, 'active': active,
                'restart_required': enabled != active if active is not None else None}

    def set_trusted_local_bash_settings(self, enabled: bool) -> dict[str, Any]:
        """Persist a local development preference; never change a running worker."""
        if type(enabled) is not bool:
            raise ValueError('trusted_local_bash_setting_invalid')
        _write_trusted_local_bash_preference(enabled)
        return self.trusted_local_bash_settings()

    def owner_continuation_settings(self) -> dict[str, Any]:
        raw = self.runtime.user_store._setting('owner_continuation_checkpoint')
        try:
            value = json.loads(raw) if raw else None
            if (not isinstance(value, dict) or set(value) != {'metric', 'interval'}
                    or value['metric'] not in {'actions', 'model_calls'}
                    or type(value['interval']) is not int
                    or not 1 <= value['interval'] <= (9 if value['metric'] == 'actions' else 10)):
                return {'enabled': False}
            return {'enabled': True, **value}
        except (ValueError, TypeError):
            return {'enabled': False}

    @staticmethod
    def _owner_continuation_window(metric: str, interval: int, *, total, elapsed_ms,
                                   action_ceiling, token_ceilings) -> dict[str, Any]:
        # Keep the grant terms for finite legacy budgets while preserving explicit ceilings.
        increment = {
            'actions': 10 if total['actions'] is not None and action_ceiling is None else 0,
            'model_calls': 12 if total['model_calls'] is not None else 0,
            'input_tokens': 786432 if total['input_tokens'] is not None and 'input_tokens' not in token_ceilings else 0,
            'output_tokens': 196608 if total['output_tokens'] is not None and 'output_tokens' not in token_ceilings else 0,
        }
        if increment[metric]:
            increment[metric] = interval
        elapsed_increment = 165000 if elapsed_ms is not None else 0
        return {'increment': increment, 'increment_caps': dict(increment),
                'elapsed_increment_ms': elapsed_increment, 'elapsed_increment_cap_ms': elapsed_increment,
                'total_caps': None, 'total_elapsed_cap_ms': None}

    def set_owner_continuation_settings(self, value: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(value, dict) or set(value) not in ({'enabled'}, {'enabled', 'metric', 'interval'}) or type(value.get('enabled')) is not bool:
            raise ValueError('owner_continuation_settings_invalid')
        if value['enabled']:
            metric, interval = value.get('metric'), value.get('interval')
            if (metric not in {'actions', 'model_calls'} or type(interval) is not int
                    or not 1 <= interval <= (9 if metric == 'actions' else 10)):
                raise ValueError('owner_continuation_settings_invalid')
            encoded = json.dumps({'metric': metric, 'interval': interval})
        else:
            if set(value) != {'enabled'}:
                raise ValueError('owner_continuation_settings_invalid')
            encoded = ''
        self.runtime.user_store._set_setting('owner_continuation_checkpoint', encoded)
        return self.owner_continuation_settings()

    def _start_owner_only(self) -> None:
        """Start the explicitly selected read-only owner worker and socket.

        This deliberately does not start the legacy scheduler, integrations or
        V3 worker. Fenced queue ownership and an atomic owner processor are
        required; uncertain claims are left untouched rather than reclaimed.
        """
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_read_processor import OwnerReadConversationProcessor
        from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
        processor = getattr(self.runtime.processor, 'owner_read_candidate', None)
        if (type(self.experimental_owner_only) is not bool
                or type(self.runtime.queue) is not SQLiteMessageQueue
                or self.runtime.queue.experimental_claim_fencing is not True
                or not isinstance(processor, OwnerReadConversationProcessor)
                or processor.atomic_checkpoints is None):
            raise RuntimeError('owner_worker_configuration_invalid')
        failure = None
        with self._lifecycle_lock:
            if self._stopped or getattr(self, '_owner_start_failed', False):
                raise RuntimeError('alphonse_v2_daemon_stopped')
            if self._processor_thread is not None and self._processor_thread.is_alive():
                return
            self._acquire_single_instance_lock()
            try:
                # Keep the check, IPC startup and worker creation in one
                # lifecycle critical section. Concurrent calls on this same
                # object share the process lock and otherwise can both start
                # an owner worker before either publishes its thread.
                self._stop.clear()
                from .owner_image_history import purge_unconsented_images
                with self.runtime.queue._connect() as conn:
                    purge_unconsented_images(conn)
                processor.selected_draft_sink = self.register_owner_checkpoint
                if self.owner_telegram_enabled:
                    from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_delivery import ensure_schema
                    from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_ingress import ensure_telegram_origin_schema
                    from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_listener import TelegramOwnerListener
                    with self.runtime.queue._connect() as conn:
                        ensure_telegram_origin_schema(conn)
                        ensure_schema(conn)
                    telegram = next((item for item in self.runtime.integration_store.list_enabled()
                                     if item.provider_key == 'telegram'), None)
                    if telegram is not None:
                        self._owner_telegram_listener = TelegramOwnerListener(
                            self.runtime.queue, self.runtime.integration_store, telegram.integration_id)
                        self._owner_telegram_listener.start()
                        self._owner_telegram_reminder_thread = threading.Thread(
                            target=self._owner_telegram_reminder_loop, name='alphonse-telegram-reminders', daemon=True)
                        self._owner_telegram_reminder_thread.start()
                if (getattr(getattr(self.runtime, 'user_store', None), 'db_path', None)
                        and self.runtime.queue.db_path not in (None, ':memory:')
                        and os.path.realpath(self.runtime.queue.db_path) == os.path.realpath(self.runtime.user_store.db_path)):
                    from .owner_timers import OwnerTimers
                    self.owner_timers = OwnerTimers(self.runtime.queue.db_path)
                    self.owner_timers.worker.start()
                self.ipc.experimental_owner_ingress = True
                self.ipc.start()
                self._processor_thread = threading.Thread(target=self._owner_process_loop_with_release,
                    name='alphonse-owner-read', daemon=True)
                monitor = getattr(self, 'monitor', None)
                if monitor is not None:
                    monitor.recover_interrupted()
                self._processor_thread.start()
                self._owner_separate_thread = threading.Thread(target=self._owner_separate_loop,
                    name='alphonse-owner-separate', daemon=True)
                self._owner_separate_thread.start()
                from .integrations.mcp_management import McpManagement

                if isinstance(getattr(self.runtime, 'mcp_management', None), McpManagement):
                    self._owner_mcp_readback_thread = threading.Thread(target=self._owner_mcp_readback_loop,
                        name='alphonse-owner-mcp-readback', daemon=True)
                    self._owner_mcp_readback_thread.start()
                if monitor is not None:
                    self._owner_monitor_thread = threading.Thread(
                        target=self._owner_monitor_loop, name='alphonse-monitor', daemon=True)
                    self._owner_monitor_thread.start()
                if getattr(self, 'dreaming', None) is not None:
                    self.dreaming.worker.start()
            except Exception as exc:
                # Block another start before releasing the lifecycle lock,
                # but perform stop/join after releasing it: IPC and worker
                # cleanup may themselves need that lock.
                self._owner_start_failed = True
                failure = exc
        if failure is not None:
            self.stop()
            raise failure

    def _owner_process_loop_with_release(self) -> None:
        self._owner_process_loop()

    def _owner_telegram_reminder_loop(self) -> None:
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_reminders import deliver_due_reminders

        listener = self._owner_telegram_listener
        while not self._stop.is_set():
            try:
                deliver_due_reminders(self.runtime.queue, self.runtime.conversation_store,
                    integration_id=listener.integration_id, send=listener.send_reply, stopping=self._stop.is_set)
            except Exception:
                # A transient database failure should not terminate due delivery.
                logger.warning('Telegram reminder scan failed')
                self._stop.wait(1)
            self._stop.wait(max(.1, self.poll_interval_sec))

    def _owner_monitor_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.monitor.run_once(stopping=self._stop.is_set)
            except Exception:
                # Preserve other work and avoid logging private provider content.
                logger.warning('Monitor check could not be recorded')
                self._stop.wait(5)
            self._stop.wait(max(.1, self.poll_interval_sec))

    def _release_after_owner_quiescence(self) -> None:
        """Retain process exclusion until worker and accepted requests exit."""
        if getattr(self, 'dreaming', None) is not None:
            self.dreaming.worker.join()
        worker = self._processor_thread
        if worker is not None and worker.is_alive():
            worker.join()
        separate = getattr(self, '_owner_separate_thread', None)
        if separate is not None and separate.is_alive():
            separate.join()
        readback = getattr(self, '_owner_mcp_readback_thread', None)
        if readback is not None and readback.is_alive():
            readback.join()
        reminders = getattr(self, '_owner_telegram_reminder_thread', None)
        if reminders is not None and reminders.is_alive():
            reminders.join()
        monitor_worker = getattr(self, '_owner_monitor_thread', None)
        if monitor_worker is not None and monitor_worker.is_alive():
            monitor_worker.join()
        if self.owner_timers and self.owner_timers.worker.is_alive():
            self.owner_timers.worker.join()
        listener = getattr(self, '_owner_telegram_listener', None)
        if listener is not None:
            while not listener.stop(timeout=60):
                pass
        wait = getattr(self.ipc, 'wait_quiescent', None)
        if callable(wait) and wait():
            self._release_single_instance_lock()

    def _maintain_owner_claim(self, checkpoint, finished, lost, is_cancelled) -> None:
        from .core.intelligence.simple_loop.owner_claim_continuity import (
            OWNER_WORKER_HEARTBEAT_SECONDS, renew_owner_worker_claim,
        )

        while not finished.wait(OWNER_WORKER_HEARTBEAT_SECONDS):
            if is_cancelled():
                return
            try:
                renew_owner_worker_claim(checkpoint)
            except Exception as exc:
                lost.set()
                logger.info('owner worker claim could not renew (%s)', type(exc).__name__)
                return

    def _owner_task_context(self, receipt, *, cancellation_checker, effect_commit, gmail_approval_until=None,
                            gmail_interactive_review=False, separate_conversation=False):
        from alphonse.agent_v2.core.core import CoreLoopContext

        if separate_conversation:
            from .core.intelligence.simple_loop.owner_clock import OWNER_CLOCK_TOOL_ID
            from .core.tools.registry import InMemoryToolRegistry
            from .core.tools.registry.native.memory import READ_MEMORY_SOURCE_TOOL_ID, SEARCH_MEMORY_TOOL_ID

            tools = InMemoryToolRegistry()
            for tool_id in (SEARCH_MEMORY_TOOL_ID, READ_MEMORY_SOURCE_TOOL_ID, OWNER_CLOCK_TOOL_ID):
                definition = self.runtime.core.tools.get_definition(tool_id)
                if definition is not None and definition.descriptor.read_only is True:
                    tools.register(definition)
            context = CoreLoopContext(messages=self.runtime.queue, claim_receipt=receipt, tools=tools,
                inference=self.runtime.core.inference, system_one=self.runtime.core.system_one,
                conversation_store=self.runtime.conversation_store,
                user_timezone_provider=self.runtime.user_store.timezone, cancellation_checker=cancellation_checker)
            context.owner_separate_conversation = True
            return context

        return CoreLoopContext(messages=self.runtime.queue, claim_receipt=receipt,
            tools=self.runtime.core.tools, inference=self.runtime.core.inference,
            system_one=self.runtime.core.system_one,
            conversation_store=self.runtime.conversation_store,
            identity_resolver=self.runtime.identity_resolver,
            project_store=self.runtime.project_store,
            owner_gmail_service=self.runtime.owner_gmail_service,
            owner_outlook_service=self.runtime.owner_outlook_service,
            owner_calendar_service=self.runtime.owner_calendar_service,
            owner_calendar_edit_service=self.runtime.integration_management.calendar_edits,
            owner_gmail_search_service=self.runtime.owner_gmail_search_service,
            owner_monitor=getattr(self, 'monitor', None),
            owner_timers=getattr(self, 'owner_timers', None),
            owner_gmail_interactive_review=gmail_interactive_review,
            owner_gmail_approval_until=gmail_approval_until,
            owner_mcp_service=self.runtime.mcp_management,
            owner_integration_db_path=getattr(getattr(self.runtime, 'integration_store', None), 'db_path', None),
            schedule_store=self.runtime.schedule_store,
            owner_schedule_store=self.runtime.owner_schedule_store,
            owner_schedule_creation_enabled=(self.runtime.owner_schedule_store is not None),
            skill_store=self.runtime.core.skill_store,
            artifact_resources=self.runtime.core.artifact_resources,
            skill_bindings=self.runtime.core.skill_bindings,
            user_timezone_provider=self.runtime.user_store.timezone,
            owner_effect_commit=effect_commit, cancellation_checker=cancellation_checker)

    def _owner_mcp_readback_loop(self) -> None:
        """Run one bounded prior-daemon readback without occupying Conversation."""
        from .core.intelligence.simple_loop.owner_mcp_reconciliation import recover_interrupted_mcp_claim

        queue = self.runtime.queue
        store = self.runtime.processor.owner_read_candidate.atomic_checkpoints
        while not self._stop.is_set():
            try:
                pending, recovered = recover_interrupted_mcp_claim(queue, store, service=self.runtime.mcp_management,
                    lease_owner=self.daemon_id, clock=self._owner_claim_clock)
                if not pending:
                    # Exclusive ownership prevents new prior-daemon dispatches.
                    return
                if recovered is not None:
                    self._run_owner_mcp_readback(store, *recovered)
            except Exception as exc:
                logger.info('owner MCP readback could not be recovered (%s)', type(exc).__name__)
            self._stop.wait(max(.1, self.poll_interval_sec))

    def _run_owner_mcp_readback(self, store, acquired, version) -> None:
        from .core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerAtomicCheckpoint
        from .core.intelligence.simple_loop.owner_mcp_reconciliation import finish_interrupted_mcp_reply
        from .core.intelligence.task_state import TaskState

        message_id = acquired.claim_receipt.message_id
        coordinator = self._owner_readback_cancel
        with self._owner_status_lock:
            self._owner_statuses[message_id] = 'pending'
            self._owner_failure_codes.pop(message_id, None)
        ready = False
        try:
            task = TaskState.from_message(acquired.message, message_id=message_id)
            task.task_id = message_id
            checkpoint = OwnerAtomicCheckpoint(self.runtime.queue, store, task,
                acquired.claim_receipt, clock=self._owner_claim_clock)
            checkpoint.version = version
            context = self._owner_task_context(acquired.claim_receipt,
                cancellation_checker=lambda: self._stop.is_set() or coordinator.is_cancelled(message_id),
                effect_commit=lambda commit, *, terminal=True: coordinator.commit_if_active(message_id, commit, terminal=terminal))
            coordinator.activate(message_id=message_id, task_id=task.task_id, user_id=task.user,
                                 project_id=task.project_id or '', metadata=task.metadata)
            with self._owner_checkpoint_lock:
                self._active_owner_readback = checkpoint
            self._desktop_delivery_changed(task.user)
            finish_interrupted_mcp_reply(checkpoint, context)
            self.register_owner_checkpoint(checkpoint, context)
            ready = True
        except Exception as exc:
            logger.info('owner MCP reconciliation did not produce a reply (%s)', type(exc).__name__)
        finally:
            coordinator.clear(message_id)
            with self._owner_checkpoint_lock:
                self._active_owner_readback = None
            with self._owner_status_lock:
                self._owner_statuses[message_id] = 'ready' if ready else 'failed'
                if not ready:
                    self._owner_failure_codes[message_id] = 'needs_attention'
            self._desktop_delivery_changed(acquired.claim_receipt.user_id)

    def desktop_delivery_revision(self, owner: str) -> int:
        with self._owner_status_lock:
            return self._desktop_delivery_revisions.get(owner, 0)

    def _desktop_delivery_changed(self, owner: str) -> None:
        """Invalidate tracked delivery commands without inspecting or recovering them."""
        with self._owner_status_lock:
            revisions = self._desktop_delivery_revisions
            revisions[owner] = revisions.get(owner, 0) + 1
        self.desktop_session_signal.changed()

    def _live_owner_readback(self, message_id=None):
        if getattr(self, '_owner_mcp_readback_thread', None) is None or self._stop.is_set():
            return None
        with self._owner_checkpoint_lock:
            checkpoint = self._active_owner_readback
        if (checkpoint is None or (message_id is not None and checkpoint.task.message_id != message_id)
                or not checkpoint.queue.verify_trusted_local_owner_claim(
                    checkpoint.receipt, checkpoint.task, clock=checkpoint.clock)):
            return None
        return checkpoint

    def active_owner_readback_id(self, owner_id=None):
        from .core.intelligence.simple_loop.owner_mcp_reconciliation import readback_still_authorized

        checkpoint = self._live_owner_readback()
        if checkpoint is None or (owner_id is not None and checkpoint.task.user != owner_id):
            return None
        message_id = checkpoint.task.message_id
        if (readback_still_authorized(checkpoint, self.runtime.mcp_management)
                and self._owner_readback_cancel.can_cancel(message_id)):
            return message_id
        return None

    @contextmanager
    def _yield_owner_read(self, task, is_cancelled):
        """Track the attested native read and any authorized separate slot."""
        gap = _OwnerReadWait(task.message_id, task.user, is_cancelled)
        with self._owner_read_gap_lock:
            if not is_cancelled():
                self._owner_read_gap = gap
                self._desktop_delivery_changed(gap.owner)
        try:
            yield
        finally:
            with self._owner_read_gap_lock:
                if self._owner_read_gap is gap:
                    self._owner_read_gap = None
                    self._desktop_delivery_changed(gap.owner)

    def _foreground_read_status(self, message_id):
        if not hasattr(self, '_owner_read_gap_lock'):
            return {}
        worker = self._owner_separate_thread
        available = worker is not None and worker.is_alive() and self._owner_separate_cancel.active() is None
        with self._owner_read_gap_lock:
            gap = self._owner_read_gap
            if gap is None or message_id != gap.message_id or gap.cancelled():
                return {}
            status = {'foreground_waiting': True}
            if available and gap.slot_available:
                status['foreground_yielded'] = True
            return status

    def active_owner_waiting_id(self, actor: str) -> str | None:
        """Discover a local owner's attested foreground wait after UI reload."""
        with self._owner_read_gap_lock:
            gap = self._owner_read_gap
        if gap is None or gap.owner != actor or gap.cancelled():
            return None
        with self._owner_status_lock:
            active = self._owner_active_conversations.get(gap.message_id)
        if active is None:
            return None
        checkpoint, _ = active
        if (checkpoint.task.user != actor or not checkpoint.queue.verify_trusted_local_owner_claim(
                checkpoint.receipt, checkpoint.task, clock=checkpoint.clock)):
            return None
        with self._owner_read_gap_lock:
            return gap.message_id if self._owner_read_gap is gap and not gap.cancelled() else None

    def _owner_separate_loop(self) -> None:
        from .core.messages.queue import MessageSelector
        from .core.intelligence.simple_loop.owner_claim_continuity import OWNER_WORKER_LEASE

        queue = self.runtime.queue
        while not self._stop.is_set():
            with self._owner_read_gap_lock:
                gap = self._owner_read_gap
            if gap is not None and gap.slot_available and not gap.cancelled():
                try:
                    with queue._connect() as conn:
                        row = conn.execute("""SELECT q.message_id FROM v2_inbound_messages q
                            JOIN v2_trusted_owner_ingress o ON o.message_id=q.message_id AND o.owner_id=q.user_id
                            WHERE q.status='pending' AND q.user_id=? AND o.peer_uid=?
                              AND json_valid(q.metadata_json)
                              AND json_type(q.metadata_json, '$.separate_conversation')='true'
                            ORDER BY q.sequence LIMIT 1""", (gap.owner, os.getuid())).fetchone()
                    if row is not None:
                        with self._owner_read_gap_lock:
                            if self._owner_read_gap is not gap or gap.cancelled():
                                continue
                            # Claim one slot at a time. The separate turn's
                            # scope stays fixed if the primary read returns.
                            gap.slot_available = False
                            self._desktop_delivery_changed(gap.owner)
                        message_id = row['message_id']
                        try:
                            acquired = queue.claim_next(selector=MessageSelector(message_id=message_id),
                                lease_owner=self.daemon_id, lease_seconds=int(OWNER_WORKER_LEASE.total_seconds()))
                            if acquired is not None:
                                self._run_owner_turn(acquired, message_id=message_id,
                                    continuation_config=None, secondary=True)
                        finally:
                            with self._owner_read_gap_lock:
                                if self._owner_read_gap is gap:
                                    gap.slot_available = True
                                    self._desktop_delivery_changed(gap.owner)
                except Exception:
                    logger.warning('separate owner conversation could not be scheduled')
            self._stop.wait(self.poll_interval_sec)

    def _owner_process_loop(self) -> None:
        from alphonse.agent_v2.core.messages.queue import MessageSelector
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_deferred_work import due_deferred_work, wake_deferred_work
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_acquisition import recover_gmail_acquisition
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_claim_continuity import (
            OWNER_WORKER_LEASE, recover_quiescent_owner_claim,
        )
        queue = self.runtime.queue
        processor = self.runtime.processor.owner_read_candidate
        while not self._stop.is_set():
            message_id = ''
            acquired = None
            try:
                listener = self._owner_telegram_listener
                if listener is not None and processor.atomic_checkpoints is not None:
                    from .core.intelligence.simple_loop.owner_telegram_recovery import notify_interrupted_telegram
                    try:
                        notify_interrupted_telegram(queue, processor.atomic_checkpoints,
                            integration_id=listener.integration_id, lease_owner=self.daemon_id,
                            cancelled=lambda mid: self._stop.is_set() or self.kill_switch.is_cancelled(mid),
                            send=listener.send_reply)
                    except Exception as exc:
                        # A damaged or revoked prior request must not starve new work.
                        logger.warning('Telegram recovery unavailable (%s)', type(exc).__name__)
                continuation_config = self.owner_continuation_settings()
                continuation_config = ({'metric': continuation_config['metric'], 'interval': continuation_config['interval']}
                                       if continuation_config['enabled'] and getattr(self, '_continuation_experimental_enabled', False) else None)
                continuation_version = None
                recovered_claim_version = None
                deferred_resume = None
                recovered_active = False
                gmail_resume = False
                held = None
                if getattr(self, '_continuation_experimental_enabled', False):
                    with queue._connect() as conn:
                        origin_exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_trusted_owner_ingress'").fetchone()
                        held_rows = conn.execute('''SELECT q.message_id FROM v2_inbound_messages q
                        JOIN v2_trusted_owner_ingress o ON o.message_id=q.message_id
                        JOIN v2_task_checkpoints c ON c.task_id=q.message_id AND c.owner_id=q.user_id
                        WHERE q.status='processing' AND json_valid(c.task_state_json)
                          AND json_extract(c.task_state_json,'$.metadata.owner_continuation_handoff.status')='held'
                          AND json_extract(c.task_state_json,'$.metadata.owner_continuation_grant.expires_at_ms')>?
                        ORDER BY q.sequence LIMIT 100''', (int(datetime.now(timezone.utc).timestamp() * 1000),)).fetchall() if origin_exists else []
                        held = next((item for item in held_rows if item['message_id'] not in self._continuation_failed_reclaims), None)
                if held:
                    from alphonse.agent_v2.core.intelligence.simple_loop.owner_continuation_reclaim import reclaim_approved_pause
                    message_id = str(held['message_id'])
                    try:
                        acquired, continuation_version = reclaim_approved_pause(queue, processor.atomic_checkpoints,
                            message_id, lease_owner=self.daemon_id,
                            cancellation_checker=lambda: self._stop.is_set() or self.kill_switch.is_cancelled(message_id))
                    except Exception:
                        # A damaged held request must not prevent unrelated
                        # owner messages from being claimed and processed.
                        with self._owner_status_lock:
                            self._owner_statuses[message_id] = 'failed'
                            self._owner_failure_codes[message_id] = 'needs_attention'
                        self._continuation_failed_reclaims.add(message_id)
                        acquired = None
                if acquired is None and getattr(self, '_continuation_experimental_enabled', False):
                    with queue._connect() as conn:
                        activated_rows = conn.execute('''SELECT q.message_id FROM v2_inbound_messages q
                            JOIN v2_trusted_owner_ingress o ON o.message_id=q.message_id
                            JOIN v2_task_checkpoints c ON c.task_id=q.message_id AND c.owner_id=q.user_id
                            WHERE q.status='processing' AND datetime(q.lease_expires_at)<=datetime('now')
                              AND json_valid(c.task_state_json)
                              AND json_array_length(json_extract(c.task_state_json,'$.metadata.owner_continuation_history'))>0
                              AND json_extract(c.task_state_json,'$.metadata.owner_continuation_pause') IS NULL
                            ORDER BY q.sequence LIMIT 100''').fetchall() if origin_exists else []
                        activated = next((item for item in activated_rows if item['message_id'] not in self._continuation_failed_reclaims), None)
                    if activated:
                        from alphonse.agent_v2.core.intelligence.simple_loop.owner_continuation_reclaim import reclaim_quiescent_activated
                        message_id = str(activated['message_id'])
                        try:
                            acquired, continuation_version = reclaim_quiescent_activated(queue, processor.atomic_checkpoints,
                                message_id, lease_owner=self.daemon_id,
                                cancellation_checker=lambda: self._stop.is_set() or self.kill_switch.is_cancelled(message_id))
                            recovered_active = True
                        except Exception:
                            with self._owner_status_lock:
                                self._owner_statuses[message_id] = 'failed'
                                self._owner_failure_codes[message_id] = 'needs_attention'
                            self._continuation_failed_reclaims.add(message_id)
                            acquired = None
                if acquired is None:
                    now = datetime.now(timezone.utc)
                    for deferred_id in due_deferred_work(queue, int(now.timestamp() * 1000)):
                        if deferred_id in self._continuation_failed_reclaims:
                            continue
                        try:
                            acquired, continuation_version, deferred_resume = wake_deferred_work(
                                queue, processor.atomic_checkpoints, deferred_id, lease_owner=self.daemon_id, now=now,
                                cancellation_checker=lambda: self._stop.is_set() or self.kill_switch.is_cancelled(deferred_id))
                        except Exception:
                            with self._owner_status_lock:
                                self._owner_statuses[deferred_id] = 'failed'
                                self._owner_failure_codes[deferred_id] = 'needs_attention'
                            self._continuation_failed_reclaims.add(deferred_id)
                            continue
                        message_id = deferred_id
                        break
                if acquired is None and processor.atomic_checkpoints is not None:
                    recovered = recover_gmail_acquisition(
                        queue, processor.atomic_checkpoints, lease_owner=self.daemon_id, clock=self._owner_claim_clock)
                    if recovered is not None:
                        acquired, recovered_claim_version = recovered
                        message_id = acquired.claim_receipt.message_id
                        gmail_resume = True
                if acquired is None and processor.atomic_checkpoints is not None:
                    recovered = recover_quiescent_owner_claim(
                        queue, processor.atomic_checkpoints, lease_owner=self.daemon_id, clock=self._owner_claim_clock)
                    if recovered is not None:
                        acquired, recovered_claim_version = recovered
                        message_id = acquired.claim_receipt.message_id
                # A held follow-up can become trusted ingress only after its
                # predecessor has a verified, acknowledged conversation turn.
                # The store serializes release with ingress and removal. No
                # failed, cancelled or uncertain predecessor is replayed.
                with queue._connect() as conn:
                    has_followups = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_held_followups'").fetchone()
                if has_followups:
                    from alphonse.agent_v2.owner_followups import OwnerFollowups
                    owner = self.runtime.user_store.admin_user()
                    if owner is not None and owner.is_active is True and owner.role in ('admin', 'owner'):
                        OwnerFollowups(queue, owner.user_id, os.getuid()).release_next()
                # Only schedules created by the current owner path have the
                # separate provenance row. Legacy schedules remain paused.
                from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_origin import stage_due_occurrence_locked
                with queue._connect() as conn:
                    has_schedules = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_schedule_origins'").fetchone()
                    if has_schedules:
                        conn.execute('BEGIN IMMEDIATE')
                        now = queue._owner_schedule_clock()
                        candidates = conn.execute('''SELECT o.scheduled_task_id FROM v2_owner_schedule_origins o
                            JOIN v2_scheduled_tasks t ON t.scheduled_task_id=o.scheduled_task_id
                            WHERE t.status='active' AND t.job_kind='prompt' AND julianday(t.next_run_at)<=julianday(?)
                            ORDER BY t.next_run_at''', (now.astimezone(timezone.utc).isoformat(),)).fetchall()
                        for candidate in candidates:
                            try:
                                stage_due_occurrence_locked(conn, candidate['scheduled_task_id'], now=now)
                            except ValueError:
                                # Not-yet-due, revoked or invalid schedules are
                                # never made into owner-authorized messages.
                                continue
                # Claim only a server-bound local-owner ingress. Generic queue
                # messages belong to other paths and must never be consumed.
                with queue._connect() as conn:
                    origin = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_trusted_owner_ingress'").fetchone()
                    schedules = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_schedule_occurrences'").fetchone()
                    filters = []
                    if origin:
                        filters.append('EXISTS (SELECT 1 FROM v2_trusted_owner_ingress o WHERE o.message_id=q.message_id)')
                    if schedules:
                        filters.append("EXISTS (SELECT 1 FROM v2_owner_schedule_occurrences x WHERE x.message_id=q.message_id AND x.state='queued')")
                    if self._owner_telegram_listener is not None:
                        filters.append('EXISTS (SELECT 1 FROM v2_owner_telegram_ingress t WHERE t.message_id=q.message_id)')
                    row = conn.execute("SELECT q.message_id FROM v2_inbound_messages q WHERE q.status='pending' AND ("
                        + ' OR '.join(filters) + ") ORDER BY q.sequence LIMIT 1").fetchone() if filters else None
                if row is None and acquired is None:
                    self._stop.wait(self.poll_interval_sec)
                    continue
                if acquired is None:
                    message_id = str(row['message_id'])
                    acquired = queue.claim_next(selector=MessageSelector(message_id=message_id),
                                                lease_owner=self.daemon_id,
                                                lease_seconds=int(OWNER_WORKER_LEASE.total_seconds()))
                if acquired is None:
                    self._stop.wait(self.poll_interval_sec)
                    continue
                self._run_owner_turn(acquired, message_id=message_id, continuation_config=continuation_config,
                    continuation_version=continuation_version, recovered_claim_version=recovered_claim_version,
                    deferred_resume=deferred_resume, recovered_active=recovered_active, gmail_resume=gmail_resume)
            except Exception:
                if message_id:
                    with self._owner_status_lock:
                        self._owner_statuses[message_id] = 'failed'
                        self._owner_failure_codes[message_id] = 'needs_attention'
                logger.exception('owner scheduling failed')
                self._stop.wait(self.poll_interval_sec)

    def _run_owner_turn(self, acquired, *, message_id, continuation_config,
                        continuation_version=None, recovered_claim_version=None,
                        deferred_resume=None, recovered_active=False, secondary=False, gmail_resume=False):
        from .core.core import ProcessingStatus
        from .core.intelligence.task_state import TaskState
        from .core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerAtomicCheckpoint
        from .core.intelligence.simple_loop.owner_budget import host_token_limits, owner_action_ceiling

        queue = self.runtime.queue
        processor = self.runtime.processor.owner_read_candidate
        coordinator = self._owner_separate_cancel if secondary else self.kill_switch
        task = None
        worker_claim = None
        scheduled_occurrence = False
        local_origin = False
        try:
            gmail_approval_until = (datetime.fromtimestamp(deferred_resume['work_deadline_ms'] / 1000, tz=timezone.utc)
                                    if deferred_resume is not None and 'work_deadline_ms' in deferred_resume else None)
            with self._owner_status_lock:
                self._owner_statuses[message_id] = 'pending'
                self._owner_failure_codes.pop(message_id, None)
            task = TaskState.from_message(acquired.message, message_id=message_id)
            task.task_id = message_id
            if continuation_version is not None:
                task._checkpoint_version = continuation_version
            elif recovered_claim_version is not None:
                task._checkpoint_version = recovered_claim_version
            with queue._connect() as conn:
                schedule_table = conn.execute("SELECT 1 FROM sqlite_master WHERE name='v2_owner_schedule_occurrences'").fetchone()
                scheduled_occurrence = bool(schedule_table and conn.execute(
                    'SELECT 1 FROM v2_owner_schedule_occurrences WHERE message_id=? AND owner_id=?',
                    (message_id, task.user)).fetchone())
                local_origin_table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_trusted_owner_ingress'").fetchone()
                local_origin = bool(local_origin_table and conn.execute(
                    'SELECT 1 FROM v2_trusted_owner_ingress WHERE message_id=? AND owner_id=?',
                    (message_id, task.user)).fetchone())
            separate = task.metadata.get('separate_conversation') is True
            if secondary and (not separate or not local_origin or scheduled_occurrence):
                raise RuntimeError('owner_separate_conversation_unavailable')
            self._activate_kill_switch_task(acquired, task, coordinator=coordinator)
            if local_origin:
                self._desktop_delivery_changed(task.user)
            cancelled = threading.Event()
            claim_lost = threading.Event()
            def is_cancelled(current_id=message_id, cancellation=cancelled):
                if self._stop.is_set() or coordinator.is_cancelled(current_id):
                    cancellation.set()
                return cancellation.is_set()
            context = self._owner_task_context(acquired.claim_receipt,
                gmail_approval_until=gmail_approval_until if not scheduled_occurrence else None,
                gmail_interactive_review=local_origin and not separate and not scheduled_occurrence,
                cancellation_checker=lambda check=is_cancelled, lost=claim_lost: check() or lost.is_set(),
                effect_commit=lambda commit, *, terminal=True, target=message_id: (
                    coordinator.commit_if_active(target, commit) if terminal
                    else coordinator.commit_if_active(target, commit, terminal=False)),
                separate_conversation=separate)
            context.owner_deferred_work_enabled = not separate and processor.atomic_checkpoints is not None
            if local_origin and not separate and not scheduled_occurrence:
                context.owner_read_wait = lambda: self._yield_owner_read(task, context.is_cancelled)
            context.owner_deferred_resume = deferred_resume
            context.owner_gmail_acquisition_resume = gmail_resume
            context.owner_gmail_shutdown_requested = lambda: (
                self._stop.is_set() and not coordinator.is_cancelled(message_id) and not claim_lost.is_set())
            if continuation_config is not None and not separate:
                context.owner_continuation_config = continuation_config
            if continuation_version is not None and deferred_resume is None and not separate:
                context.owner_continuation_resume = not recovered_active
                context.owner_continuation_recover_active = recovered_active
                with queue._connect() as conn:
                    saved_row = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (message_id,)).fetchone()
                    metadata = json.loads(saved_row['task_state_json'])['metadata']
                    pause = (metadata['owner_continuation_history'][-1]['pause'] if recovered_active
                             else metadata['owner_continuation_pause'])
                context.owner_continuation_config = {'metric': pause['metric'], 'interval': pause['interval']}
                saved_limits = metadata['single_loop_checkpoint']['budget']['limits']
                context.owner_continuation_budget_window = self._owner_continuation_window(
                    pause['metric'], pause['interval'],
                    total=saved_limits['total'], elapsed_ms=saved_limits['elapsed_ms'],
                    action_ceiling=owner_action_ceiling(task.metadata, metadata),
                    token_ceilings=host_token_limits(metadata))
            result = None
            scheduled_recorded = False
            activity = None
            listener = None if separate else self._owner_telegram_listener
            if listener is not None and callable(getattr(listener, 'begin_activity', None)):
                try:
                    activity = listener.begin_activity(message_id, cancelled=is_cancelled)
                except Exception:
                    # Feedback must never change task execution or delivery.
                    pass
            heartbeat = None
            heartbeat_finished = threading.Event()
            if (local_origin or (listener is not None and not scheduled_occurrence)) and processor.atomic_checkpoints is not None:
                worker_claim = OwnerAtomicCheckpoint(queue, processor.atomic_checkpoints, task,
                    acquired.claim_receipt, clock=self._owner_claim_clock)
                if local_origin:
                    with self._owner_status_lock:
                        self._owner_active_conversations[message_id] = (worker_claim, coordinator)
                heartbeat = threading.Thread(target=self._maintain_owner_claim,
                    args=(worker_claim, heartbeat_finished, claim_lost, is_cancelled), name='owner-claim-heartbeat')
                heartbeat.start()
            try:
                result = processor.process(task, context)
            except Exception:
                # An exceptional exit can precede the first checkpoint. Report
                # through the same fenced, single-send path as normal failures.
                if worker_claim is not None and worker_claim.telegram_origin and not is_cancelled():
                    from .core.intelligence.simple_loop.owner_telegram_handoff import send_failure_reply
                    try:
                        send_failure_reply(queue, acquired.claim_receipt, task,
                                           cancelled=is_cancelled, send=listener.send_reply)
                    except Exception as exc:
                        logger.warning('Telegram failure reply unavailable (%s)', type(exc).__name__)
                raise
            finally:
                if heartbeat is not None:
                    heartbeat_finished.set()
                    heartbeat.join()
                if activity is not None:
                    activity.set()
                with self._owner_checkpoint_lock:
                    selected_pair = self._owner_checkpoints.get(message_id)
                scheduled_delivery_error = None
                if (result is not None and result.status == ProcessingStatus.WAITING
                        and selected_pair is not None and selected_pair[0].scheduled_origin
                        and not self._stop.is_set() and not cancelled.is_set()):
                    try:
                        from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_scheduled_delivery import (
                            is_telegram_scheduled_origin, stage_scheduled_telegram_reply,
                            dispatch_scheduled_telegram_reply,
                        )
                        telegram_schedule = is_telegram_scheduled_origin(selected_pair[0])
                        if telegram_schedule is None:
                            raise RuntimeError('scheduled_origin_unavailable')
                        if telegram_schedule:
                            if self._owner_telegram_listener is None:
                                raise RuntimeError('telegram_scheduled_delivery_unavailable')
                            stage_scheduled_telegram_reply(selected_pair[0], selected_pair[1])
                            dispatch_scheduled_telegram_reply(selected_pair[0], selected_pair[1],
                                send=self._owner_telegram_listener.send_reply)
                    except Exception as exc:
                        scheduled_delivery_error = exc
                def finish_ready_handoff():
                    nonlocal scheduled_recorded
                    # This callback executes while cancellation is locked
                    # out by finish_handoff. A crash before the marker is
                    # committed must never make the draft recoverable.
                    if (result is not None and result.status == ProcessingStatus.WAITING
                            and selected_pair is not None and not self._stop.is_set()
                            and not claim_lost.is_set() and scheduled_delivery_error is None):
                        if selected_pair[0].scheduled_origin:
                            selected_pair[0].finalize_scheduled_result(selected_pair[1])
                            scheduled_recorded = True
                        else:
                            selected_pair[0].mark_ready_handoff()
                    publish_recovery = getattr(context, '_owner_failure_recovery_publish', None)
                    if (result is not None and result.status == ProcessingStatus.FAILED
                            and callable(publish_recovery) and not self._stop.is_set()
                            and not claim_lost.is_set()):
                        try:
                            publish_recovery()
                        except Exception:
                            pass  # The original failure remains visible.
                    return True
                cancelled_at_finish, _ = coordinator.finish_handoff(
                    message_id, release=finish_ready_handoff, cancel=lambda: True)
                if cancelled_at_finish:
                    cancelled.set()
                if scheduled_delivery_error is not None:
                    raise RuntimeError('scheduled_delivery_unavailable') from scheduled_delivery_error
            with self._owner_checkpoint_lock:
                if scheduled_recorded or claim_lost.is_set():
                    self._owner_checkpoints.pop(message_id, None)
                ready = message_id in self._owner_checkpoints
                pair = self._owner_checkpoints.get(message_id)
            telegram_status = ('superseded' if result.status == ProcessingStatus.SUPERSEDED
                               and worker_claim is not None and worker_claim.telegram_origin else None)
            if ready and pair is not None and pair[0].telegram_origin and not cancelled.is_set():
                from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_handoff import (
                    stage_telegram_reply, dispatch_telegram_reply, finalize_telegram_reply, send_failure_reply,
                )
                try:
                    stage_telegram_reply(pair[0], pair[1])
                    telegram_status = dispatch_telegram_reply(pair[0], pair[1], send=listener.send_reply,
                        prepare_send=getattr(listener, 'prepare_reply', None))
                    if telegram_status == 'provider_accepted':
                        finalize_telegram_reply(pair[0], pair[1])
                except Exception:
                    # Replace only a reply that has not begun dispatch.
                    # The active chat and claim are checked again.
                    telegram_status = send_failure_reply(queue, acquired.claim_receipt, task,
                                                         cancelled=is_cancelled, send=listener.send_reply)
                if telegram_status == 'provider_accepted':
                    with self._owner_checkpoint_lock:
                        self._owner_checkpoints.pop(message_id, None)
                    ready = False
            elif (result.status == ProcessingStatus.FAILED and listener is not None
                    and not is_cancelled()):
                from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_handoff import send_failure_reply
                from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_ingress import verify_telegram_owner_claim
                if verify_telegram_owner_claim(queue, acquired.claim_receipt, task):
                    telegram_status = send_failure_reply(queue, acquired.claim_receipt, task,
                                                         cancelled=is_cancelled, send=listener.send_reply)
            with self._owner_status_lock:
                is_ready = (ready and not cancelled.is_set() and not claim_lost.is_set()
                            and result.status == ProcessingStatus.WAITING)
                is_paused = (not cancelled.is_set() and result.status == ProcessingStatus.WAITING
                             and result.snapshot.metadata.get('status') == 'continuation_paused')
                is_deferred = (not cancelled.is_set() and result.status == ProcessingStatus.WAITING
                               and result.snapshot.metadata.get('status') == 'deferred')
                self._owner_statuses[message_id] = ('telegram_' + telegram_status if telegram_status else
                    ('recorded' if scheduled_recorded else ('ready' if is_ready else
                    ('continuation_paused' if is_paused else 'deferred' if is_deferred else 'failed'))))
                if not is_ready and not is_paused and not is_deferred and not scheduled_recorded and telegram_status is None:
                    self._owner_failure_codes[message_id] = ('needs_attention' if claim_lost.is_set()
                        else _owner_public_failure_code(
                            result.error, cancelled=cancelled.is_set() or result.status == ProcessingStatus.CANCELLED))
                    if 'owner_media' in task.metadata and self._owner_failure_codes[message_id] == 'model_unavailable':
                        self._owner_failure_codes[message_id] = 'media_unavailable'
            if scheduled_occurrence and not is_ready and not scheduled_recorded:
                try:
                    from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_recovery import record_uncertain_schedule
                    record_uncertain_schedule(queue, acquired.claim_receipt, task)
                except Exception:
                    # Expired or invalid claims cannot write the marker;
                    # the read-only observer reports their state as uncertain.
                    logger.warning('scheduled occurrence needs attention; durable marker unavailable')
        except Exception:
            if scheduled_occurrence and acquired is not None and task is not None:
                try:
                    from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_recovery import record_uncertain_schedule
                    record_uncertain_schedule(queue, acquired.claim_receipt, task)
                except Exception:
                    logger.warning('scheduled occurrence needs attention; durable marker unavailable')
            if message_id:
                with self._owner_status_lock:
                    self._owner_statuses[message_id] = 'failed'
                    self._owner_failure_codes[message_id] = 'needs_attention'
            logger.exception('owner read worker failed')
            if not secondary:
                self._stop.wait(self.poll_interval_sec)
        finally:
            coordinator.clear(message_id)
            with self._owner_status_lock:
                active = self._owner_active_conversations.get(message_id)
                if active is not None and active[0] is worker_claim:
                    self._owner_active_conversations.pop(message_id, None)
            if local_origin:
                self._desktop_delivery_changed(acquired.claim_receipt.user_id)

    def owner_processing_ready(self) -> bool:
        return self.owner_processing_blocking_reason() is None

    def owner_processing_blocking_reason(self) -> str | None:
        """Return an owner-safe readiness diagnostic, never a claim fence.

        A live thread alone cannot process owner work while legacy claims
        conflict with the queue's fenced mode. The actual enqueue and claim
        each repeat their own transaction-bound checks.
        """
        if not (self.experimental_owner_only and self._processor_thread is not None
                and self._processor_thread.is_alive() and not self._stop.is_set()):
            return 'worker_unavailable'
        try:
            if self.runtime.queue.claim_mode_blocked():
                return 'legacy_claim_conflict'
        except Exception:
            return 'queue_unavailable'
        return None

    def owner_paused_legacy_requests(self) -> int | None:
        """Count other inbound work this exclusive worker will not process.

        The local owner status reports only a count, never request contents or
        identities. This snapshot does not migrate, release or replay work.
        """
        if not self.experimental_owner_only:
            return None
        try:
            with self.runtime.queue._connect() as conn:
                origin = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_trusted_owner_ingress'").fetchone()
                filter_sql = ("AND NOT EXISTS (SELECT 1 FROM v2_trusted_owner_ingress o WHERE o.message_id=q.message_id)"
                              if origin else "")
                row = conn.execute(f"""SELECT COUNT(*) AS n FROM v2_inbound_messages q
                    WHERE q.status IN ('pending','retry_wait','processing') {filter_sql}""").fetchone()
                return int(row['n'])
        except Exception:
            return None

    def owner_delivered_questions(self) -> list[dict[str, str | bool]]:
        """List bounded, acknowledged owner questions for explicit reply selection.

        The socket handler authenticates the local peer; every candidate is
        revalidated again during enqueue and under the new task's live claim.
        """
        from .desktop_owner_views import delivered_questions_locked
        if not self.experimental_owner_only:
            raise ValueError('owner_question_context_unavailable')
        try:
            with self.runtime.queue._connect() as conn:
                conn.execute('BEGIN')
                admin = conn.execute("""SELECT u.user_id FROM v2_users u JOIN v2_user_settings s
                    ON s.key='admin_user_id' AND s.value=u.user_id
                    WHERE u.role IN ('admin','owner') AND u.is_active=1""").fetchone()
                if admin is None:
                    return []
                actor = str(admin['user_id'])
                return delivered_questions_locked(conn, actor)
        except sqlite3.Error as exc:
            raise ValueError('owner_question_context_unavailable') from exc

    def dismiss_owner_delivered_question(self, message_id: str) -> dict[str, str]:
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_clarification import dismiss_owner_question
        from alphonse.agent_v2.monitor import active_monitor_question_locked, change_monitor_locked

        if not self.experimental_owner_only:
            raise ValueError('owner_question_context_unavailable')
        with self.runtime.queue._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            admin = conn.execute('''SELECT u.user_id FROM v2_users u JOIN v2_user_settings s
                ON s.key='admin_user_id' AND s.value=u.user_id
                WHERE u.role IN ('admin','owner') AND u.is_active=1''').fetchone()
            if admin is None:
                raise PermissionError('owner_question_context_unavailable')
            if active_monitor_question_locked(conn, admin['user_id'], message_id) is not None:
                try:
                    change_monitor_locked(conn, owner=admin['user_id'], monitor_id=message_id, action='dismiss',
                                          now=self.monitor.clock())
                except (AttributeError, ValueError, PermissionError) as exc:
                    raise ValueError('owner_question_context_unavailable') from exc
                return {'message_id': message_id, 'status': 'dismissed'}
            return dismiss_owner_question(conn, admin['user_id'], message_id)

    def _restore_owner_ready(self, message_id: str) -> bool:
        """Restore an unpicked terminal draft after exclusive daemon restart.

        No task is resumed and no effect or inference is replayed. The durable
        marker proves that cancellation handoff completed before the old
        worker stopped. Normal single-instance exclusion must still be held.
        An expired lease can transfer to a fresh generation while the draft
        remains unpicked. The ordinary pickup path revalidates each source.
        """
        if (not self.experimental_owner_only or self._lock_file is None
                or not self.owner_processing_ready()):
            return False
        from alphonse.agent_v2.core.core import CoreLoopContext
        from alphonse.agent_v2.core.intelligence.task_state import TaskState
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerAtomicCheckpoint, _decision_digest
        from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_checkpoint import STATE_KEY
        from alphonse.agent_v2.core.messages.experimental_claim_checkpoint import _claim_digest
        from alphonse.agent_v2.core.messages.sqlite_queue import _row_to_message
        try:
            queue = self.runtime.queue
            with self._owner_checkpoint_lock:
                if message_id in self._owner_checkpoints:
                    return False
                from .core.intelligence.simple_loop.owner_claim_continuity import rebind_expired_owner_draft
                rebind_expired_owner_draft(queue, self.runtime.processor.owner_read_candidate.atomic_checkpoints,
                                           message_id, lease_owner=self.daemon_id, clock=self._owner_claim_clock)
                with queue._connect() as conn:
                    row = conn.execute("""SELECT q.*,c.version AS checkpoint_version
                        FROM v2_inbound_messages q
                        JOIN v2_trusted_owner_ingress o ON o.message_id=q.message_id
                        JOIN v2_task_checkpoints c ON c.task_id=q.message_id AND c.owner_id=q.user_id
                        WHERE q.message_id=? AND q.status='processing' AND o.owner_id=q.user_id""",
                        (message_id,)).fetchone()
                if row is None or type(row['checkpoint_version']) is not int:
                    return False
                queued = _row_to_message(row, include_claim=True)
                task = TaskState.from_message(queued.message, message_id=message_id)
                task.task_id = message_id
                processor = self.runtime.processor.owner_read_candidate
                checkpoint = OwnerAtomicCheckpoint(queue, processor.atomic_checkpoints, task,
                    queued.claim_receipt, clock=self._owner_claim_clock)
                checkpoint.version = row['checkpoint_version']
                with checkpoint._transaction() as conn:
                    _, raw, state, budget = checkpoint._load(conn, checkpoint.version)
                    md = raw['metadata']
                    from .core.intelligence.simple_loop.candidate_decision_policy import OWNER_REPLY_LANGUAGE_KEY
                    from .core.intelligence.simple_loop.owner_budget import HOST_TOKEN_LIMITS_KEY
                    from .core.intelligence.simple_loop.owner_mcp_reply import unresolved_delivery_usage
                    selected, marker = md.get('owner_read_selected_draft'), md.get('owner_read_ready_handoff')
                    allowed = set(task.metadata) | {STATE_KEY, 'owner_read_observations', 'owner_schedule_prior_reads',
                                                    'owner_read_selected_draft', 'owner_read_ready_handoff',
                                                    'owner_steering_included_projection', 'owner_deferred_resume',
                                                    'owner_host_action_limit', HOST_TOKEN_LIMITS_KEY, OWNER_REPLY_LANGUAGE_KEY,
                                                    'owner_household_view'}
                    outbox_exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_outbox'").fetchone()
                    if (state.status not in {'completed', 'waiting_user'} or state.inflight
                            or budget.usage()['in_flight'] or unresolved_delivery_usage(budget)
                            or raw.get('goal') != task.goal
                            or any(json.dumps(md.get(key), sort_keys=True, allow_nan=False)
                                   != json.dumps(value, sort_keys=True, allow_nan=False)
                                   for key, value in task.metadata.items())
                            or set(md) - allowed or not outbox_exists
                            or conn.execute('SELECT 1 FROM v2_outbox WHERE task_id=? LIMIT 1', (message_id,)).fetchone()
                            or conn.execute('SELECT 1 FROM v2_scheduled_handoffs WHERE message_id=?', (message_id,)).fetchone()
                            or 'owner_read_pending_action' in md or 'owner_read_pending_decision' in md
                            or 'owner_read_desktop_pickup_started' in md
                            or not isinstance(selected, dict) or not isinstance(marker, dict)
                            or selected.get('claim_digest') != _claim_digest(queued.claim_receipt)
                            or set(marker) != {'schema_version', 'claim_digest', 'selected_sha256'}
                            or type(marker['schema_version']) is not int or marker['schema_version'] != 1
                            or marker['claim_digest'] != _claim_digest(queued.claim_receipt)
                            or marker['selected_sha256'] != _decision_digest(selected)):
                        return False
                    deferred_resume = md.get('owner_deferred_resume')
                if task.metadata.get('separate_conversation') is True:
                    context = self._owner_task_context(queued.claim_receipt, cancellation_checker=self._stop.is_set,
                                                       effect_commit=None, separate_conversation=True)
                else:
                    context = CoreLoopContext(messages=queue, claim_receipt=queued.claim_receipt,
                        tools=self.runtime.core.tools, inference=self.runtime.core.inference,
                        conversation_store=self.runtime.conversation_store,
                        identity_resolver=self.runtime.identity_resolver,
                        project_store=self.runtime.project_store,
                        owner_gmail_service=self.runtime.owner_gmail_service,
                        owner_outlook_service=self.runtime.owner_outlook_service,
                        owner_calendar_service=self.runtime.owner_calendar_service,
                        owner_calendar_edit_service=self.runtime.integration_management.calendar_edits,
                        owner_gmail_search_service=self.runtime.owner_gmail_search_service,
                        owner_mcp_service=self.runtime.mcp_management,
                        owner_integration_db_path=getattr(getattr(self.runtime, 'integration_store', None), 'db_path', None),
                        schedule_store=self.runtime.schedule_store,
                        owner_schedule_store=self.runtime.owner_schedule_store,
                        skill_store=self.runtime.core.skill_store,
                        artifact_resources=self.runtime.core.artifact_resources,
                        skill_bindings=self.runtime.core.skill_bindings,
                        user_timezone_provider=self.runtime.user_store.timezone,
                        cancellation_checker=lambda: self._stop.is_set())
                context.owner_deferred_resume = deferred_resume
                self._owner_checkpoints[message_id] = (checkpoint, context)
                with self._owner_status_lock:
                    self._owner_statuses[message_id] = 'ready'
                return True
        except Exception:
            return False

    def owner_message_status(self, message_id: str) -> str:
        if not isinstance(message_id, str) or re.fullmatch(r'[0-9a-f]{32}', message_id) is None:
            return 'unavailable'
        try:
            with self.runtime.queue._connect() as conn:
                identity = conn.execute("""SELECT 1 FROM v2_trusted_owner_ingress o
                    JOIN v2_user_settings s ON s.key='admin_user_id' AND s.value=o.owner_id
                    JOIN v2_users u ON u.user_id=o.owner_id AND u.role IN ('admin','owner') AND u.is_active=1
                    WHERE o.message_id=? AND o.peer_uid=?""", (message_id, os.getuid())).fetchone()
                if identity is None:
                    return 'unavailable'
                exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_abandoned'").fetchone()
                if exists and conn.execute("""SELECT 1 FROM v2_owner_abandoned a
                    JOIN v2_trusted_owner_ingress o ON o.message_id=a.message_id AND o.owner_id=a.owner_id
                    JOIN v2_user_settings s ON s.key='admin_user_id' AND s.value=a.owner_id
                    JOIN v2_users u ON u.user_id=a.owner_id AND u.role IN ('admin','owner') AND u.is_active=1
                    WHERE a.message_id=? AND o.peer_uid=?""", (message_id, os.getuid())).fetchone():
                    return 'abandoned'
        except Exception:
            return 'unavailable'
        if message_id in getattr(self, '_continuation_failed_reclaims', set()):
            return 'failed'
        if self._owner_deferral(message_id) is not None:
            return 'deferred'
        try:
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_continuation_detached import open_detached_paused_checkpoint
            paused = open_detached_paused_checkpoint(self.runtime.queue,
                self.runtime.processor.owner_read_candidate.atomic_checkpoints, message_id)
            with paused._transaction() as conn:
                _, raw, _, _ = paused._load(conn, paused.version, allow_paused=True)
                if 'owner_continuation_pause' in raw['metadata']:
                    choice = raw['metadata'].get('owner_continuation_choice')
                    if choice is None:
                        return 'continuation_paused'
                    if isinstance(choice, dict) and choice.get('approved') is False:
                        return 'continuation_declined'
                    if isinstance(choice, dict) and choice.get('approved') is True:
                        grant = raw['metadata'].get('owner_continuation_grant')
                        if isinstance(grant, dict) and type(grant.get('expires_at_ms')) is int:
                            if grant['expires_at_ms'] <= int(datetime.now(timezone.utc).timestamp() * 1000):
                                return 'continuation_expired'
                            return 'continuation_accepted'
        except Exception:
            pass
        with self._owner_status_lock:
            status = self._owner_statuses.get(message_id)
        if status == 'deferred':
            status = None
        if not status and self._restore_owner_ready(message_id):
            status = 'ready'
        if status == 'ready':
            with self._owner_checkpoint_lock:
                pair = self._owner_checkpoints.get(message_id)
            if pair is None or not pair[0].queue.verify_trusted_local_owner_claim(
                    pair[0].receipt, pair[0].task, clock=self._owner_claim_clock):
                with self._owner_checkpoint_lock:
                    if self._owner_checkpoints.get(message_id) is pair:
                        self._owner_checkpoints.pop(message_id, None)
                return 'ready' if self._restore_owner_ready(message_id) else 'unavailable'
        if status:
            return status
        # Only server-owned origin rows are observable to this endpoint. An
        # old in-flight claim after restart is uncertain, not pending work.
        try:
            with self.runtime.queue._connect() as conn:
                row = conn.execute("""SELECT q.status,q.lease_owner,q.lease_expires_at FROM v2_inbound_messages q
                    JOIN v2_trusted_owner_ingress o ON o.message_id=q.message_id
                    WHERE q.message_id=?""", (message_id,)).fetchone()
            if row is not None and row['status'] == 'pending':
                return 'pending'
            if row is not None and row['status'] == 'processing' and self.owner_processing_ready() and row['lease_owner'] == self.daemon_id:
                expiry = datetime.fromisoformat(row['lease_expires_at'])
                if expiry.tzinfo is not None and expiry.utcoffset() is not None and expiry > self._owner_claim_clock():
                    return 'pending'
            return 'unavailable'
        except Exception:
            return 'unavailable'

    def owner_message_status_payload(self, message_id: str) -> dict[str, Any]:
        """Return only an authorized status and, where known, a fixed reason."""
        if not isinstance(message_id, str) or re.fullmatch(r'[0-9a-f]{32}', message_id) is None:
            return {'status': 'unavailable'}
        status = self.owner_message_status(message_id)
        result = {'status': status}
        if status == 'pending' and self._live_owner_readback(message_id) is not None:
            result['background_readback'] = True
        if status == 'pending':
            result.update(self._foreground_read_status(message_id))
        if status == 'deferred':
            pause = self._owner_deferral(message_id)
            return {**result, **pause} if pause is not None else {'status': 'pending'}
        if status == 'failed':
            with self._owner_status_lock:
                if self._owner_statuses.get(message_id) == 'failed':
                    result['failure_code'] = self._owner_failure_codes.get(message_id, 'needs_attention')
        if status in {'pending', 'failed', 'unavailable', 'started_unconfirmed'}:
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_failure_recovery import stored_owner_failure_recoveries
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_acquisition import GMAIL_REVIEW_DISPOSITIONS
            recovery = stored_owner_failure_recoveries(self.runtime.queue, message_id=message_id,
                                                       include_partial=True,
                                                       include_schedule_refusal=True).get(message_id)
            if recovery is not None and (status == 'unavailable'
                    or recovery['failure_code'] in GMAIL_REVIEW_DISPOSITIONS
                    or result.get('failure_code') == recovery['failure_code']
                    or status == 'pending' and (
                        'schedule_failure' in recovery or recovery.get('failure_recovery', {}).get('kind') == 'partial')
                    or status == 'started_unconfirmed' and recovery.get('delivery_status') == status):
                result.update(recovery, status=recovery.get('delivery_status', 'failed'))
            if status not in {'pending', 'started_unconfirmed'} and self._unconfirmed_owner_mcp_action(message_id):
                result.pop('schedule_failure', None)
                result.pop('schedule_reply_to', None)
                result.update(status='failed', failure_code='action_unconfirmed')
        return result

    def _unconfirmed_owner_mcp_action(self, message_id: str) -> bool:
        return message_id in self._unconfirmed_owner_mcp_actions(message_id=message_id)

    def _unconfirmed_owner_mcp_actions(self, *, message_id=None, history_events=()):
        """Project a fixed status from owner-bound interrupted MCP checkpoints."""
        from .core.intelligence.simple_loop.owner_mcp_reconciliation import unresolved_dispatch_claim
        from .core.messages.sqlite_queue import _owner_ingress_matches

        history = {event.source_message_id.removeprefix('inbound:'): event for event in history_events
                   if event.role == 'user' and event.source == 'desktop'
                   and re.fullmatch(r'inbound:[0-9a-f]{32}', event.source_message_id)}
        if message_id is None and not history:
            return {}
        with self._owner_status_lock:
            statuses = {key: self._owner_statuses.get(key) for key in history}
        result = {}
        try:
            with self.runtime.queue._connect() as conn:
                conn.execute('BEGIN')
                exists = conn.execute("""SELECT 1 FROM sqlite_master
                    WHERE type='table' AND name='v2_owner_worker_claims'""").fetchone()
                if not exists:
                    return {}
                where = ' AND q.message_id=?' if message_id is not None else ''
                params = (os.getuid(), message_id) if message_id is not None else (os.getuid(),)
                rows = conn.execute("""SELECT q.*,o.history_version,o.history_event_id,o.payload_sha256,
                    c.task_state_json,w.claim_digest FROM v2_owner_worker_claims w
                    JOIN v2_inbound_messages q ON q.message_id=w.message_id
                    JOIN v2_trusted_owner_ingress o ON o.message_id=q.message_id AND o.owner_id=q.user_id
                    JOIN v2_user_settings s ON s.key='admin_user_id' AND s.value=q.user_id
                    JOIN v2_users u ON u.user_id=q.user_id AND u.role IN ('admin','owner') AND u.is_active=1
                    JOIN v2_task_checkpoints c ON c.task_id=q.message_id AND c.owner_id=q.user_id
                    WHERE q.status='processing' AND o.peer_uid=?""" + where, params)
                for row in rows:
                    key = row['message_id']
                    try:
                        if message_id is None:
                            event = history.get(key)
                            if (event is None or event.owner_user_id != row['user_id']
                                    or row['history_version'] != 1 or row['history_event_id'] != event.event_id
                                    or statuses.get(key) == 'pending'):
                                continue
                            if row['lease_owner'] == self.daemon_id and statuses.get(key) != 'failed':
                                expiry = datetime.fromisoformat(row['lease_expires_at'])
                                if expiry.utcoffset() is None or expiry > self._owner_claim_clock():
                                    continue
                            payload = [row[field] for field in ('message_id', 'timestamp', 'prompt', 'user_id',
                                       'project_id', 'tag', 'correlation_id', 'memory_session_id', 'metadata_json')]
                            if not _owner_ingress_matches(conn, row, payload):
                                continue
                        digest = unresolved_dispatch_claim(conn, key, row['claim_digest'])
                        if _owner_mcp_action_unconfirmed(json.loads(row['task_state_json']),
                                message_id=key, actor=row['user_id'], claim_digest=digest):
                            result[key] = row['history_event_id']
                    except (KeyError, TypeError, ValueError):
                        continue
        except sqlite3.Error:
            return {}
        return result

    def _owner_deferral(self, message_id: str) -> dict | None:
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_deferred_work import deferred_status
        try:
            store = self.runtime.processor.owner_read_candidate.atomic_checkpoints
            return deferred_status(self.runtime.queue, store, message_id) if store is not None else None
        except Exception:
            return None

    def abandon_owner_message(self, message_id: str) -> dict[str, str]:
        result = self.runtime.queue.abandon_trusted_owner_message(message_id)
        with self._owner_checkpoint_lock:
            self._owner_checkpoints.pop(message_id, None)
        with self._owner_status_lock:
            self._owner_statuses[message_id] = 'abandoned'
        return result

    def owner_continuation_list(self) -> list[dict[str, Any]]:
        """List trusted-local, durably paused work without requiring its old lease.

        Same-UID processes have the same authority as Desktop in local mode.
        A continuation choice never comes from the model or a client actor ID.
        """
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_budget import host_token_limits, owner_action_ceiling
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_continuation_detached import open_detached_paused_checkpoint
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_continuation_question import (
            _paused, render_window_question, start_question, valid_question,
        )
        processor = self.runtime.processor.owner_read_candidate
        queue = self.runtime.queue
        with queue._connect() as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_trusted_owner_ingress'").fetchone():
                return []
            rows = conn.execute('''SELECT q.message_id FROM v2_inbound_messages q
                JOIN v2_trusted_owner_ingress o ON o.message_id=q.message_id
                JOIN v2_task_checkpoints c ON c.task_id=q.message_id AND c.owner_id=q.user_id
                WHERE q.status='processing' AND o.owner_id=q.user_id ORDER BY q.sequence LIMIT 100''').fetchall()
        items = []
        for row in rows:
            message_id = row['message_id']
            cancelled = lambda: self._stop.is_set() or self.kill_switch.is_cancelled(message_id)
            try:
                checkpoint = open_detached_paused_checkpoint(queue, processor.atomic_checkpoints, message_id)
                with checkpoint._transaction() as conn:
                    _, raw, _, budget, pause = _paused(checkpoint, conn, checkpoint.version, cancelled)
                    question = raw['metadata'].get('owner_continuation_question')
                    choice = raw['metadata'].get('owner_continuation_choice')
                if choice is not None:
                    continue
                if question is None:
                    # State the measured fact without asserting semantic progress.
                    window = self._owner_continuation_window(
                        pause['metric'], pause['interval'],
                        total=budget.limits.total, elapsed_ms=budget.limits.elapsed_ms,
                        action_ceiling=owner_action_ceiling(checkpoint.task.metadata, raw['metadata']),
                        token_ceilings=host_token_limits(raw['metadata']))
                    text = render_window_question(pause, window)
                    start_question(checkpoint, expected_version=checkpoint.version, question=text,
                                   cancellation_checker=cancelled)
                    with checkpoint._transaction() as conn:
                        _, raw, _, _, pause = _paused(checkpoint, conn, checkpoint.version, cancelled)
                        question = raw['metadata'].get('owner_continuation_question')
                if valid_question(question, pause, 'started_unconfirmed'):
                    items.append({'message_id': message_id, 'checkpoint_version': checkpoint.version,
                                  'question': question['question']})
            except Exception:
                continue
        return items

    def owner_continuation_choose(self, message_id: str, checkpoint_version: int, approve: bool) -> dict[str, str]:
        """Atomically acknowledge the displayed question and record the local choice."""
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import _decision_digest
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_continuation_detached import open_detached_paused_checkpoint
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_continuation_question import _paused, valid_question
        from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_checkpoint import CheckpointConflict
        if (not isinstance(message_id, str) or re.fullmatch(r'[0-9a-f]{32}', message_id) is None
                or type(checkpoint_version) is not int or checkpoint_version < 1 or type(approve) is not bool):
            raise ValueError('owner_continuation_choice_unavailable')
        checkpoint = open_detached_paused_checkpoint(self.runtime.queue,
            self.runtime.processor.owner_read_candidate.atomic_checkpoints, message_id)
        cancelled = lambda: self._stop.is_set() or self.kill_switch.is_cancelled(message_id)
        with checkpoint._transaction() as conn:
            row, raw, state, budget, pause = _paused(checkpoint, conn, checkpoint_version, cancelled)
            md = raw['metadata']
            q = md.get('owner_continuation_question')
            if (not valid_question(q, pause, 'started_unconfirmed') or 'owner_continuation_choice' in md
                    or 'owner_continuation_grant' in md or 'owner_continuation_handoff' in md):
                raise CheckpointConflict('owner_continuation_choice_unavailable')
            q['status'] = 'acknowledged'
            choice = {'schema_version': 1, 'owner_id': checkpoint.task.user, 'message_id': message_id,
                      'pause_version': q['pause_version'], 'pause_sha256': q['pause_sha256'],
                      'question_sha256': q['question_sha256'], 'approved': approve}
            md['owner_continuation_choice'] = choice
            if approve:
                now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
                grant = {'schema_version': 1, 'owner_id': checkpoint.task.user, 'message_id': message_id,
                    'pause_version': choice['pause_version'], 'pause_sha256': choice['pause_sha256'],
                    'choice_sha256': _decision_digest(choice), 'metric': pause['metric'],
                    'checkpoint': pause['counter'], 'through': pause['counter'] + pause['interval'],
                    'issued_at_ms': now_ms, 'expires_at_ms': now_ms + 300000, 'status': 'consumed'}
                md['owner_continuation_grant'] = grant
                md['owner_continuation_handoff'] = {'schema_version': 1, 'status': 'held',
                    'grant_sha256': _decision_digest(grant), 'original_claim_digest': pause['claim_digest'],
                    'prepared_at_ms': now_ms}
            checkpoint.store._write(conn, row, raw, state, budget)
            if cancelled():
                raise CheckpointConflict('owner_continuation_choice_unavailable')
        return {'status': 'accepted' if approve else 'declined'}

    def owner_recovery_list(self, *, include_triage: bool = False) -> list[dict[str, Any]]:
        """List current owner's unresolved requests without exposing claim tokens."""
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_recovery_triage import active_owner_id, recovery_rows

        try:
            with self.runtime.queue._connect() as conn:
                conn.execute('BEGIN')
                owner_id = active_owner_id(conn)
                if owner_id is None:
                    return []
                rows = recovery_rows(conn, owner_id, os.getuid())
            items = self._owner_recovery_items(rows, include_triage=include_triage)
            with self.runtime.queue._connect() as conn:
                return items if active_owner_id(conn) == owner_id else []
        except Exception:
            raise RuntimeError('owner_recovery_unavailable') from None

    def _owner_recovery_items(
        self, rows: dict[str, list[sqlite3.Row]], *, include_triage: bool,
    ) -> list[dict[str, Any]]:
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_recovery_triage import DISMISSIBLE_STATUSES
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_cancel import committed_cancel_for_recovery

        desktop_ids = [row['message_id'] for row in rows['desktop']]
        readback_id = self.active_owner_readback_id() if desktop_ids else None
        eligibility = {}
        for start in range(0, len(desktop_ids), 50):
            eligibility.update(self.runtime.queue.can_abandon_trusted_owner_messages(desktop_ids[start:start + 50]))

        items = []

        def add(row: sqlite3.Row, item: dict[str, Any], channel: str) -> None:
            dismissible = item['status'] in DISMISSIBLE_STATUSES
            dismissed = dismissible and row['dismissed'] == 1 and row['reviewed_status'] == item['status']
            if include_triage:
                item.update(channel=channel, can_dismiss=dismissible, dismissed=dismissed)
                for field in ('requested_at', 'reminder_due_at'):
                    if field not in row.keys() or (field == 'reminder_due_at' and channel != 'telegram'):
                        continue
                    try:
                        timestamp = datetime.fromisoformat(row[field])
                        if timestamp.utcoffset() is not None:
                            item[field] = timestamp.astimezone(timezone.utc).isoformat()
                    except (TypeError, ValueError, OverflowError):
                        pass
            if include_triage or not dismissed:
                items.append(item)

        for row in rows['desktop']:
            message_id = row['message_id']
            # Queue eligibility remains advisory. The stop action rechecks it
            # transactionally and the review action only changes visibility.
            can_abandon = eligibility.get(message_id, False)
            status = self.owner_message_status(message_id)
            if status in {'unavailable', 'failed'} and row['task_state_json']:
                try:
                    raw = json.loads(row['task_state_json'])
                    if (_owner_bash_action_unconfirmed(raw, message_id=message_id, actor=row['owner_id'])
                            or self._unconfirmed_owner_mcp_action(message_id)):
                        status = 'action_unconfirmed'
                        can_abandon = False
                    elif status == 'unavailable':
                        marker = raw.get('metadata', {}).get('owner_read_desktop_pickup_started', {})
                        if marker.get('status') == 'started_unconfirmed':
                            status = 'started_unconfirmed'
                except (AttributeError, TypeError, ValueError):
                    pass
            item = {'message_id': message_id, 'prompt': str(row['prompt'])[:240],
                    'status': status, 'can_abandon': bool(can_abandon)}
            if status == 'pending' and readback_id == message_id:
                item.update(can_abandon=False, can_cancel_active=True)
            if status == 'deferred':
                pause = self._owner_deferral(message_id)
                if pause is not None:
                    item.update(pause)
                else:
                    item['status'] = 'pending'
            if status in {'failed', 'unavailable'}:
                effect = committed_cancel_for_recovery(self.runtime.queue, message_id, row['owner_id'])
                if effect is not None:
                    item.update(status='effect_committed', can_abandon=False, committed_effect=effect)
            add(row, item, 'desktop')

        for row in rows['telegram_replies']:
            status = ('telegram_delivery_unconfirmed' if row['status'] == 'started_unconfirmed'
                      else 'telegram_reconciliation_required')
            prompt = (row['original_prompt'] if include_triage else None) or row['prompt']
            add(row, {'message_id': row['message_id'], 'prompt': prompt, 'status': status,
                      'can_abandon': False}, 'telegram')
        for row in rows['telegram_requests']:
            prompt = (row['original_prompt'] if include_triage else None) or row['prompt']
            add(row, {'message_id': row['message_id'], 'prompt': prompt, 'status': 'telegram_reply_unavailable',
                      'can_abandon': False}, 'telegram')
        return items

    def triage_owner_recovery(
        self, message_ids: list[str], dismissed: bool, *, expected_statuses: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Change review visibility for the statuses the owner saw."""
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_recovery_triage import (
            DISMISSIBLE_STATUSES, MAX_TRIAGE_SELECTION, active_owner_id,
            dismiss_recovery_statuses, recovery_rows, restore_recovery_notices,
        )

        if (type(dismissed) is not bool or not isinstance(message_ids, list)
                or not 1 <= len(message_ids) <= MAX_TRIAGE_SELECTION
                or any(not isinstance(value, str) or not re.fullmatch(
                    r'(?:[0-9a-f]{32}|scheduled_task_[0-9a-f]{16})', value) for value in message_ids)
                or len(set(message_ids)) != len(message_ids)):
            raise ValueError('owner_recovery_triage_payload_denied')
        if dismissed:
            if (not isinstance(expected_statuses, dict) or expected_statuses.keys() != set(message_ids)
                    or any(not isinstance(status, str) or status not in DISMISSIBLE_STATUSES
                           for status in expected_statuses.values())):
                raise ValueError('owner_recovery_triage_payload_denied')
        elif expected_statuses is not None:
            raise ValueError('owner_recovery_triage_payload_denied')

        queue = self.runtime.queue
        if not queue.experimental_claim_fencing or queue.db_path == ':memory:':
            raise ValueError('owner_recovery_triage_unavailable')
        try:
            if expected_statuses is not None:
                # Some Desktop statuses consult the worker, so classify outside
                # the write lock and recheck the selected durable inputs within it.
                with queue._connect() as conn:
                    conn.execute('BEGIN')
                    owner_id = active_owner_id(conn)
                    if owner_id is None:
                        raise ValueError
                    rows = recovery_rows(conn, owner_id, os.getuid(), message_ids=message_ids)
                eligible = {item['message_id']: item['status']
                            for item in self._owner_recovery_items(rows, include_triage=True) if item['can_dismiss']}
                if expected_statuses != eligible:
                    raise ValueError

            with queue._connect() as conn:
                conn.execute('BEGIN IMMEDIATE')
                current_owner = active_owner_id(conn)
                if current_owner is None:
                    raise ValueError
                if expected_statuses is not None:
                    if current_owner != owner_id:
                        raise ValueError
                    current_rows = recovery_rows(conn, current_owner, os.getuid(), message_ids=message_ids)

                    def source_inputs(grouped):
                        return {source: [tuple(row[key] for key in row.keys()
                                               if key not in {'dismissed', 'reviewed_status'}) for row in records]
                                for source, records in grouped.items()}

                    if source_inputs(current_rows) != source_inputs(rows):
                        raise ValueError
                    dismiss_recovery_statuses(conn, current_owner, expected_statuses)
                else:
                    restore_recovery_notices(conn, current_owner, message_ids)
            return {'message_ids': message_ids, 'dismissed': dismissed}
        except Exception:
            raise ValueError('owner_recovery_triage_unavailable') from None

    def start(self) -> None:
        if self.experimental_owner_only:
            self._start_owner_only()
            return
        # A daemon startup also performs migrations, reclamation and starts
        # background workers. The run_once guard alone cannot protect those
        # paths while experimental claim receipts are not propagated end to end.
        if getattr(self.runtime.queue, "experimental_claim_fencing", False) is True:
            raise RuntimeError("claim_fencing_runtime_unavailable")
        with self._lifecycle_lock:
            if self._stopped:
                raise RuntimeError("alphonse_v2_daemon_stopped")
            if self._processor_thread is not None and self._processor_thread.is_alive():
                return
            self._acquire_single_instance_lock()
        try:
            self._stop.clear()
            admin = self.runtime.user_store.admin_user()
            if (admin is not None and admin.is_active is True and admin.role in ('admin', 'owner')
                    and self.runtime.user_store.is_admin(admin.user_id)):
                # Migrate only untouched, owner-bound identity notifications;
                # ambiguous or previously attempted TUI records stay untouched.
                self.runtime.outbox.migrate_untouched_tui_identity_notices(admin.user_id)
            self._ensure_home_projects()
            family_users = [user.user_id for user in self.runtime.user_store.list_users() if user.is_active]
            self.runtime.project_store.migrate_legacy_shared_access(family_users)
            self._migrate_blank_project_records()
            self._memory_migration_thread = threading.Thread(target=self._migrate_project_memories, name="alphonse-v2-memory-migration", daemon=True)
            self._memory_migration_thread.start()
            reclaim_expired = getattr(self.runtime.queue, "reclaim_expired", None)
            if callable(reclaim_expired):
                reclaim_expired()
            self._run_retention_if_due(force=True)
            # Publish the health socket before optional providers initialize so
            # clients can distinguish a live daemon from a failed startup.
            self.ipc.start()
            self._align_configured_provider_addresses()
            start_runtime_integrations(
                self.runtime,
                on_outbox_delivered=self._on_outbox_delivered,
                on_outbox_failed=self._on_outbox_failed,
            )
            if self.project_check_worker is not None:
                self.project_check_worker.start()
            self.scheduler.start()
            self.event_dispatcher.start()
            self._processor_thread = threading.Thread(target=self._process_loop, name="alphonse-v2-core", daemon=True)
            self._processor_thread.start()
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        with self._lifecycle_lock:
            if self._stopped:
                return
            self._stopped = True
        self._stop.set()
        if self.owner_timers:
            self.owner_timers.engine.close()
        self.ipc.stop()
        if self.experimental_owner_only:
            listener = getattr(self, '_owner_telegram_listener', None)
            dreaming = getattr(self, 'dreaming', None)
            if dreaming is not None:
                dreaming.worker.stop()
            listener_stopped = listener is None or listener.stop(timeout=12)
            if self._processor_thread is not None and self._processor_thread.is_alive():
                self._processor_thread.join(timeout=5)
            separate = getattr(self, '_owner_separate_thread', None)
            if separate is not None and separate.is_alive():
                separate.join(timeout=5)
            readback = getattr(self, '_owner_mcp_readback_thread', None)
            if readback is not None and readback.is_alive():
                readback.join(timeout=5)
            reminders = getattr(self, '_owner_telegram_reminder_thread', None)
            if reminders is not None and reminders.is_alive():
                reminders.join(timeout=5)
            monitor_worker = getattr(self, '_owner_monitor_thread', None)
            if monitor_worker is not None and monitor_worker.is_alive():
                monitor_worker.join(timeout=5)
            if self.owner_timers and self.owner_timers.worker.is_alive():
                self.owner_timers.worker.join(timeout=5)
            wait = getattr(self.ipc, 'wait_quiescent', None)
            if (listener_stopped and (self._processor_thread is None or not self._processor_thread.is_alive())
                    and (separate is None or not separate.is_alive())
                    and (readback is None or not readback.is_alive())
                    and (reminders is None or not reminders.is_alive())
                    and (dreaming is None or not dreaming.worker.is_alive())
                    and (monitor_worker is None or not monitor_worker.is_alive())
                    and (self.owner_timers is None or not self.owner_timers.worker.is_alive())
                    and callable(wait) and wait(0)):
                self._release_single_instance_lock()
            else:
                # A provider or accepted IPC/OAuth callback can outlive the
                # bounded stop. Keep the instance lock until all have exited.
                threading.Thread(target=self._release_after_owner_quiescence,
                    name='alphonse-owner-shutdown', daemon=True).start()
            return
        self.scheduler.stop()
        if self.project_check_worker is not None:
            self.project_check_worker.stop()
        self.event_dispatcher.stop()
        stop_runtime_integrations(self.runtime)
        if self._processor_thread is not None and self._processor_thread.is_alive():
            self._processor_thread.join(timeout=5)
        if self._memory_migration_thread is not None and self._memory_migration_thread.is_alive():
            self._memory_migration_thread.join(timeout=5)
        self._release_single_instance_lock()

    def _migrate_project_memories(self) -> None:
        admin = self.runtime.user_store.admin_user()
        requester = admin.user_id if admin is not None else ""
        projects = self.runtime.project_store.list_visible_projects(requester, requester_is_admin=True)
        for project in projects:
            if self._stop.is_set(): return
            status = self.runtime.memory_session_store.migration_status(project.project_id)
            if status.get("status") == "complete": continue
            self.runtime.memory_session_store.set_migration_status(project.project_id, "running")
            try:
                self.runtime.memory_session_store.ensure_general(project_id=project.project_id, created_by_user_id=project.owner_user_id)
                if not self.runtime.conversation_store.legacy_import_completed(owner_user_id=project.owner_user_id, project_id=project.project_id):
                    legacy = self.runtime.core.memory.latest_content(user_id=project.owner_user_id, project_id=project.project_id)
                    self.runtime.conversation_store.import_legacy_events(
                        owner_user_id=project.owner_user_id,
                        project_id=project.project_id,
                        events=legacy_ledger_events(legacy, owner_user_id=project.owner_user_id, project_id=project.project_id, limit=500),
                    )
                self.runtime.core.memory.migrate_project_legacy(user_id=project.owner_user_id, project_id=project.project_id)
                self.runtime.memory_session_store.set_migration_status(project.project_id, "complete")
            except Exception as exc:
                logger.exception("project memory migration failed project_id=%s", project.project_id)
                self.runtime.memory_session_store.set_migration_status(project.project_id, "failed", str(exc))

    def restart_integrations(self) -> None:
        if self.experimental_owner_only:
            raise RuntimeError('owner_only_integrations_unavailable')
        self._align_configured_provider_addresses()
        start_runtime_integrations(
            self.runtime,
            on_outbox_delivered=self._on_outbox_delivered,
            on_outbox_failed=self._on_outbox_failed,
        )

    def _activate_kill_switch_task(self, queued: Any, task: Any, *, coordinator=None) -> None:
        message = getattr(queued, "message", None)
        (self.kill_switch if coordinator is None else coordinator).activate(
            message_id=str(getattr(queued, "message_id", "") or ""),
            task_id=str(getattr(task, "task_id", "") or ""),
            user_id=str(getattr(task, "user", "") or ""),
            project_id=str(getattr(task, "project_id", "") or ""),
            metadata=dict(getattr(message, "metadata", {}) or {}),
        )

    def _handle_kill_switch_command(self, *, user_id: str, address: Any, arguments: str) -> str:
        if str(arguments or "").strip():
            return "Usage: /killswitch"
        result = self.trigger_killswitch(actor_user_id=user_id, source=address.to_dict())
        if result["status"] == "denied":
            return "Access denied: administrator privileges are required."
        if result["status"] == "no_active_task":
            return "Kill switch checked: no conversation task is running."
        if result["status"] == "effect_already_committed":
            return "The task's effect was already committed, so cancellation was too late."
        if result["status"] == "cancel_unconfirmed":
            return "Cancellation was requested, but durable recovery protection could not be confirmed."
        notice = "queued" if result.get("notification_outbox_id") else "could not be queued"
        return f"Kill switch engaged. Active task cancelled; owner security notice {notice}. Audit: {result['audit_id']}."

    def trigger_killswitch(self, *, actor_user_id: str, source: dict[str, Any] | None = None) -> dict[str, Any]:
        """Cancel the foreground task, or the separate turn when it is alone."""
        separate = getattr(self, '_owner_separate_cancel', None)
        if separate is not None and self.kill_switch.active() is None:
            active = separate.active()
            if active is not None:
                return self._cancel_owner_task(separate, actor_user_id=actor_user_id, source=source,
                                               message_id=active.message_id)
        return self._cancel_owner_task(self.kill_switch, actor_user_id=actor_user_id, source=source)

    def stop_owner_conversation(self, message_id: str, actor_user_id: str) -> dict[str, Any]:
        """Cancel the named local claim without falling through to either lane."""
        with self._owner_status_lock:
            active = self._owner_active_conversations.get(message_id)
        if active is None or active[0].task.user != actor_user_id:
            return {'status': 'no_active_task'}
        checkpoint, coordinator = active
        if not checkpoint.queue.verify_trusted_local_owner_claim(
                checkpoint.receipt, checkpoint.task, clock=checkpoint.clock):
            return {'status': 'no_active_task'}
        return self._cancel_owner_task(coordinator, actor_user_id=actor_user_id, checkpoint=checkpoint,
                                       source={'integration_id': 'desktop', 'provider_key': 'desktop'})

    def stop_owner_mcp_readback(self, message_id: str, actor_user_id: str) -> dict[str, Any]:
        """Cancel only the named local owner's verified active readback."""
        checkpoint = self._live_owner_readback(message_id)
        if checkpoint is None or checkpoint.task.user != actor_user_id:
            return {'status': 'no_active_task'}
        return self._cancel_owner_task(
            self._owner_readback_cancel, actor_user_id=actor_user_id, checkpoint=checkpoint,
            source={'integration_id': 'desktop', 'provider_key': 'desktop'})

    def _cancel_owner_task(self, coordinator, *, actor_user_id, source=None, checkpoint=None, message_id=None):
        actor = str(actor_user_id or "").strip()
        source_value = dict(source or {})
        if not self.runtime.user_store.is_admin(actor):
            return {"authorized": False, "status": "denied", "active_task": {}, "audit_id": ""}
        cancel_status, active = coordinator.request_cancel_status(
            message_id=checkpoint.task.message_id if checkpoint is not None else message_id)
        if cancel_status == 'effect_already_committed':
            audit_id = self.kill_switch_audit.record(actor_user_id=actor, source=source_value, active=active, status=cancel_status)
            return {"authorized": True, "status": cancel_status, "active_task": {
                "message_id": active.message_id, "task_id": active.task_id, "user_id": active.user_id,
                "project_id": active.project_id,
            }, "audit_id": audit_id}
        if active is None:
            audit_id = self.kill_switch_audit.record(actor_user_id=actor, source=source_value, active=None, status="no_active_task")
            return {"authorized": True, "status": "no_active_task", "active_task": {}, "audit_id": audit_id}
        if self.experimental_owner_only:
            try:
                with self.runtime.queue._connect() as conn:
                    exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_trusted_owner_ingress'").fetchone()
                    local = exists and conn.execute('SELECT 1 FROM v2_trusted_owner_ingress WHERE message_id=? AND owner_id=?',
                        (active.message_id, active.user_id)).fetchone()
                    if not local and checkpoint is None and conn.execute(
                            "SELECT 1 FROM sqlite_master WHERE name='v2_owner_telegram_ingress'").fetchone():
                        conn.execute('BEGIN IMMEDIATE')
                        if conn.execute('SELECT 1 FROM v2_owner_telegram_ingress WHERE message_id=? AND owner_id=?',
                                        (active.message_id, active.user_id)).fetchone():
                            from .core.intelligence.simple_loop.owner_continuation_detached import record_cancellation_locked
                            record_cancellation_locked(conn, active.message_id, active.user_id)
                if local or checkpoint is not None:
                    from alphonse.agent_v2.core.intelligence.simple_loop.owner_continuation_detached import persist_continuation_cancellation
                    if checkpoint is None:
                        persist_continuation_cancellation(self.runtime.queue, active.message_id, active.user_id)
                    else:
                        with self.runtime.queue.trusted_local_owner_claim_transaction(
                                checkpoint.receipt, checkpoint.task, clock=checkpoint.clock) as conn:
                            persist_continuation_cancellation(self.runtime.queue, active.message_id, active.user_id,
                                                              connection=conn)
                            from .core.intelligence.simple_loop.owner_gmail_acquisition import record_gmail_stop_locked

                            record_gmail_stop_locked(conn, checkpoint)
            except Exception:
                audit_id = self.kill_switch_audit.record(actor_user_id=actor, source=source_value, active=active, status='cancel_unconfirmed')
                return {"authorized": True, "status": "cancel_unconfirmed", "active_task": {
                    "message_id": active.message_id, "task_id": active.task_id, "user_id": active.user_id,
                    "project_id": active.project_id}, "audit_id": audit_id}
        if self.experimental_owner_only:
            # This worker has no legacy outbox dispatcher; leave no delayed
            # unfenced notice that could be sent after switching modes.
            notification_outbox_id, notification_error = '', 'owner_notice_unavailable'
        else:
            notification_outbox_id, notification_error = self._queue_killswitch_notice(active)
        audit_id = self.kill_switch_audit.record(
            actor_user_id=actor, source=source_value, active=active, status="cancel_requested",
            notification_outbox_id=notification_outbox_id, notification_error=notification_error,
        )
        return {
            "authorized": True, "status": "cancel_requested", "active_task": {
                "message_id": active.message_id, "task_id": active.task_id, "user_id": active.user_id,
                "project_id": active.project_id,
            }, "notification_outbox_id": notification_outbox_id, "notification_error": notification_error,
            "audit_id": audit_id,
        }

    def _queue_killswitch_notice(self, active: Any) -> tuple[str, str]:
        fallback = channel_address_from_metadata(active.metadata)
        resolved = self.runtime.identity_resolver.resolve_outbound_address(
            alphonse_user_id=active.user_id, fallback_address=fallback,
        )
        if not resolved.resolved or resolved.address is None:
            return "", str(resolved.reason or "owner_delivery_unavailable")
        try:
            outbound = self.runtime.outbox.enqueue(
                address=resolved.address,
                message="Your task was eliminated for security reasons. Please try later or contact Alphonse’s Admin.",
                kind="security_notice", audience_user_id=active.user_id, task_id=active.task_id,
                project_id=active.project_id, metadata={"killswitch": True, "target_message_id": active.message_id},
            )
        except Exception as exc:
            return "", f"{type(exc).__name__}: {exc}"
        return outbound.outbox_message_id, ""

    def _align_configured_provider_addresses(self) -> None:
        records = self.runtime.integration_store.list_enabled()
        for record in records:
            same_provider = [item for item in records if item.provider_key == record.provider_key]
            if len(same_provider) == 1:
                self.runtime.user_store.align_provider_addresses(
                    provider_key=record.provider_key,
                    integration_id=record.integration_id,
                )

    def update_inference_settings(self, *, provider_key: str, model_id: str) -> dict[str, str]:
        if not self._inference_settings_lock.acquire(blocking=False):
            raise ValueError("inference_settings_busy")
        try:
            settings = validate_and_save_inference_settings(
                self.runtime.inference_settings_store,
                provider_key=provider_key,
                model_id=model_id,
            )
            refresh_runtime_inference(self.runtime, settings)
            return settings.to_dict()
        finally:
            self._inference_settings_lock.release()

    def onboarding_status(self) -> dict[str, object]:
        return self.runtime.user_store.status()

    def onboard(self, *, display_name: str, workspace_root: str = "", users_root: str = "", import_v1: bool = False) -> dict[str, object]:
        store = self.runtime.user_store
        # Kept as an ignored IPC parameter so an already-installed desktop client
        # can complete onboarding after the v1 code has been removed.
        del import_v1
        if str(workspace_root or "").strip():
            old_skills_root = Path(self.runtime.skill_store.skills_dir).expanduser().resolve()
            store.set_workspace_root(workspace_root)
            new_skills_root = store.skills_root()
            if old_skills_root != new_skills_root.resolve():
                copy_tree_missing(old_skills_root, new_skills_root)
            new_skills_root.mkdir(parents=True, exist_ok=True)
            self.runtime.skill_store.skills_dir = new_skills_root
            admin = store.onboard(display_name=display_name)
        else:
            # Compatibility for existing clients. New Desktop setup always
            # asks for the canonical Workspace directory.
            admin = store.onboard(display_name=display_name, users_root=users_root)
        imported = {}
        self.runtime.user = admin.user_id
        self._ensure_home_projects()
        self._migrate_blank_project_records()
        migrated = self._migrate_legacy_local(admin.user_id)
        # Legacy-local ownership becomes resolvable only after the ownership
        # migration, so run the idempotent provenance pass once more.
        self._ensure_home_projects()
        self._migrate_blank_project_records()
        self.runtime.asset_store.migrate_to_user_directories()
        refresh_runtime_identity_resolver(self.runtime)
        if store.workspace_root() is not None:
            self.runtime.core.artifact_resources.ensure_repository()
        self.runtime.artifact_store.capture_legacy_roots(self.runtime.project_store)
        return {"admin_user": admin.to_dict(), "migration": {**imported, **migrated}, "users_root": str(store.users_root()), "workspace_root": str(store.workspace_root() or "")}

    def _migrate_legacy_local(self, admin_user_id: str) -> dict[str, int]:
        """Idempotently claim records created before canonical-user onboarding."""
        projects = self.runtime.project_store.migrate_owner("local", admin_user_id)
        sessions = self.runtime.project_session_store.migrate_user("local", admin_user_id)
        integrations = 0
        schedules = 0
        for record in self.runtime.integration_store.list():
            config = dict(record.config)
            if str(config.get("owner_user_id") or "") != "local":
                continue
            config["owner_user_id"] = admin_user_id
            self.runtime.integration_store.upsert(integration_id=record.integration_id, provider_key=record.provider_key, display_name=record.display_name, enabled=record.enabled, config=config, secrets=dict(record.secrets))
            integrations += 1
        if getattr(self.runtime.schedule_store, "db_path", ":memory:") != ":memory:":
            with connect_database(self.runtime.schedule_store.db_path) as conn:
                schedules = conn.execute("UPDATE v2_scheduled_tasks SET owner_user_id=? WHERE owner_user_id='local'", (admin_user_id,)).rowcount
        return {"local_projects_migrated": projects, "local_sessions_migrated": sessions, "local_integrations_migrated": integrations, "local_schedules_migrated": schedules}

    def current_user(self) -> dict[str, object]:
        admin = self.runtime.user_store.admin_user()
        workspace = self.runtime.user_store.workspace_root()
        return {"user": admin.to_dict() if admin else None, "onboarded": admin is not None,
                "workspace_root": str(workspace or ""), "workspace_configured": workspace is not None}

    def _admin_user_id(self, requested: str = "") -> str:
        admin = self.runtime.user_store.admin_user()
        if admin is None:
            if self.runtime.user_store.is_ephemeral and str(requested or "").strip():
                return str(requested).strip()
            raise RuntimeError("v2_onboarding_required")
        return admin.user_id

    def list_users(self) -> list[dict[str, object]]:
        self.runtime.user_store.normalize_duplicate_addresses({record.integration_id for record in self.runtime.integration_store.list()})
        return [{**user.to_dict(), "addresses": [address.to_dict() for address in self.runtime.user_store.list_addresses(user.user_id)], "aliases": self.runtime.user_store.list_aliases(user.user_id)} for user in self.runtime.user_store.list_users()]

    def create_user(self, *, display_name: str, role: str = "member") -> dict[str, object]:
        user = self.runtime.user_store.create_user(display_name=display_name, role=role)
        self._ensure_home_projects()
        self._migrate_blank_project_records()
        return user.to_dict()

    def household_overview(self, *, actor_user_id: str, include_personal: bool = False) -> dict[str, Any]:
        from alphonse.agent_v2.household import household_overview
        return household_overview(self.runtime, actor=str(actor_user_id or "").strip(), include_personal=include_personal)

    def work_items(self, *, actor_user_id: str, owner_user_id: str = "", view: str = "active", limit: int = 50, offset: int = 0, project_id: str = "") -> dict[str, Any]:
        from alphonse.agent_v2.work_items import project_work_items
        actor = str(actor_user_id or "").strip()
        if not actor or self.runtime.user_store.get_user(actor) is None:
            raise PermissionError("work_actor_required")
        owner = str(owner_user_id or actor).strip()
        if owner != actor and not self.runtime.user_store.is_admin(actor):
            raise PermissionError("work_owner_forbidden")
        if self.runtime.user_store.get_user(owner) is None:
            raise KeyError("work_owner_not_found")
        project_id = str(project_id or "").strip()
        if project_id and not self.runtime.project_store.get_project(project_id, requester_user_id=actor, requester_is_admin=self.runtime.user_store.is_admin(actor), include_archived=True):
            raise PermissionError("work_project_forbidden")
        return project_work_items(self.runtime, actor=actor, owner=owner, view=view, limit=limit, offset=offset, project_id=project_id)

    def project_records(self, *, actor_user_id: str, owner_user_id: str, project_id: str,
                        schedules_offset: int = 0, executions_offset: int = 0, todos_offset: int = 0,
                        limit: int = 50) -> dict[str, Any]:
        actor = str(actor_user_id or "").strip()
        owner = str(owner_user_id or actor).strip()
        project = str(project_id or "").strip()
        if not actor or self.runtime.user_store.get_user(actor) is None:
            raise PermissionError("work_actor_required")
        if owner != actor and not self.runtime.user_store.is_admin(actor):
            raise PermissionError("work_owner_forbidden")
        if self.runtime.user_store.get_user(owner) is None:
            raise KeyError("work_owner_not_found")
        if not project or not self.runtime.project_store.get_project(project, requester_user_id=actor,
                requester_is_admin=self.runtime.user_store.is_admin(actor), include_archived=True):
            raise PermissionError("work_project_forbidden")
        size = max(1, min(int(limit), 100))
        schedules = self.runtime.schedule_store.project_tasks_page(owner_user_id=owner, project_id=project, limit=size + 1, offset=schedules_offset)
        executions = self.runtime.schedule_store.project_executions_page(owner_user_id=owner, project_id=project, limit=size + 1, offset=executions_offset)
        todos = self.runtime.schedule_store.project_todos_page(owner_user_id=owner, project_id=project, limit=size + 1, offset=todos_offset)
        return {
            "todos": todos[:size], "todos_more": len(todos) > size,
            "schedules": [{"scheduled_task_id": task.scheduled_task_id, "name": task.name, "status": task.status, "next_run_at": task.next_run_at, "schedule_kind": task.schedule.get("kind", "")} for task in schedules[:size]],
            "schedules_more": len(schedules) > size,
            "executions": executions[:size], "executions_more": len(executions) > size,
        }

    def mutate_project_todo(self, *, actor_user_id: str, project_id: str, action: str,
                            title: str = "", todo_id: str = "", request_key: str = "") -> dict[str, Any]:
        actor = str(actor_user_id or "").strip()
        user = self.runtime.user_store.get_user(actor) if actor else None
        if user is None or not user.is_active:
            raise PermissionError("project_todo_actor_forbidden")
        project = self.runtime.project_store.get_project(project_id, requester_user_id=actor,
                    requester_is_admin=self.runtime.user_store.is_admin(actor))
        if project is None or project.status != "active":
            raise PermissionError("project_todo_project_forbidden")
        if action == "create":
            key = str(request_key or "").strip()
            if not key or len(key) > 200:
                raise ValueError("project_todo_request_key_required")
            return self.runtime.schedule_store.create_project_todo(owner_user_id=actor, project_id=project.project_id,
                         title=title, idempotency_key="desktop:" + key)
        if action in {"complete", "reopen", "cancel"}:
            return self.runtime.schedule_store.update_project_todo(owner_user_id=actor, project_id=project.project_id,
                         todo_id=todo_id, status={"complete": "completed", "reopen": "pending", "cancel": "cancelled"}[action])
        raise ValueError("project_todo_action_invalid")

    def scheduled_tasks(
        self,
        *,
        actor_user_id: str = "",
        owner_user_id: str = "",
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, object]]:
        owner = self._scheduled_task_owner(actor_user_id=actor_user_id, requested_owner_user_id=owner_user_id)
        store = self.runtime.schedule_store
        tasks = store.list_tasks(owner_user_id=owner, status=status, limit=limit)
        return [{**task.to_dict(), "latest_execution": self._latest_scheduled_execution(task.scheduled_task_id),
                 "reminder_delivery_status": store.telegram_reminder_execution_status(task)} for task in tasks]

    def cancel_owner_schedule(self, *, actor_user_id: str, scheduled_task_id: str) -> dict[str, object]:
        """Cancel one provenance-bound owner schedule without touching legacy jobs.

        The IPC caller authenticates the local peer; actor is checked again in
        the same transaction as cancellation. A running effect is uncertain.
        """
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_origin import verified_schedule_origin_locked
        if not self.experimental_owner_only or not isinstance(scheduled_task_id, str) or not scheduled_task_id:
            raise ValueError('owner_schedule_cancel_unavailable')
        queue = self.runtime.queue
        with queue._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            row = verified_schedule_origin_locked(conn, scheduled_task_id)
            if (row is None or row['owner_user_id'] != actor_user_id
                    or row['status'] not in {'active', 'paused'}):
                raise ValueError('owner_schedule_cancel_unavailable')
            from .core.scheduled_tasks import OWNER_TELEGRAM_REMINDER
            if row['job_kind'] == OWNER_TELEGRAM_REMINDER:
                from .core.intelligence.simple_loop.owner_schedule_origin import verified_telegram_schedule_destination_locked
                from .core.intelligence.simple_loop.owner_reminder_grants import valid_at_dispatch
                from .core.intelligence.simple_loop.owner_recovery_triage import active_owner_id
                destination = verified_telegram_schedule_destination_locked(conn, scheduled_task_id)
                # Once dispatch has started the owner needs the actual delivery
                # state. Cancellation cannot recall a message or erase its warning.
                if (active_owner_id(conn) != actor_user_id or not destination
                        or destination['owner_id'] != actor_user_id
                        or not valid_at_dispatch(conn, row['origin_channel_json'], destination, queue._owner_schedule_clock())
                        or conn.execute("SELECT 1 FROM v2_owner_telegram_replies WHERE message_id=? AND status!='pending'",
                                        (scheduled_task_id,)).fetchone()):
                    raise ValueError('owner_schedule_cancel_unavailable')
            occurrence = conn.execute('''SELECT x.message_id,q.status AS queue_status
                FROM v2_owner_schedule_occurrences x LEFT JOIN v2_inbound_messages q ON q.message_id=x.message_id
                WHERE x.schedule_id=? AND x.state='queued' ''', (scheduled_task_id,)).fetchone()
            running = occurrence is not None and occurrence['queue_status'] != 'pending'
            changed = conn.execute("UPDATE v2_scheduled_tasks SET status='cancelled', next_run_at=NULL WHERE scheduled_task_id=? AND owner_user_id=? AND status IN ('active','paused')",
                                   (scheduled_task_id, actor_user_id))
            if changed.rowcount != 1:
                raise ValueError('owner_schedule_cancel_unavailable')
            if occurrence is not None:
                conn.execute("UPDATE v2_owner_schedule_occurrences SET state='cancelled' WHERE schedule_id=? AND state='queued'", (scheduled_task_id,))
                if not running:
                    conn.execute("DELETE FROM v2_inbound_messages WHERE message_id=? AND status='pending'", (occurrence['message_id'],))
            return {'scheduled_task_id': scheduled_task_id, 'status': 'cancelled',
                    'execution_may_have_started': running}

    def scheduled_task_executions(self, *, actor_user_id: str = "", scheduled_task_id: str, limit: int = 100) -> list[dict[str, object]]:
        self._scheduled_task_for_actor(actor_user_id=actor_user_id, scheduled_task_id=scheduled_task_id)
        return [item.to_dict() for item in self.runtime.schedule_store.list_executions(scheduled_task_id=scheduled_task_id, limit=limit)]

    def update_scheduled_task(self, *, actor_user_id: str = "", scheduled_task_id: str, name: str, prompt: str) -> dict[str, object]:
        self._scheduled_task_for_actor(actor_user_id=actor_user_id, scheduled_task_id=scheduled_task_id)
        return self.runtime.schedule_store.update_task(scheduled_task_id, name=name, prompt=prompt).to_dict()

    def pause_scheduled_task(self, *, actor_user_id: str = "", scheduled_task_id: str) -> dict[str, object]:
        self._scheduled_task_for_actor(actor_user_id=actor_user_id, scheduled_task_id=scheduled_task_id)
        return self.runtime.schedule_store.pause_task(scheduled_task_id).to_dict()

    def resume_scheduled_task(self, *, actor_user_id: str = "", scheduled_task_id: str) -> dict[str, object]:
        self._scheduled_task_for_actor(actor_user_id=actor_user_id, scheduled_task_id=scheduled_task_id)
        return self.runtime.schedule_store.resume_task(scheduled_task_id).to_dict()

    def cancel_scheduled_task(self, *, actor_user_id: str = "", scheduled_task_id: str) -> dict[str, object]:
        task = self._scheduled_task_for_actor(actor_user_id=actor_user_id, scheduled_task_id=scheduled_task_id)
        if getattr(task, "status", "") not in {"active", "paused"}:
            raise ValueError("scheduled_task_not_cancellable")
        cancelled = self.runtime.schedule_store.cancel_task(scheduled_task_id)
        self._last_unconfirmed_delivery_reconciliation = None
        self._reconcile_unconfirmed_scheduled_deliveries()
        return cancelled.to_dict()

    def delete_scheduled_task(self, *, actor_user_id: str = "", scheduled_task_id: str) -> bool:
        self._scheduled_task_for_actor(actor_user_id=actor_user_id, scheduled_task_id=scheduled_task_id)
        return self.runtime.schedule_store.delete_task(scheduled_task_id)

    def _scheduled_task_owner(self, *, actor_user_id: str, requested_owner_user_id: str) -> str:
        actor = str(actor_user_id or self._admin_user_id()).strip() or self._admin_user_id()
        if self.runtime.user_store.get_user(actor) is None:
            raise ValueError("scheduled_task_actor_not_found")
        requested = str(requested_owner_user_id or actor).strip() or actor
        if requested != actor and not self.runtime.user_store.is_admin(actor):
            raise PermissionError("scheduled_task_owner_forbidden")
        if self.runtime.user_store.get_user(requested) is None:
            raise KeyError("scheduled_task_owner_not_found")
        return requested

    def _scheduled_task_for_actor(self, *, actor_user_id: str, scheduled_task_id: str) -> object:
        task = self.runtime.schedule_store.get_task(scheduled_task_id)
        if task is None:
            raise KeyError(f"scheduled_task_not_found: {scheduled_task_id}")
        owner = self._scheduled_task_owner(actor_user_id=actor_user_id, requested_owner_user_id=task.owner_user_id)
        if task.owner_user_id != owner:
            raise PermissionError("scheduled_task_owner_forbidden")
        return task

    def _latest_scheduled_execution(self, scheduled_task_id: str) -> dict[str, object] | None:
        executions = self.runtime.schedule_store.list_executions(scheduled_task_id=scheduled_task_id, limit=1)
        return executions[0].to_dict() if executions else None

    def update_user(self, user_id: str, **values: Any) -> dict[str, object]:
        return self.runtime.user_store.update_user(user_id, display_name=values.get("display_name"), role=values.get("role"), is_active=values.get("is_active")).to_dict()

    def delete_user(self, user_id: str, *, confirmation: str) -> dict[str, int]:
        self._admin_user_id()
        user = self.runtime.user_store.get_user(user_id)
        if user is None:
            raise KeyError("user_not_found")
        if str(confirmation or "") != user.user_id:
            raise ValueError("delete_confirmation_must_match_user_id")
        # Reject protected targets before removing any project, schedule, queue,
        # or filesystem state. V2UserStore also enforces this at its boundary,
        # but that check happens only after the earlier deletion steps.
        if self.runtime.user_store.is_admin(user.user_id):
            raise ValueError("admin_user_cannot_be_deleted")
        users_root = self.runtime.user_store.users_root().expanduser().resolve()
        identity = user.user_id
        if not identity or identity in {".", ".."} or Path(identity).name != identity:
            raise ValueError("user_profile_path_invalid")
        roots = self._delete_user_projects(identity, users_root)
        self.runtime.project_session_store.delete_user(user.user_id)
        schedules = self._delete_user_schedule_data(user.user_id)
        questions = self._delete_user_question_data(user.user_id)
        inbound = self._delete_user_inbound_data(user.user_id)
        outbound = self._delete_user_outbound_data(user.user_id)
        deleted = self.runtime.user_store.delete_user(user.user_id)
        return {"deleted": int(deleted), "projects": len(roots), "schedules": schedules, "questions": questions, "inbound": inbound, "outbound": outbound}

    def _delete_user_projects(self, identity: str, users_root: Path) -> list[str]:
        profile = users_root / identity

        def remove_managed_roots(roots: list[str]) -> None:
            from alphonse.agent_v2.workspace import remove_directory_beneath
            # A project may be a reference to an external location: retain the
            # historical behavior of not deleting those directories. Within
            # managed storage, reject paths owned by another user or involving
            # a symlink rather than guessing what may be removed.
            if profile.is_symlink():
                raise ValueError("user_profile_symlink")
            managed: list[Path] = []
            for raw in roots:
                path = Path(os.path.abspath(os.path.expanduser(raw)))
                if users_root not in path.parents:
                    continue
                if profile not in path.parents:
                    raise ValueError("project_cleanup_outside_owner_profile")
                relative = path.relative_to(profile)
                current = profile
                for part in relative.parts:
                    current = current / part
                    if current.is_symlink():
                        raise ValueError("project_cleanup_symlink")
                if path.resolve() != profile / relative:
                    raise ValueError("project_cleanup_escape")
                managed.append(path)
            # Validate every path before deleting the first one. The project
            # write transaction keeps records discoverable on interruption.
            for path in sorted(set(managed), key=lambda item: len(item.parts), reverse=True):
                remove_directory_beneath(users_root, (identity, *path.relative_to(profile).parts),
                                         error="project_cleanup_symlink")

        return self.runtime.project_store.delete_owned_by(identity, before_delete=remove_managed_roots)

    def _delete_user_schedule_data(self, user_id: str) -> int:
        store = self.runtime.schedule_store
        with store._connect() as conn:
            ids = [str(row[0]) for row in conn.execute("SELECT scheduled_task_id FROM v2_scheduled_tasks WHERE owner_user_id=?", (user_id,)).fetchall()]
            if ids:
                conn.executemany("DELETE FROM v2_scheduled_task_executions WHERE scheduled_task_id=?", [(task_id,) for task_id in ids])
            conn.execute("DELETE FROM v2_project_todos WHERE owner_user_id=?", (user_id,))
            return conn.execute("DELETE FROM v2_scheduled_tasks WHERE owner_user_id=?", (user_id,)).rowcount

    def _delete_user_question_data(self, user_id: str) -> int:
        store = self.runtime.question_store
        with store._connect() as conn:
            rows = conn.execute("SELECT question_id FROM v2_questions WHERE respondent_user_id=? OR originator_user_id=?", (user_id, user_id)).fetchall()
            ids = [str(row[0]) for row in rows]
            if ids:
                conn.executemany("DELETE FROM v2_task_dependencies WHERE question_id=?", [(question_id,) for question_id in ids])
            conn.execute("DELETE FROM v2_task_checkpoints WHERE owner_id=?", (user_id,))
            return conn.execute("DELETE FROM v2_questions WHERE respondent_user_id=? OR originator_user_id=?", (user_id, user_id)).rowcount

    def _delete_user_inbound_data(self, user_id: str) -> int:
        queue = self.runtime.queue
        connect = getattr(queue, "_connect", None)
        if not callable(connect):
            return 0
        with connect() as conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_abandoned'").fetchone():
                conn.execute('DELETE FROM v2_owner_abandoned WHERE owner_id=?', (user_id,))
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_trusted_owner_ingress'").fetchone():
                conn.execute('DELETE FROM v2_trusted_owner_ingress WHERE owner_id=?', (user_id,))
            return conn.execute("DELETE FROM v2_inbound_messages WHERE user_id=?", (user_id,)).rowcount

    def _delete_user_outbound_data(self, user_id: str) -> int:
        with self.runtime.outbox._connect() as conn:
            return conn.execute("DELETE FROM v2_outbox WHERE audience_user_id=?", (user_id,)).rowcount

    def user_context(self, user_id: str) -> dict[str, str]:
        return {"user_id": user_id, "content": self.runtime.user_store.read_user_context(user_id)}

    def save_user_context(self, user_id: str, content: str) -> dict[str, str]:
        return {"user_id": user_id, "path": self.runtime.user_store.write_user_context(user_id, content)}

    def bind_user_address(self, **values: Any) -> dict[str, object]:
        return self.runtime.user_store.bind_address(**values).to_dict()

    def remove_user_address(self, address_id: str) -> bool:
        return self.runtime.user_store.remove_address(address_id)

    def set_user_aliases(self, *, user_id: str, aliases: list[str]) -> dict[str, object]:
        return {"user_id": user_id, "aliases": self.runtime.user_store.set_aliases(user_id, aliases)}

    def pending_access_requests(self) -> list[dict[str, object]]:
        return [request.to_dict() for request in self.runtime.user_store.list_access_requests()]

    def approve_access_request(self, *, request_id: str, display_name: str = "", user_id: str = "") -> dict[str, object]:
        if self.experimental_owner_only:
            raise RuntimeError('owner_only_integrations_unavailable')
        request, address = self.runtime.user_store.approve_access_request(
            request_id,
            display_name=display_name,
            user_id=user_id,
        )
        self._ensure_home_projects()
        self._migrate_blank_project_records()
        if request.provider_key == "telegram":
            record = self.runtime.integration_store.get(request.integration_id)
            if record is None:
                raise ValueError("access_request_integration_not_found")
            config = dict(record.config)
            allowed = {str(value).strip() for value in config.get("allowed_chat_ids", []) if str(value).strip()}
            allowed.add(request.channel_target)
            self.runtime.integration_store.upsert(
                integration_id=record.integration_id,
                provider_key=record.provider_key,
                display_name=record.display_name,
                enabled=record.enabled,
                config={**config, "allowed_chat_ids": sorted(allowed)},
                secrets=record.secrets,
            )
            refresh_runtime_identity_resolver(self.runtime)
            self.restart_integrations()
        return {"request": request.to_dict(), "address": address.to_dict()}

    def _ensure_home_projects(self) -> None:
        """Reconcile the protected default project for every active user."""
        for user in self.runtime.user_store.list_users():
            if not user.is_active:
                continue
            root = self.runtime.user_store.managed_project_root(user.user_id) / "home"
            project = self.runtime.project_store.ensure_home_project(user.user_id, root_path=str(root))
            migrate = getattr(self.runtime.core.memory, "migrate_legacy_project_ledgers", None)
            if callable(migrate):
                migrate(project.project_id)
            if not self.runtime.conversation_store.legacy_import_completed(owner_user_id=user.user_id, project_id=""):
                legacy = self.runtime.core.memory.latest_content(user_id=user.user_id, project_id="")
                self.runtime.conversation_store.import_legacy_events(
                    owner_user_id=user.user_id,
                    project_id="",
                    events=legacy_ledger_events(legacy, owner_user_id=user.user_id, project_id="", limit=10_000),
                )
        migrate = getattr(self.runtime.core.memory, "migrate_legacy_project_ledgers", None)
        if callable(migrate):
            for project in self.runtime.project_store.list_manageable_projects("", requester_is_admin=True):
                migrate(project.project_id)
                if not self.runtime.conversation_store.legacy_import_completed(owner_user_id=project.owner_user_id, project_id=project.project_id):
                    legacy = self.runtime.core.memory.latest_content(user_id=project.owner_user_id, project_id=project.project_id)
                    if project.is_system_home:
                        # Older releases copied the generic user ledger into Home's
                        # project ledger. It is imported separately above with no project.
                        marker = re.search(r"(?ms)^## Migrated legacy Home ledger:.*\Z", legacy)
                        if marker:
                            legacy = legacy[:marker.start()]
                    self.runtime.conversation_store.import_legacy_events(
                        owner_user_id=project.owner_user_id,
                        project_id=project.project_id,
                        events=legacy_ledger_events(legacy, owner_user_id=project.owner_user_id, project_id=project.project_id, limit=10_000),
                    )

    def _migrate_blank_project_records(self) -> None:
        """Preserve optional project provenance on unscoped records."""
        path = str(getattr(self.runtime.queue, "db_path", ":memory:"))
        if path == ":memory:":
            return
        with connect_database(path) as conn:
            tables = {str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "v2_project_sessions" in tables:
                conn.execute("DELETE FROM v2_project_sessions WHERE active_project_id='' OR active_project_id IS NULL")
            if "v2_scheduled_task_executions" in tables:
                conn.execute("UPDATE v2_scheduled_task_executions SET project_id=(SELECT project_id FROM v2_scheduled_tasks t WHERE t.scheduled_task_id=v2_scheduled_task_executions.scheduled_task_id) WHERE project_id='' OR project_id IS NULL")
            if "v2_automation_executions" in tables:
                # Executions derive project provenance from their automation; no independent project column exists.
                pass
            if "v2_questions" in tables:
                conn.execute("UPDATE v2_questions SET project_id=(SELECT project_id FROM v2_task_checkpoints c WHERE c.task_id=v2_questions.task_id) WHERE project_id='' OR project_id IS NULL")
            if "v2_inbound_messages" in tables:
                conn.execute(
                    "UPDATE v2_inbound_messages SET metadata_json=json_set(COALESCE(metadata_json, '{}'), '$.routing_disposition', 'pdca_task') "
                    "WHERE json_extract(COALESCE(metadata_json, '{}'), '$.routing_disposition') IS NULL"
                )

    def reject_access_request(self, *, request_id: str) -> dict[str, object]:
        return self.runtime.user_store.reject_access_request(request_id).to_dict()

    def settings(self) -> dict[str, object]:
        return self.runtime.user_store.status()

    def save_settings(
        self,
        *,
        actor_user_id: str,
        workspace_root: str,
        timezone_name: str = "",
        mirror_automation_messages_to_preferred_channel: bool | None = None,
    ) -> dict[str, object]:
        self._require_admin(actor_user_id)
        root = Path(str(workspace_root or "").strip()).expanduser().resolve()
        if not str(workspace_root or "").strip():
            raise ValueError("workspace_root_required")
        root.mkdir(parents=True, exist_ok=True)
        user_store = self.runtime.user_store
        previous_project_roots = {
            user.user_id: user_store.managed_project_root(user.user_id)
            for user in user_store.list_users()
        }
        old_artifacts_root = self.runtime.user_store.artifacts_root()
        old_skills_root = Path(self.runtime.skill_store.skills_dir).expanduser().resolve()
        old_agent_config_root = Path(self.runtime.agent_config_store.config_dir).expanduser().resolve()
        new_skills_root = root / "skills"
        new_agent_config_root = root / "agent-config"
        if old_skills_root != new_skills_root.resolve():
            copy_tree_missing(old_skills_root, new_skills_root)
        if old_agent_config_root != new_agent_config_root.resolve():
            copy_tree_missing(old_agent_config_root, new_agent_config_root)
        if old_artifacts_root.resolve() != (root / "artifacts").resolve():
            if (root / "artifacts").exists() and any((root / "artifacts").iterdir()):
                raise ValueError("artifact_repository_destination_not_empty")
            if old_artifacts_root.is_dir():
                shutil.copytree(old_artifacts_root, root / "artifacts", dirs_exist_ok=True, symlinks=True)
        migrated_projects = self.runtime.project_store.migrate_managed_roots(previous_project_roots, root)
        self.runtime.artifact_store.capture_legacy_roots(self.runtime.project_store, refresh=True)
        saved_workspace_root = user_store.set_workspace_root(root)
        self.runtime.skill_store.skills_dir = new_skills_root
        self.runtime.core.artifact_resources.ensure_repository()
        self.runtime.agent_config_store.config_dir = new_agent_config_root
        self.runtime.agent_config_store._ensure_seeded()
        timezone_value = self.runtime.user_store.set_timezone(timezone_name) if str(timezone_name).strip() else self.runtime.user_store.timezone()
        if mirror_automation_messages_to_preferred_channel is not None:
            self.runtime.user_store.set_mirror_automation_messages_to_preferred_channel(
                mirror_automation_messages_to_preferred_channel
            )
        self.runtime.asset_store.migrate_to_user_directories()
        return {
            "workspace_root": saved_workspace_root,
            "users_root": str(self.runtime.user_store.users_root()),
            "migrated_projects": migrated_projects,
            "timezone": timezone_value,
            "mirror_automation_messages_to_preferred_channel": self.runtime.user_store.mirror_automation_messages_to_preferred_channel(),
            "warning_repository_path": "/Alphonse/" in str(root),
        }

    def timezone_settings(self, *, actor_user_id: str) -> dict[str, str]:
        self._require_admin(actor_user_id)
        actor = self._admin_user_id(actor_user_id)
        return {"timezone": self.runtime.user_store.timezone(actor)}

    def save_timezone_settings(self, *, actor_user_id: str, timezone_name: str) -> dict[str, str]:
        self._require_admin(actor_user_id)
        actor = self._admin_user_id(actor_user_id)
        return {"timezone": self.runtime.user_store.set_timezone(timezone_name, user_id=actor)}

    def memory_settings(self, *, actor_user_id: str) -> dict[str, object]:
        self._require_admin(actor_user_id)
        return self.runtime.memory_settings_store.get().to_dict()

    def save_memory_settings(self, *, actor_user_id: str, values: dict[str, Any]) -> dict[str, object]:
        self._require_admin(actor_user_id)
        current = self.runtime.memory_settings_store.get()
        saved = self.runtime.memory_settings_store.save(MemorySettings(
            max_ledger_bytes=values.get("max_ledger_bytes", current.max_ledger_bytes),
            compaction_summary_max_words=values.get("compaction_summary_max_words", current.compaction_summary_max_words),
            memory_context_token_budget=values.get("memory_context_token_budget", current.memory_context_token_budget),
        ))
        return saved.to_dict()

    def system_one_settings(self, *, actor_user_id: str) -> dict[str, object]:
        self._require_admin(actor_user_id)
        return self.runtime.system_one_settings_store.get().to_dict()

    def save_system_one_settings(self, *, actor_user_id: str, values: dict[str, Any]) -> dict[str, object]:
        self._require_admin(actor_user_id)
        saved = validate_and_save_system_one_settings(self.runtime.system_one_settings_store, values=values)
        refresh_runtime_system_one(self.runtime, saved)
        return saved.to_dict()

    def intelligence_engine_settings(self, *, actor_user_id: str) -> dict[str, object]:
        self._require_admin(actor_user_id)
        return self.runtime.intelligence_engine_settings_store.get().to_dict()

    def save_intelligence_engine_settings(self, *, actor_user_id: str, values: dict[str, Any]) -> dict[str, object]:
        self._require_admin(actor_user_id)
        current = self.runtime.intelligence_engine_settings_store.get()
        saved = self.runtime.intelligence_engine_settings_store.save(IntelligenceEngineSettings(
            default_engine=str(values.get("default_engine") or current.default_engine),
        ))
        return saved.to_dict()

    def legacy_skill_migration(self, *, actor_user_id: str, operation: str = "preview", artifact_id: str = "", review_token: str = "", instructions: str = "", location: dict | None = None) -> dict[str, Any]:
        from alphonse.agent_v2.legacy_migration import LegacyMigration
        migration = LegacyMigration(self.runtime.core.artifact_resources, self.runtime.core.skill_bindings)
        if operation == "preview":
            return {"resources": migration.preview(actor_user_id)}
        if operation == "apply":
            return migration.apply(actor_user_id, artifact_id, review_token=review_token, instructions=instructions, location=location)
        if operation == "rollback":
            return migration.rollback(actor_user_id, artifact_id)
        raise ValueError("legacy_migration_operation_invalid")

    def list_artifacts(self, *, actor_user_id: str) -> list[dict[str, Any]]:
        actor = str(actor_user_id or "").strip()
        if not actor: raise PermissionError("artifact_manager_required")
        resources = self.runtime.core.artifact_resources
        return [{**item.to_dict(), "resource": resources.describe(item, actor)}
                for item in self.runtime.artifact_store.list() if resources.can_use(item, actor)]

    def update_artifact(self, *, actor_user_id: str, artifact_id: str, name: str, description: str) -> dict[str, Any]:
        self._require_artifact_manager(actor_user_id, self.runtime.artifact_store.get(artifact_id))
        saved = self.runtime.core.artifact_resources.update_metadata(artifact_id, actor_user_id, name=name, description=description)
        refresh_runtime_artifacts(self.runtime)
        return saved.to_dict()

    def relocate_artifact(self, *, actor_user_id: str, artifact_id: str, storage_kind: str, entrypoint_path: str, execution: dict[str, Any], shared_with_user_ids: list[str] | None = None) -> dict[str, Any]:
        resources = self.runtime.core.artifact_resources
        saved = resources.relocate(artifact_id, actor_user_id, storage_kind=storage_kind, entrypoint_path=entrypoint_path,
                                   execution=execution, shared_with_user_ids=shared_with_user_ids)
        refresh_runtime_artifacts(self.runtime)
        return {**saved.to_dict(), "resource": resources.describe(saved, actor_user_id)}

    def reconcile_artifacts(self, *, actor_user_id: str) -> list[dict[str, Any]]:
        actor = str(actor_user_id or "").strip()
        if not actor:
            raise PermissionError("artifact_manager_required")
        resources = self.runtime.core.artifact_resources
        return [resources.reconcile(item, actor) for item in self.runtime.artifact_store.list()
                if item.owner_user_id == actor or resources.is_admin(actor)]

    def set_artifact_enabled(self, *, actor_user_id: str, artifact_id: str, enabled: bool) -> dict[str, Any]:
        self._require_artifact_manager(actor_user_id, self.runtime.artifact_store.get(artifact_id))
        saved = self.runtime.artifact_store.set_enabled(artifact_id, enabled)
        refresh_runtime_artifacts(self.runtime)
        return saved.to_dict()

    def delete_artifact(self, *, actor_user_id: str, artifact_id: str) -> dict[str, Any]:
        record = self.runtime.artifact_store.get(artifact_id)
        self._require_artifact_manager(actor_user_id, record)
        if record and record.skill_id:
            skill = self.runtime.skill_store.get(record.skill_id)
            if skill and Path(skill.directory).resolve().is_relative_to(self.runtime.skill_store.skills_dir.resolve()):
                self.runtime.skill_store.remove_artifact_instructions(skill.skill_id, record.artifact_id)
        self.runtime.artifact_store.delete(artifact_id)
        refresh_runtime_artifacts(self.runtime)
        return {"deleted": artifact_id}

    def list_skills(self, *, actor_user_id: str) -> list[dict[str, Any]]:
        return self.list_skills_workspace(actor_user_id=actor_user_id)["skills"]

    def list_skills_overview(self, *, actor_user_id: str) -> dict[str, Any]:
        from alphonse.agent_v2.skill_appearances import resolve_appearance

        self._require_admin(actor_user_id)
        records = self.runtime.skill_store.list_skills()
        bundled = self.runtime.skill_store._bundled_skills_dir().resolve()
        return {
            "skills": [{**item.candidate(), "bundled": Path(item.directory).parent == bundled,
                        "appearance": resolve_appearance(item)} for item in records],
            "diagnostics": list(self.runtime.skill_store.diagnostics),
        }

    def list_skills_workspace(self, *, actor_user_id: str, skill_id: str = "") -> dict[str, Any]:
        from alphonse.agent_v2.skill_appearances import resolve_appearance

        self._require_admin(actor_user_id)
        artifacts = self.runtime.artifact_store.list()
        return {
            "skills": [
                {**item.candidate(), **item.package_metadata(), "directory": item.directory, "editable": Path(item.directory).resolve().is_relative_to(self.runtime.skill_store.skills_dir.resolve()), "instructions": item.instructions,
                 "lifecycle": self.runtime.skill_store.management_status(item.skill_id),
                 "bindings": self.runtime.core.skill_bindings.management_status(actor_id=actor_user_id, skill_id=item.skill_id),
                 "files": self.runtime.skill_store.files(item.skill_id),
                 "directories": self.runtime.skill_store.directories(item.skill_id),
                 "appearance": resolve_appearance(item), "appearance_configured": bool(item.appearance),
                 "artifacts": []}
                for item in self.runtime.skill_store.list_skills() if not skill_id or item.skill_id == skill_id
            ],
            "diagnostics": list(self.runtime.skill_store.diagnostics),
            "unassigned_artifacts": [],
            "legacy_migration_required": any(
                not self._legacy_migration_complete(item.artifact_id) for item in artifacts),
        }

    def skill_appearance(self, *, actor_user_id: str, skill_id: str) -> dict[str, Any]:
        from alphonse.agent_v2.skill_appearances import resolve_appearance

        self._require_admin(actor_user_id)
        record = self.runtime.skill_store.get(skill_id)
        return {"appearance": resolve_appearance(record, include_resources=True) if record else None}

    def set_skill_appearance(self, *, actor_user_id: str, skill_id: str, preset: str) -> dict[str, str]:
        self._require_admin(actor_user_id)
        self.runtime.skill_store.set_appearance(skill_id, preset)
        return {"saved": skill_id}

    def desktop_appearance_context(self, user: str) -> dict[str, Any]:
        """Project only the current user's persisted skill decision, never task contents."""
        from alphonse.agent_v2.skill_appearances import leading_skill, resolve_appearance

        active = self.kill_switch.active()
        if active is None or active.user_id != user or self.kill_switch.is_cancelled(active.message_id):
            return {"task_id": "", "ready": False, "appearance": None}
        task = self.runtime.question_store.load_task_checkpoint(active.task_id)
        if task is None or task.user != user or task.status in {"completed", "failed", "cancelled", "waiting_user"}:
            return {"task_id": active.task_id, "ready": False, "appearance": None}
        selection = task.metadata.get("v3_skill_selection")
        skill_id = leading_skill(selection)
        try:
            record = self.runtime.skill_store.get(skill_id) if skill_id else None
            appearance = resolve_appearance(record) if record else None
        except (KeyError, OSError, ValueError):
            appearance = None
        return {"task_id": active.task_id, "ready": isinstance(selection, dict), "appearance": appearance}

    def desktop_widget_context(self, user: str, widget_ids: Any = None) -> dict[str, Any] | None:
        """Keep a stalled widget scan from occupying multiple IPC handlers."""
        if not self._desktop_widget_refresh.acquire(blocking=False):
            return None
        try:
            return self._project_desktop_widget_context(user, widget_ids)
        finally:
            self._desktop_widget_refresh.release()

    def _project_desktop_widget_context(self, user: str, widget_ids: Any) -> dict[str, Any]:
        from alphonse.agent_v2.widget_context import project_widgets

        active = self.kill_switch.active()
        task = None
        if active and active.user_id == user and not self.kill_switch.is_cancelled(active.message_id):
            candidate = self.runtime.question_store.load_task_checkpoint(active.task_id)
            if candidate and candidate.user == user and candidate.status not in {"completed", "failed", "cancelled"}:
                task = candidate
        # A daemon-local lifetime is only a suggestion for new placements. Saved
        # placement expiry is never extended by a poll/reconnect.
        key = (user, task.task_id if task else "")
        lifetime = getattr(self, "_widget_context_lifetime", None)
        if lifetime is None or lifetime[0] != key:
            lifetime = (key, int(time.time() * 1000) + 30 * 60 * 1000)
            self._widget_context_lifetime = lifetime
        expiry = lifetime[1]
        try:
            requested_ids = {item for item in widget_ids[:128] if isinstance(item, str)} if isinstance(widget_ids, list) else set()
            widgets = project_widgets(self.runtime, user, task, expires_at=expiry, requested_ids=requested_ids)
        except (OSError, ValueError, KeyError):
            widgets = []
        return {"version": 1, "member": user, "widgets": widgets}

    def attach_artifact_to_skill(self, *, actor_user_id: str, artifact_id: str, skill_id: str, instructions: str) -> dict[str, Any]:
        self._require_admin(actor_user_id)
        record = self.runtime.artifact_store.get(artifact_id)
        if record is None:
            raise KeyError("artifact_not_found")
        skill = self.runtime.skill_store.get(skill_id)
        if skill is None or not Path(skill.directory).resolve().is_relative_to(self.runtime.skill_store.skills_dir.resolve()):
            raise ValueError("installed_skill_required")
        detail = str(instructions or "").strip()
        if not detail:
            raise ValueError("artifact_instructions_required")
        if record.skill_id and record.skill_id != skill.skill_id:
            raise ValueError("artifact_already_assigned")
        assigned = self.runtime.artifact_store.assign_to_skill(artifact_id, skill.skill_id)
        try:
            self.runtime.skill_store.add_artifact_instructions(skill.skill_id, assigned.artifact_id, assigned.name, detail, assigned.skill_definition())
            self.runtime.skill_store.update_artifact_definition(skill.skill_id, assigned.artifact_id, assigned.name, assigned.skill_definition())
        except Exception:
            if not record.skill_id:
                self.runtime.artifact_store.set_skill(artifact_id, "")
            raise
        saved = self.runtime.artifact_store.get(artifact_id)
        if saved is None:
            raise KeyError("artifact_not_found")
        return saved.to_dict()

    def list_unassigned_artifacts(self, *, actor_user_id: str) -> list[dict[str, Any]]:
        self._require_admin(actor_user_id)
        return [record.to_dict() for record in self.runtime.artifact_store.list() if not record.skill_id]

    def create_skill(self, *, actor_user_id: str, name: str, description: str, instructions: str) -> dict[str, str]:
        self._require_admin(actor_user_id)
        return self.runtime.skill_store.create_skill(name, description, instructions, owner=actor_user_id).candidate()

    def update_skill(self, *, actor_user_id: str, skill_id: str, description: str) -> dict[str, str]:
        self._require_admin(actor_user_id)
        return self.runtime.skill_store.update_description(skill_id, description).candidate()

    def customize_skill(self, *, actor_user_id: str, skill_id: str) -> dict[str, str]:
        self._require_admin(actor_user_id)
        return self.runtime.skill_store.customize(skill_id, owner=actor_user_id).candidate()

    def read_skill_file(self, *, actor_user_id: str, skill_id: str, path: str) -> dict[str, Any]:
        self._require_admin(actor_user_id)
        return self.runtime.skill_store.inspect_file(skill_id, path)

    def write_skill_file(self, *, actor_user_id: str, skill_id: str, path: str, content: str) -> dict[str, str]:
        self._require_admin(actor_user_id)
        self.runtime.skill_store.write_file(skill_id, path, content)
        return {"saved": path}

    def delete_skill_file(self, *, actor_user_id: str, skill_id: str, path: str) -> dict[str, str]:
        self._require_admin(actor_user_id)
        self.runtime.skill_store.delete_file(skill_id, path)
        return {"deleted": path}

    def add_skill_file(self, *, actor_user_id: str, skill_id: str, source_path: str) -> dict[str, str]:
        self._require_admin(actor_user_id)
        return {"path": self.runtime.skill_store.add_file_from_path(skill_id, source_path)}

    def install_skill(self, *, actor_user_id: str, source_directory: str) -> dict[str, str]:
        self._require_admin(actor_user_id)
        installed = self.runtime.skill_store.install_directory(source_directory, owner=actor_user_id)
        return installed.candidate()

    def _legacy_migration_complete(self, identity: str) -> bool:
        from alphonse.agent_v2.legacy_migration import LegacyMigration
        migration = LegacyMigration(self.runtime.core.artifact_resources, self.runtime.core.skill_bindings)
        journal = migration._journal(identity)
        return bool(journal and journal[0] == "complete")

    def _require_legacy_lifecycle_safe(self, skill_id: str) -> None:
        from alphonse.agent_v2.legacy_migration import LegacyMigration
        migration = LegacyMigration(self.runtime.core.artifact_resources, self.runtime.core.skill_bindings)
        for item in self.runtime.core.artifact_resources.access_records():
            if item.skill_id != skill_id:
                continue
            journal = migration._journal(item.artifact_id)
            if item.storage_kind == "skill" or not journal or journal[0] != "complete":
                raise ValueError("skill_has_retained_legacy_resources: reconcile migration/embedded data before lifecycle changes")

    def export_skill(self, *, actor_user_id: str, skill_id: str, destination_directory: str) -> dict[str, str]:
        self._require_admin(actor_user_id)
        canonical_id = "skill:" + str(skill_id).removeprefix("skill:")
        self._require_legacy_lifecycle_safe(canonical_id)
        return {"directory": str(self.runtime.skill_store.export_directory(skill_id, destination_directory))}

    def replace_skill(self, *, actor_user_id: str, skill_id: str, source_directory: str, resolution: str = "") -> dict[str, str]:
        self._require_admin(actor_user_id)
        canonical_id = "skill:" + str(skill_id).removeprefix("skill:")
        self._require_legacy_lifecycle_safe(canonical_id)
        replaced = self.runtime.skill_store.replace_directory(skill_id, source_directory, resolution=resolution)
        return replaced.candidate()

    def delete_skill(self, *, actor_user_id: str, skill_id: str) -> dict[str, str]:
        self._require_admin(actor_user_id)
        canonical_id = "skill:" + str(skill_id).removeprefix("skill:")
        self._require_legacy_lifecycle_safe(canonical_id)
        deleted = self.runtime.skill_store.uninstall(skill_id)
        return {"deleted": deleted}

    def web_tools_settings(self, *, actor_user_id: str) -> dict[str, object]:
        self._require_admin(actor_user_id)
        return self.runtime.web_tools_settings_store.get().to_dict()

    def code_mode_settings(self, *, actor_user_id: str) -> dict[str, object]:
        self._require_admin(actor_user_id)
        return self.runtime.code_mode_settings_store.get().to_dict()

    def save_code_mode_settings(self, *, actor_user_id: str, values: dict[str, Any], acknowledge_unsafe: bool = False) -> dict[str, object]:
        self._require_admin(actor_user_id)
        current = self.runtime.code_mode_settings_store.get()
        saved = CodeModeSettings(
            enabled=bool(values.get("enabled", current.enabled)), docker_bin=str(values.get("docker_bin", current.docker_bin)), image=str(values.get("image", current.image)),
            timeout_seconds=values.get("timeout_seconds", current.timeout_seconds), max_tool_calls=values.get("max_tool_calls", current.max_tool_calls), max_parallel_calls=values.get("max_parallel_calls", current.max_parallel_calls),
            memory_mb=values.get("memory_mb", current.memory_mb), cpu_count=values.get("cpu_count", current.cpu_count), pid_limit=values.get("pid_limit", current.pid_limit), tmpfs_mb=values.get("tmpfs_mb", current.tmpfs_mb),
            network_disabled=bool(values.get("network_disabled", current.network_disabled)), read_only_filesystem=bool(values.get("read_only_filesystem", current.read_only_filesystem)),
            run_as_non_root=bool(values.get("run_as_non_root", current.run_as_non_root)), drop_all_capabilities=bool(values.get("drop_all_capabilities", current.drop_all_capabilities)), no_new_privileges=bool(values.get("no_new_privileges", current.no_new_privileges)),
        )
        if saved.weakened_protections and not acknowledge_unsafe:
            raise ValueError("code_mode_unsafe_configuration_confirmation_required")
        return self.runtime.code_mode_settings_store.save(saved).to_dict()

    def verify_code_mode(self, *, actor_user_id: str) -> dict[str, object]:
        self._require_admin(actor_user_id)
        result = self.runtime.core.program_runner.verify()
        settings = self.runtime.code_mode_settings_store.mark_verification(ready=bool(result.get("ready")), error=str(result.get("error") or ""))
        return {"result": result, "settings": settings.to_dict()}

    def save_web_tools_settings(self, *, actor_user_id: str, values: dict[str, Any]) -> dict[str, object]:
        self._require_admin(actor_user_id)
        current = self.runtime.web_tools_settings_store.get()
        saved = self.runtime.web_tools_settings_store.save(WebToolsSettings(
            enabled=bool(values.get("enabled", current.enabled)), searxng_base_url=str(values.get("searxng_base_url", current.searxng_base_url)),
            search_timeout_seconds=values.get("search_timeout_seconds", current.search_timeout_seconds), fetch_timeout_seconds=values.get("fetch_timeout_seconds", current.fetch_timeout_seconds),
            fetch_max_chars=values.get("fetch_max_chars", current.fetch_max_chars),
        ))
        refresh_runtime_web_tools(self.runtime)
        return saved.to_dict()

    def verify_web_tools(self, *, actor_user_id: str, kind: str) -> dict[str, Any]:
        self._require_admin(actor_user_id)
        settings = self.runtime.web_tools_settings_store.get()
        if kind == "search": return execute_web_search({"query": "Python programming language", "limit": 1}, settings=settings)
        if kind == "fetch": return execute_web_fetch({"url": "https://example.com", "max_chars": 200}, settings=settings)
        raise ValueError("web_tools_verify_kind_invalid")

    def media_tools_settings(self, *, actor_user_id: str) -> dict[str, object]:
        self._require_admin(actor_user_id)
        return self.runtime.media_tools_settings_store.get().to_dict()

    def save_media_tools_settings(self, *, actor_user_id: str, kind: str, values: dict[str, Any]) -> dict[str, object]:
        self._require_admin(actor_user_id)
        saved = self.runtime.media_tools_settings_store.update(kind, values)
        refresh_runtime_media_tools(self.runtime)
        return saved.to_dict()

    def verify_media_tools(self, *, actor_user_id: str, kind: str, sample: str = "") -> dict[str, Any]:
        self._require_admin(actor_user_id)
        settings = self.runtime.media_tools_settings_store.get()
        if kind == "tts": result = verify_tts(settings.tts, sample_text=sample or "Alphonse text-to-speech verification.")
        elif kind == "stt": result = verify_stt(settings.stt, sample_path=sample)
        else: raise ValueError("media_tools_kind_invalid")
        exception = result.get("exception") if isinstance(result, dict) else {"message": "verification_failed"}
        output = result.get("output") if isinstance(result, dict) else {}
        preview = str((output or {}).get("text") or (output or {}).get("file_path") or "")
        error = str((exception or {}).get("message") or "") if isinstance(exception, dict) else ""
        details = (exception or {}).get("details") if isinstance(exception, dict) else {}
        detail_error = str((details or {}).get("error") or "") if isinstance(details, dict) else ""
        if detail_error:
            error = f"{error}: {detail_error}"
        saved = self.runtime.media_tools_settings_store.mark_verification(kind, ready=not bool(exception), error=error, preview=preview)
        refresh_runtime_media_tools(self.runtime)
        return {"result": result, "settings": saved.to_dict()}

    def verify_stt_recording(
        self,
        *,
        actor_user_id: str,
        audio_base64: str,
        mime_type: str,
        duration_ms: int,
    ) -> dict[str, Any]:
        self._require_admin(actor_user_id)
        settings = self.runtime.media_tools_settings_store.get()
        result = verify_stt_recording(
            settings.stt,
            audio_base64=audio_base64,
            mime_type=mime_type,
            duration_ms=duration_ms,
        )
        exception = result.get("exception") if isinstance(result, dict) else {"message": "verification_failed"}
        output = result.get("output") if isinstance(result, dict) else {}
        preview = str((output or {}).get("text") or "")
        error = str((exception or {}).get("message") or "") if isinstance(exception, dict) else ""
        details = (exception or {}).get("details") if isinstance(exception, dict) else {}
        detail_error = str((details or {}).get("error") or "") if isinstance(details, dict) else ""
        if detail_error:
            error = f"{error}: {detail_error}"
        saved = self.runtime.media_tools_settings_store.mark_verification(
            "stt", ready=not bool(exception), error=error, preview=preview,
        )
        refresh_runtime_media_tools(self.runtime)
        return {"result": result, "settings": saved.to_dict()}

    def _require_admin(self, actor_user_id: str) -> None:
        actor = str(actor_user_id or "").strip()
        if not actor or not self.runtime.user_store.is_admin(actor):
            raise PermissionError("admin_required")

    def _require_artifact_manager(self, actor_user_id: str, record: Any) -> None:
        if record is None:
            raise KeyError("artifact_not_found")
        actor = str(actor_user_id or "").strip()
        if actor != str(record.owner_user_id) and not self.runtime.user_store.is_admin(actor):
            raise PermissionError("artifact_manager_required")

    def list_agent_config(self) -> list[dict[str, str]]:
        return [document.to_dict(include_content=False) for document in self.runtime.agent_config_store.list_documents()]

    def read_agent_config(self, file_name: str) -> dict[str, str]:
        return self.runtime.agent_config_store.read(file_name).to_dict()

    def save_agent_config(self, file_name: str, content: str) -> dict[str, str]:
        return self.runtime.agent_config_store.save(file_name, content).to_dict()

    def decision_context(self, *, actor_user_id: str, task_id: str, decision_id: str = "", source_id: str = "") -> dict[str, Any]:
        """Read captured manifests; optional source expansion rechecks current visibility.

        Source expansion is a current read, never a reconstruction of model input.
        Unknown tasks, decisions and forbidden sources share the same response.
        """
        from copy import deepcopy
        from alphonse.agent_v2.core.core import ToolExecutionContext
        from alphonse.agent_v2.core.tools.registry.native.memory import execute_read_memory_source
        self._require_admin(actor_user_id)
        actor = str(actor_user_id).strip()
        task = self.runtime.question_store.load_task_checkpoint(task_id)
        missing = {"status": "not_found", "manifests": []}
        if task is None or task.user != actor:
            return missing
        manifests = task.metadata.get("decision_context_manifests", [])
        if not source_id:
            return {"status": "found", "manifests": deepcopy(manifests), "legacy": not bool(manifests)}
        decision = next((item for item in manifests if item["decision_id"] == decision_id), None)
        sources = {record["source_id"] for projection in decision.get("projections", []) for record in projection.get("records", [])} if decision else set()
        if decision:
            sources.update(record["source_id"] for record in decision.get("sources", []))
        if source_id not in sources:
            return missing
        result = execute_read_memory_source({"source_id": source_id, "neighbors": 0}, context=ToolExecutionContext(
            task=task, messages=self.runtime.queue, memory=self.runtime.core.memory, conversation_store=self.runtime.conversation_store,
        ))
        return {"status": result["status"], "source": result, "expansion": "current_authorized_source; not retained decision text"}

    def pop_activity_events(self) -> list[dict[str, Any]]:
        """Compatibility polling backed by a shared, non-destructive journal."""
        with self._event_lock:
            self._collect_activity_events()
            events = [event for event in self._activity_event_journal if int(event["sequence"]) > self._legacy_activity_cursor]
            if events:
                self._legacy_activity_cursor = int(events[-1]["sequence"])
            return [_without_sequence(event) for event in events]

    def activity_events_since(
        self,
        *,
        after_sequence: int = 0,
        integration_id: str = "",
        channel_target: str = "",
        limit: int = 100,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return a non-destructive, client-cursored view of activity."""
        with self._event_lock:
            self._collect_activity_events()
            cursor = max(0, int(after_sequence or 0))
            if cursor > self._activity_event_sequence:
                cursor = 0
            matched = [
                event
                for event in self._activity_event_journal
                if int(event["sequence"]) > cursor
                and (not integration_id or event["integration_id"] == integration_id)
                and (not channel_target or event["channel_target"] == channel_target)
            ][: max(1, min(int(limit or 100), 500))]
            next_sequence = int(matched[-1]["sequence"]) if matched else cursor
            return matched, next_sequence

    def register_owner_checkpoint(self, checkpoint: Any, context: Any) -> None:
        """Register a terminal candidate checkpoint for opt-in owner pickup."""
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerAtomicCheckpoint
        from alphonse.agent_v2.core.core import CoreLoopContext
        if (type(checkpoint) is not OwnerAtomicCheckpoint or not isinstance(context, CoreLoopContext)
                or checkpoint.queue is not self.runtime.queue or context.messages is not checkpoint.queue
                or context.claim_receipt is not checkpoint.receipt or checkpoint.task.message_id != checkpoint.task.task_id):
            raise ValueError('owner_desktop_pickup_unavailable')
        saved, _ = checkpoint.load(expected_version=checkpoint.version)
        if saved.state.status not in {'completed', 'waiting_user'}:
            raise ValueError('owner_desktop_pickup_unavailable')
        with self._owner_checkpoint_lock:
            if checkpoint.task.message_id in self._owner_checkpoints:
                raise ValueError('owner_desktop_pickup_unavailable')
            self._owner_checkpoints[checkpoint.task.message_id] = (checkpoint, context)

    def take_owner_desktop_draft(self, message_id: str) -> dict:
        """Take a registered draft once; caller must authenticate the local owner."""
        if not isinstance(message_id, str) or re.fullmatch(r'[0-9a-f]{32}', message_id) is None:
            raise ValueError('owner_desktop_pickup_unavailable')
        with self._owner_checkpoint_lock:
            pair = self._owner_checkpoints.get(message_id)
            if pair is None:
                raise ValueError('owner_desktop_pickup_unavailable')
            if getattr(pair[0], 'telegram_origin', False):
                raise ValueError('owner_desktop_pickup_unavailable')
            if getattr(self, 'experimental_owner_only', False):
                with self._owner_status_lock:
                    if self._owner_statuses.get(message_id) != 'ready':
                        raise ValueError('owner_desktop_pickup_unavailable')
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerDesktopSourcesWithheld

            try:
                result = pair[0].take_desktop_draft(pair[1])
            except OwnerDesktopSourcesWithheld:
                self._owner_checkpoints.pop(message_id, None)
                with self._owner_status_lock:
                    self._owner_statuses[message_id] = 'failed'
                    self._owner_failure_codes[message_id] = 'source_changed'
                raise
            if hasattr(self, '_owner_status_lock'):
                with self._owner_status_lock:
                    self._owner_statuses[message_id] = 'started_unconfirmed'
            return result

    def acknowledge_owner_desktop_draft(self, message_id: str, token: str) -> None:
        """Record an authenticated client's acknowledgement of a pickup."""
        if not isinstance(message_id, str) or re.fullmatch(r'[0-9a-f]{32}', message_id) is None:
            raise ValueError('owner_desktop_ack_unavailable')
        with self._owner_checkpoint_lock:
            pair = self._owner_checkpoints.get(message_id)
            if pair is None:
                from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import verify_finalized_owner_ack
                if verify_finalized_owner_ack(self.runtime.queue, message_id, token):
                    return
                raise ValueError('owner_desktop_ack_unavailable')
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerDesktopSourcesWithheld

            try:
                pair[0].acknowledge_desktop_draft(pair[1], token)
            except OwnerDesktopSourcesWithheld:
                self._owner_checkpoints.pop(message_id, None)
                raise
            del self._owner_checkpoints[message_id]
            if hasattr(self, '_owner_status_lock'):
                with self._owner_status_lock:
                    self._owner_statuses[message_id] = 'client_acknowledged'

    def poll_desktop(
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
        """Collect Desktop activity and atomically lease its pending messages."""
        normalized_user = self._question_actor(user)
        # Desktop polling is user scoped. Project IDs remain on tasks and events
        # but never constrain the main conversation or its pending surfaces.
        normalized_project = ""
        zone = ZoneInfo(self.runtime.user_store.timezone(normalized_user))
        day = _conversation_day(local_date, zone)
        day_start, day_end = _conversation_day_bounds(day, zone)
        normalized_client = str(client_id or "desktop").strip() or "desktop"
        client_daemon_id = str(daemon_id or "").strip()
        daemon_changed = bool(client_daemon_id and client_daemon_id != self.daemon_id)
        activity_cursor = 0 if daemon_changed else after_sequence
        ui_cursor = 0 if daemon_changed else after_ui_sequence
        capabilities = dict(client_capabilities or {})
        catalogs = capabilities.get("supportedCatalogIds")
        self._desktop_capabilities[normalized_client] = {
            str(catalog).strip() for catalog in catalogs if str(catalog).strip()
        } if isinstance(catalogs, list) else set()
        watched = capabilities.get("watchedViews")
        if not self.experimental_owner_only or not isinstance(watched, list):
            watched = []
        if "activity" in watched:
            events, next_sequence = [], activity_cursor
        else:
            events, next_sequence = self.activity_events_since(
                after_sequence=activity_cursor,
                integration_id="desktop",
                channel_target=normalized_user,
                limit=limit,
            )
            if self.experimental_owner_only and events:
                # A fallback reader can replay the same retained journal.
                from .desktop_activity import visible_activity
                with self.runtime.conversation_store._connect() as conn:
                    events = visible_activity(conn, normalized_user, [e for e in events if e["user"] == normalized_user])
        selector = OutboundSelector(integration_id="desktop", channel_target=normalized_user, status="pending")
        deliveries: list[dict[str, Any]] = []
        for _ in range(0 if self.experimental_owner_only else max(1, min(int(limit or 20), 100))):
            delivery = self.runtime.outbox.claim_next(selector, lease_owner=f"desktop:{normalized_client}", lease_seconds=120)
            if delivery is None:
                break
            question = self.runtime.question_store.get_question(delivery.question_id) if delivery.kind == "question" and delivery.question_id else None
            if question is not None and question.respondent_user_id != normalized_user:
                question = None
            question_event = self._record_question_conversation_event(question) if question is not None else None
            deliveries.append({
                **delivery.to_dict(),
                "conversation_id": f"question:{question.question_id}" if question is not None else delivery.outbox_message_id,
                "conversation_created_at": question.created_at if question is not None else delivery.created_at,
                "conversation_sequence": question_event.sequence if question_event is not None else self.runtime.conversation_store.sequence_for_source_message_id(
                    f"question:{question.question_id}" if question is not None else f"outbound:{delivery.outbox_message_id}"
                ),
            })
        questions = []
        for question in ([] if self.experimental_owner_only else self.runtime.question_store.list_pending_for_respondent(
            normalized_user,
            project_id=None,
        )):
            event = self._record_question_conversation_event(question)
            questions.append({
                **question.to_dict(),
                "metadata": {},
                "context": self._question_context(question, normalized_user),
                "conversation_sequence": event.sequence if event is not None else self.runtime.conversation_store.sequence_for_source_message_id(
                    f"question:{question.question_id}"
                ),
            })
        if "activity" in watched:
            ui_events, next_ui_sequence = [], ui_cursor
        else:
            ui_events, next_ui_sequence = self.ui_events_since(
                after_sequence=ui_cursor,
                user=normalized_user,
                limit=limit,
            )
            if ALPHONSE_DESKTOP_CATALOG_ID in self._desktop_capabilities[normalized_client]:
                ui_events = self._a2ui_task_progress_events(
                    events,
                    client_id=normalized_client,
                    user=normalized_user,
                    project_id=normalized_project,
                ) + ui_events
                ui_events = self._a2ui_scheduled_task_events(ui_events, project_id=normalized_project)
                if not self.experimental_owner_only:
                    ui_events.extend(self._sync_question_surfaces(
                        client_id=normalized_client,
                        user=normalized_user,
                        project_id=normalized_project,
                    ))
            else:
                ui_events = [item for item in ui_events if _event_name(item) != "scheduled_task_created"]
        # Counts only: legacy TUI notifications may have ambiguous authority
        # or an uncertain delivery. Never expose their content or retry them.
        legacy_notifications = self.runtime.outbox.legacy_tui_unresolved_summary(normalized_user)
        if capabilities.get("deferredWidgetContext") is True:
            widget_response = {"widget_context_deferred": True}
        else:
            widget_response = {"widget_context": self.desktop_widget_context(normalized_user, capabilities.get("widgetIds"))}
        status = {}
        if "activity" not in watched:
            work = self.active_work()
            if self.experimental_owner_only and work.get("user") != normalized_user:
                work = {}
            status = {"active_work": work, "activity": self.activity_status(), "queue": self._inbound_queue_status()}
        return {
            "daemon_id": self.daemon_id,
            "daemon_changed": daemon_changed,
            "events": events,
            "next_sequence": next_sequence,
            "deliveries": deliveries,
            "questions": questions,
            "ui_events": ui_events,
            "next_ui_sequence": next_ui_sequence,
            "legacy_notification_review": legacy_notifications,
            "server_capabilities": self._a2ui.server_capabilities(),
            "conversation_has_unseen_messages": "conversation" not in watched and self.runtime.conversation_store.user_has_unseen_messages(owner_user_id=normalized_user, local_date=day.isoformat(), start_utc=day_start.isoformat(), end_utc=day_end.isoformat()),
            "status": status,
            "mascot": self.desktop_appearance_context(normalized_user),
            **widget_response,
        }

    def acknowledge_desktop_delivery(self, *, client_id: str, outbox_message_id: str,
                                     attempt_count: int | None = None) -> bool:
        # A client that echoes the acquisition count must identify this exact
        # claim, including after the same client reacquires a delivery. Older
        # clients remain supported, but their acknowledgements lack this fence.
        if attempt_count is not None and (type(attempt_count) is not int or attempt_count < 1):
            return False
        delivery = self.runtime.outbox.get(outbox_message_id)
        if attempt_count is not None and (delivery is None or delivery.attempt_count != attempt_count):
            return False
        expected_owner = f"desktop:{str(client_id or 'desktop').strip() or 'desktop'}"
        late_owner = str(delivery.metadata.get("unconfirmed_lease_owner") or "") if delivery is not None else ""
        valid_lease = delivery is not None and (delivery.lease_owner == expected_owner or
                      (delivery.status == "unconfirmed" and late_owner == expected_owner))
        if delivery is None or delivery.integration_id != "desktop" or not valid_lease:
            return False
        acknowledged = self.runtime.outbox.acknowledge_desktop_claim(delivery, lease_owner=expected_owner)
        if acknowledged:
            self._on_outbox_delivered(delivery)
        if acknowledged and delivery.task_id and delivery.kind != "task_acknowledgement":
            key = (str(client_id or "desktop").strip() or "desktop", str(delivery.audience_user_id or "").strip())
            self._desktop_progress_closures.setdefault(key, set()).add(str(delivery.task_id))
        return acknowledged

    def desktop_conversation_history(self, *, user: str, project_id: str = "", local_date: str = "",
                                     limit: int = 100, include_verified_private_cards: bool = False) -> list[dict[str, Any]]:
        normalized_user = self._admin_user_id(user)
        # project_id remains accepted for old clients, but Desktop history is owner scoped.
        zone = ZoneInfo(self.runtime.user_store.timezone(normalized_user))
        day = _conversation_day(local_date, zone)
        start, end = _conversation_day_bounds(day, zone)
        legacy_project = str(project_id or "").strip()
        if (not self.experimental_owner_only and legacy_project
                and not self.runtime.conversation_store.legacy_import_completed(owner_user_id=normalized_user, project_id=legacy_project)):
            project = self.runtime.project_store.get_project(legacy_project, requester_user_id=normalized_user, requester_is_admin=self.runtime.user_store.is_admin(normalized_user))
            if project is not None:
                legacy = self.runtime.core.memory.latest_content(user_id=normalized_user, project_id=legacy_project)
                self.runtime.conversation_store.import_legacy_events(
                    owner_user_id=normalized_user,
                    project_id=legacy_project,
                    events=legacy_ledger_events(legacy, owner_user_id=normalized_user, project_id=legacy_project, limit=10_000),
                )
        for question in ([] if self.experimental_owner_only else self.runtime.question_store.list_for_conversation(
            normalized_user,
            project_id=None,
        )):
            self._record_question_conversation_event(question)
        timeline = self.runtime.conversation_store.list_between(owner_user_id=normalized_user, start_utc=start.isoformat(), end_utc=end.isoformat())
        private_cards = {}
        images = {}
        reply_languages = {}
        diagnostics = {}
        unconfirmed_history = {}
        if include_verified_private_cards and self.experimental_owner_only and user == normalized_user:
            from alphonse.agent_v2.owner_image_history import image_descriptors
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_private_history import history_reply_languages
            with self.runtime.queue._connect() as conn:
                conn.execute('BEGIN')
                images = image_descriptors(conn, normalized_user, [
                    event.event_id for event in timeline if event.role == 'user' and event.visibility == 'private'])
                reply_languages = history_reply_languages(conn, normalized_user, timeline)
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_private_history import private_cards_for_desktop_history
            private_cards = private_cards_for_desktop_history(
                self.runtime.queue, owner=normalized_user, events=timeline, timezone_name=zone.key)
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_diagnostic_history import for_desktop_history

            diagnostics = for_desktop_history(self.runtime.queue, owner=normalized_user, events=timeline,
                                              run_id=self.daemon_id)
            unconfirmed_history = self._unconfirmed_owner_mcp_actions(history_events=timeline)
        recoveries = {}
        redactions = {}
        if self.experimental_owner_only:
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_failure_recovery import stored_owner_failure_recoveries
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_private_history import redactions_for_desktop_history

            redactions = redactions_for_desktop_history(self.runtime.queue, owner=normalized_user, events=timeline)
            recoveries = stored_owner_failure_recoveries(self.runtime.queue, actor=normalized_user,
                start=start.isoformat(), end=end.isoformat(),
                include_partial=include_verified_private_cards and user == normalized_user,
                include_schedule_refusal=include_verified_private_cards and user == normalized_user,
                mcp_service=(getattr(self.runtime, 'mcp_management', None)
                             if include_verified_private_cards and user == normalized_user else None))
        messages: dict[str, dict[str, Any]] = {}
        for event in timeline:
            # Older stores may contain both an outbound question and its
            # backfilled question event. Only an explicit outbox relationship
            # identifies them as the same event; equal text is not enough.
            if not self.experimental_owner_only and event.source_message_id.startswith("outbound:"):
                delivery = self.runtime.outbox.get(event.source_message_id.removeprefix("outbound:"))
                question = self.runtime.question_store.get_question(delivery.question_id) if delivery and delivery.kind == "question" and delivery.question_id else None
                if question is not None and question.respondent_user_id == normalized_user:
                    canonical = self._record_question_conversation_event(question)
                    if canonical is None:
                        canonical = self.runtime.conversation_store.event_for_source_message_id(
                            owner_user_id=normalized_user, source_message_id=f"question:{question.question_id}"
                        )
                    if canonical is not None:
                        # A delayed delivery belongs to the question's day,
                        # not the later day on which it was sent.
                        occurred = datetime.fromisoformat(canonical.created_at)
                        if not start <= occurred < end:
                            continue
                        event = canonical
            message_id = _conversation_message_id(event.source_message_id, event.event_id)
            messages[message_id] = {
                "id": message_id,
                "role": event.role,
                "content": redactions.get(event.event_id, event.content),
                "source": event.source,
                "created_at": event.created_at,
                "project_id": event.project_id,
                "sequence": event.sequence,
            }
            if event.role == 'user' and event.source == 'desktop' and message_id in recoveries:
                messages[message_id].update(recoveries[message_id])
            if unconfirmed_history.get(message_id) == event.event_id:
                messages[message_id].pop('schedule_failure', None)
                messages[message_id].pop('schedule_reply_to', None)
                messages[message_id]['failure_code'] = 'action_unconfirmed'
            if event.event_id in private_cards:
                messages[message_id]['private_card'] = private_cards[event.event_id]
            if event.event_id not in redactions:
                if images.get(event.event_id):
                    messages[message_id]['image_event_id'] = event.event_id
                    messages[message_id]['images'] = images[event.event_id]
                if event.event_id in reply_languages:
                    messages[message_id]['reply_language'] = reply_languages[event.event_id]
            if event.event_id in diagnostics:
                messages[message_id]['integration_diagnostic'] = diagnostics[event.event_id]
            if self.experimental_owner_only and event.source_message_id.startswith('outbound:owner:'):
                from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_cancel import committed_cancel_for_recovery
                effect = committed_cancel_for_recovery(self.runtime.queue,
                    event.source_message_id.removeprefix('outbound:owner:'), normalized_user)
                if effect is not None:
                    messages[message_id]['committed_effect'] = effect
        return list(messages.values())

    def mark_desktop_project_seen(self, *, user: str, project_id: str = "", local_date: str = "", through_sequence: int | None = None) -> dict[str, Any]:
        normalized_user = self._admin_user_id(user)
        zone = ZoneInfo(self.runtime.user_store.timezone(normalized_user))
        day = _conversation_day(local_date, zone)
        start, end = _conversation_day_bounds(day, zone)
        sequence = self.runtime.conversation_store.mark_user_seen(owner_user_id=normalized_user, local_date=day.isoformat(), through_sequence=through_sequence, start_utc=start.isoformat(), end_utc=end.isoformat())
        return {"local_date": day.isoformat(), "seen_through_sequence": sequence}

    def list_projects(self, *, user: str) -> list[dict[str, str]]:
        normalized = self._admin_user_id(user)
        return [project.to_dict() for project in self.runtime.project_store.list_visible_projects(normalized, requester_is_admin=True)]

    def project_recent_files(self, *, user: str, project_id: str, limit: int = 4) -> list[dict[str, str]]:
        """Return the newest accessible direct children of an authorized project root."""
        actor = self._admin_user_id(user)
        project = self.runtime.project_store.get_project(
            project_id,
            requester_user_id=actor,
            requester_is_admin=True,
        )
        if project is None:
            raise ValueError("project_not_found")

        root = Path(project.root_path).expanduser()
        if not root.is_dir():
            return []
        entries: list[tuple[float, dict[str, str]]] = []
        try:
            children = root.iterdir()
            for child in children:
                if child.name.startswith(".") or not os.access(child, os.R_OK):
                    continue
                try:
                    stat = child.stat()
                    kind = "directory" if child.is_dir() else "file"
                except OSError:
                    continue
                entries.append((stat.st_mtime, {
                    "name": child.name,
                    "kind": kind,
                    "modified_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                }))
        except OSError:
            return []
        entries.sort(key=lambda item: item[0], reverse=True)
        bounded_limit = max(1, min(int(limit or 4), 4))
        return [entry for _, entry in entries[:bounded_limit]]

    def project_files(self, *, user: str, project_id: str) -> list[dict[str, str]]:
        actor = self._admin_user_id(user)
        project = self.runtime.project_store.get_project(project_id, requester_user_id=actor, requester_is_admin=True)
        if project is None:
            raise ValueError("project_not_found")
        root = Path(project.root_path).resolve()
        if not root.is_dir():
            return []
        rows: list[dict[str, str]] = []
        for current, directories, filenames in os.walk(root, followlinks=False):
            directories[:] = [name for name in directories if not name.startswith(".") and not (Path(current) / name).is_symlink()]
            for filename in filenames:
                child = Path(current) / filename
                if filename.startswith(".") or filename in {"project_config.json", "project_context.md"} or child.is_symlink():
                    continue
                relative = child.relative_to(root).as_posix()
                rows.append({"name": relative, "kind": "file"})
                if len(rows) >= 1000:
                    return sorted(rows, key=lambda item: item["name"].casefold())
        return sorted(rows, key=lambda item: item["name"].casefold())

    def remove_project_file(self, *, user: str, project_id: str, name: str) -> dict[str, Any]:
        actor = self._admin_user_id(user)
        project = self.runtime.project_store.get_project(project_id, requester_user_id=actor, requester_is_admin=True)
        if project is None:
            raise ValueError("project_not_found")
        file_name = str(name or "").strip()
        relative = Path(file_name)
        if not file_name or relative.is_absolute() or ".." in relative.parts or any(part.startswith(".") for part in relative.parts) or relative.name in {"project_config.json", "project_context.md"}:
            raise ValueError("project_file_removal_not_allowed")
        root = Path(project.root_path).resolve()
        target = root / relative
        if any((root / Path(*relative.parts[:index])).is_symlink() for index in range(1, len(relative.parts))):
            raise ValueError("project_file_not_found")
        if not target.resolve().is_relative_to(root) or target.is_symlink() or not target.is_file():
            raise ValueError("project_file_not_found")
        target.unlink()
        return {"removed": True, "name": file_name}

    def copy_desktop_project_files(self, *, user: str, project_id: str, source_paths: list[str]) -> list[dict[str, Any]]:
        """Copy user-selected Desktop files into an authorized project root at send time."""
        actor = self._admin_user_id(user)
        project = self.runtime.project_store.get_project(
            str(project_id or "").strip(), requester_user_id=actor, requester_is_admin=True,
        )
        if project is None:
            raise ValueError("project_required")
        root = Path(project.root_path).expanduser().resolve()
        if not root.is_dir():
            raise ValueError("project_directory_unavailable")
        paths = [str(item or "").strip() for item in source_paths]
        if not paths:
            return []

        max_bytes = 50 * 1024 * 1024
        sources: list[tuple[Path, os.stat_result]] = []
        for raw_path in paths:
            source = Path(raw_path).expanduser()
            if not raw_path or source.is_symlink() or not source.is_file() or not os.access(source, os.R_OK):
                raise ValueError("desktop_attachment_file_unavailable")
            try:
                stat = source.stat()
            except OSError as exc:
                raise ValueError("desktop_attachment_file_unavailable") from exc
            if stat.st_size > max_bytes:
                raise ValueError("desktop_attachment_too_large")
            sources.append((source, stat))

        created: list[Path] = []
        registered_assets: list[str] = []
        descriptors: list[dict[str, Any]] = []
        try:
            for source, stat in sources:
                destination = self._copy_desktop_file_to_project(source, root)
                created.append(destination)
                mime_type = mimetypes.guess_type(destination.name)[0] or "application/octet-stream"
                asset_id = ""
                if mime_type.startswith("image/"):
                    asset = self.runtime.asset_store.register_bytes(
                        owner_user_id=actor,
                        descriptor=AttachmentDescriptor(destination.name, mime_type, stat.st_size),
                        content=destination.read_bytes(),
                        source="desktop",
                    )
                    asset_id = asset.asset_id
                    registered_assets.append(asset_id)
                descriptors.append({
                    "asset_id": asset_id,
                    "filename": destination.name,
                    "mime_type": mime_type,
                    "size_bytes": stat.st_size,
                    "kind": "desktop_project_file",
                    "ingestion_status": "copied",
                    "project_path": str(destination),
                    "relative_path": destination.name,
                    "caption": "",
                })
        except Exception:
            for asset_id in registered_assets:
                self.runtime.asset_store.delete(asset_id, requester_user_id=actor)
            for destination in created:
                try:
                    destination.unlink()
                except OSError:
                    pass
            raise
        return descriptors

    @staticmethod
    def _copy_desktop_file_to_project(source: Path, root: Path) -> Path:
        safe_name = source.name[:180] or "attachment"
        stem, suffix = Path(safe_name).stem, Path(safe_name).suffix
        temporary = root / f".alphonse-upload-{uuid4().hex}.tmp"
        shutil.copy2(source, temporary)
        try:
            for index in range(10_000):
                candidate_name = safe_name if index == 0 else f"{stem} ({index}){suffix}"
                destination = root / candidate_name
                try:
                    os.link(temporary, destination)
                except FileExistsError:
                    continue
                return destination
            raise RuntimeError("desktop_attachment_name_conflict")
        finally:
            try:
                temporary.unlink()
            except OSError:
                pass

    def manageable_projects(self, *, user: str, status: str = "") -> list[dict[str, Any]]:
        actor = self._admin_user_id(user)
        status_value = str(status or "").strip() or None
        projects = self.runtime.project_store.list_manageable_projects(actor, requester_is_admin=True, status=status_value)  # type: ignore[arg-type]
        users = {item["user_id"]: item for item in self.list_users()}
        return [{**project.to_dict(), "owner": users.get(project.owner_user_id)} for project in projects]

    def create_project(self, *, user: str, name: str, description: str, root_path: str, visibility: str) -> dict[str, str]:
        owner = self._admin_user_id(user)
        from pathlib import Path
        slug = "-".join(part for part in "".join(char.lower() if char.isalnum() else " " for char in name).split()) or "project"
        parent = Path(root_path).expanduser() if str(root_path).strip() else self.runtime.user_store.managed_project_root(owner)
        project = self.runtime.project_store.create_project(
            name=name,
            description=description,
            root_path=str(parent / slug),
            visibility=visibility,  # type: ignore[arg-type]
            owner_user_id=owner,
        )
        self.runtime.memory_session_store.ensure_general(project_id=project.project_id, created_by_user_id=owner)
        return project.to_dict()

    def import_project(self, *, user: str, name: str, description: str, root_path: str, visibility: str) -> dict[str, Any]:
        owner = self._admin_user_id(user)
        root = Path(root_path).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise ValueError("project_import_directory_required")
        if self.runtime.project_store.find_project_by_root(str(root)) is not None:
            raise ValueError("project_root_already_registered")
        project = self.runtime.project_store.create_project(name=name, description=description, root_path=str(root), visibility=visibility, owner_user_id=owner)  # type: ignore[arg-type]
        self.runtime.memory_session_store.ensure_general(project_id=project.project_id, created_by_user_id=owner)
        return project.to_dict()

    def update_project(self, *, user: str, project_id: str, name: str, description: str, visibility: str, member_user_ids: list[str] | None = None) -> dict[str, Any]:
        actor = self._admin_user_id(user)
        members = member_user_ids
        for member in members or []:
            if self.runtime.user_store.get_user(str(member)) is None:
                raise KeyError("user_not_found")
        return self.runtime.project_store.update_project(project_id, name=name, description=description, visibility=visibility, requester_user_id=actor, requester_is_admin=True, member_user_ids=members).to_dict()  # type: ignore[arg-type]

    def set_project_status(self, *, user: str, project_id: str, status: str) -> dict[str, Any]:
        actor = self._admin_user_id(user)
        if status == "archived":
            self._ensure_project_has_no_live_schedules(project_id)
        return self.runtime.project_store.set_status(project_id, status, requester_user_id=actor, requester_is_admin=True).to_dict()  # type: ignore[arg-type]

    def project_config(self, *, user: str, project_id: str) -> dict[str, Any]:
        actor = self._admin_user_id(user)
        return self.runtime.project_store.read_project_config(project_id, requester_user_id=actor, requester_is_admin=True)

    def save_project_config(self, *, user: str, project_id: str, config: dict[str, Any]) -> dict[str, Any]:
        actor = self._admin_user_id(user)
        return self.runtime.project_store.write_project_config(project_id, config, requester_user_id=actor, requester_is_admin=True).to_dict()

    def archive_project(self, *, user: str, project_id: str) -> dict[str, Any]:
        actor = self._admin_user_id(user)
        self._ensure_project_has_no_live_schedules(project_id)
        project = self.runtime.project_store.archive_project(project_id, requester_user_id=actor, requester_is_admin=True)
        self.runtime.project_session_store.clear_project(project.project_id)
        if self.runtime.active_project_id == project.project_id: self.runtime.active_project_id = ""
        return project.to_dict()

    def restore_project(self, *, user: str, project_id: str) -> dict[str, Any]:
        actor = self._admin_user_id(user)
        return self.runtime.project_store.restore_project(project_id, requester_user_id=actor, requester_is_admin=True).to_dict()

    def delete_project(self, *, user: str, project_id: str, confirmation: str) -> dict[str, Any]:
        actor = self._admin_user_id(user)
        if str(confirmation or "") != str(project_id or ""):
            raise ValueError("delete_confirmation_must_match_project_id")
        self._ensure_project_has_no_live_schedules(project_id)
        project = self.runtime.project_store.delete_project(project_id, requester_user_id=actor, requester_is_admin=True)
        self.runtime.project_session_store.clear_project(project.project_id)
        if self.runtime.active_project_id == project.project_id: self.runtime.active_project_id = ""
        root = Path(project.root_path).resolve()
        managed = self.runtime.user_store.managed_project_root(project.owner_user_id).resolve()
        removed_files = False
        try:
            root.relative_to(managed)
            if root.exists():
                shutil.rmtree(root)
                removed_files = True
        except ValueError:
            pass
        return {"deleted": True, "project_id": project.project_id, "removed_managed_files": removed_files}

    def _ensure_project_has_no_live_schedules(self, project_id: str) -> None:
        tasks = self.runtime.schedule_store.list_tasks(project_id=str(project_id or ""), limit=1000)
        if any(task.status in {"active", "paused"} for task in tasks):
            raise ValueError("project_has_active_scheduled_tasks")

    def project_members(self, project_id: str) -> list[str]:
        self._admin_user_id()
        return self.runtime.project_store.list_members(project_id)

    def add_project_member(self, project_id: str, user_id: str) -> None:
        self._admin_user_id()
        if self.runtime.user_store.get_user(user_id) is None:
            raise KeyError("user_not_found")
        self.runtime.project_store.add_member(project_id, user_id)

    def remove_project_member(self, project_id: str, user_id: str) -> bool:
        self._admin_user_id()
        return self.runtime.project_store.remove_member(project_id, user_id)

    def select_project_session(
        self,
        *,
        user: str,
        integration_id: str,
        channel_target: str,
        thread_id: str,
        project_id: str,
    ) -> dict[str, str]:
        user = self._admin_user_id(user)
        key = ProjectSessionKey(user, integration_id, channel_target or user, thread_id)
        project = self.runtime.inbound_router.select_project(key, project_id)
        return self.runtime.project_session_store.set(key, project).to_dict()

    def active_project_session(self, *, user: str, integration_id: str, channel_target: str, thread_id: str) -> dict[str, str] | None:
        user = self._admin_user_id(user)
        key = ProjectSessionKey(user, integration_id, channel_target or user, thread_id)
        project = self.runtime.inbound_router.active_project(key)
        if project is None:
            return None
        session = self.runtime.project_session_store.get(key)
        return session.to_dict() if session is not None else None

    def list_memory_sessions(self, *, user: str, project_id: str, include_closed: bool = False) -> list[dict[str, object]]:
        actor = self._admin_user_id(user)
        project = self.runtime.project_store.get_project(project_id, requester_user_id=actor, requester_is_admin=self.runtime.user_store.is_admin(actor))
        if project is None: raise PermissionError("project_not_accessible")
        return [item.to_dict() for item in self.runtime.memory_session_store.list(project.project_id, include_closed=include_closed)]

    def active_memory_session(self, *, user: str, project_id: str, integration_id: str = "desktop", channel_target: str = "", thread_id: str = "") -> dict[str, object]:
        actor = self._admin_user_id(user)
        project = self.runtime.project_store.get_project(project_id, requester_user_id=actor, requester_is_admin=self.runtime.user_store.is_admin(actor))
        if project is None: raise PermissionError("project_not_accessible")
        key = MemorySessionBindingKey(actor, integration_id, channel_target or actor, thread_id, project.project_id)
        session = self.runtime.memory_session_store.get_binding(key)
        if session is None:
            session = self.runtime.memory_session_store.ensure_general(project_id=project.project_id, created_by_user_id=actor)
            self.runtime.memory_session_store.bind(key, session)
        return session.to_dict()

    def create_memory_session(self, *, user: str, project_id: str, name: str, integration_id: str = "desktop", channel_target: str = "", thread_id: str = "") -> dict[str, object]:
        actor = self._admin_user_id(user)
        project = self.runtime.project_store.get_project(project_id, requester_user_id=actor, requester_is_admin=self.runtime.user_store.is_admin(actor))
        if project is None: raise PermissionError("project_not_accessible")
        session = self.runtime.memory_session_store.create(project_id=project.project_id, name=name, created_by_user_id=actor)
        key = MemorySessionBindingKey(actor, integration_id, channel_target or actor, thread_id, project.project_id)
        self.runtime.memory_session_store.bind(key, session)
        return session.to_dict()

    def select_memory_session(self, *, user: str, project_id: str, session_id: str, integration_id: str = "desktop", channel_target: str = "", thread_id: str = "") -> dict[str, object]:
        actor = self._admin_user_id(user)
        project = self.runtime.project_store.get_project(project_id, requester_user_id=actor, requester_is_admin=self.runtime.user_store.is_admin(actor))
        if project is None: raise PermissionError("project_not_accessible")
        session = self.runtime.memory_session_store.resolve_open(project.project_id, session_id)
        self.runtime.memory_session_store.bind(MemorySessionBindingKey(actor, integration_id, channel_target or actor, thread_id, project.project_id), session)
        return session.to_dict()

    def close_memory_session(self, *, user: str, project_id: str, session_id: str, integration_id: str = "desktop", channel_target: str = "", thread_id: str = "") -> dict[str, object]:
        actor = self._admin_user_id(user)
        project = self.runtime.project_store.get_project(project_id, requester_user_id=actor, requester_is_admin=self.runtime.user_store.is_admin(actor))
        if project is None: raise PermissionError("project_not_accessible")
        session = self.runtime.memory_session_store.get(session_id)
        if session is None or session.project_id != project.project_id: raise LookupError("memory_session_not_found")
        pending = getattr(self.runtime.queue, "has_pending_memory_session", None)
        if (callable(pending) and pending(session.session_id)) or str(self.active_work().get("memory_session_id") or "") == session.session_id:
            raise RuntimeError("memory_session_has_active_or_queued_work")
        self.runtime.core.memory.close_session(user_id=actor, project_id=project.project_id, session_id=session.session_id)
        closed = self.runtime.memory_session_store.close(session.session_id)
        general = self.runtime.memory_session_store.ensure_general(project_id=project.project_id, created_by_user_id=actor)
        self.runtime.memory_session_store.bind(MemorySessionBindingKey(actor, integration_id, channel_target or actor, thread_id, project.project_id), general)
        return {"closed": closed.to_dict(), "active": general.to_dict()}

    def memory_migration_status(self, *, user: str, project_id: str) -> dict[str, str]:
        actor = self._admin_user_id(user)
        if self.runtime.project_store.get_project(project_id, requester_user_id=actor, requester_is_admin=self.runtime.user_store.is_admin(actor)) is None:
            raise PermissionError("project_not_accessible")
        return self.runtime.memory_session_store.migration_status(project_id)

    def ingest_message(self, **values: Any) -> dict[str, Any]:
        routed = self.runtime.inbound_router.ingest(**values)
        return {
            "message_id": routed.queued.message_id if routed.queued is not None else "",
            "handled_command": routed.handled_command,
            "project_id": routed.project_id,
            "routing_disposition": routed.disposition,
            "turns_ahead": routed.turns_ahead,
            "created_at": routed.queued.message.timestamp.isoformat() if routed.queued is not None else "",
            "conversation_sequence": self.runtime.conversation_store.sequence_for_source_message_id(
                f"inbound:{routed.queued.message_id}"
            ) if routed.queued is not None else 0,
        }

    def publish_event(self, **values: Any) -> dict[str, Any]:
        assert self.event_store is not None
        result = self.event_store.publish(
            worker_id=str(values.get("worker_id") or ""), event_id=str(values.get("event_id") or ""),
            event_type=str(values.get("event_type") or ""), event_version=str(values.get("event_version") or ""),
            occurred_at=str(values.get("occurred_at") or ""), payload=dict(values.get("payload") or {}),
        )
        self._dispatch_event_publication(result)
        return result

    def publish_managed_event(self, **values: Any) -> dict[str, Any]:
        """In-process adapter entrypoint; deliberately absent from generic IPC."""
        assert self.event_store is not None
        result = self.event_store.publish_managed(**values)
        self._dispatch_event_publication(result)
        return result

    def _dispatch_event_publication(self, result: dict[str, Any]) -> None:
        assert self.event_store is not None
        if not result.get("accepted") or result.get("duplicate"):
            return
        self.event_dispatcher.run_once()

    def _enqueue_event_execution(self, execution: dict[str, Any]) -> str:
        payload = _event_payload(execution)
        queued = self.runtime.channel.queue_message(
            prompt=str(execution["prompt"]), user=str(execution["owner_user_id"]), project_id=str(execution["project_id"]),
            memory_session_id=self.runtime.memory_session_store.ensure_system(
                project_id=str(execution["project_id"]), identity=str(execution["automation_id"]),
                created_by_user_id=str(execution["owner_user_id"])).session_id,
            metadata={"source": "event_automation", "automation_id": str(execution["automation_id"]),
                      "automation_execution_id": str(execution["execution_id"]), "event": payload,
                      "channel": _json_object(execution.get("origin_channel_json"))},
            message_id=f"event:{execution['execution_id']}",
        )
        return queued.message_id

    def register_event_worker(self, **values: Any) -> dict[str, Any]:
        assert self.event_store is not None
        if self.event_store.is_managed_worker(str(values.get("worker_id") or "")):
            raise PermissionError("managed_adapter_required")
        return self.event_store.register_worker(worker_id=str(values.get("worker_id") or ""), display_name=str(values.get("display_name") or ""), allowed_event_types=[str(item) for item in values.get("allowed_event_types", []) if str(item)], enabled=bool(values.get("enabled", True))).to_dict()

    def register_event_type(self, **values: Any) -> dict[str, Any]:
        assert self.event_store is not None
        if self.event_store.is_private_type(str(values.get("event_type") or "")):
            raise PermissionError("managed_adapter_required")
        return self.event_store.register_event_type(event_type=str(values.get("event_type") or ""), version=str(values.get("version") or ""), schema=dict(values.get("schema") or {}), max_history=int(values.get("max_history") or 500), enabled=bool(values.get("enabled", True))).to_dict()

    def create_event_automation(self, **values: Any) -> dict[str, Any]:
        assert self.event_store is not None
        owner = self._admin_user_id("local")
        project_id = str(values.get("project_id") or "").strip()
        project = self.runtime.project_store.get_project(project_id, requester_user_id=owner, requester_is_admin=self.runtime.user_store.is_admin(owner))
        if project is None:
            raise ValueError("automation_project_not_accessible")
        return self.event_store.create_event_automation(owner_user_id=owner, name=str(values.get("name") or ""), prompt=str(values.get("prompt") or ""), event_type=str(values.get("event_type") or ""), event_version=str(values.get("event_version") or ""), filters=dict(values.get("filters") or {}), project_id=project.project_id, origin_channel=dict(values.get("origin_channel") or {}), enabled=bool(values.get("enabled", True))).to_dict()

    def automation_catalog(self) -> dict[str, Any]:
        assert self.event_store is not None
        actor = self._admin_user_id("local")
        schedules = [
            {"automation_id": task.scheduled_task_id, "name": task.name, "trigger_kind": "schedule", "status": task.status, "trigger": dict(task.schedule)}
            for task in self.runtime.schedule_store.list_tasks(owner_user_id=actor, limit=1000)
        ]
        events = [item.to_dict() for item in self.event_store.visible_automations(actor_user_id=actor)]
        workers = [
            item.to_dict() for item in self.event_store.list_workers()
            if not self.event_store.is_managed_worker(item.worker_id)
            and not any(self.event_store.is_private_type(kind) for kind in item.allowed_event_types)
        ]
        event_types = [
            item.to_dict() for item in self.event_store.list_event_types()
            if not self.event_store.is_private_type(item.event_type)
        ]
        return {
            "workers": workers, "event_types": event_types,
            "automations": schedules + events,
            "events": self.event_store.list_events(limit=100, actor_user_id=actor),
        }

    def expand_automation_event(self, event_key: str) -> dict[str, Any] | None:
        assert self.event_store is not None
        actor = self._admin_user_id("local")
        return self.event_store.read_event(event_key, actor_user_id=actor)

    def read_project_context(self, *, user: str, project_id: str) -> dict[str, str]:
        user = self._admin_user_id(user)
        project = self.runtime.project_store.get_project(project_id, requester_user_id=user, requester_is_admin=True)
        if project is None:
            raise KeyError(f"project_not_found: {project_id}")
        return {"project_id": project.project_id, "content": self.runtime.project_store.read_project_context(project.project_id, requester_user_id=user)}

    def save_project_context(self, *, user: str, project_id: str, content: str) -> dict[str, str]:
        return self.runtime.project_store.write_project_context(project_id, content, requester_user_id=self._admin_user_id(user), requester_is_admin=True).to_dict()

    def _question_context(self, question: Any, actor: str) -> dict[str, Any]:
        # Only explicit question context crosses the respondent boundary. Never
        # expose arbitrary task metadata, paths, executable instructions or data.
        if question.respondent_user_id != actor:
            raise PermissionError("question_respondent_required")
        delivery = question.metadata.get("delivery") or {}
        context = delivery.get("question_context") or {}
        if not isinstance(context, dict):
            return {}
        artifacts = []
        resources = self.runtime.core.artifact_resources
        ids = context.get("artifact_ids")
        for artifact_id in (ids[:8] if isinstance(ids, list) else []):
            record = self.runtime.artifact_store.get(str(artifact_id))
            if record is None or not resources.can_use(record, actor):
                # Do not echo names or identifiers of inaccessible resources.
                artifacts.append({"status": "unavailable"})
                continue
            detail = resources.describe(record, actor)
            artifacts.append({"artifact_id": record.artifact_id, "name": record.name,
                              "description": record.description, "status": detail["status"]})
        return {"text": str(context.get("text") or "")[:4000], "artifacts": artifacts}

    def _question_actor(self, user: str) -> str:
        """Desktop is the local administrator channel; never rewrite a supplied actor."""
        actor = str(user or "").strip()
        admin = self.runtime.user_store.admin_user()
        if not actor or (admin is not None and actor != admin.user_id):
            raise PermissionError("question_respondent_required")
        if admin is None and not self.runtime.user_store.is_ephemeral:
            raise PermissionError("question_respondent_required")
        return actor

    def answer_question(self, *, user: str, question_id: str, text: str = "", payload: dict[str, Any] | None = None) -> dict[str, Any]:
        normalized_user = self._question_actor(user)
        question = self.runtime.question_store.get_question(question_id)
        if question is not None and question.respondent_user_id != normalized_user:
            raise PermissionError("question_respondent_required")
        private_browser = bool(question is not None and (question.metadata.get("delivery") or {}).get("private_browser_value") is True)
        private_ref = None
        private_validator = None
        if private_browser:
            service = getattr(self.runtime.core, "browser_workflow_service", None)
            checkpoint = self.runtime.question_store.load_task_checkpoint(question.task_id)
            value = text if text else payload.get("text") if isinstance(payload, dict) and set(payload) == {"text"} else None
            if service is None or checkpoint is None or not isinstance(value, str) or not value:
                raise ValueError("browser_private_input_unavailable")
            private_ref = service.store_pending_answer(checkpoint, actor_id=normalized_user, question_id=question_id, value=value)
            private_validator = service.validate_pending_answer
            text = ""
            payload = {"text": private_ref}
        if question is not None:
            self._record_question_conversation_event(question)
        if question is not None and question.kind == "datetime" and isinstance(payload, dict):
            raw = str(payload.get("datetime") or "").strip()
            try:
                parsed = datetime.fromisoformat(raw)
                if parsed.tzinfo is None:
                    payload = {**payload, "datetime": _local_datetime_to_utc(parsed, timezone_name=self.runtime.user_store.timezone(normalized_user))}
            except (ValueError, TypeError):
                pass
        result = self.runtime.question_store.route_answer(
            respondent_user_id=normalized_user,
            question_id=question_id,
            text=text or None,
            payload=payload,
            private_browser_ref=private_ref,
            private_ref_validator=private_validator,
        )
        if result.handled and result.question is not None:
            child_id = str(result.question.metadata.get("child_task_id") or "").strip()
            if child_id:
                child = self.runtime.question_store.load_task_checkpoint(child_id)
                if child is not None:
                    self.runtime.core.memory.event(child, "Conversation", f"- {normalized_user}: {text or _question_answer_text(payload)}")
                    child.status = "completed"
                    child.outcome = {"status": "success", "answered_question_id": result.question.question_id}
                    self.runtime.core.memory.finish_task(child)
                    self.runtime.question_store.mark_task_checkpoint_terminal(child_id, status="done")
        if result.handled and result.resumed_task is not None:
            self.runtime.ui_events.append(
                CoreUiEvent(
                    event_type="question_interrupt_resolved",
                    payload={"question": result.question.to_dict() if result.question else None,
                             "answer": {"private_input_provided": True} if private_browser else result.answer},
                )
            )
            queued = self.runtime.channel.queue_message(
                prompt="Private input provided." if private_browser else text or _question_answer_text(payload),
                user=normalized_user,
                project_id=result.resumed_task.project_id,
                memory_session_id=result.resumed_task.memory_session_id,
                correlation_id=result.resumed_task.correlation_id,
                metadata={
                    "task_state": result.resumed_task.to_dict(),
                    "answered_question_id": result.question.question_id if result.question else "",
                    "routing_disposition": "correlated_response",
                },
                integration_id="desktop",
                provider_key="desktop",
                channel_target=normalized_user,
            )
            payload_result = result.to_dict()
            if private_browser:
                payload_result["answer"] = {"private_input_provided": True}
                payload_result.pop("resumed_task", None)
            payload_result["message_id"] = queued.message_id
            return payload_result
        return result.to_dict()

    def _record_question_conversation_event(self, question: Any) -> Any:
        """Make an interrupt question a durable assistant turn exactly once."""
        return self.runtime.conversation_store.record(
            owner_user_id=str(question.respondent_user_id or "").strip(),
            project_id=str(question.project_id or "").strip(),
            role="assistant",
            content=str(question.message or "").strip(),
            source="desktop",
            source_message_id=f"question:{str(question.question_id or '').strip()}",
            created_at=str(question.created_at or ""),
        )

    def cancel_question(self, question_id: str, *, user: str) -> bool:
        actor = self._question_actor(user)
        self.runtime.question_store.expire_questions()
        question = self.runtime.question_store.get_question(question_id)
        if question is not None and question.respondent_user_id != actor:
            raise PermissionError("question_respondent_required")
        cancelled = self.runtime.question_store.cancel_question(question_id)
        if cancelled:
            self.runtime.ui_events.append(
                CoreUiEvent(
                    event_type="question_interrupt_cancelled",
                    payload={"question": question.to_dict() if question else None, "cancelled": True},
                )
            )
        return cancelled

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
        """Perform a validated action from a server-owned A2UI surface."""
        client = str(client_id or "desktop").strip() or "desktop"
        respondent = self._question_actor(user)
        self.runtime.question_store.expire_questions()
        if ALPHONSE_DESKTOP_CATALOG_ID not in self._desktop_capabilities.get(client, set()):
            raise ValueError("a2ui_catalog_not_negotiated")
        values = dict(context or {})
        action = str(action_name or "").strip()
        source = str(source_component_id or "").strip()
        scheduled_task_id = _scheduled_task_id_from_surface(surface_id)
        if action == "view_scheduled_task":
            if source != "view" or not scheduled_task_id or scheduled_task_id != str(values.get("scheduled_task_id") or ""):
                raise ValueError("a2ui_surface_or_context_invalid")
            task = self._scheduled_task_for_actor(actor_user_id=respondent, scheduled_task_id=scheduled_task_id)
            return {
                "action": "view_scheduled_task",
                "scheduled_task_id": scheduled_task_id,
                "project_id": task.project_id,
            }
        question_id = question_id_from_surface(surface_id)
        if not question_id or question_id != str(values.get("question_id") or ""):
            raise ValueError("a2ui_surface_or_context_invalid")
        question = self.runtime.question_store.get_question(question_id)
        if question is None or question.status != "pending" or question.respondent_user_id != respondent:
            raise ValueError("a2ui_question_not_available")
        if action == "cancel_question" and source == "cancel":
            return {"cancelled": self.cancel_question(question_id, user=respondent)}
        if action != "answer_question":
            raise ValueError("a2ui_action_not_allowed")
        payload: dict[str, Any]
        text = ""
        if question.kind == "yes_no":
            model = dict(data_model or {})
            answer = model.get("answer") if isinstance(model.get("answer"), dict) else {}
            if source != "submit" or not isinstance(answer.get("answer"), bool):
                raise ValueError("a2ui_answer_invalid")
            payload, text = {"answer": answer["answer"]}, "yes" if answer["answer"] else "no"
        elif question.kind in {"single_choice", "multi_choice"}:
            model = dict(data_model or {})
            answer = model.get("answer") if isinstance(model.get("answer"), dict) else {}
            selected = answer.get("choice_ids") if isinstance(answer.get("choice_ids"), list) else []
            selected_ids = [str(item) for item in selected]
            valid = {choice.id: choice.label for choice in question.choices}
            if source != "submit" or not selected_ids or len(selected_ids) != len(set(selected_ids)) or any(choice_id not in valid for choice_id in selected_ids):
                raise ValueError("a2ui_choice_invalid")
            if question.kind == "single_choice" and len(selected_ids) != 1:
                raise ValueError("a2ui_choice_invalid")
            payload = {"choice_id": selected_ids[0]} if question.kind == "single_choice" else {"choice_ids": selected_ids}
            text = ", ".join(valid[choice_id] for choice_id in selected_ids)
        elif question.kind == "datetime":
            model = dict(data_model or {})
            answer = model.get("answer") if isinstance(model.get("answer"), dict) else {}
            raw = str(answer.get("datetime") or "").strip()
            try:
                local = datetime.fromisoformat(raw)
                if local.tzinfo is not None:
                    raise ValueError
                converted = _local_datetime_to_utc(local, timezone_name=self.runtime.user_store.timezone(str(question.respondent_user_id or "")))
            except (ValueError, TypeError):
                raise ValueError("a2ui_datetime_invalid") from None
            if source != "submit":
                raise ValueError("a2ui_datetime_invalid")
            payload, text = {"datetime": converted}, converted
        else:
            model = dict(data_model or {})
            answer = model.get("answer") if isinstance(model.get("answer"), dict) else {}
            text = str(answer.get("text") or "").strip()
            payload = {"text": text}
            if source != "submit" or not text:
                raise ValueError("a2ui_text_invalid")
        return self.answer_question(user=respondent, question_id=question_id, text=text, payload=payload)

    def _a2ui_scheduled_task_events(self, events: list[dict[str, Any]], *, project_id: str) -> list[dict[str, Any]]:
        rendered: list[dict[str, Any]] = []
        for item in events:
            event = item.get("event") if isinstance(item.get("event"), dict) else {}
            if event.get("type") != "CUSTOM" or event.get("name") != "scheduled_task_created":
                rendered.append(item)
                continue
            payload = event.get("value") if isinstance(event.get("value"), dict) else {}
            task = payload.get("scheduled_task") if isinstance(payload.get("scheduled_task"), dict) else {}
            if project_id and str(task.get("project_id") or "").strip() != project_id:
                continue
            try:
                rendered.extend({"event": _a2ui_custom(envelope)} for envelope in self._a2ui.scheduled_task_created(task, project_name=str(payload.get("project_name") or "")))
            except ValueError:
                continue
        return rendered

    def optional_accounts(self, session):
        """Trusted setup/adapter API; session must come from authenticated context.

        Legacy payload `user` is not an authenticated actor. Management uses
        a verified local OS peer or trusted conversation context. Never serialize
        this service or its token API.
        """
        from alphonse.agent_v2.accounts import AccountService, AccountSession
        from alphonse.agent_v2.integrations.oauth import ClientConfig, OAuthService
        if not isinstance(session, AccountSession):
            raise PermissionError("account_trusted_session_required")
        accounts = AccountService(self.runtime.integration_store, self.runtime.user_store)
        accounts._active(session.actor_user_id)
        with self._lifecycle_lock:
            if self._optional_account_service is None:
                clients = []
                for provider in ("google", "microsoft"):
                    prefix = "ALPHONSE_" + provider.upper() + "_OAUTH_"
                    if provider == 'google':
                        from alphonse.agent_v2.integrations.google_client_config import resolve_google_config
                        google = resolve_google_config(self.runtime.user_store, os.environ)
                        if google is not None:
                            clients.append(google)
                    else:
                        client_id, redirect = os.environ.get(prefix + "CLIENT_ID", ""), os.environ.get(prefix + "REDIRECT_URI", "")
                        if client_id or redirect:
                            clients.append(ClientConfig(provider, client_id, redirect))
                def owner_session_guard(candidate):
                    if getattr(self, 'experimental_owner_only', False) is not True:
                        return True
                    owner = self.runtime.user_store.admin_user()
                    return bool(owner is not None and owner.is_active is True and owner.role in ('admin', 'owner')
                                and self.runtime.user_store.is_admin(owner.user_id)
                                and candidate.actor_user_id == owner.user_id)
                def owner_transaction_guard(db, candidate):
                    if getattr(self, 'experimental_owner_only', False) is not True:
                        return True
                    try:
                        if not os.path.samefile(self.runtime.user_store.db_path, self.runtime.integration_store.db_path):
                            return False
                        row = db.execute('''SELECT 1 FROM v2_user_settings s JOIN v2_users u ON u.user_id=s.value
                            WHERE s.key='admin_user_id' AND s.value=? AND u.role IN ('admin','owner') AND u.is_active=1''',
                                         (candidate.actor_user_id,)).fetchone()
                        return row is not None
                    except (OSError, AttributeError, TypeError, ValueError):
                        return False
                self._optional_account_service = OAuthService(accounts, clients, session_guard=owner_session_guard,
                                                               transaction_guard=owner_transaction_guard)
            return self._optional_account_service

    def list_integrations(self) -> list[dict[str, Any]]:
        records = {record.provider_key: record for record in self.runtime.integration_store.list()}
        return [
            {
                "provider_key": descriptor.provider_key,
                "display_name": descriptor.display_name,
                "integration": records[descriptor.provider_key].to_dict() if descriptor.provider_key in records else None,
            }
            for descriptor in self.runtime.integration_registry.list()
        ]

    def save_telegram_integration(self, *, user: str, values: dict[str, Any]) -> dict[str, Any]:
        if self.experimental_owner_only:
            raise RuntimeError('owner_only_integrations_unavailable')
        existing = self.runtime.integration_store.get(str(values.get("integration_id") or "")) or self.runtime.integration_store.get_by_provider("telegram")
        secrets = dict(existing.secrets) if existing is not None else {}
        token = str(values.get("bot_token") or "").strip()
        if bool(values.get("remove_token")):
            secrets.pop("bot_token", None)
        elif token:
            secrets["bot_token"] = token
        enabled = bool(values.get("enabled"))
        if enabled and not str(secrets.get("bot_token") or "").strip():
            raise ValueError("telegram_bot_token_required")
        provider_user_id = str(values.get("telegram_user_id") or "").strip()
        if provider_user_id:
            self.runtime.user_store.bind_address(
                user_id=self._admin_user_id(user),
                integration_id=str(values.get("integration_id") or "telegram-home"),
                provider_key="telegram",
                provider_user_id=provider_user_id,
            )
        record = self.runtime.integration_store.upsert(
            integration_id=str(values.get("integration_id") or "telegram-home").strip() or "telegram-home",
            provider_key="telegram",
            display_name=str(values.get("display_name") or "Telegram").strip() or "Telegram",
            enabled=enabled,
            config={
                "poll_interval_sec": _positive_float(values.get("poll_interval_sec")),
                "allowed_chat_ids": _comma_values(values.get("allowed_chat_ids")),
                "owner_user_id": self._admin_user_id(user),
                "telegram_user_id": provider_user_id,
                "presence_enabled": bool(values.get("presence_enabled", True)),
            },
            secrets=secrets,
        )
        refresh_runtime_identity_resolver(self.runtime)
        self.restart_integrations()
        return record.to_dict()

    def save_discord_integration(self, *, user: str, values: dict[str, Any]) -> dict[str, Any]:
        if self.experimental_owner_only:
            raise RuntimeError('owner_only_integrations_unavailable')
        existing = self.runtime.integration_store.get(str(values.get("integration_id") or "")) or self.runtime.integration_store.get_by_provider("discord")
        secrets = dict(existing.secrets) if existing is not None else {}
        token = str(values.get("bot_token") or "").strip()
        if bool(values.get("remove_token")):
            secrets.pop("bot_token", None)
        elif token:
            secrets["bot_token"] = token
        enabled = bool(values.get("enabled"))
        if enabled and not str(secrets.get("bot_token") or "").strip():
            raise ValueError("discord_bot_token_required")
        integration_id = str(values.get("integration_id") or "discord-home").strip() or "discord-home"
        provider_user_id = str(values.get("discord_user_id") or "").strip()
        if provider_user_id:
            self.runtime.user_store.bind_address(
                user_id=self._admin_user_id(user), integration_id=integration_id,
                provider_key="discord", provider_user_id=provider_user_id,
            )
        record = self.runtime.integration_store.upsert(
            integration_id=integration_id,
            provider_key="discord",
            display_name=str(values.get("display_name") or "Discord").strip() or "Discord",
            enabled=enabled,
            config={
                "allowed_guild_ids": _comma_values(values.get("allowed_guild_ids")),
                "allowed_channel_ids": _comma_values(values.get("allowed_channel_ids")),
                "owner_user_id": self._admin_user_id(user),
                "discord_user_id": provider_user_id,
                "presence_enabled": bool(values.get("presence_enabled", True)),
            },
            secrets=secrets,
        )
        refresh_runtime_identity_resolver(self.runtime)
        self.restart_integrations()
        return record.to_dict()

    def _collect_activity_events(self) -> None:
        events = list(self.runtime.activity_events)
        del self.runtime.activity_events[:len(events)]
        for event in events:
            self._activity_event_sequence += 1
            self._activity_event_journal.append(
                {
                    "sequence": self._activity_event_sequence,
                    "phase": event.phase.value,
                    "label": event.label,
                    "message": event.message,
                    "speaker": event.speaker,
                    "task_id": event.task_id,
                    "message_id": event.message_id,
                    "user": event.user,
                    "integration_id": event.integration_id,
                    "channel_target": event.channel_target,
                    "progress": dict(event.progress),
                    "occurred_at": event.occurred_at,
                }
            )
        if len(self._activity_event_journal) > 2000:
            self._activity_event_journal = self._activity_event_journal[-2000:]

    def _a2ui_task_progress_events(
        self,
        events: list[dict[str, Any]],
        *,
        client_id: str,
        user: str,
        project_id: str,
        request_positions: dict[str, tuple[str, int]] | None = None,
    ) -> list[dict[str, Any]]:
        """Emit task-progress cards only for the local admin's Desktop work."""
        admin = self.runtime.user_store.admin_user()
        if admin is None or user != admin.user_id:
            return []
        key = (client_id, user)
        known = self._desktop_progress_surfaces.setdefault(key, set())
        closing = self._desktop_progress_closures.pop(key, set())
        rendered = []
        for event in events:
            if event.get("user") != admin.user_id or event.get("integration_id") != "desktop":
                continue
            task_id = str(event.get("task_id") or "").strip()
            progress = event.get("progress") if isinstance(event.get("progress"), dict) else {}
            if not task_id or not progress or (project_id and str(progress.get("project_id") or "").strip() != project_id):
                continue
            if request_positions is None:
                request = self.runtime.conversation_store.event_for_source_message_id(
                    owner_user_id=user, source_message_id=f"inbound:{task_id}"
                )
                created_at, sequence = (request.created_at, request.sequence) if request else ("", 0)
            else:
                created_at, sequence = request_positions.get(task_id, ("", 0))
            progress = {**progress, "updated_at": str(event.get("occurred_at") or ""),
                        "request_created_at": created_at, "request_sequence": sequence}
            rendered.extend({"event": _a2ui_custom(envelope)} for envelope in self._a2ui.task_progress(task_id, progress))
            known.add(task_id)
            if str(progress.get("status") or "") in {"completed", "done", "failed", "cancelled", "abandoned"}:
                closing.add(task_id)
            else:
                closing.discard(task_id)
        # Closure follows the final update, even when both share a poll.
        rendered.extend({"event": _a2ui_custom(self._a2ui.task_progress_closed(task_id))} for task_id in sorted(closing))
        known.difference_update(closing)
        return rendered

    def _inbound_queue_status(self) -> dict[str, int]:
        if self.experimental_owner_only:
            # Owner-only processing does not reclaim arbitrary legacy or
            # unresolved rows. Report the worker's active task and the pending
            # ingress it can actually claim, not every retained processing row.
            with self.runtime.queue._connect() as conn:
                tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                eligible = []
                if 'v2_trusted_owner_ingress' in tables:
                    eligible.append('EXISTS (SELECT 1 FROM v2_trusted_owner_ingress o WHERE o.message_id=q.message_id)')
                if 'v2_owner_schedule_occurrences' in tables:
                    eligible.append("EXISTS (SELECT 1 FROM v2_owner_schedule_occurrences x WHERE x.message_id=q.message_id AND x.state='queued')")
                if self._owner_telegram_listener is not None and 'v2_owner_telegram_ingress' in tables:
                    eligible.append('EXISTS (SELECT 1 FROM v2_owner_telegram_ingress t WHERE t.message_id=q.message_id)')
                ready = conn.execute("SELECT count(*) FROM v2_inbound_messages q WHERE q.status='pending' AND ("
                                     + ' OR '.join(eligible) + ')').fetchone()[0] if eligible else 0
            processing = sum(coordinator.active() is not None for coordinator in (
                self.kill_switch, self._owner_readback_cancel, self._owner_separate_cancel))
            return {'ready': int(ready), 'processing': processing, 'retry_wait': 0}
        counts = getattr(self.runtime.queue, "status_counts", lambda: {})()
        values = dict(counts) if isinstance(counts, dict) else {}
        ready = int(self.runtime.queue.size() or 0)
        processing = int(values.get("processing", 0) or 0)
        return {"ready": ready, "processing": processing, "retry_wait": int(values.get("retry_wait", 0) or 0)}

    def ui_events_since(self, *, after_sequence: int = 0, user: str, limit: int = 100) -> tuple[list[dict[str, Any]], int]:
        """Return ordered AG-UI events without changing activity polling."""
        with self._ui_event_lock:
            self._collect_ui_events()
            cursor = max(0, int(after_sequence or 0))
            if cursor > self._ui_event_sequence:
                cursor = 0
            matched = [
                event
                for event in self._ui_event_journal
                if int(event["sequence"]) > cursor and (not event["user"] or event["user"] == user)
            ][: max(1, min(int(limit or 100), 500))]
            return matched, int(matched[-1]["sequence"]) if matched else cursor

    def _collect_ui_events(self) -> None:
        events = list(self.runtime.ui_events)
        del self.runtime.ui_events[:len(events)]
        for core_event in events:
            event_type = str(core_event.event_type or "")
            actor = _ui_event_user(core_event)
            payload = core_event.payload or {}
            public_status = (event_type == "state_snapshot" and set(payload) == {"status"} and isinstance(payload["status"], str)
                             and payload["status"] in {"working", "idle", "paused", "stopped"})
            # Any event that contains a task can carry private state, including
            # event types added by schedulers or future producers.
            if ("task" in payload or "task_state" in payload) and not actor:
                continue
            # These events may contain full task, tool or answer data. Other
            # unscoped global status events remain supported, but private
            # payloads without an identifiable actor are never broadcast.
            if (event_type in {"run_started", "run_finished", "state_snapshot", "tool_call_started",
                               "tool_call_result", "program_execution_started", "program_execution_finished",
                               "tactical_tools_revealed", "question_answer_rejected"}
                    or event_type.startswith("question_interrupt_")) and not actor and not public_status:
                continue
            for event in self._ag_ui.map_event(core_event):
                self._ui_event_sequence += 1
                self._ui_event_journal.append(
                    {
                        "sequence": self._ui_event_sequence,
                        "user": actor,
                        "event": event,
                    }
                )
        if len(self._ui_event_journal) > 2000:
            self._ui_event_journal = self._ui_event_journal[-2000:]

    def _sync_question_surfaces(self, *, client_id: str, user: str, project_id: str) -> list[dict[str, Any]]:
        """Reconcile trusted question surfaces per Desktop client.

        This is deliberately state based: a reconnect (and question expiry) is
        recoverable even if a prior poll response was lost.
        """
        key = (client_id, user, project_id)
        known = self._desktop_surfaces.setdefault(key, set())
        pending = self.runtime.question_store.list_pending_for_respondent(user, project_id=project_id or None)
        expected = {surface_id_for_question(question.question_id): question for question in pending}
        events: list[dict[str, Any]] = []
        for surface_id in sorted(known - set(expected)):
            events.append({"event": _a2ui_custom(self._a2ui.question_closed(question_id_from_surface(surface_id)))})
        for surface_id, question in expected.items():
            if surface_id not in known:
                events.extend({"event": _a2ui_custom(message)} for message in self._a2ui.question_opened(question, timezone=self.runtime.user_store.timezone(user)))
        self._desktop_surfaces[key] = set(expected)
        return events

    def active_work(self) -> dict[str, str]:
        with self._active_work_lock:
            return dict(self._active_work)

    def activity_status(self) -> dict[str, str]:
        with self._active_work_lock:
            return dict(self._activity_status)

    def run_once(self) -> Any:
        if not self._run_once_lock.acquire(blocking=False):
            from alphonse.agent_v2.core.core import LoopStepResult
            from alphonse.agent_v2.core.state.runtime import State
            state = State.snapshot()
            return LoopStepResult(status=LoopStepStatus.BUSY, state_before=state, state_after=state)
        try:
            return self._run_once_exclusive()
        finally:
            self._run_once_lock.release()

    def _run_once_exclusive(self) -> Any:
        # The experimental queue can issue fenced claims, but this daemon does
        # not yet carry their receipts through publication and acknowledgement.
        # Refuse the entire turn before retention, reconciliation, presence,
        # queue inspection, or any other work can mutate household state.
        if getattr(self.runtime.queue, "experimental_claim_fencing", False) is True:
            from alphonse.agent_v2.core.core import LoopStepResult
            from alphonse.agent_v2.core.state.runtime import State
            state = State.snapshot()
            return LoopStepResult(
                status=LoopStepStatus.BUSY,
                state_before=state,
                state_after=state,
                error="claim_fencing_runtime_unavailable",
            )
        self._run_retention_if_due()
        self._reconcile_unconfirmed_scheduled_deliveries()
        queued = self.runtime.queue.peek()
        self._set_active_work(queued)
        if queued is not None:
            self._set_activity_status("working")
        event_metadata = getattr(getattr(queued, "message", None), "metadata", {}) or {}
        event_execution_id = str(event_metadata.get("automation_execution_id") or "")
        if event_execution_id:
            self.event_store.execution_lifecycle(event_execution_id, "processing")
        with self.runtime.presence_projector.processing(queued):
            step = self.runtime.core.step()
            if step.status == LoopStepStatus.SUPERSEDED:
                # The processing context otherwise emits a failure on exit.
                # No snapshot, queue disposition, event or notification may be
                # published from this superseded run.
                self.runtime.presence_projector.discard()
                return step
            if step.status in {
                LoopStepStatus.PROCESSED,
                LoopStepStatus.YIELDED,
                LoopStepStatus.PARKED,
                LoopStepStatus.WAITING,
                LoopStepStatus.CANCELLED,
                LoopStepStatus.FAILED,
            }:
                self.runtime.presence_projector.finish(
                    failed=step.status == LoopStepStatus.FAILED,
                    waiting=step.status in {LoopStepStatus.PARKED, LoopStepStatus.WAITING},
                )
        # An unadvertised fenced receipt may only be discovered when core
        # dequeues it.  The daemon has no claim-aware disposition or
        # publication path, so do not reconcile events, inspect a possibly
        # unrelated snapshot, acknowledge, retry, or publish after refusal.
        # Prework above may already have occurred; this is not claim fencing.
        if step.status == LoopStepStatus.BUSY and step.error == "claim_fencing_runtime_unavailable":
            return step
        snapshot = self.runtime.visible_state.snapshot()
        queued_metadata = self._scheduled_metadata_for_step(queued, snapshot)
        occurrence_key = str(queued_metadata.get("occurrence_key") or "").strip()
        if occurrence_key and step.queued_message_id:
            self.runtime.schedule_store.mark_occurrence_processing(occurrence_key)
        handoff_release_failed = False
        if step.status == LoopStepStatus.YIELDED and step.queued_message_id:
            release = getattr(self.runtime.queue, "release_scheduled_handoff", None)
            cancel = getattr(self.runtime.queue, "cancel_scheduled_handoff", None)
            from alphonse.agent_v2.core.intelligence.task_state import TaskState
            raw_task = snapshot.metadata.get("task_state") if isinstance(snapshot.metadata, dict) else None
            saved_task = TaskState.from_dict(raw_task) if isinstance(raw_task, dict) else None
            waiting = saved_task.metadata.get("v3_scheduled_delivery_wait") if saved_task is not None else None
            if occurrence_key and isinstance(waiting, dict):
                self.runtime.schedule_store.mark_occurrence_response_pending(
                    occurrence_key, response_outbox_id=str(waiting.get("outbox_message_id") or ""),
                )
            cancelled, finished = self.kill_switch.finish_handoff(
                step.queued_message_id,
                release=lambda: callable(release) and release(step.queued_message_id, lease_owner=self.daemon_id),
                cancel=lambda: saved_task is not None and callable(cancel) and cancel(
                    saved_task, self.runtime.question_store, lease_owner=self.daemon_id,
                ),
            )
            if not finished:
                handoff_release_failed = True
                logger.error("scheduled handoff lease release failed message_id=%s", step.queued_message_id)
            elif cancelled:
                step = replace(step, status=LoopStepStatus.CANCELLED)
                if occurrence_key:
                    self.runtime.schedule_store.mark_occurrence_cancelled(occurrence_key)
                self._publish_task_progress(snapshot, status="cancelled")
        elif step.status in {LoopStepStatus.PROCESSED, LoopStepStatus.PARKED, LoopStepStatus.WAITING}:
            if step.status == LoopStepStatus.PROCESSED:
                self._clear_selected_model_access_warning()
            outbox_path = str(getattr(self.runtime.outbox, "db_path", ":memory:"))
            conversation_path = str(getattr(self.runtime.conversation_store, "db_path", ":memory:"))
            schedule_path = str(getattr(self.runtime.schedule_store, "db_path", ":memory:"))
            if outbox_path != ":memory:" and outbox_path == conversation_path == schedule_path:
                with transaction(outbox_path, immediate=True) as connection:
                    projected = self._project_snapshot_delivery(snapshot, connection=connection)
                    self._mark_projected_occurrence(projected, connection=connection)
            else:
                projected = self._project_snapshot_delivery(snapshot)
                self._mark_projected_occurrence(projected)
            self._emit_scheduled_task_card(snapshot)
            if step.queued_message_id:
                acknowledge = getattr(self.runtime.queue, "ack", None)
                if callable(acknowledge):
                    if event_execution_id and step.status in {LoopStepStatus.PARKED, LoopStepStatus.WAITING}:
                        acknowledged = acknowledge(step.queued_message_id, lease_owner=self.daemon_id, outcome="processing")
                    else:
                        acknowledged = acknowledge(step.queued_message_id, lease_owner=self.daemon_id)
                    if acknowledged is not True:
                        # The legacy queue may have lost ownership before the
                        # disposition. Projection already happened and cannot
                        # be undone; do not additionally claim terminal success,
                        # complete the checkpoint, or reconcile this event.
                        # A durable claim-bound publication protocol is still
                        # required to prevent the earlier stale projection.
                        logger.warning("Inbound acknowledgement was rejected; reconciliation is required")
                        return self._rejected_queue_disposition(step)
            if step.status == LoopStepStatus.PROCESSED:
                self._mark_snapshot_checkpoint_terminal(snapshot, status="done")
                if occurrence_key:
                    self._reconcile_completed_scheduled_delivery(occurrence_key)
                self._publish_task_progress(snapshot, status="completed")
        elif step.status == LoopStepStatus.CANCELLED and step.queued_message_id:
            acknowledge = getattr(self.runtime.queue, "ack", None)
            if callable(acknowledge):
                if event_execution_id:
                    acknowledged = acknowledge(step.queued_message_id, lease_owner=self.daemon_id, outcome="cancelled")
                else:
                    acknowledged = acknowledge(step.queued_message_id, lease_owner=self.daemon_id)
                if acknowledged is not True:
                    logger.warning("Inbound cancellation acknowledgement was rejected; reconciliation is required")
                    return self._rejected_queue_disposition(step)
            self._mark_snapshot_checkpoint_terminal(snapshot, status="cancelled")
            if occurrence_key:
                self.runtime.schedule_store.mark_occurrence_cancelled(occurrence_key)
            self._publish_task_progress(snapshot, status="cancelled")
        elif step.status == LoopStepStatus.FAILED and step.queued_message_id:
            error = str(getattr(step, "error", "") or "capd_processing_failed")
            metadata = queued_metadata
            scheduled_occurrence = occurrence_key
            non_retryable = _scheduled_failure_is_non_retryable(error)
            if _model_access_rejection(error):
                self._record_selected_model_access_warning(error)
            retry = getattr(self.runtime.queue, "retry", None)
            if callable(retry):
                disposition_recorded = retry(
                    step.queued_message_id,
                    error=error,
                    next_attempt_at=datetime.now(timezone.utc) + timedelta(seconds=5),
                    lease_owner=self.daemon_id,
                    max_attempts=1 if non_retryable else self.inbound_max_attempts,
                )
                if disposition_recorded is not True:
                    # The queue did not accept this worker's outcome. Avoid
                    # announcing failure/retry or reconciling another owner's
                    # event based on a disposition that never happened.
                    logger.warning("Inbound retry disposition was rejected; reconciliation is required")
                    return self._rejected_queue_disposition(step)
            status_for = getattr(self.runtime.queue, "status_for", None)
            terminal = non_retryable or (callable(status_for) and status_for(step.queued_message_id) == "failed")
            if terminal:
                self._publish_task_progress(snapshot, status="failed")
            else:
                self._publish_task_progress(snapshot, status="retrying")
            if scheduled_occurrence and terminal:
                if error == "v3_task_failed:scheduled_delivery_outcome_unavailable":
                    failed_task = snapshot.metadata.get("task_state") if isinstance(snapshot.metadata, dict) else {}
                    failed_metadata = failed_task.get("metadata") if isinstance(failed_task, dict) else {}
                    failed_metadata = failed_metadata if isinstance(failed_metadata, dict) else {}
                    self.runtime.schedule_store.mark_occurrence_delivery_unconfirmed(
                        scheduled_occurrence, response_outbox_id=str(failed_metadata.get("v3_unconfirmed_delivery_outbox_id") or ""),
                    )
                    self._notify_scheduled_delivery_unconfirmed(metadata)
                else:
                    self.runtime.schedule_store.mark_occurrence_processing_failed(scheduled_occurrence, error=error)
                    self._notify_scheduled_task_failure(metadata, error=error)
            elif terminal and queued is not None:
                self._notify_inbound_failure(queued, error=error, task_state=snapshot.metadata.get("task_state"))
            self.runtime.core.clear_failure()
        if event_execution_id:
            status_for = getattr(self.runtime.queue, "status_for", None)
            if callable(status_for):
                self.event_dispatcher.reconcile(event_execution_id, status_for(queued.message_id))
            elif step.status in {LoopStepStatus.PROCESSED, LoopStepStatus.CANCELLED, LoopStepStatus.FAILED}:
                self.event_store.execution_lifecycle(event_execution_id, {
                    LoopStepStatus.PROCESSED: "completed", LoopStepStatus.CANCELLED: "cancelled",
                    LoopStepStatus.FAILED: "failed",
                }[step.status])
        if step.status != LoopStepStatus.BUSY:
            if not handoff_release_failed:
                self.kill_switch.clear(str(step.queued_message_id or ""))
            self._set_active_work(None)
            terminal_state = {
                LoopStepStatus.WAITING: "waiting",
                LoopStepStatus.PARKED: "waiting",
                LoopStepStatus.FAILED: "error",
            }.get(step.status, "idle")
            self._set_activity_status(terminal_state)
        return step

    def _reconcile_unconfirmed_scheduled_deliveries(self) -> None:
        now = datetime.now(timezone.utc)
        last = getattr(self, "_last_unconfirmed_delivery_reconciliation", None)
        if last is not None and now - last < timedelta(seconds=30):
            return
        self.runtime.outbox.reclaim_expired(now=now)
        for outbound in self.runtime.outbox.list_unconfirmed_scheduled():
            self.runtime.schedule_store.mark_occurrence_delivery_unconfirmed(
                str(outbound.metadata["occurrence_key"]), response_outbox_id=outbound.outbox_message_id,
            )
            self._notify_scheduled_delivery_unconfirmed(outbound.metadata)
        for outbound in self.runtime.outbox.list_confirmed_scheduled_evidence():
            self._reconcile_confirmed_scheduled_evidence(outbound)
        schedule_path = str(getattr(self.runtime.schedule_store, "db_path", ""))
        if (schedule_path and schedule_path != ":memory:"
                and schedule_path == str(getattr(self.runtime.question_store, "db_path", ""))
                and schedule_path == str(getattr(self.runtime.queue, "db_path", ""))):
            for parked in self.runtime.schedule_store.cancelled_parked_questions():
                question = self.runtime.question_store.get_question(parked["question_id"])
                if (question is not None and question.task_id == parked["task_id"] and question.status == "pending"
                        and self.runtime.question_store.cancel_question(question.question_id)):
                    self.runtime.schedule_store.mark_occurrence_cancelled(parked["occurrence_key"])
            self.runtime.schedule_store.reconcile_terminal_checkpoints()
            for occurrence in self.runtime.schedule_store.completed_unreconciled_occurrences():
                self._reconcile_completed_scheduled_delivery(occurrence)
        self._last_unconfirmed_delivery_reconciliation = now

    def _scheduled_metadata_for_step(self, queued: Any, snapshot: Any) -> dict[str, Any]:
        """Recover occurrence provenance for a verified answer to a parked task."""
        message = getattr(queued, "message", None)
        metadata = getattr(message, "metadata", {}) or {}
        if not isinstance(metadata, dict):
            return {}
        if metadata.get("source") == "scheduled_task":
            matches = self.runtime.schedule_store.matches_queued_occurrence(
                occurrence_key=str(metadata.get("occurrence_key") or ""),
                scheduled_task_id=str(metadata.get("scheduled_task_id") or ""),
                message_id=str(getattr(queued, "message_id", "") or ""),
                owner_user_id=str(getattr(message, "user", "") or ""),
            )
            return metadata if matches else {}
        if metadata.get("routing_disposition") != "correlated_response":
            return {}
        question_id = str(metadata.get("answered_question_id") or "")
        question = self.runtime.question_store.get_question(question_id) if question_id else None
        snapshot_metadata = getattr(snapshot, "metadata", {}) or {}
        task_state = snapshot_metadata.get("task_state") if isinstance(snapshot_metadata, dict) else None
        if not isinstance(task_state, dict) or question is None:
            return {}
        if (question.status != "answered" or question.task_id != str(task_state.get("task_id") or "")
                or question.respondent_user_id != str(getattr(message, "user", "") or "")):
            return {}
        checkpoint = self.runtime.question_store.load_task_checkpoint(question.task_id)
        checkpoint_metadata = checkpoint.metadata if checkpoint is not None else {}
        task_metadata = task_state.get("metadata")
        if (not isinstance(task_metadata, dict) or not isinstance(checkpoint_metadata, dict)
                or checkpoint_metadata.get("source") != "scheduled_task"
                or not checkpoint_metadata.get("occurrence_key")
                or checkpoint_metadata.get("occurrence_key") != task_metadata.get("occurrence_key")):
            return {}
        if not self.runtime.schedule_store.matches_queued_occurrence(
            occurrence_key=str(checkpoint_metadata["occurrence_key"]),
            scheduled_task_id=str(checkpoint_metadata.get("scheduled_task_id") or ""),
            message_id=question.task_id, owner_user_id=str(checkpoint.user or ""),
        ):
            return {}
        return checkpoint_metadata

    def _project_snapshot_delivery(
        self,
        snapshot: Any,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> Any:
        projected = project_snapshot_to_outbox(
            snapshot=snapshot,
            outbox=self.runtime.outbox,
            identity_resolver=self.runtime.identity_resolver,
            mirror_automation_messages_to_preferred_channel=self.runtime.user_store.mirror_automation_messages_to_preferred_channel(),
            connection=connection,
        )
        if projected is not None:
            task_state = snapshot.metadata.get("task_state") if isinstance(getattr(snapshot, "metadata", None), dict) else {}
            self.runtime.conversation_store.record(
                owner_user_id=projected.audience_user_id,
                project_id=projected.project_id,
                memory_session_id=str(task_state.get("memory_session_id") or "") if isinstance(task_state, dict) else "",
                role="assistant",
                content=projected.message,
                source=projected.integration_id,
                source_message_id=f"outbound:{projected.outbox_message_id}",
                created_at=projected.created_at,
                connection=connection,
            )
        return projected

    def _mark_projected_occurrence(
        self,
        projected: Any,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> None:
        if projected is None:
            return
        occurrence_key = str(projected.metadata.get("occurrence_key") or "").strip()
        if occurrence_key:
            arguments = {"response_outbox_id": projected.outbox_message_id}
            if connection is not None:
                arguments["connection"] = connection
            self.runtime.schedule_store.mark_occurrence_response_pending(occurrence_key, **arguments)

    def _deliver_scheduled_reminder(self, occurrence: Any) -> str:
        """Deliver notification-only schedules without starting an LLM/PDCA run."""
        task = occurrence.task
        memory_session = self.runtime.memory_session_store.ensure_system(project_id=task.project_id, identity=task.scheduled_task_id, created_by_user_id=task.owner_user_id) if task.project_id else None
        raw_channels = task.origin_channel.get("delivery_channels") if isinstance(task.origin_channel, dict) else None
        origins = [channel_address_from_metadata({"channel": channel}) for channel in raw_channels if isinstance(channel, dict)] if isinstance(raw_channels, list) else []
        origins = [address for address in origins if address is not None]
        origin = channel_address_from_metadata({"channel": dict(task.origin_channel)})
        recipient = str(task.origin_channel.get("reminder_recipient_user_id") or "").strip()
        if recipient:
            # Re-resolve the intended person at delivery time. A removed address
            # must fail visibly, never fall back to sending the requester a copy.
            resolved = self.runtime.identity_resolver.resolve_outbound_address(
                alphonse_user_id=recipient,
                preferred_integration_id=str(task.origin_channel.get("reminder_recipient_integration_id") or ""),
            )
            if not resolved.resolved or resolved.address is None or resolved.address.alphonse_user_id != recipient:
                raise RuntimeError("scheduled_reminder_recipient_unresolved")
            origins = [resolved.address]
            for integration_id in task.origin_channel.get("reminder_additional_integration_ids") or []:
                additional = self.runtime.identity_resolver.resolve_outbound_address(
                    alphonse_user_id=recipient, preferred_integration_id=str(integration_id),
                )
                if not additional.resolved or additional.address is None or additional.address.alphonse_user_id != recipient:
                    raise RuntimeError("scheduled_reminder_recipient_unresolved")
                origins.append(additional.address)
        else:
            # Older self-reminders did not persist a recipient. Prefer the
            # owner's current settings even when they saved delivery channels.
            # Keep explicitly saved destinations as additional copies.
            resolved = self.runtime.identity_resolver.resolve_outbound_address(
                alphonse_user_id=task.owner_user_id,
            )
            if resolved.resolved and resolved.address is not None and resolved.address.alphonse_user_id == task.owner_user_id:
                origins.insert(0, resolved.address)
            elif origin is not None and origin not in origins:
                origins.insert(0, origin)
        if not origins:
            raise RuntimeError("scheduled_reminder_delivery_unresolved")
        destinations = list({(item.integration_id, item.provider_key, item.channel_target): item for item in origins}.values())
        message = str(task.description or task.name or "Reminder").strip()
        outbounds = []
        for destination in destinations:
            outbound = self.runtime.outbox.enqueue(
                address=destination,
                message=f"Reminder: {message}",
                kind="scheduled_reminder",
                audience_user_id=recipient or task.owner_user_id,
                project_id=task.project_id,
                metadata={
                    "source": "scheduled_reminder",
                    "scheduled_task_id": task.scheduled_task_id,
                    "occurrence_key": occurrence.occurrence_key,
                    "occurrence_delivery_count": len(destinations),
                },
                idempotency_key=f"scheduled-reminder:{occurrence.occurrence_key}:{destination.integration_id}:{destination.channel_target}",
            )
            outbounds.append(outbound)
            self.runtime.conversation_store.record(
                owner_user_id=recipient or task.owner_user_id,
                project_id=task.project_id,
                memory_session_id=memory_session.session_id if memory_session is not None else "",
                role="assistant",
                content=outbound.message,
                source=destination.integration_id,
                source_message_id=f"outbound:{outbound.outbox_message_id}",
            )
        return outbounds[0].outbox_message_id

    def _notify_scheduled_task_failure(self, metadata: dict[str, Any], *, error: str) -> None:
        """Notify the owner when scheduled work cannot run, without involving the model."""
        task_id = str(metadata.get("scheduled_task_id") or "").strip()
        task = self.runtime.schedule_store.get_task(task_id)
        if task is None:
            return
        origin = channel_address_from_metadata({"channel": metadata.get("channel")})
        if origin is None:
            origin = channel_address_from_metadata({"channel": dict(task.origin_channel)})
        if origin is None:
            resolved = self.runtime.identity_resolver.resolve_outbound_address(alphonse_user_id=task.owner_user_id)
            origin = resolved.address if resolved.resolved else None
        if origin is None:
            logger.error("scheduled task failure could not be delivered task_id=%s error=%s", task_id, error)
            return
        message = _scheduled_failure_message(task.name, error)
        outbound = self.runtime.outbox.enqueue(
            address=origin,
            message=message,
            kind="scheduled_task_failed",
            audience_user_id=task.owner_user_id,
            project_id=task.project_id,
            metadata={"source": "scheduled_task_failure", "scheduled_task_id": task_id, "failure_code": _scheduled_failure_code(error)},
            idempotency_key=("scheduled-failure:" + str(metadata["occurrence_key"])) if metadata.get("occurrence_key") else "",
        )
        self.runtime.conversation_store.record(
            owner_user_id=task.owner_user_id,
            project_id=task.project_id,
            role="assistant",
            content=message,
            source=origin.integration_id,
            source_message_id=f"outbound:{outbound.outbox_message_id}",
        )

    def _notify_scheduled_delivery_unconfirmed(self, metadata: dict[str, Any]) -> None:
        task = self.runtime.schedule_store.get_task(str(metadata.get("scheduled_task_id") or ""))
        occurrence = str(metadata.get("occurrence_key") or "")
        if task is None or not occurrence:
            return
        origin = channel_address_from_metadata({"channel": dict(task.origin_channel)})
        if origin is None:
            resolved = self.runtime.identity_resolver.resolve_outbound_address(alphonse_user_id=task.owner_user_id)
            origin = resolved.address if resolved.resolved else None
        if origin is None:
            return
        message = f"I could not confirm whether the reminder ‘{task.name}’ was delivered. Please check before retrying."
        outbound = self.runtime.outbox.enqueue(
            address=origin, message=message, kind="scheduled_delivery_unconfirmed",
            audience_user_id=task.owner_user_id, project_id=task.project_id,
            metadata={"source": "scheduled_delivery_unconfirmed", "scheduled_task_id": task.scheduled_task_id},
            idempotency_key=f"scheduled-delivery-unconfirmed:{occurrence}",
        )
        self.runtime.conversation_store.record(
            owner_user_id=task.owner_user_id, project_id=task.project_id, role="assistant", content=message,
            source=origin.integration_id, source_message_id=f"outbound:{outbound.outbox_message_id}",
        )

    def _notify_inbound_failure(self, queued: Any, *, error: str, task_state: Any = None) -> None:
        """Tell the originating user when ordinary work has terminally failed."""
        inbound = getattr(queued, "message", None)
        metadata = getattr(inbound, "metadata", {}) or {}
        user_id = str(getattr(inbound, "user", "") or "").strip()
        project_id = str(getattr(inbound, "project_id", "") or "").strip()
        origin = channel_address_from_metadata({"channel": metadata.get("channel")}) if isinstance(metadata, dict) else None
        if origin is None and user_id:
            resolved = self.runtime.identity_resolver.resolve_outbound_address(alphonse_user_id=user_id)
            origin = resolved.address if resolved.resolved else None
        if origin is None:
            logger.error("inbound failure could not be delivered message_id=%s error=%s", getattr(queued, "message_id", ""), error)
            return
        matched_task = (isinstance(task_state, dict) and task_state.get('status') == 'failed'
                        and str(task_state.get('user') or '') == user_id
                        and str(task_state.get('message_id') or '') == str(getattr(queued, 'message_id', '')))
        message = _inbound_failure_message(error, self.runtime.inference_settings_store.get().model_id,
                                           task_state=task_state if matched_task else None)
        if (
            _scheduled_failure_code(error) == "v3_task_failed"
            and isinstance(task_state, dict)
            and task_state.get("status") == "failed"
            and str(task_state.get("user") or "") == user_id
            and str(task_state.get("message_id") or "") == str(getattr(queued, "message_id", ""))
        ):
            task_metadata = task_state.get("metadata")
            response = task_metadata.get("v3_failure_response") if isinstance(task_metadata, dict) else None
            if isinstance(response, dict) and str(response.get("message") or "").strip():
                message = str(response["message"]).strip()
        outbound = self.runtime.outbox.enqueue(
            address=origin,
            message=message,
            kind="task_failed",
            audience_user_id=user_id,
            task_id=str(task_state.get("task_id") or "") if isinstance(task_state, dict)
                and str(task_state.get("message_id") or "") == str(getattr(queued, "message_id", ""))
                and str(task_state.get("user") or "") == user_id else str(getattr(queued, "message_id", "")),
            project_id=project_id,
            correlation_id=str(getattr(inbound, "correlation_id", "") or ""),
            metadata={"source": "inbound_failure", "failure_code": _scheduled_failure_code(error)},
        )
        self.runtime.conversation_store.record(
            owner_user_id=user_id,
            project_id=project_id,
            role="assistant",
            content=message,
            source=origin.integration_id,
            source_message_id=f"outbound:{outbound.outbox_message_id}",
        )

    def _record_selected_model_access_warning(self, error: str) -> None:
        """Record a transient backend rejection without invalidating a known-good model."""
        store = self.runtime.inference_settings_store
        current = store.get()
        reported_model = error.partition(":")[2].strip()
        if reported_model and reported_model != current.model_id:
            return
        store.update_validation_error(current, error or "openai_codex_model_access_rejected")

    def _clear_selected_model_access_warning(self) -> None:
        store = self.runtime.inference_settings_store
        current = store.get()
        if _model_access_rejection(current.validation_error):
            store.update_validation_error(current, "")

    def _run_retention_if_due(self, *, force: bool = False) -> None:
        now = datetime.now(timezone.utc)
        if not force and self._last_retention_at is not None and now - self._last_retention_at < timedelta(days=1):
            return
        db_path = str(getattr(self.runtime.user_store, "db_path", ":memory:"))
        if db_path != ":memory:":
            deleted = prune_operational_data(db_path, now=now)
            logger.info("operational retention completed deleted=%s", deleted)
        self._last_retention_at = now

    def _mark_snapshot_checkpoint_terminal(self, snapshot: Any, *, status: str) -> None:
        metadata = getattr(snapshot, "metadata", {}) if snapshot is not None else {}
        task_state = metadata.get("task_state") if isinstance(metadata, dict) else None
        task_id = str(task_state.get("task_id") or "").strip() if isinstance(task_state, dict) else ""
        task_metadata = task_state.get("metadata", {}) if isinstance(task_state, dict) else {}
        execution_id = str(task_metadata.get("automation_execution_id") or "")
        if execution_id:
            outcome = {"done": "completed", "cancelled": "cancelled", "failed": "failed"}.get(status)
            if outcome:
                finish = getattr(self.runtime.queue, "finish_event", None)
                if callable(finish):
                    finish(f"event:{execution_id}", outcome)
                self.event_store.execution_lifecycle(execution_id, outcome)
        if task_id:
            from alphonse.agent_v2.core.intelligence.task_state import TaskState

            # Persist the final serialized state, not only the checkpoint status
            # column. This prevents a terminal row from containing stale running
            # criteria and outcome data after a resumed task.
            final_task = TaskState.from_dict(task_state)
            self.runtime.question_store.save_task_checkpoint(final_task, status=status)

    def _publish_task_progress(self, snapshot: Any, *, status: str) -> None:
        """Publish runtime lifecycle evidence even when no outbound reply exists."""
        metadata = getattr(snapshot, "metadata", {}) if snapshot is not None else {}
        task_state = metadata.get("task_state") if isinstance(metadata, dict) else None
        if not isinstance(task_state, dict):
            return
        task_id = str(task_state.get("task_id") or "").strip()
        owner = str(task_state.get("user") or "").strip()
        if not task_id or not owner:
            return
        from alphonse.agent_v2.core.intelligence.task_state import TaskState
        task = TaskState.from_dict(task_state)
        channel = task.metadata.get("channel")
        channel = channel if isinstance(channel, dict) else {}
        integration = str(channel.get("integration_id") or "")
        known_desktop = any(key[1] == owner and task_id in known for key, known in self._desktop_progress_surfaces.items())
        if integration != "desktop" and (integration or not known_desktop):
            return
        task.status = task.status if status == "completed" and task.status in {"failed", "cancelled", "abandoned"} else status
        self.runtime.activity_events.append(CoreActivityEvent(
            phase=ImprovementPhase.ACT, label="task retry" if status == "retrying" else "task finished", message="",
            task_id=task_id, user=owner, integration_id="desktop", channel_target=owner,
            progress=_task_progress_snapshot(task),
        ))

    def _rejected_queue_disposition(self, step: Any) -> Any:
        # These are daemon-local indicators, not the task checkpoint or the
        # generation-less core FSM. Do not clear cancellation or reset the FSM:
        # ownership and the durable outcome still require reconciliation.
        with self._active_work_lock:
            self._active_work = {}
            self._activity_status = {"state": "error", "updated_at": datetime.now(timezone.utc).isoformat()}
        return replace(step, status=LoopStepStatus.SUPERSEDED, queued_message_id=None, error=None)

    def _set_activity_status(self, state: str) -> None:
        with self._active_work_lock:
            changed = self._activity_status.get("state") != state
            self._activity_status = {"state": state, "updated_at": datetime.now(timezone.utc).isoformat()}
        if changed and hasattr(self.runtime.activity_events, "changed"):
            self.runtime.activity_events.changed()

    def _set_active_work(self, queued: Any | None) -> None:
        with self._active_work_lock:
            if queued is None:
                self._active_work = {}
                return
            message = getattr(queued, "message", None)
            self._active_work = {
                "message_id": str(getattr(queued, "message_id", "") or ""),
                "user": str(getattr(message, "user", "") or ""),
                "project_id": str(getattr(message, "project_id", "") or ""),
                "memory_session_id": str(getattr(message, "memory_session_id", "") or ""),
                "correlation_id": str(getattr(message, "correlation_id", "") or ""),
                "prompt": str(getattr(message, "prompt", "") or ""),
                "routing_disposition": str((getattr(message, "metadata", {}) or {}).get("routing_disposition") or "pdca_task"),
                "started_at": datetime.now(timezone.utc).isoformat(),
            }

    def run_forever(self) -> None:
        self.start()
        try:
            while not self._stop.wait(0.5):
                if not self.ipc.is_serving():
                    logger.error("Daemon IPC listener stopped unexpectedly; shutting down to release the instance lock.")
                    break
        finally:
            self.stop()

    def _emit_scheduled_task_card(self, snapshot: Any) -> None:
        metadata = getattr(snapshot, "metadata", {}) or {}
        task_state = metadata.get("task_state") if isinstance(metadata, dict) else None
        result = _scheduled_task_result(task_state)
        if result is None:
            return
        task_metadata = task_state.get("metadata") if isinstance(task_state.get("metadata"), dict) else {}
        channel = task_metadata.get("channel") if isinstance(task_metadata.get("channel"), dict) else {}
        if str(channel.get("integration_id") or "") != "desktop":
            return
        record = self.runtime.schedule_store.get_task(str(result.get("scheduled_task_id") or ""))
        if record is None:
            return
        project_id = str(task_state.get("project_id") or "").strip()
        project = self.runtime.project_store.get_project(project_id, requester_user_id=str(task_state.get("user") or ""), requester_is_admin=True) if project_id else None
        self.runtime.ui_events.append(
            CoreUiEvent(
                event_type="scheduled_task_created",
                payload={
                    "task_state": task_state,
                    "scheduled_task": {**record.to_dict(), "schedule_summary": schedule_summary(record.schedule)},
                    "project_name": project.name if project is not None else "",
                },
            )
        )

    def _process_loop(self) -> None:
        while not self._stop.is_set():
            try:
                step = self.run_once()
                self._last_processor_error = ""
            except Exception as exc:
                self._last_processor_error = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
                self._stop.wait(max(0.1, self.poll_interval_sec))
                continue
            if step.status in {LoopStepStatus.EMPTY, LoopStepStatus.BUSY}:
                self._stop.wait(max(0.01, self.poll_interval_sec))

    def _acquire_single_instance_lock(self) -> None:
        if self._lock_file is not None:
            return
        lock_file = _claim_single_instance_lock(self.daemon_id)
        try:
            db_path = getattr(self.runtime.queue, 'db_path', None)
            database_lock = (_claim_database_instance_lock(str(db_path), self.daemon_id)
                             if db_path and str(db_path) != ':memory:' else None)
        except Exception:
            _unlock_instance_file(lock_file)
            raise
        self._lock_file = lock_file
        self._database_lock_file = database_lock

    def _release_single_instance_lock(self) -> None:
        with self._lifecycle_lock:
            lock_file = self._lock_file
            database_lock = getattr(self, '_database_lock_file', None)
            self._lock_file = None
            self._database_lock_file = None
        failure = None
        for item in (database_lock, lock_file):
            if item is not None:
                try:
                    _unlock_instance_file(item)
                except Exception as exc:
                    failure = failure or exc
        if failure is not None:
            raise failure

    def _on_outbox_delivered(self, outbound: Any) -> None:
        message_id = str(getattr(outbound, "outbox_message_id", "") or "")
        delivered = self.runtime.outbox.get(message_id) if message_id else None
        if delivered is None or delivered.status != "delivered":
            return
        self.runtime.communication_router.threads.mark_delivered(
            message_id, str(getattr(delivered, "provider_message_id", "") or ""),
        )
        metadata = delivered.metadata
        if metadata.get("scheduled_question"):
            occurrence_key = str(metadata.get("occurrence_key") or "").strip()
            if occurrence_key:
                self.runtime.schedule_store.mark_question_delivery_confirmed(occurrence_key, response_outbox_id=message_id)
            return
        if metadata.get("scheduled_delivery_evidence"):
            self._reconcile_confirmed_scheduled_evidence(delivered)
            return
        occurrence_key = str(metadata.get("occurrence_key") or "").strip() if isinstance(metadata, dict) else ""
        if occurrence_key:
            expected = metadata.get("occurrence_delivery_count", 1)
            if not isinstance(expected, int) or expected < 1:
                return
            deliveries = self.runtime.outbox.list_for_occurrence(occurrence_key)
            if len(deliveries) < expected or any(item.status != "delivered" for item in deliveries):
                return
            self.runtime.schedule_store.mark_occurrence_delivered(
                occurrence_key,
                response_outbox_id=message_id,
            )

    def _reconcile_confirmed_scheduled_evidence(self, delivered: Any) -> None:
        resume = getattr(self.runtime.queue, "resume_confirmed_scheduled_delivery", None)
        if callable(resume) and resume(delivered.outbox_message_id, self.runtime.question_store):
            return
        metadata = delivered.metadata if isinstance(delivered.metadata, dict) else {}
        checkpoint = self.runtime.question_store.load_task_checkpoint(delivered.task_id) if delivered.task_id else None
        if (checkpoint is not None and checkpoint.status == "completed" and metadata.get("occurrence_key")
                and checkpoint.metadata.get("occurrence_key") == metadata.get("occurrence_key")):
            self._reconcile_completed_scheduled_delivery(str(metadata["occurrence_key"]))

    def _reconcile_completed_scheduled_delivery(self, occurrence_key: str) -> None:
        deliveries = self.runtime.outbox.list_for_occurrence(occurrence_key)
        if not deliveries:
            self.runtime.schedule_store.mark_occurrence_completed_without_delivery(occurrence_key)
            return
        if any(item.status == "unconfirmed" for item in deliveries):
            item = next(item for item in deliveries if item.status == "unconfirmed")
            self.runtime.schedule_store.mark_occurrence_delivery_unconfirmed(occurrence_key, response_outbox_id=item.outbox_message_id)
        elif any(item.status == "failed" for item in deliveries):
            self.runtime.schedule_store.mark_occurrence_failed(occurrence_key, error="scheduled_delivery_failed")
        elif all(item.status == "delivered" for item in deliveries):
            self.runtime.schedule_store.mark_occurrence_delivered(occurrence_key, response_outbox_id=deliveries[0].outbox_message_id)
        else:
            self.runtime.schedule_store.mark_occurrence_response_pending(occurrence_key, response_outbox_id=deliveries[0].outbox_message_id)

    def _on_outbox_failed(self, outbound: Any, error: str) -> None:
        message_id = str(getattr(outbound, "outbox_message_id", "") or "")
        persisted = self.runtime.outbox.get(message_id) if message_id else None
        if persisted is not None and persisted.status == "unconfirmed":
            occurrence_key = str(persisted.metadata.get("occurrence_key") or "").strip()
            if occurrence_key:
                self.runtime.schedule_store.mark_occurrence_delivery_unconfirmed(
                    occurrence_key, response_outbox_id=message_id,
                )
                self._notify_scheduled_delivery_unconfirmed(persisted.metadata)
            return
        if message_id:
            thread = self.runtime.communication_router.threads.mark_failed(message_id)
            if thread is not None:
                self.runtime.outbox.enqueue(
                    address=thread.origin,
                    message="I could not deliver your message. Please try again later.",
                    kind="communication_delivery_failed",
                    audience_user_id=thread.sender_user_id,
                    metadata={"communication_thread_id": thread.thread_id},
                )
        metadata = getattr(outbound, "metadata", {}) if outbound is not None else {}
        if isinstance(metadata, dict) and metadata.get("automation_preferred_channel_copy"):
            logger.warning(
                "automation preferred-channel copy delivery failed correlation_id=%s error=%s",
                str(getattr(outbound, "correlation_id", "") or ""),
                error,
            )
            return
        occurrence_key = str(metadata.get("occurrence_key") or "").strip() if isinstance(metadata, dict) else ""
        if occurrence_key:
            self.runtime.schedule_store.mark_occurrence_failed(occurrence_key, error=error)
            if isinstance(metadata, dict) and metadata.get("scheduled_task_id"):
                self._notify_scheduled_task_failure(metadata, error=error)


def _without_sequence(event: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in event.items() if key != "sequence"}


def _conversation_day(value: str, zone: ZoneInfo) -> date:
    try:
        return datetime.strptime(str(value or "").strip(), "%Y-%m-%d").date() if str(value or "").strip() else datetime.now(zone).date()
    except ValueError as exc:
        raise ValueError("invalid_conversation_day") from exc


def _conversation_day_bounds(day: date, zone: ZoneInfo) -> tuple[datetime, datetime]:
    start = datetime.combine(day, datetime.min.time(), tzinfo=zone).astimezone(timezone.utc)
    end = datetime.combine(day + timedelta(days=1), datetime.min.time(), tzinfo=zone).astimezone(timezone.utc)
    return start, end


def _conversation_message_id(source_message_id: str, fallback_event_id: str) -> str:
    value = str(source_message_id or "").strip()
    for prefix in ("inbound:", "outbound:"):
        if value.startswith(prefix):
            return value.removeprefix(prefix)
    return value or str(fallback_event_id or "").strip()


def _ui_event_user(event: CoreUiEvent) -> str:
    payload = dict(event.payload or {})
    task_keys = [key for key in ("task", "task_state") if key in payload]
    if task_keys:
        tasks = [payload[key] for key in task_keys]
        if any(not isinstance(task, dict) for task in tasks):
            return ""
        owners = {str(task.get("user") or "").strip() for task in tasks}
        return owners.pop() if len(owners) == 1 and "" not in owners else ""
    question = payload.get("question")
    if isinstance(question, dict):
        return str(question.get("respondent_user_id") or "").strip()
    return str(payload.get("user") or "").strip()


def _a2ui_custom(envelope: dict[str, Any]) -> dict[str, Any]:
    return {"type": "CUSTOM", "name": "a2ui.envelope", "value": envelope}


def _event_name(item: dict[str, Any]) -> str:
    event = item.get("event") if isinstance(item.get("event"), dict) else {}
    return str(event.get("name") or "")


def _local_datetime_to_utc(value: datetime, *, timezone_name: str) -> str:
    """Convert an unambiguous local wall time to a canonical UTC instant."""
    zone = ZoneInfo(str(timezone_name or "UTC"))
    candidates = {
        candidate.astimezone(timezone.utc)
        for fold in (0, 1)
        if (candidate := value.replace(tzinfo=zone, fold=fold)).astimezone(timezone.utc).astimezone(zone).replace(tzinfo=None) == value
    }
    if len(candidates) != 1:
        raise ValueError("local_datetime_ambiguous_or_invalid")
    return next(iter(candidates)).isoformat().replace("+00:00", "Z")


def _scheduled_task_id_from_surface(surface_id: str) -> str:
    value = str(surface_id or "").strip()
    return value.removeprefix("scheduled-task:") if value.startswith("scheduled-task:") else ""


def _scheduled_failure_code(error: str) -> str:
    value = str(error or "").strip()
    return value.split(":", 1)[0] or "scheduled_task_processing_failed"


def _scheduled_failure_is_non_retryable(error: str) -> bool:
    return _scheduled_failure_code(error) in {
        "capd_processing_failed",
        "inference_cancelled",
        "intelligence_engine_unregistered",
        "candidate_checkpoint_unavailable",
        "openai_codex_auth_required",
        "openai_codex_cli_missing",
        "openai_codex_cli_upgrade_required",
        "openai_codex_model_not_configured",
        "v3_task_failed",
        "system_one_unavailable",
    }


def _model_access_rejection(error: str) -> bool:
    return _scheduled_failure_code(error) in {
        "openai_codex_model_access_rejected",
        # Preserve recovery behavior for diagnostics saved by older builds.
        "openai_codex_model_unavailable",
    }


def _scheduled_failure_message(task_name: str, error: str) -> str:
    code = _scheduled_failure_code(error)
    if error == "v3_task_failed:scheduled_delivery_repetition_unresolved":
        detail = "A similar message was already queued or delivered. I stopped to avoid sending it again; please check before retrying."
    elif code in {"intelligence_engine_unregistered", "candidate_checkpoint_unavailable"}:
        detail = "This saved task cannot run in the current version. Its previous state needs review before any work is restarted."
    elif code == "system_one_unavailable":
        detail = _system_one_failure_detail(error)
    elif code == "openai_codex_auth_required":
        detail = "Codex needs to be signed in again before I can run it."
    elif code == "openai_codex_cli_missing":
        detail = "The Codex command-line tool is unavailable on this machine."
    elif code == "openai_codex_cli_upgrade_required":
        detail = "Codex needs to be updated before I can run it."
    elif _model_access_rejection(error):
        detail = "The Codex backend temporarily rejected the saved agent model after repeated attempts. Its catalog entry remains valid; try again later or validate another model."
    else:
        detail = "I could not complete it after retrying."
    return f"Scheduled task failed: {task_name}. {detail}"


def _system_one_failure_detail(error: str) -> str:
    """Distinguish rejected requests from outages without exposing provider prose."""
    error = str(error or '')
    if any(code in error for code in ('system_one_context_limit_exceeded', 'system_one_context_budget_exceeded',
                                      'act_context_required_input_exceeds_budget',
                                      'system_one_request_rejected:413', 'system_one_http_error:413')):
        return "An internal review request exceeded its size limit. The task remains unverified."
    if any(code in error for code in ('system_one_request_rejected', 'system_one_request_invalid',
                                      'system_one_http_error:400', 'system_one_http_error:413',
                                      'system_one_http_error:415', 'system_one_http_error:422')):
        return "An internal review request was rejected. The task remains unverified."
    if any(code in error for code in ('system_one_api_key_required', 'system_one_api_key_invalid', 'system_one_http_error:401')):
        return "The review service credentials need to be corrected before verification can finish."
    if any(code in error for code in ('system_one_connection_failed', 'system_one_temporarily_unavailable',
                                      'system_one_http_error:5')):
        return "A required service is temporarily unavailable. Please try again later."
    return "A required review could not be completed. The task remains unverified."


def _inbound_failure_message(error: str, model_id: str, *, task_state=None) -> str:
    code = _scheduled_failure_code(error)
    model = str(model_id or "").strip()
    if code in {"intelligence_engine_unregistered", "candidate_checkpoint_unavailable"}:
        return "I couldn't run this saved task in the current version. Its previous state needs review before any work is restarted."
    if code == "system_one_unavailable":
        detail = _system_one_failure_detail(error)
        metadata = (task_state.get('metadata') or {}) if isinstance(task_state, dict) else {}
        criteria = (task_state.get('acceptance_contract') or {}).get('criteria', []) if isinstance(task_state, dict) else []
        if (any(stage in error for stage in ('act_recommendation', 'act_context'))
                and (metadata.get('prepared_user_response') or {}).get('message')
                and (metadata.get('v3_phase_review') or {}).get('status') == 'phase_verified_task_complete'
                and criteria and all(row.get('status') == 'satisfied' for row in criteria if row.get('required', True))):
            detail += " A draft answer was prepared, but final verification did not finish; the draft was not delivered."
        return "I couldn't complete this task. " + detail
    if code == "v3_task_failed":
        reason = str(error or "").partition(":")[2].strip() or "V3 reported a terminal task failure."
        if reason.startswith("v3_phase_plan_invalid:"):
            return "I couldn't form a workable plan for this task. Please try rephrasing it or breaking it into smaller steps."
        return "I couldn't complete this task. Execution stopped before I could verify the requested result."
    if code == "openai_codex_auth_required":
        return "I couldn't complete this task because Codex needs to be signed in again."
    if code == "openai_codex_cli_missing":
        return "I couldn't complete this task because the Codex command-line tool is unavailable."
    if code == "openai_codex_cli_upgrade_required":
        return "I couldn't complete this task because Codex needs to be updated."
    if code == "openai_codex_model_not_configured":
        return "I couldn't start this task because no agent model is configured. Choose and validate one in Alphonse settings."
    if _model_access_rejection(error):
        selected = f" ({model})" if model else ""
        return f"I couldn't complete this task because the Codex backend temporarily rejected the saved agent model{selected} after repeated attempts. Please try again later or validate another model in Alphonse settings."
    selected = f" ({model})" if model else ""
    return f"I couldn't complete this task after retrying the saved agent model{selected}. Please try again or validate another model in Alphonse settings."


def _json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    try:
        parsed = json.loads(str(value or "{}"))
    except (TypeError, ValueError):
        return {}
    return dict(parsed) if isinstance(parsed, dict) else {}


def _event_payload(execution: dict[str, Any]) -> dict[str, Any]:
    envelope = _json_object(execution.get("envelope_json"))
    return {
        "event_key": str(execution.get("event_key") or ""),
        "worker_id": str(execution.get("worker_id") or ""),
        "event_id": str(execution.get("source_event_id") or ""),
        "event_type": str(execution.get("event_type") or ""),
        "event_version": str(execution.get("event_version") or ""),
        "occurred_at": str(execution.get("occurred_at") or ""),
        # Private content is expanded through the current authority gate, never
        # copied into a queue/checkpoint where revocation could be bypassed.
        "payload": {} if envelope else _json_object(execution.get("payload_json")),
        **({"envelope": envelope, "requires_expansion": True} if envelope else {}),
    }


def _scheduled_task_result(task_state: Any) -> dict[str, Any] | None:
    if not isinstance(task_state, dict):
        return None
    calls = task_state.get("plan_json")
    try:
        import json
        calls = json.loads(calls) if isinstance(calls, str) else calls
    except (TypeError, ValueError):
        return None
    if not isinstance(calls, list):
        return None
    for call in reversed(calls):
        if not isinstance(call, dict) or str(call.get("tool_id") or "") != "native.scheduled_task":
            continue
        execution = call.get("execution") if isinstance(call.get("execution"), dict) else {}
        result = execution.get("result") if isinstance(execution.get("result"), dict) else {}
        if str(execution.get("status") or "") == "success" and str(result.get("scheduled_task_id") or ""):
            return result
    return None


def _comma_values(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def _positive_float(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 1.0
    return parsed if parsed > 0 else 1.0


def _configure_trusted_local_bash(runtime: Any, *, enabled: bool) -> None:
    """Explicit local development opt-in; this is not a protected boundary."""
    if type(enabled) is not bool:
        raise ValueError('trusted_local_bash_configuration_invalid')
    if enabled:
        candidate = getattr(getattr(runtime, 'processor', None), 'owner_read_candidate', None)
        if candidate is None or not callable(getattr(candidate, 'enable_owner_host_bash', None)):
            raise ValueError('trusted_local_bash_owner_worker_unavailable')
        candidate.enable_owner_host_bash(trusted_local_development=True)
        logger.warning('Trusted local development Bash is enabled without a protected owner authority boundary.')


def _trusted_local_bash_preference_path() -> Path:
    return Path.home() / '.alphonse' / 'trusted-local-development.json'


def _read_trusted_local_bash_preference(path: Path | None = None) -> bool:
    """Read the exact setting; do not silently overwrite invalid household data."""
    path = path if path is not None else _trusted_local_bash_preference_path()

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate_setting_key')
            result[key] = value
        return result

    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    except FileNotFoundError:
        return False
    except OSError:
        raise ValueError('trusted_local_bash_setting_unavailable') from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > 4096:
            raise ValueError('trusted_local_bash_setting_invalid')
        with os.fdopen(fd, 'rb') as source:
            fd = -1
            value = json.loads(source.read(4097), object_pairs_hook=unique_object)
    except (OSError, ValueError, UnicodeError):
        raise ValueError('trusted_local_bash_setting_invalid') from None
    finally:
        if fd != -1:
            os.close(fd)
    if (not isinstance(value, dict) or set(value) != {'trusted_local_bash'}
            or type(value['trusted_local_bash']) is not bool):
        raise ValueError('trusted_local_bash_setting_invalid')
    return value['trusted_local_bash']


def _write_trusted_local_bash_preference(enabled: bool, path: Path | None = None) -> None:
    if type(enabled) is not bool:
        raise ValueError('trusted_local_bash_setting_invalid')
    path = path if path is not None else _trusted_local_bash_preference_path()
    # Refuse to replace malformed, unknown, or symlinked content.
    _read_trusted_local_bash_preference(path)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.trusted-local-development-', delete=False) as temp:
            temp_name = temp.name
            json.dump({'trusted_local_bash': enabled}, temp)
            temp.write('\n')
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp_name, path)
        temp_name = None
    except OSError:
        raise ValueError('trusted_local_bash_setting_unavailable') from None
    finally:
        if temp_name is not None:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass


def _trusted_local_bash_enabled(path: Path | None = None) -> bool:
    """Fail closed for the same-user-writable development preference at startup."""
    try:
        return _read_trusted_local_bash_preference(path)
    except ValueError:
        return False


def _question_answer_text(payload: dict[str, Any] | None) -> str:
    value = dict(payload or {})
    if "text" in value:
        return str(value["text"] or "")
    if "choice_id" in value:
        return str(value["choice_id"] or "")
    if "choice_ids" in value:
        return ", ".join(str(item) for item in value["choice_ids"] or [])
    if "datetime" in value:
        return str(value["datetime"] or "")
    if "answer" in value:
        return "yes" if bool(value["answer"]) else "no"
    return "answer"


def main() -> None:
    daemon_id = f"daemon-{uuid4().hex[:12]}"
    startup_lock = _claim_single_instance_lock(daemon_id)
    startup_database_lock = None
    try:
        startup_database_lock = _claim_database_instance_lock(str(default_database_path()), daemon_id)
        migration = migrate_legacy_databases()
        logger.info(
            "storage migration status=%s target=%s sources=%s",
            migration.get("status"),
            migration.get("target"),
            len(migration.get("sources") or []),
        )
        user_store = V2UserStore.default()
        asset_store = SQLiteAssetStore.default(users_root=user_store.users_root)
        asset_store.migrate_to_user_directories()
        daemon = V2Daemon(
            build_runtime_host(
                user=user_store.admin_user().user_id if user_store.admin_user() else "",
                user_store=user_store,
                messages=SQLiteMessageQueue(default_database_path(), lease_owner=daemon_id,
                    experimental_claim_fencing=True),
                question_store=SQLiteQuestionStore.default(),
                project_store=ProjectStore.default(),
                schedule_store=ScheduledTaskStore.default(),
                web_tools_settings_store=SQLiteWebToolsSettingsStore.default(),
                code_mode_settings_store=SQLiteCodeModeSettingsStore.default(),
                media_tools_settings_store=SQLiteMediaToolsSettingsStore.default(),
                asset_store=asset_store,
                artifact_store=SQLiteArtifactStore.default(),
                conversation_store=SQLiteConversationStore.default(),
                memory_settings_store=SQLiteMemorySettingsStore.default(),
                system_one_settings_store=SQLiteSystemOneSettingsStore.default(),
                intelligence_engine_settings_store=SQLiteIntelligenceEngineSettingsStore.default(),
                outbox=SQLiteOutboundStore.default(),
                integration_store=SQLiteIntegrationStore.default(),
                inference_settings_store=SQLiteInferenceSettingsStore.default(),
                agent_config_store=AgentConfigStore(user_store.agent_config_root()),
                project_session_store=SQLiteProjectSessionStore.default(),
                memory_session_store=SQLiteMemorySessionStore.default(),
                communication_thread_store=SQLiteCommunicationThreadStore.default(),
                experimental_owner_read=True,
                owner_selected_draft_sink=lambda *_: None,
            ),
            daemon_id=daemon_id,
            experimental_owner_only=True,
            owner_telegram_enabled=True,
        )
        _configure_trusted_local_bash(daemon.runtime, enabled=_trusted_local_bash_enabled())
        logger.warning('Simple loop: owner-only read conversation; schedulers and integrations are disabled.')
        daemon._lock_file = startup_lock
        daemon._database_lock_file = startup_database_lock
        startup_lock = None
        startup_database_lock = None
    finally:
        try:
            if startup_database_lock is not None:
                _unlock_instance_file(startup_database_lock)
        finally:
            if startup_lock is not None:
                _unlock_instance_file(startup_lock)
    previous = {}

    def _request_stop(signum: int, frame: Any) -> None:
        _ = signum, frame
        daemon.stop()

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous[signum] = signal.signal(signum, _request_stop)
    try:
        daemon.run_forever()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    main()
