"""Scheduled task storage and runner for Alphonse agent v2."""

from __future__ import annotations

import json
import os
import sqlite3
import hashlib
import threading
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Callable
from uuid import uuid4
from zoneinfo import ZoneInfo

from dateutil.rrule import rrulestr

from alphonse.agent_v2.core.messages import CommunicationChannel
from alphonse.agent_v2.database import connect_database, default_database_path

OWNER_TELEGRAM_REMINDER = "owner_telegram_reminder"

ScheduleKind = Literal["once", "rrule"]
ScheduledTaskStatus = Literal["active", "paused", "completed", "cancelled", "failed"]
ExecutionStatus = Literal[
    "pending",
    "claimed",
    "enqueued",
    "processing",
    "response_pending",
    "retry_wait",
    "delivered",
    "failed",
    "delivery_failed",
    "unconfirmed",
    "cancelled",
    "completed",
]


@dataclass(frozen=True)
class ScheduledTaskRecord:
    scheduled_task_id: str
    owner_user_id: str
    project_id: str
    name: str
    description: str
    prompt: str
    delivery_mode: str
    idempotency_key: str
    origin_channel: dict[str, Any]
    schedule: dict[str, Any]
    timezone: str
    status: ScheduledTaskStatus
    next_run_at: str | None
    last_run_at: str | None
    created_at: str
    updated_at: str
    job_kind: str = "prompt"
    job_version: int = 1
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_kind": self.job_kind,
            "job_version": self.job_version,
            "payload": dict(self.payload),
            "scheduled_task_id": self.scheduled_task_id,
            "owner_user_id": self.owner_user_id,
            "project_id": self.project_id,
            "name": self.name,
            "description": self.description,
            "prompt": self.prompt,
            "delivery_mode": self.delivery_mode,
            "idempotency_key": self.idempotency_key,
            "origin_channel": dict(self.origin_channel),
            "schedule": dict(self.schedule),
            "timezone": self.timezone,
            "status": self.status,
            "next_run_at": self.next_run_at,
            "last_run_at": self.last_run_at,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class ScheduledTaskExecutionRecord:
    scheduled_task_id: str
    project_id: str
    run_id: str
    status: ExecutionStatus
    queued_message_id: str | None
    started_at: str
    finished_at: str | None
    error: str
    occurrence_key: str = ""
    attempt_count: int = 0
    lease_owner: str = ""
    lease_expires_at: str = ""
    next_attempt_at: str = ""
    response_outbox_id: str = ""
    last_error: str = ""
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "scheduled_task_id": self.scheduled_task_id,
            "project_id": self.project_id,
            "run_id": self.run_id,
            "status": self.status,
            "queued_message_id": self.queued_message_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "occurrence_key": self.occurrence_key,
            "attempt_count": self.attempt_count,
            "lease_owner": self.lease_owner,
            "lease_expires_at": self.lease_expires_at,
            "next_attempt_at": self.next_attempt_at,
            "response_outbox_id": self.response_outbox_id,
            "last_error": self.last_error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class ScheduledOccurrence:
    task: ScheduledTaskRecord
    occurrence_key: str
    run_id: str
    scheduled_run_at: str
    attempt_count: int
    lease_owner: str
    lease_expires_at: str


class ScheduledTaskStore:
    """SQLite-backed v2 scheduled task store."""

    def __init__(self, db_path: str | None = ":memory:") -> None:
        self.db_path = str(db_path or ":memory:")
        self._memory_lock = threading.RLock()
        self._memory_connection: sqlite3.Connection | None = None
        if self.db_path == ":memory:":
            self._memory_connection = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_connection.row_factory = sqlite3.Row
        self._ensure_schema()

    @classmethod
    def default(cls) -> "ScheduledTaskStore":
        return cls(_default_schedule_db_path())

    def create_task(
        self,
        *,
        owner_user_id: str,
        project_id: str = "",
        name: str,
        description: str = "",
        prompt: str = "",
        job_kind: str = "prompt",
        job_version: int = 1,
        payload: dict[str, Any] | None = None,
        schedule_kind: ScheduleKind,
        run_at: str | None = None,
        rrule: str | None = None,
        dtstart: str | None = None,
        origin_channel: dict[str, Any] | None = None,
        timezone_name: str = "UTC",
        enabled: bool = True,
        delivery_mode: str = "pdca",
        idempotency_key: str = "",
        now: datetime | None = None,
        connection: sqlite3.Connection | None = None,
    ) -> ScheduledTaskRecord:
        # Callers using an existing transaction own its commit and rollback.
        # The transaction must belong to this store, not another database.
        if connection is not None:
            if not isinstance(connection, sqlite3.Connection) or not connection.in_transaction:
                raise ValueError("scheduled_task_transaction_required")
            row = connection.execute("PRAGMA database_list").fetchone()
            database_path = row[2] if row else ""
            if (self.db_path == ":memory:" or not database_path
                    or not os.path.samefile(database_path, self.db_path)):
                raise ValueError("scheduled_task_transaction_store_mismatch")
        def write_connection():
            return nullcontext(connection) if connection is not None else self._connect()
        owner = str(owner_user_id or "").strip()
        name_value = str(name or "").strip()
        prompt_value = str(prompt or "").strip()
        if not owner:
            raise ValueError("scheduled_task_owner_required")
        if not name_value:
            raise ValueError("scheduled_task_name_required")
        if job_kind not in {"prompt", "project_check", OWNER_TELEGRAM_REMINDER} or type(job_version) is not int or job_version != 1:
            raise ValueError("unsupported_job_version")
        payload = dict(payload or {})
        if job_kind == "project_check":
            if (set(payload) != {"policy_id", "policy_revision"}
                    or not isinstance(payload["policy_id"], str) or not payload["policy_id"]
                    or type(payload["policy_revision"]) is not int or payload["policy_revision"] < 1
                    or prompt_value):
                raise ValueError("project_check_payload_invalid")
        elif job_kind == OWNER_TELEGRAM_REMINDER:
            message = payload.get("message")
            if (set(payload) != {"message"} or not isinstance(message, str) or not 1 <= len(message.strip()) <= 1000
                    or not prompt_value or project_id or schedule_kind != "once" or delivery_mode != "direct"
                    or connection is None):
                raise ValueError("telegram_reminder_payload_invalid")
        elif payload:
            raise ValueError("scheduled_prompt_payload_invalid")
        if job_kind == "prompt" and not prompt_value:
            raise ValueError("scheduled_task_prompt_required")
        project_value = str(project_id or "").strip()
        mode = str(delivery_mode or "pdca").strip().lower()
        if mode not in {"pdca", "direct"}:
            raise ValueError("scheduled_task_delivery_mode_invalid")
        key = str(idempotency_key or "").strip()
        if key:
            with write_connection() as conn:
                row = conn.execute(
                    "SELECT * FROM v2_scheduled_tasks WHERE idempotency_key=?",
                    (key,),
                ).fetchone()
            existing = _task_from_row(row)
            if existing is not None:
                return existing
        timezone_value = _normalize_timezone(timezone_name)
        schedule = _build_schedule(
            schedule_kind=schedule_kind,
            run_at=run_at,
            rrule=rrule,
            dtstart=dtstart,
            timezone_name=timezone_value,
        )
        current = now or _now_utc()
        gaps: list[str] = []
        next_run_at = compute_next_run_at(schedule=schedule, timezone_name=timezone_value, after=current, on_gap=gaps.append)
        now_text = _now_iso()
        record = ScheduledTaskRecord(
            job_kind=job_kind, job_version=job_version, payload=payload,
            scheduled_task_id=f"scheduled_task_{uuid4().hex[:16]}",
            owner_user_id=owner,
            project_id=project_value,
            name=name_value,
            description=str(description or "").strip(),
            prompt=prompt_value,
            delivery_mode=mode,
            idempotency_key=key,
            origin_channel=dict(origin_channel or {}),
            schedule=schedule,
            timezone=timezone_value,
            status="active" if enabled else "paused",
            next_run_at=next_run_at if enabled else None,
            last_run_at=None,
            created_at=now_text,
            updated_at=now_text,
        )
        with write_connection() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO v2_scheduled_tasks (
                      scheduled_task_id, owner_user_id, project_id, name, description, prompt,
                      schedule_json, origin_channel_json, timezone, status, next_run_at, last_run_at, created_at, updated_at,
                      delivery_mode, idempotency_key, job_kind, job_version, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    _task_values(record),
                )
                self._write_schedule_gaps(conn, record, gaps)
            except sqlite3.IntegrityError:
                if not key:
                    raise
                row = conn.execute(
                    "SELECT * FROM v2_scheduled_tasks WHERE idempotency_key=?",
                    (key,),
                ).fetchone()
                existing = _task_from_row(row)
                if existing is None:
                    raise
                return existing
        return record

    def get_task(self, scheduled_task_id: str) -> ScheduledTaskRecord | None:
        task_id = str(scheduled_task_id or "").strip()
        if not task_id:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM v2_scheduled_tasks WHERE scheduled_task_id = ?", (task_id,)).fetchone()
        return _task_from_row(row)

    def get_task_for_owner(self, scheduled_task_id: str, *, owner_user_id: str) -> ScheduledTaskRecord | None:
        task = self.get_task(scheduled_task_id)
        return task if task is not None and task.owner_user_id == str(owner_user_id or "").strip() else None

    def list_tasks(
        self,
        *,
        owner_user_id: str | None = None,
        project_id: str | None = None,
        status: ScheduledTaskStatus | None = None,
        limit: int = 100,
    ) -> list[ScheduledTaskRecord]:
        filters: list[str] = []
        values: list[Any] = []
        if owner_user_id is not None:
            filters.append("owner_user_id = ?")
            values.append(str(owner_user_id or "").strip())
        if project_id is not None:
            filters.append("project_id = ?")
            values.append(str(project_id or "").strip())
        if status is not None:
            filters.append("status = ?")
            values.append(_normalize_status(status))
        where = f"WHERE {' AND '.join(filters)}" if filters else ""
        values.append(max(1, min(int(limit), 1000)))
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM v2_scheduled_tasks
                {where}
                ORDER BY next_run_at IS NULL, next_run_at, updated_at
                LIMIT ?
                """,
                tuple(values),
            ).fetchall()
        return [_task_from_row(row) for row in rows if _task_from_row(row) is not None]

    def create_project_todo(self, *, owner_user_id: str, project_id: str, title: str, idempotency_key: str) -> dict[str, Any]:
        owner, project, name, key = (str(value or "").strip() for value in (owner_user_id, project_id, title, idempotency_key))
        if not owner or not project or not name or len(name) > 300 or not key or len(key) > 256:
            raise ValueError("project_todo_invalid")
        now = _now_iso()
        with self._connect() as conn:
            conn.execute("INSERT OR IGNORE INTO v2_project_todos (todo_id, owner_user_id, project_id, title, status, idempotency_key, created_at, updated_at) VALUES (?, ?, ?, ?, 'pending', ?, ?, ?)",
                         (f"todo_{uuid4().hex}", owner, project, name, key, now, now))
            row = conn.execute("SELECT * FROM v2_project_todos WHERE owner_user_id=? AND project_id=? AND idempotency_key=?", (owner, project, key)).fetchone()
            if row is None or row["title"] != name:
                raise ValueError("project_todo_idempotency_conflict")
        return dict(row)

    def project_todos_page(self, *, owner_user_id: str, project_id: str, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT todo_id, owner_user_id, project_id, title, status, created_at, updated_at FROM v2_project_todos WHERE owner_user_id=? AND project_id=? ORDER BY created_at DESC, todo_id DESC LIMIT ? OFFSET ?", (owner_user_id, project_id, max(1, min(limit, 101)), max(0, offset))).fetchall()
        return [dict(row) for row in rows]

    def update_project_todo(self, *, owner_user_id: str, project_id: str, todo_id: str, status: str) -> dict[str, Any]:
        if status not in {"pending", "completed", "cancelled"}:
            raise ValueError("project_todo_status_invalid")
        with self._connect() as conn:
            cursor = conn.execute("UPDATE v2_project_todos SET status=?, updated_at=? WHERE todo_id=? AND owner_user_id=? AND project_id=?", (status, _now_iso(), todo_id, owner_user_id, project_id))
            if cursor.rowcount != 1:
                raise KeyError("project_todo_not_found")
            row = conn.execute("SELECT todo_id, owner_user_id, project_id, title, status, created_at, updated_at FROM v2_project_todos WHERE todo_id=? AND owner_user_id=? AND project_id=?", (todo_id, owner_user_id, project_id)).fetchone()
        if row is None or row["status"] != status:
            raise RuntimeError("project_todo_readback_failed")
        return dict(row)

    def project_tasks_page(self, *, owner_user_id: str, project_id: str, limit: int = 50, offset: int = 0) -> list[ScheduledTaskRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM v2_scheduled_tasks WHERE owner_user_id=? AND project_id=? "
                "ORDER BY created_at DESC, scheduled_task_id DESC LIMIT ? OFFSET ?",
                (owner_user_id, project_id, max(1, min(limit, 101)), max(0, offset)),
            ).fetchall()
        return [task for row in rows if (task := _task_from_row(row)) is not None]

    def project_executions_page(self, *, owner_user_id: str, project_id: str, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT e.*, t.name AS task_name FROM v2_scheduled_task_executions e "
                "JOIN v2_scheduled_tasks t ON t.scheduled_task_id=e.scheduled_task_id "
                "WHERE t.owner_user_id=? AND t.project_id=? AND e.project_id=t.project_id "
                "ORDER BY e.started_at DESC, e.run_id DESC LIMIT ? OFFSET ?",
                (owner_user_id, project_id, max(1, min(limit, 101)), max(0, offset)),
            ).fetchall()
        return [{"run_id": row["run_id"], "scheduled_task_id": row["scheduled_task_id"],
                 "task_name": row["task_name"], "status": row["status"], "started_at": row["started_at"],
                 "finished_at": row["finished_at"]} for row in rows]

    def due_tasks(self, *, now: datetime | None = None) -> list[ScheduledTaskRecord]:
        current = _as_utc(now or _now_utc()).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM v2_scheduled_tasks
                WHERE status = 'active' AND job_kind != ?
                  AND next_run_at IS NOT NULL
                  AND next_run_at <= ?
                ORDER BY next_run_at, created_at
                """,
                (OWNER_TELEGRAM_REMINDER, current),
            ).fetchall()
        return [_task_from_row(row) for row in rows if _task_from_row(row) is not None]

    def pause_task(self, scheduled_task_id: str) -> ScheduledTaskRecord:
        task = self._require_task(scheduled_task_id)
        if task.status != "active":
            raise ValueError("scheduled_task_not_active")
        return self._set_status(scheduled_task_id, "paused", clear_next=True)

    def resume_task(self, scheduled_task_id: str, *, now: datetime | None = None) -> ScheduledTaskRecord:
        task = self._require_task(scheduled_task_id)
        if task.status != "paused":
            raise ValueError("scheduled_task_not_paused")
        next_run_at = compute_next_run_at(schedule=task.schedule, timezone_name=task.timezone, after=now or _now_utc())
        updated = _replace_task(task, status="active", next_run_at=next_run_at, updated_at=_now_iso())
        self._save_task(updated)
        return updated

    def cancel_task(self, scheduled_task_id: str) -> ScheduledTaskRecord:
        return self._set_status(scheduled_task_id, "cancelled", clear_next=True)

    def update_task(
        self,
        scheduled_task_id: str,
        *,
        name: str | None = None,
        prompt: str | None = None,
        origin_channel: dict[str, Any] | None = None,
    ) -> ScheduledTaskRecord:
        task = self._require_task(scheduled_task_id)
        if task.status not in {"active", "paused"}:
            raise ValueError("scheduled_task_not_editable")
        name_value = str(task.name if name is None else name or "").strip()
        prompt_value = str(task.prompt if prompt is None else prompt or "").strip()
        if not name_value:
            raise ValueError("scheduled_task_name_required")
        if not prompt_value:
            raise ValueError("scheduled_task_prompt_required")
        updated = _replace_task(
            task,
            name=name_value,
            prompt=prompt_value,
            origin_channel=dict(origin_channel) if origin_channel is not None else task.origin_channel,
            updated_at=_now_iso(),
        )
        self._save_task(updated)
        return updated

    def delete_task(self, scheduled_task_id: str) -> bool:
        task = self._require_task(scheduled_task_id)
        with self._connect() as conn:
            conn.execute("DELETE FROM v2_scheduled_task_executions WHERE scheduled_task_id = ?", (task.scheduled_task_id,))
            return conn.execute("DELETE FROM v2_scheduled_tasks WHERE scheduled_task_id = ?", (task.scheduled_task_id,)).rowcount == 1

    def complete_task(self, scheduled_task_id: str, *, last_run_at: str | None = None) -> ScheduledTaskRecord:
        task = self._require_task(scheduled_task_id)
        updated = _replace_task(
            task,
            status="completed",
            next_run_at=None,
            last_run_at=last_run_at or _now_iso(),
            updated_at=_now_iso(),
        )
        self._save_task(updated)
        return updated

    def mark_failed(self, scheduled_task_id: str, *, error: str) -> ScheduledTaskRecord:
        _ = error
        return self._set_status(scheduled_task_id, "failed", clear_next=True)

    def update_after_run(
        self,
        task: ScheduledTaskRecord,
        *,
        now: datetime,
    ) -> ScheduledTaskRecord:
        run_at = _as_utc(now).isoformat()
        if str(task.schedule.get("kind") or "") == "once":
            return self.complete_task(task.scheduled_task_id, last_run_at=run_at)
        next_run_at = compute_next_run_at(schedule=task.schedule, timezone_name=task.timezone, after=now)
        updated = _replace_task(
            task,
            last_run_at=run_at,
            next_run_at=next_run_at,
            status="active" if next_run_at else "completed",
            updated_at=_now_iso(),
        )
        self._save_task(updated)
        return updated

    def record_execution(
        self,
        *,
        scheduled_task_id: str,
        run_id: str,
        status: ExecutionStatus,
        queued_message_id: str | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
        error: str = "",
    ) -> ScheduledTaskExecutionRecord:
        task = self._require_task(scheduled_task_id)
        record = ScheduledTaskExecutionRecord(
            scheduled_task_id=str(scheduled_task_id or "").strip(),
            project_id=task.project_id,
            run_id=str(run_id or "").strip(),
            status=_normalize_execution_status(status),
            queued_message_id=str(queued_message_id or "").strip() or None,
            started_at=started_at or _now_iso(),
            finished_at=finished_at,
            error=str(error or "").strip(),
            occurrence_key=f"{str(scheduled_task_id or '').strip()}:{str(run_id or '').strip()}",
            attempt_count=1,
            last_error=str(error or "").strip(),
            created_at=started_at or _now_iso(),
            updated_at=finished_at or _now_iso(),
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO v2_scheduled_task_executions (
                  scheduled_task_id, project_id, occurrence_key, run_id, status, queued_message_id,
                  started_at, finished_at, error, attempt_count, last_error, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.scheduled_task_id,
                    record.project_id,
                    record.occurrence_key,
                    record.run_id,
                    record.status,
                    record.queued_message_id,
                    record.started_at,
                    record.finished_at,
                    record.error,
                    record.attempt_count,
                    record.last_error,
                    record.created_at,
                    record.updated_at,
                ),
            )
        return record

    def list_executions(self, *, scheduled_task_id: str, limit: int = 100) -> list[ScheduledTaskExecutionRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM v2_scheduled_task_executions
                WHERE scheduled_task_id = ?
                ORDER BY started_at DESC
                LIMIT ?
                """,
                (str(scheduled_task_id or "").strip(), max(1, min(int(limit), 1000))),
            ).fetchall()
        return [_execution_from_row(row) for row in rows if _execution_from_row(row) is not None]

    def agenda_executions(self, *, scheduled_task_id: str, start_at: str, end_at: str) -> list[ScheduledTaskExecutionRecord]:
        # Canonical occurrence keys contain the scheduled timestamp after the stable ID.
        # Legacy keys have no timestamp; their started_at is an explicitly labelled fallback.
        prefix = str(scheduled_task_id) + ":"
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT * FROM v2_scheduled_task_executions
                   WHERE scheduled_task_id = ? AND
                   julianday(COALESCE(CASE WHEN substr(occurrence_key, 1, ?) = ?
                     AND julianday(substr(occurrence_key, ?)) IS NOT NULL
                     THEN substr(occurrence_key, ?) END, started_at)) >= julianday(?) AND
                   julianday(COALESCE(CASE WHEN substr(occurrence_key, 1, ?) = ?
                     AND julianday(substr(occurrence_key, ?)) IS NOT NULL
                     THEN substr(occurrence_key, ?) END, started_at)) < julianday(?)
                   ORDER BY started_at LIMIT 501""",
                (scheduled_task_id, len(prefix), prefix, len(prefix) + 1, len(prefix) + 1, start_at,
                 len(prefix), prefix, len(prefix) + 1, len(prefix) + 1, end_at),
            ).fetchall()
        return [_execution_from_row(row) for row in rows]

    def telegram_reminder_execution_status(self, task: ScheduledTaskRecord) -> ExecutionStatus | None:
        """Read delivery evidence for a one-time reminder handled outside the scheduler."""
        if (task.job_kind != OWNER_TELEGRAM_REMINDER or task.job_version != 1
                or task.delivery_mode != "direct" or task.schedule.get("kind") != "once"):
            return None
        with self._connect() as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_telegram_replies'").fetchone():
                return None
            reply = conn.execute(
                """SELECT status FROM v2_owner_telegram_replies
                   WHERE message_id=? AND owner_id=?
                     AND (status!='provider_accepted' OR trim(reply_provider_message_id)!='')""",
                (task.scheduled_task_id, task.owner_user_id),
            ).fetchone()
        if reply is None:
            return None
        if reply["status"] == "provider_accepted":
            return "delivered"
        if reply["status"] == "started_unconfirmed":
            return "unconfirmed"
        if reply["status"] == "pending" and task.status == "active":
            return "pending"
        return None

    def matches_queued_occurrence(self, *, occurrence_key: str, scheduled_task_id: str, message_id: str, owner_user_id: str, allow_terminal: bool = False) -> bool:
        """Authenticate an automation envelope against its durable occurrence."""
        if not all((occurrence_key, scheduled_task_id, message_id, owner_user_id)):
            return False
        with self._connect() as conn:
            row = conn.execute(
                """SELECT e.status, e.queued_message_id FROM v2_scheduled_task_executions e
                   JOIN v2_scheduled_tasks t ON t.scheduled_task_id=e.scheduled_task_id
                   WHERE e.occurrence_key=? AND e.scheduled_task_id=? AND t.owner_user_id=?""",
                (occurrence_key, scheduled_task_id, owner_user_id),
            ).fetchone()
        if row is None:
            return False
        allowed = {"enqueued", "processing", "response_pending", "unconfirmed"}
        if allow_terminal:
            allowed.update({"failed", "delivery_failed", "delivered"})
        return ((row["status"] in allowed and str(row["queued_message_id"] or "") == message_id) or
                (row["status"] == "claimed" and message_id == f"scheduled:{occurrence_key}"))

    def occurrence_belongs_to_schedule(self, *, occurrence_key: str, scheduled_task_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT status FROM v2_scheduled_task_executions WHERE occurrence_key=? AND scheduled_task_id=?",
                (occurrence_key, scheduled_task_id),
            ).fetchone()
        return row is not None and row["status"] not in {"cancelled", "failed", "delivery_failed"}

    def claim_due_occurrences(
        self,
        *,
        worker_id: str,
        now: datetime | None = None,
        lease_seconds: float = 30.0,
        limit: int = 20,
    ) -> list[ScheduledOccurrence]:
        current = _as_utc(now or _now_utc())
        now_text = current.isoformat()
        lease_until = (current + timedelta(seconds=max(1.0, float(lease_seconds)))).isoformat()
        owner = str(worker_id or "").strip()
        if not owner:
            raise ValueError("scheduled_worker_id_required")
        claimed: list[ScheduledOccurrence] = []
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                """
                SELECT * FROM v2_scheduled_tasks
                WHERE status = 'active' AND job_kind != ? AND next_run_at IS NOT NULL AND next_run_at <= ?
                ORDER BY next_run_at, created_at LIMIT ?
                """,
                (OWNER_TELEGRAM_REMINDER, now_text, max(1, min(int(limit), 100))),
            ).fetchall()
            for row in rows:
                task = _task_from_row(row)
                if task is None or not task.next_run_at:
                    continue
                scheduled_run_at = str(task.next_run_at)
                occurrence_key = f"{task.scheduled_task_id}:{scheduled_run_at}"
                run_id = f"scheduled_run_{hashlib.sha256(occurrence_key.encode()).hexdigest()[:16]}"
                existing = conn.execute(
                    "SELECT * FROM v2_scheduled_task_executions WHERE occurrence_key = ?",
                    (occurrence_key,),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO v2_scheduled_task_executions (
                          scheduled_task_id, project_id, occurrence_key, run_id, status, queued_message_id,
                          started_at, finished_at, error, attempt_count, lease_owner,
                          lease_expires_at, next_attempt_at, response_outbox_id, last_error,
                          created_at, updated_at
                        ) VALUES (?, ?, ?, ?, 'pending', '', ?, '', '', 0, '', '', '', '', '', ?, ?)
                        """,
                        (task.scheduled_task_id, task.project_id, occurrence_key, run_id, now_text, now_text, now_text),
                    )
                    existing = conn.execute(
                        "SELECT * FROM v2_scheduled_task_executions WHERE occurrence_key = ?",
                        (occurrence_key,),
                    ).fetchone()
                status = str(existing["status"] or "")
                expired = str(existing["lease_expires_at"] or "") <= now_text
                if status in {"delivered", "completed", "failed", "delivery_failed", "unconfirmed", "cancelled", "enqueued", "response_pending"}:
                    continue
                if status == "claimed" and not expired and str(existing["lease_owner"] or "") != owner:
                    continue
                attempt = int(existing["attempt_count"] or 0) + 1
                conn.execute(
                    """
                    UPDATE v2_scheduled_task_executions
                    SET status = 'claimed', attempt_count = ?, lease_owner = ?, lease_expires_at = ?,
                        next_attempt_at = '', updated_at = ?, last_error = ''
                    WHERE occurrence_key = ?
                    """,
                    (attempt, owner, lease_until, now_text, occurrence_key),
                )
                gaps: list[str] = []
                updated_task = task
                if str(task.schedule.get("kind") or "") == "once":
                    updated_task = _replace_task(task, next_run_at=None)
                else:
                    updated_task = _replace_task(
                        task,
                        next_run_at=compute_next_run_at(
                            schedule=task.schedule,
                            timezone_name=task.timezone,
                            after=current, on_gap=gaps.append,
                        ),
                    )
                self._write_schedule_gaps(conn, task, gaps)
                self._save_task_connection(conn, updated_task)
                claimed.append(
                    ScheduledOccurrence(
                        task=task,
                        occurrence_key=occurrence_key,
                        run_id=run_id,
                        scheduled_run_at=scheduled_run_at,
                        attempt_count=attempt,
                        lease_owner=owner,
                        lease_expires_at=lease_until,
                    )
                )
            conn.commit()
        return claimed

    def claim_retry_occurrences(
        self,
        *,
        worker_id: str,
        now: datetime | None = None,
        lease_seconds: float = 30.0,
        limit: int = 20,
    ) -> list[ScheduledOccurrence]:
        current = _as_utc(now or _now_utc())
        now_text = current.isoformat()
        lease_until = (current + timedelta(seconds=max(1.0, float(lease_seconds)))).isoformat()
        owner = str(worker_id or "").strip()
        claimed: list[ScheduledOccurrence] = []
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                """
                SELECT e.occurrence_key, e.run_id, e.attempt_count, e.lease_expires_at,
                       e.status AS execution_status, t.*
                FROM v2_scheduled_task_executions e
                JOIN v2_scheduled_tasks t ON t.scheduled_task_id = e.scheduled_task_id
                WHERE e.status = 'retry_wait' AND e.next_attempt_at != '' AND e.next_attempt_at <= ?
                ORDER BY e.next_attempt_at LIMIT ?
                """,
                (now_text, max(1, min(int(limit), 100))),
            ).fetchall()
            for row in rows:
                if str(row["lease_expires_at"] or "") > now_text:
                    continue
                task = _task_from_row(row)
                if task is None:
                    continue
                attempt = int(row["attempt_count"] or 0) + 1
                conn.execute(
                    """
                    UPDATE v2_scheduled_task_executions
                    SET status = 'claimed', attempt_count = ?, lease_owner = ?, lease_expires_at = ?,
                        next_attempt_at = '', updated_at = ?
                    WHERE occurrence_key = ? AND status = 'retry_wait'
                    """,
                    (attempt, owner, lease_until, now_text, str(row["occurrence_key"])),
                )
                claimed.append(
                    ScheduledOccurrence(
                        task=task,
                        occurrence_key=str(row["occurrence_key"]),
                        run_id=str(row["run_id"]),
                        scheduled_run_at=str(row["occurrence_key"])[len(task.scheduled_task_id) + 1:],
                        attempt_count=attempt,
                        lease_owner=owner,
                        lease_expires_at=lease_until,
                    )
                )
            conn.commit()
        return claimed

    def claim_expired_occurrences(
        self,
        *,
        worker_id: str,
        now: datetime | None = None,
        lease_seconds: float = 30.0,
        limit: int = 20,
    ) -> list[ScheduledOccurrence]:
        current = _as_utc(now or _now_utc())
        now_text = current.isoformat()
        lease_until = (current + timedelta(seconds=max(1.0, float(lease_seconds)))).isoformat()
        owner = str(worker_id or "").strip()
        if not owner:
            raise ValueError("scheduled_worker_id_required")
        claimed: list[ScheduledOccurrence] = []
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                """
                SELECT e.occurrence_key, e.run_id, e.attempt_count, e.lease_expires_at,
                       e.status AS execution_status, t.*
                FROM v2_scheduled_task_executions e
                JOIN v2_scheduled_tasks t ON t.scheduled_task_id = e.scheduled_task_id
                WHERE e.status = 'claimed'
                  AND e.lease_expires_at != ''
                  AND e.lease_expires_at <= ?
                ORDER BY e.lease_expires_at LIMIT ?
                """,
                (now_text, max(1, min(int(limit), 100))),
            ).fetchall()
            for row in rows:
                task = _task_from_row(row)
                if task is None:
                    continue
                attempt = int(row["attempt_count"] or 0) + 1
                cursor = conn.execute(
                    """
                    UPDATE v2_scheduled_task_executions
                    SET status = 'claimed', attempt_count = ?, lease_owner = ?, lease_expires_at = ?,
                        next_attempt_at = '', updated_at = ?, last_error = ''
                    WHERE occurrence_key = ?
                      AND status = 'claimed'
                      AND lease_expires_at != ''
                      AND lease_expires_at <= ?
                    """,
                    (attempt, owner, lease_until, now_text, str(row["occurrence_key"]), now_text),
                )
                if cursor.rowcount != 1:
                    continue
                claimed.append(
                    ScheduledOccurrence(
                        task=task,
                        occurrence_key=str(row["occurrence_key"]),
                        run_id=str(row["run_id"]),
                        scheduled_run_at=str(row["occurrence_key"])[len(task.scheduled_task_id) + 1:],
                        attempt_count=attempt,
                        lease_owner=owner,
                        lease_expires_at=lease_until,
                    )
                )
            conn.commit()
        return claimed

    def mark_occurrence_enqueued(self, occurrence_key: str, *, worker_id: str, message_id: str) -> bool:
        return self._update_occurrence(
            occurrence_key,
            worker_id=worker_id,
            from_statuses=("claimed",),
            status="enqueued",
            queued_message_id=message_id,
            lease_expires_at="",
        )

    def mark_occurrence_retry(
        self,
        occurrence_key: str,
        *,
        worker_id: str,
        error: str,
        next_attempt_at: str,
    ) -> bool:
        return self._update_occurrence(
            occurrence_key,
            worker_id=worker_id,
            status="retry_wait",
            last_error=error,
            error=error,
            next_attempt_at=next_attempt_at,
            lease_expires_at="",
        )

    def mark_occurrence_delivered(self, occurrence_key: str, *, response_outbox_id: str = "") -> bool:
        return self._finish_occurrence(occurrence_key, status="delivered", response_outbox_id=response_outbox_id)

    def mark_occurrence_completed_without_delivery(self, occurrence_key: str) -> bool:
        return self._finish_occurrence(occurrence_key, status="completed")

    def mark_occurrence_processing_failed(self, occurrence_key: str, *, error: str) -> bool:
        return self._finish_occurrence(occurrence_key, status="failed", error=error)

    def reconcile_terminal_checkpoints(self) -> int:
        """Repair failed or cancelled occurrences after inbound work is no longer runnable.

        The daemon calls this only when queues, checkpoints and schedules share
        the same durable database. Correlated answer deliveries are considered
        active work for the original task as well as the original queue row.
        """
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                """SELECT e.occurrence_key, c.task_state_json
                   , c.status AS checkpoint_status FROM v2_scheduled_task_executions e
                   JOIN v2_task_checkpoints c ON c.task_id=e.queued_message_id
                   WHERE e.status IN ('enqueued', 'processing', 'response_pending', 'unconfirmed') AND c.status IN ('failed', 'cancelled')
                     AND NOT EXISTS (
                       SELECT 1 FROM v2_inbound_messages q
                       WHERE q.status IN ('pending','processing','retry_wait')
                         AND (q.message_id=e.queued_message_id OR
                           (json_valid(q.metadata_json) AND
                            json_extract(q.metadata_json, '$.task_state.task_id')=c.task_id))
                     )"""
            ).fetchall()
            repaired: list[tuple[str, str]] = []
            for row in rows:
                try:
                    state = json.loads(str(row["task_state_json"]))
                except (ValueError, TypeError):
                    continue
                outcome = state.get("outcome") if isinstance(state, dict) else None
                reason = str(outcome.get("reason") or "checkpoint_failed") if isinstance(outcome, dict) else "checkpoint_failed"
                occurrence = str(row["occurrence_key"])
                status = ("cancelled" if row["checkpoint_status"] == "cancelled" else
                          "unconfirmed" if reason == "scheduled_delivery_outcome_unavailable" else "failed")
                if self._update_occurrence(
                    occurrence, connection=conn, from_statuses=("enqueued", "processing", "response_pending", "unconfirmed"), status=status,
                    last_error=reason if status != "cancelled" else "", error=reason if status != "cancelled" else "", lease_owner="", lease_expires_at="",
                ):
                    repaired.append((occurrence, reason))
                    if status != "unconfirmed":
                        conn.execute(
                            """UPDATE v2_scheduled_tasks SET status=?, next_run_at=NULL, updated_at=?
                               WHERE scheduled_task_id=(SELECT scheduled_task_id FROM v2_scheduled_task_executions WHERE occurrence_key=?)
                                 AND status='active' AND json_extract(schedule_json, '$.kind')='once'""",
                            (status, _now_iso(), occurrence),
                        )
        return len(repaired)

    def completed_unreconciled_occurrences(self) -> list[str]:
        """Find completed checkpoints whose original or answer delivery is no longer running."""
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT e.occurrence_key FROM v2_scheduled_task_executions e
                   JOIN v2_task_checkpoints c ON c.task_id=e.queued_message_id
                   WHERE e.status IN ('enqueued','processing') AND c.status='done'
                     AND NOT EXISTS (
                       SELECT 1 FROM v2_inbound_messages q
                       WHERE q.status IN ('pending','processing','retry_wait')
                         AND (q.message_id=e.queued_message_id OR
                           (json_valid(q.metadata_json) AND json_extract(q.metadata_json, '$.task_state.task_id')=c.task_id))
                     )"""
            ).fetchall()
        return [str(row["occurrence_key"]) for row in rows]

    def cancelled_parked_questions(self) -> list[dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT e.occurrence_key, c.task_id,
                          json_extract(c.task_state_json, '$.metadata.pending_question_id') AS question_id
                   FROM v2_scheduled_task_executions e
                   JOIN v2_scheduled_tasks s ON s.scheduled_task_id=e.scheduled_task_id
                   JOIN v2_task_checkpoints c ON c.task_id=e.queued_message_id AND c.owner_id=s.owner_user_id
                   WHERE s.status='cancelled' AND c.status='waiting_user'
                     AND json_valid(c.task_state_json)
                     AND json_extract(c.task_state_json, '$.metadata.occurrence_key')=e.occurrence_key
                     AND json_extract(c.task_state_json, '$.metadata.scheduled_task_id')=s.scheduled_task_id"""
            ).fetchall()
        return [{"occurrence_key": str(row["occurrence_key"]), "task_id": str(row["task_id"]),
                 "question_id": str(row["question_id"] or "")} for row in rows if row["question_id"]]

    def mark_occurrence_processing(self, occurrence_key: str) -> bool:
        return self._update_occurrence(
            occurrence_key,
            from_statuses=("enqueued", "processing"),
            status="processing",
            lease_owner="",
            lease_expires_at="",
        )

    def mark_occurrence_response_pending(
        self,
        occurrence_key: str,
        *,
        response_outbox_id: str = "",
        connection: sqlite3.Connection | None = None,
    ) -> bool:
        return self._update_occurrence(
            occurrence_key,
            from_statuses=("enqueued", "processing", "response_pending"),
            status="response_pending",
            response_outbox_id=str(response_outbox_id or "").strip(),
            lease_owner="",
            lease_expires_at="",
            connection=connection,
        )

    def mark_occurrence_delivery_unconfirmed(self, occurrence_key: str, *, response_outbox_id: str) -> bool:
        """Retain a nonterminal occurrence when the provider outcome is unknown."""
        return self._update_occurrence(
            occurrence_key,
            from_statuses=("claimed", "enqueued", "processing", "response_pending"),
            status="unconfirmed", response_outbox_id=response_outbox_id,
            last_error="delivery_unconfirmed", error="delivery_unconfirmed",
            lease_owner="", lease_expires_at="",
        )

    def mark_question_delivery_confirmed(self, occurrence_key: str, *, response_outbox_id: str) -> bool:
        """Clear uncertainty only for the question whose receipt was confirmed."""
        with self._connect() as conn:
            cursor = conn.execute(
                """UPDATE v2_scheduled_task_executions
                   SET status='processing', response_outbox_id='', error='', last_error='', updated_at=?
                   WHERE occurrence_key=? AND status='unconfirmed' AND response_outbox_id=?""",
                (_now_iso(), occurrence_key, response_outbox_id),
            )
            return cursor.rowcount == 1

    def mark_occurrence_cancelled(self, occurrence_key: str) -> bool:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            updated = self._update_occurrence(
                occurrence_key, connection=conn, from_statuses=("claimed", "enqueued", "processing", "response_pending", "unconfirmed"), status="cancelled",
                last_error="", error="", lease_owner="", lease_expires_at="",
            )
            if updated:
                conn.execute(
                    """UPDATE v2_scheduled_tasks SET status='cancelled', next_run_at=NULL, updated_at=?
                       WHERE scheduled_task_id=(SELECT scheduled_task_id FROM v2_scheduled_task_executions WHERE occurrence_key=?)
                         AND status='active' AND json_extract(schedule_json, '$.kind')='once'""",
                    (_now_iso(), occurrence_key),
                )
            return updated

    def mark_occurrence_failed(self, occurrence_key: str, *, error: str) -> bool:
        return self._finish_occurrence(occurrence_key, status="delivery_failed", error=error)

    def _finish_occurrence(self, occurrence_key: str, *, status: str, error: str = "", response_outbox_id: str = "") -> bool:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            values = {"status": status, "last_error": error, "error": error, "lease_owner": "", "lease_expires_at": ""}
            if response_outbox_id:
                values["response_outbox_id"] = response_outbox_id
            updated = self._update_occurrence(
                occurrence_key, connection=conn,
                from_statuses=("claimed", "enqueued", "processing", "response_pending", "unconfirmed"), **values,
            )
            if updated:
                now = _now_iso()
                conn.execute(
                    """UPDATE v2_scheduled_tasks SET status=?, next_run_at=NULL, updated_at=?,
                         last_run_at=CASE WHEN ? IN ('delivered', 'completed') THEN ? ELSE last_run_at END
                       WHERE scheduled_task_id=(SELECT scheduled_task_id FROM v2_scheduled_task_executions WHERE occurrence_key=?)
                         AND status='active' AND json_extract(schedule_json, '$.kind')='once'""",
                    ("completed" if status in {"delivered", "completed"} else "failed", now, status, now, occurrence_key),
                )
            return updated

    def _update_occurrence(
        self,
        occurrence_key: str,
        *,
        worker_id: str = "",
        connection: sqlite3.Connection | None = None,
        from_statuses: tuple[str, ...] = (),
        **values: Any,
    ) -> bool:
        allowed = {
            "status", "queued_message_id", "lease_expires_at", "lease_owner", "last_error",
            "error", "next_attempt_at", "response_outbox_id",
        }
        updates = {key: value for key, value in values.items() if key in allowed}
        updates["updated_at"] = _now_iso()
        assignments = ", ".join(f"{key} = ?" for key in updates)
        params = list(updates.values()) + [str(occurrence_key or "").strip()]
        where = "occurrence_key = ?"
        if worker_id:
            where += " AND lease_owner = ?"
            params.append(str(worker_id).strip())
        if from_statuses:
            where += " AND status IN (" + ", ".join("?" for _ in from_statuses) + ")"
            params.extend(from_statuses)
        if connection is not None:
            cursor = connection.execute(
                f"UPDATE v2_scheduled_task_executions SET {assignments} WHERE {where}",
                tuple(params),
            )
            return cursor.rowcount == 1
        with self._connect() as conn:
            cursor = conn.execute(
                f"UPDATE v2_scheduled_task_executions SET {assignments} WHERE {where}",
                tuple(params),
            )
        return cursor.rowcount == 1

    def _set_status(self, scheduled_task_id: str, status: ScheduledTaskStatus, *, clear_next: bool) -> ScheduledTaskRecord:
        task = self._require_task(scheduled_task_id)
        updated = _replace_task(
            task,
            status=_normalize_status(status),
            next_run_at=None if clear_next else task.next_run_at,
            updated_at=_now_iso(),
        )
        self._save_task(updated)
        return updated

    def _require_task(self, scheduled_task_id: str) -> ScheduledTaskRecord:
        task = self.get_task(scheduled_task_id)
        if task is None:
            raise KeyError(f"scheduled_task_not_found: {scheduled_task_id}")
        return task

    def _save_task(self, task: ScheduledTaskRecord) -> None:
        with self._connect() as conn:
            self._save_task_connection(conn, task)

    def _save_task_connection(self, conn: sqlite3.Connection, task: ScheduledTaskRecord) -> None:
        conn.execute(
                """
                UPDATE v2_scheduled_tasks SET
                  owner_user_id = ?,
                  project_id = ?,
                  name = ?,
                  description = ?,
                  prompt = ?,
                  schedule_json = ?,
                  origin_channel_json = ?,
                  timezone = ?,
                  status = ?,
                  next_run_at = ?,
                  last_run_at = ?,
                  created_at = ?,
                  updated_at = ?
                WHERE scheduled_task_id = ?
                """,
                (
                    task.owner_user_id,
                    task.project_id,
                    task.name,
                    task.description,
                    task.prompt,
                    json.dumps(task.schedule, sort_keys=True),
                    json.dumps(task.origin_channel, sort_keys=True),
                    task.timezone,
                    task.status,
                    task.next_run_at,
                    task.last_run_at,
                    task.created_at,
                    task.updated_at,
                    task.scheduled_task_id,
                ),
            )

    def _write_schedule_gaps(self, conn: sqlite3.Connection, task: ScheduledTaskRecord, gaps: list[str]) -> None:
        conn.executemany(
            "INSERT OR IGNORE INTO v2_scheduled_task_gaps VALUES (?, ?, ?, 'nonexistent_local_time')",
            [(task.scheduled_task_id, value, task.timezone) for value in gaps])

    def list_schedule_gaps(self, scheduled_task_id: str, *, owner_user_id: str) -> list[dict[str, str]]:
        if self.get_task_for_owner(scheduled_task_id, owner_user_id=owner_user_id) is None:
            raise PermissionError("scheduled_task_owner_required")
        with self._connect() as conn:
            return [dict(row) for row in conn.execute(
                "SELECT * FROM v2_scheduled_task_gaps WHERE scheduled_task_id=? ORDER BY local_time", (scheduled_task_id,))]

    def _connect(self) -> sqlite3.Connection:
        if self._memory_connection is not None:
            return _ConnectionProxy(self._memory_connection, self._memory_lock)
        path = Path(self.db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return connect_database(path)

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS v2_project_todos (
                  todo_id TEXT PRIMARY KEY, owner_user_id TEXT NOT NULL, project_id TEXT NOT NULL,
                  title TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('pending','completed','cancelled')),
                  idempotency_key TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                  UNIQUE(owner_user_id, project_id, idempotency_key)
                ) STRICT;
                CREATE INDEX IF NOT EXISTS idx_v2_project_todos_owner_project ON v2_project_todos(owner_user_id, project_id, created_at);
                CREATE TABLE IF NOT EXISTS v2_scheduled_task_gaps (
                  scheduled_task_id TEXT NOT NULL, local_time TEXT NOT NULL,
                  timezone TEXT NOT NULL, reason TEXT NOT NULL,
                  PRIMARY KEY(scheduled_task_id, local_time)
                ) STRICT;
                CREATE TABLE IF NOT EXISTS v2_scheduled_tasks (
                  scheduled_task_id TEXT PRIMARY KEY,
                  owner_user_id TEXT NOT NULL,
                  project_id TEXT NOT NULL DEFAULT '',
                  name TEXT NOT NULL,
                  description TEXT NOT NULL DEFAULT '',
                  prompt TEXT NOT NULL,
                  schedule_json TEXT NOT NULL,
                  origin_channel_json TEXT NOT NULL DEFAULT '{}',
                  timezone TEXT NOT NULL,
                  status TEXT NOT NULL,
                  next_run_at TEXT,
                  last_run_at TEXT,
                  created_at TEXT NOT NULL,
                  updated_at TEXT NOT NULL,
                  delivery_mode TEXT NOT NULL DEFAULT 'pdca',
                  idempotency_key TEXT NOT NULL DEFAULT '',
                  CHECK (status IN ('active', 'paused', 'completed', 'cancelled', 'failed'))
                ) STRICT;

                CREATE INDEX IF NOT EXISTS idx_v2_scheduled_tasks_due
                  ON v2_scheduled_tasks (status, next_run_at);

                CREATE INDEX IF NOT EXISTS idx_v2_scheduled_tasks_owner_project
                  ON v2_scheduled_tasks (owner_user_id, project_id, status);

                CREATE TABLE IF NOT EXISTS v2_scheduled_task_executions (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  scheduled_task_id TEXT NOT NULL,
                  project_id TEXT NOT NULL DEFAULT '',
                  occurrence_key TEXT NOT NULL DEFAULT '',
                  run_id TEXT NOT NULL,
                  status TEXT NOT NULL,
                  queued_message_id TEXT,
                  started_at TEXT NOT NULL,
                  finished_at TEXT,
                  error TEXT NOT NULL DEFAULT '',
                  attempt_count INTEGER NOT NULL DEFAULT 0,
                  lease_owner TEXT NOT NULL DEFAULT '',
                  lease_expires_at TEXT NOT NULL DEFAULT '',
                  next_attempt_at TEXT NOT NULL DEFAULT '',
                  response_outbox_id TEXT NOT NULL DEFAULT '',
                  last_error TEXT NOT NULL DEFAULT '',
                  created_at TEXT NOT NULL DEFAULT '',
                  updated_at TEXT NOT NULL DEFAULT '',
                  CHECK (status IN ('pending', 'claimed', 'enqueued', 'processing', 'response_pending', 'retry_wait', 'delivered', 'failed', 'delivery_failed', 'unconfirmed', 'cancelled', 'completed'))
                ) STRICT;

                CREATE INDEX IF NOT EXISTS idx_v2_scheduled_task_executions_task
                  ON v2_scheduled_task_executions (scheduled_task_id, started_at);
                """
            )
            for name, definition in [("job_kind", "TEXT NOT NULL DEFAULT 'prompt'"),
                                     ("job_version", "INTEGER NOT NULL DEFAULT 1"),
                                     ("payload_json", "TEXT NOT NULL DEFAULT '{}'" )]:
                if name not in {str(r[1]) for r in conn.execute("PRAGMA table_info(v2_scheduled_tasks)")}:
                    conn.execute(f"ALTER TABLE v2_scheduled_tasks ADD COLUMN {name} {definition}")
            columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(v2_scheduled_tasks)").fetchall()}
            if "origin_channel_json" not in columns:
                conn.execute(
                    "ALTER TABLE v2_scheduled_tasks ADD COLUMN origin_channel_json TEXT NOT NULL DEFAULT '{}'"
                )
            if "delivery_mode" not in columns:
                conn.execute("ALTER TABLE v2_scheduled_tasks ADD COLUMN delivery_mode TEXT NOT NULL DEFAULT 'pdca'")
            if "idempotency_key" not in columns:
                conn.execute("ALTER TABLE v2_scheduled_tasks ADD COLUMN idempotency_key TEXT NOT NULL DEFAULT ''")
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_v2_scheduled_tasks_idempotency "
                "ON v2_scheduled_tasks(idempotency_key) WHERE idempotency_key!=''"
            )
            execution_columns = {
                str(row[1]) for row in conn.execute("PRAGMA table_info(v2_scheduled_task_executions)").fetchall()
            }
            if "occurrence_key" not in execution_columns:
                conn.execute("ALTER TABLE v2_scheduled_task_executions RENAME TO v2_scheduled_task_executions_legacy")
                conn.executescript(
                    """
                    CREATE TABLE v2_scheduled_task_executions (
                      id INTEGER PRIMARY KEY AUTOINCREMENT,
                      scheduled_task_id TEXT NOT NULL,
                      project_id TEXT NOT NULL DEFAULT '',
                      occurrence_key TEXT NOT NULL DEFAULT '',
                      run_id TEXT NOT NULL,
                      status TEXT NOT NULL,
                      queued_message_id TEXT,
                      started_at TEXT NOT NULL,
                      finished_at TEXT,
                      error TEXT NOT NULL DEFAULT '',
                      attempt_count INTEGER NOT NULL DEFAULT 0,
                      lease_owner TEXT NOT NULL DEFAULT '',
                      lease_expires_at TEXT NOT NULL DEFAULT '',
                      next_attempt_at TEXT NOT NULL DEFAULT '',
                      response_outbox_id TEXT NOT NULL DEFAULT '',
                      last_error TEXT NOT NULL DEFAULT '',
                      created_at TEXT NOT NULL DEFAULT '',
                      updated_at TEXT NOT NULL DEFAULT '',
                      CHECK (status IN ('pending', 'claimed', 'enqueued', 'processing', 'response_pending', 'retry_wait', 'delivered', 'failed', 'delivery_failed'))
                    ) STRICT;
                    """
                )
                conn.execute(
                    """
                    INSERT INTO v2_scheduled_task_executions (
                      scheduled_task_id, project_id, occurrence_key, run_id, status, queued_message_id,
                      started_at, finished_at, error, attempt_count, created_at, updated_at
                    )
                    SELECT scheduled_task_id, '', scheduled_task_id || ':' || run_id, run_id,
                           CASE status WHEN 'queued' THEN 'enqueued' ELSE 'failed' END,
                           queued_message_id, started_at, finished_at, error, 1, started_at,
                           COALESCE(finished_at, started_at)
                    FROM v2_scheduled_task_executions_legacy
                    """
                )
                conn.execute("DROP TABLE v2_scheduled_task_executions_legacy")
                execution_columns.add("project_id")
            if "project_id" not in execution_columns:
                conn.execute("ALTER TABLE v2_scheduled_task_executions ADD COLUMN project_id TEXT NOT NULL DEFAULT ''")
            _migrate_execution_status_check(conn)
            conn.execute(
                """
                UPDATE v2_scheduled_task_executions
                SET project_id=COALESCE(
                  (SELECT project_id FROM v2_scheduled_tasks t
                   WHERE t.scheduled_task_id=v2_scheduled_task_executions.scheduled_task_id),
                  ''
                )
                WHERE project_id=''
                """
            )
            conn.execute(
                "DELETE FROM v2_scheduled_task_executions WHERE occurrence_key!='' AND id NOT IN (SELECT MAX(id) FROM v2_scheduled_task_executions WHERE occurrence_key!='' GROUP BY occurrence_key)"
            )
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_v2_scheduled_task_executions_occurrence ON v2_scheduled_task_executions(occurrence_key) WHERE occurrence_key!=''"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_v2_scheduled_task_executions_project ON v2_scheduled_task_executions(project_id,started_at)"
            )


def _migrate_execution_status_check(conn: sqlite3.Connection) -> None:
    row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='v2_scheduled_task_executions'").fetchone()
    sql = str(row[0] or "") if row else ""
    if all(value in sql for value in ("'unconfirmed'", "'cancelled'", "'completed'")):
        return
    if "'delivery_failed'" not in sql:
        raise RuntimeError("scheduled_execution_schema_unrecognized")
    missing = [value for value in ("unconfirmed", "cancelled", "completed") if f"'{value}'" not in sql]
    new_sql = sql.replace("'delivery_failed'", "'delivery_failed'" + "".join(f", '{value}'" for value in missing), 1)
    conn.execute("SAVEPOINT scheduled_execution_status_migration")
    conn.execute("ALTER TABLE v2_scheduled_task_executions RENAME TO v2_scheduled_task_executions_status_legacy")
    conn.execute(new_sql)
    conn.execute("INSERT INTO v2_scheduled_task_executions SELECT * FROM v2_scheduled_task_executions_status_legacy")
    conn.execute("DROP TABLE v2_scheduled_task_executions_status_legacy")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_v2_scheduled_task_executions_task ON v2_scheduled_task_executions (scheduled_task_id, started_at)")
    conn.execute("RELEASE scheduled_execution_status_migration")


class ScheduledTaskRunner:
    """Queues due v2 scheduled tasks back into the normal message queue."""

    def __init__(self, *, store: ScheduledTaskStore, messages: Any, memory_session_resolver: Any | None = None) -> None:
        self.store = store
        self.channel = CommunicationChannel(messages)
        self.memory_session_resolver = memory_session_resolver

    def run_due_once(self, *, now: datetime | None = None) -> list[dict[str, Any]]:
        current = now or _now_utc()
        outcomes: list[dict[str, Any]] = []
        for task in self.store.due_tasks(now=current):
            outcomes.append(self._queue_task(task, now=current))
        return outcomes

    def _queue_task(self, task: ScheduledTaskRecord, *, now: datetime) -> dict[str, Any]:
        if task.job_kind != "prompt" or task.job_version != 1:
            raise ValueError("typed_job_requires_scheduled_worker")
        run_id = f"scheduled_run_{uuid4().hex[:16]}"
        started_at = _now_iso()
        try:
            queued = self.channel.queue_message(
                prompt=task.prompt,
                user=task.owner_user_id,
                project_id=task.project_id,
                memory_session_id=(str(self.memory_session_resolver(task.project_id, task.scheduled_task_id, task.owner_user_id) or "") if callable(self.memory_session_resolver) else ""),
                metadata={
                    "source": "scheduled_task",
                    "scheduled_task_id": task.scheduled_task_id,
                    "project_id": task.project_id,
                    "scheduled_run_id": run_id,
                    "occurrence_key": f"{task.scheduled_task_id}:{run_id}",
                    "delivery_mode": task.delivery_mode,
                    "channel": dict(task.origin_channel),
                },
            )
            self.store.record_execution(
                scheduled_task_id=task.scheduled_task_id,
                run_id=run_id,
                status="queued",
                queued_message_id=queued.message_id,
                started_at=started_at,
                finished_at=_now_iso(),
            )
            updated = self.store.update_after_run(task, now=now)
            return {
                "scheduled_task_id": task.scheduled_task_id,
                "project_id": task.project_id,
                "run_id": run_id,
                "status": "queued",
                "queued_message_id": queued.message_id,
                "next_run_at": updated.next_run_at,
            }
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self.store.record_execution(
                scheduled_task_id=task.scheduled_task_id,
                run_id=run_id,
                status="error",
                started_at=started_at,
                finished_at=_now_iso(),
                error=error,
            )
            return {
                "scheduled_task_id": task.scheduled_task_id,
                "project_id": task.project_id,
                "run_id": run_id,
                "status": "error",
                "error": error,
            }


def compute_next_run_at(*, schedule: dict[str, Any], timezone_name: str, after: datetime,
                        on_gap: Callable[[str], None] | None = None) -> str | None:
    kind = str(schedule.get("kind") or "").strip()
    if kind == "once":
        run_at = _parse_datetime(str(schedule.get("run_at") or ""), timezone_name=timezone_name)
        if run_at is None:
            return None
        return _as_utc(run_at).isoformat()
    if kind != "rrule":
        return None
    rrule_value = str(schedule.get("rrule") or "").strip()
    if not rrule_value:
        return None
    tz = ZoneInfo(_normalize_timezone(timezone_name))
    dtstart = _parse_datetime(str(schedule.get("dtstart") or ""), timezone_name=timezone_name)
    if dtstart is None:
        dtstart = _as_utc(after).astimezone(tz)
    else:
        dtstart = dtstart.astimezone(tz)
    rule = rrulestr(rrule_value, dtstart=dtstart)
    next_local = rule.after(_as_utc(after).astimezone(tz), inc=False)
    while next_local is not None:
        candidate = next_local.replace(fold=0)
        utc = _as_utc(candidate)
        roundtrip = utc.astimezone(tz)
        if (roundtrip.replace(tzinfo=None) == candidate.replace(tzinfo=None)
                and utc > _as_utc(after)):
            return utc.isoformat()
        if roundtrip.replace(tzinfo=None) != candidate.replace(tzinfo=None) and on_gap is not None:
            on_gap(candidate.isoformat())
        next_local = rule.after(next_local, inc=False)
    return None


def schedule_summary(schedule: dict[str, Any]) -> str:
    kind = str(schedule.get("kind") or "").strip()
    if kind == "once":
        return f"once at {schedule.get('run_at')}"
    if kind == "rrule":
        return f"rrule {schedule.get('rrule')}"
    return kind or "unknown"


class _ConnectionProxy:
    def __init__(self, conn: sqlite3.Connection, lock: Any) -> None:
        self._conn, self._lock = conn, lock

    def __enter__(self) -> sqlite3.Connection:
        self._lock.acquire()
        return self._conn

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        try:
            if exc_type is None:
                self._conn.commit()
            else:
                self._conn.rollback()
        finally:
            self._lock.release()


def _build_schedule(
    *,
    schedule_kind: ScheduleKind,
    run_at: str | None,
    rrule: str | None,
    dtstart: str | None,
    timezone_name: str,
) -> dict[str, Any]:
    kind = str(schedule_kind or "").strip()
    if kind not in {"once", "rrule"}:
        raise ValueError(f"invalid_schedule_kind: {schedule_kind}")
    if kind == "once":
        if not str(run_at or "").strip():
            raise ValueError("scheduled_task_run_at_required")
        parsed = _parse_datetime(str(run_at), timezone_name=timezone_name)
        if parsed is None:
            raise ValueError("scheduled_task_run_at_invalid")
        return {"kind": "once", "run_at": _as_utc(parsed).isoformat()}
    if not str(rrule or "").strip():
        raise ValueError("scheduled_task_rrule_required")
    schedule = {"kind": "rrule", "rrule": str(rrule or "").strip()}
    if str(dtstart or "").strip():
        parsed_dtstart = _parse_datetime(str(dtstart), timezone_name=timezone_name)
        if parsed_dtstart is None:
            raise ValueError("scheduled_task_dtstart_invalid")
        schedule["dtstart"] = parsed_dtstart.isoformat()
    return schedule


def _parse_datetime(value: str, *, timezone_name: str) -> datetime | None:
    rendered = str(value or "").strip()
    if not rendered:
        return None
    try:
        parsed = datetime.fromisoformat(rendered.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=ZoneInfo(_normalize_timezone(timezone_name)))
    return parsed


def _task_from_row(row: sqlite3.Row | None) -> ScheduledTaskRecord | None:
    if row is None:
        return None
    schedule = json.loads(str(row["schedule_json"] or "{}"))
    origin_channel = json.loads(str(row["origin_channel_json"] or "{}"))
    return ScheduledTaskRecord(
        job_kind=str(row["job_kind"]), job_version=int(row["job_version"]),
        payload=json.loads(row["payload_json"]),
        scheduled_task_id=str(row["scheduled_task_id"]),
        owner_user_id=str(row["owner_user_id"]),
        project_id=str(row["project_id"] or ""),
        name=str(row["name"]),
        description=str(row["description"] or ""),
        prompt=str(row["prompt"]),
        delivery_mode=str(row["delivery_mode"] or "pdca"),
        idempotency_key=str(row["idempotency_key"] or ""),
        origin_channel=dict(origin_channel) if isinstance(origin_channel, dict) else {},
        schedule=dict(schedule) if isinstance(schedule, dict) else {},
        timezone=str(row["timezone"] or "UTC"),
        status=_normalize_status(row["status"]),
        next_run_at=_optional_text(row["next_run_at"]),
        last_run_at=_optional_text(row["last_run_at"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _execution_from_row(row: sqlite3.Row | None) -> ScheduledTaskExecutionRecord | None:
    if row is None:
        return None
    return ScheduledTaskExecutionRecord(
        scheduled_task_id=str(row["scheduled_task_id"]),
        project_id=str(row["project_id"] or ""),
        run_id=str(row["run_id"]),
        status=_normalize_execution_status(row["status"]),
        queued_message_id=_optional_text(row["queued_message_id"]),
        started_at=str(row["started_at"]),
        finished_at=_optional_text(row["finished_at"]),
        error=str(row["error"] or ""),
        occurrence_key=str(row["occurrence_key"] or ""),
        attempt_count=int(row["attempt_count"] or 0),
        lease_owner=str(row["lease_owner"] or ""),
        lease_expires_at=str(row["lease_expires_at"] or ""),
        next_attempt_at=str(row["next_attempt_at"] or ""),
        response_outbox_id=str(row["response_outbox_id"] or ""),
        last_error=str(row["last_error"] or ""),
        created_at=str(row["created_at"] or ""),
        updated_at=str(row["updated_at"] or ""),
    )


def _task_values(record: ScheduledTaskRecord) -> tuple[Any, ...]:
    return (
        record.scheduled_task_id,
        record.owner_user_id,
        record.project_id,
        record.name,
        record.description,
        record.prompt,
        json.dumps(record.schedule, sort_keys=True),
        json.dumps(record.origin_channel, sort_keys=True),
        record.timezone,
        record.status,
        record.next_run_at,
        record.last_run_at,
        record.created_at,
        record.updated_at,
        record.delivery_mode,
        record.idempotency_key,
        record.job_kind, record.job_version, json.dumps(record.payload, sort_keys=True),
    )


def _replace_task(task: ScheduledTaskRecord, **values: Any) -> ScheduledTaskRecord:
    data = task.to_dict()
    data.update(values)
    return ScheduledTaskRecord(
        job_kind=data["job_kind"], job_version=data["job_version"], payload=dict(data["payload"]),
        scheduled_task_id=str(data["scheduled_task_id"]),
        owner_user_id=str(data["owner_user_id"]),
        project_id=str(data["project_id"] or ""),
        name=str(data["name"]),
        description=str(data["description"] or ""),
        prompt=str(data["prompt"]),
        delivery_mode=str(data.get("delivery_mode") or "pdca"),
        idempotency_key=str(data.get("idempotency_key") or ""),
        origin_channel=dict(data.get("origin_channel") or {}),
        schedule=dict(data["schedule"]),
        timezone=str(data["timezone"] or "UTC"),
        status=_normalize_status(data["status"]),
        next_run_at=_optional_text(data.get("next_run_at")),
        last_run_at=_optional_text(data.get("last_run_at")),
        created_at=str(data["created_at"]),
        updated_at=str(data["updated_at"]),
    )


def _normalize_timezone(value: object) -> str:
    rendered = str(value or "").strip() or "UTC"
    try:
        ZoneInfo(rendered)
    except Exception as exc:
        raise ValueError(f"invalid_timezone: {rendered}") from exc
    return rendered


def _normalize_status(value: object) -> ScheduledTaskStatus:
    rendered = str(value or "").strip()
    if rendered not in {"active", "paused", "completed", "cancelled", "failed"}:
        raise ValueError(f"invalid_scheduled_task_status: {value}")
    return rendered  # type: ignore[return-value]


def _normalize_execution_status(value: object) -> ExecutionStatus:
    rendered = str(value or "").strip()
    if rendered == "queued":
        rendered = "enqueued"
    if rendered == "error":
        rendered = "failed"
    if rendered not in {
        "pending", "claimed", "enqueued", "processing", "response_pending",
        "retry_wait", "delivered", "failed", "delivery_failed", "unconfirmed", "cancelled", "completed",
    }:
        raise ValueError(f"invalid_scheduled_task_execution_status: {value}")
    return rendered  # type: ignore[return-value]


def _as_utc(value: datetime) -> datetime:
    rendered = value
    if rendered.tzinfo is None:
        rendered = rendered.replace(tzinfo=timezone.utc)
    return rendered.astimezone(timezone.utc)


def _optional_text(value: object) -> str | None:
    rendered = str(value or "").strip()
    return rendered or None


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _now_iso() -> str:
    return _now_utc().isoformat()


def _default_schedule_db_path() -> str:
    return str(default_database_path())
