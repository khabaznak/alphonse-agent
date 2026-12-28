"""V2-native question interrupts and parking store."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from alphonse.agent_v2.database import connect_database, default_database_path

if TYPE_CHECKING:
    from alphonse.agent_v2.core.intelligence.task_state import TaskState

QuestionKind = Literal["open_text", "yes_no", "single_choice", "multi_choice", "datetime"]
QuestionStatus = Literal["pending", "answered", "expired", "cancelled"]

DEFAULT_EXPIRES_IN_SECONDS = 24 * 60 * 60

# These checkpoints record a conversation turn, a retired engine run, or one
# delivery of a parent task's question. None is a separate active commitment.
_ACTIVE_WORK_CHECKPOINT = """
    CASE WHEN json_valid(task_state_json) THEN
        json_type(task_state_json) = 'object'
        AND COALESCE(json_extract(task_state_json, '$.intelligence_engine'), '')
            NOT IN ('single_loop_experimental', 'hierarchical_v3')
        AND NOT EXISTS (
            SELECT 1 FROM v2_task_dependencies AS dependency
            WHERE dependency.parent_task_id = json_extract(task_state_json, '$.metadata.parent_task_id')
              AND dependency.child_task_id = v2_task_checkpoints.task_id
              AND dependency.question_id = json_extract(task_state_json, '$.metadata.question_id')
        )
    ELSE 0 END
"""

_LIVE_WORK_QUESTION = """
    EXISTS (
        SELECT 1 FROM v2_questions AS question
        WHERE question.question_id = CASE WHEN json_valid(task_state_json)
            THEN json_extract(task_state_json, '$.metadata.pending_question_id') END
          AND question.task_id = v2_task_checkpoints.task_id
          AND question.originator_user_id = v2_task_checkpoints.owner_id
          AND question.project_id = COALESCE(v2_task_checkpoints.project_id, '')
          AND question.status = 'pending' AND question.expires_at > ?
    )
"""


# A pending row can outlive its task or be superseded by another question.
# Match the same checkpoint at presentation and again when saving an answer.
_QUESTION_CAN_RESUME = f"""
    EXISTS (
        SELECT 1 FROM v2_task_checkpoints
        WHERE task_id = v2_questions.task_id AND status = 'waiting_user'
          AND owner_id = v2_questions.originator_user_id
          AND COALESCE(project_id, '') = v2_questions.project_id
          AND ({_ACTIVE_WORK_CHECKPOINT})
          AND CASE WHEN json_valid(task_state_json) THEN
            json_extract(task_state_json, '$.metadata.pending_question_id') = v2_questions.question_id
            AND json_type(task_state_json, '$.metadata.v3_browser_workflow') IS NULL
          END
    )
"""


def _live_queued_work_clause(conn: sqlite3.Connection) -> str:
    tables = {row["name"] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND name IN ('v2_inbound_messages', 'v2_scheduled_handoffs')"
    )}
    if "v2_inbound_messages" not in tables:
        return "0"
    handoff = """
        OR EXISTS (
            SELECT 1 FROM v2_scheduled_handoffs AS handoff
            WHERE handoff.message_id = queued.message_id
              AND handoff.task_id = v2_task_checkpoints.task_id
              AND handoff.owner_id = queued.user_id
        )
    """ if "v2_scheduled_handoffs" in tables else ""
    # A question answer can enqueue a new message from a different respondent.
    # Its answered question binds that sender and envelope to the original task.
    return f"""
        EXISTS (
            SELECT 1 FROM v2_inbound_messages AS queued
            WHERE queued.status IN ('pending', 'processing', 'retry_wait')
              AND queued.project_id = COALESCE(v2_task_checkpoints.project_id, '')
              AND (
                (queued.user_id = v2_task_checkpoints.owner_id AND (
                    queued.message_id = v2_task_checkpoints.task_id
                    OR queued.message_id = CASE WHEN json_valid(task_state_json)
                        THEN json_extract(task_state_json, '$.message_id') END
                    {handoff}
                ))
                OR CASE WHEN json_valid(queued.metadata_json) THEN
                    json_extract(queued.metadata_json, '$.routing_disposition') = 'correlated_response'
                    AND json_extract(queued.metadata_json, '$.task_state.task_id') = v2_task_checkpoints.task_id
                    AND json_extract(queued.metadata_json, '$.task_state.user') = v2_task_checkpoints.owner_id
                    AND EXISTS (
                        SELECT 1 FROM v2_questions AS answer
                        WHERE answer.question_id = json_extract(queued.metadata_json, '$.answered_question_id')
                          AND answer.task_id = v2_task_checkpoints.task_id
                          AND answer.originator_user_id = v2_task_checkpoints.owner_id
                          AND answer.respondent_user_id = queued.user_id
                          AND answer.project_id = queued.project_id AND answer.status = 'answered'
                    )
                ELSE 0 END
              )
        )
    """


def _live_active_work_clause(conn: sqlite3.Connection) -> str:
    return f"""({_ACTIVE_WORK_CHECKPOINT}) AND CASE status
        WHEN 'waiting_user' THEN ({_LIVE_WORK_QUESTION})
        WHEN 'queued' THEN ({_live_queued_work_clause(conn)})
        ELSE 1 END"""


@dataclass(frozen=True)
class QuestionChoice:
    id: str
    label: str

    def to_dict(self) -> dict[str, str]:
        return {"id": self.id, "label": self.label}


@dataclass(frozen=True)
class QuestionInterrupt:
    question_id: str
    task_id: str
    run_id: str
    thread_id: str
    respondent_user_id: str
    originator_user_id: str
    project_id: str
    message: str
    kind: QuestionKind
    choices: tuple[QuestionChoice, ...] = ()
    status: QuestionStatus = "pending"
    expires_at: str = ""
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def response_schema(self) -> dict[str, Any]:
        if self.kind == "yes_no":
            return {
                "type": "object",
                "additionalProperties": False,
                "properties": {"answer": {"type": "boolean"}},
                "required": ["answer"],
            }
        if self.kind == "single_choice":
            return {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "choice_id": {
                        "type": "string",
                        "enum": [choice.id for choice in self.choices],
                    }
                },
                "required": ["choice_id"],
            }
        if self.kind == "multi_choice":
            return {"type": "object", "additionalProperties": False, "properties": {"choice_ids": {"type": "array", "minItems": 1, "uniqueItems": True, "items": {"type": "string", "enum": [choice.id for choice in self.choices]}}}, "required": ["choice_ids"]}
        if self.kind == "datetime":
            return {"type": "object", "additionalProperties": False, "properties": {"datetime": {"type": "string", "format": "date-time"}}, "required": ["datetime"]}
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {"text": {"type": "string", "minLength": 1}},
            "required": ["text"],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "task_id": self.task_id,
            "run_id": self.run_id,
            "thread_id": self.thread_id,
            "respondent_user_id": self.respondent_user_id,
            "originator_user_id": self.originator_user_id,
            "project_id": self.project_id,
            "message": self.message,
            "kind": self.kind,
            "choices": [choice.to_dict() for choice in self.choices],
            "response_schema": self.response_schema,
            "status": self.status,
            "expires_at": self.expires_at,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "QuestionInterrupt":
        return cls(
            question_id=str(value.get("question_id") or "").strip(),
            task_id=str(value.get("task_id") or "").strip(),
            run_id=str(value.get("run_id") or "").strip(),
            thread_id=str(value.get("thread_id") or "").strip(),
            respondent_user_id=str(value.get("respondent_user_id") or "").strip(),
            originator_user_id=str(value.get("originator_user_id") or "").strip(),
            project_id=str(value.get("project_id") or "").strip(),
            message=str(value.get("message") or "").strip(),
            kind=_normalize_kind(value.get("kind")),
            choices=tuple(_normalize_choices(value.get("choices"), require_for_choice=False)),
            status=_normalize_status(value.get("status")),
            expires_at=str(value.get("expires_at") or "").strip(),
            created_at=str(value.get("created_at") or "").strip(),
            updated_at=str(value.get("updated_at") or "").strip(),
            metadata=dict(value.get("metadata")) if isinstance(value.get("metadata"), dict) else {},
        )


@dataclass(frozen=True)
class QuestionAnswerResult:
    handled: bool
    question: QuestionInterrupt | None = None
    resumed_task: TaskState | None = None
    answer: dict[str, Any] | None = None
    message: str = ""
    ambiguous: bool = False
    invalid: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "handled": self.handled,
            "question_id": self.question.question_id if self.question is not None else None,
            "task_id": self.question.task_id if self.question is not None else None,
            "project_id": self.question.project_id if self.question is not None else None,
            "answer": dict(self.answer or {}),
            "message": self.message,
            "ambiguous": self.ambiguous,
            "invalid": self.invalid,
            "resumed_task": self.resumed_task.to_dict() if self.resumed_task is not None else None,
        }


class SQLiteQuestionStore:
    """SQLite-backed v2 question and parked-task store."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._memory_connection: sqlite3.Connection | None = None
        if self.db_path == ":memory:":
            self._memory_connection = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_connection.row_factory = sqlite3.Row
        self._ensure_schema()

    @classmethod
    def default(cls) -> "SQLiteQuestionStore":
        return cls(_default_db_path())

    def create_question(
        self,
        *,
        task: TaskState,
        question: str,
        kind: str = "open_text",
        choices: Any = None,
        respondent_user_id: str | None = None,
        expires_in_seconds: int | None = None,
        delivery_metadata: dict[str, Any] | None = None,
    ) -> QuestionInterrupt:
        message = str(question or "").strip()
        if not message:
            raise ValueError("question_required")

        normalized_kind = _normalize_kind(kind)
        normalized_choices = tuple(_normalize_choices(choices, require_for_choice=normalized_kind in {"single_choice", "multi_choice"}))
        task_id = _ensure_task_id(task)
        originator = str(task.user or "").strip() or "unknown"
        respondent = str(respondent_user_id or originator).strip() or originator
        run_id = str(task.metadata.get("run_id") or task.message_id or task_id).strip() or task_id
        thread_id = str(task.project_id or task.correlation_id or task_id).strip() or task_id
        now = _now()
        ttl = max(int(expires_in_seconds or DEFAULT_EXPIRES_IN_SECONDS), 60)
        child_task_id = str(uuid.uuid4()) if respondent != originator else ""
        interrupt = QuestionInterrupt(
            question_id=str(uuid.uuid4()),
            task_id=task_id,
            run_id=run_id,
            thread_id=thread_id,
            respondent_user_id=respondent,
            originator_user_id=originator,
            project_id=str(task.project_id or "").strip(),
            message=message,
            kind=normalized_kind,
            choices=normalized_choices,
            status="pending",
            expires_at=(now + timedelta(seconds=ttl)).isoformat(),
            created_at=now.isoformat(),
            updated_at=now.isoformat(),
            metadata={
                "delivery": dict(delivery_metadata or {}),
                "child_task_id": child_task_id,
            },
        )

        delivery = dict(delivery_metadata or {})
        if delivery.get("private_browser_value") is True:
            # The V3 private-browser question flow is retired. Never retain or
            # route a private value through the ordinary question channel.
            raise ValueError("browser_private_question_invalid")

        if task.intelligence_engine == "hierarchical_v3" or "v3_browser_workflow" in task.metadata:
            raise ValueError("retired_task_unavailable")
        task.status = "waiting_user"
        task.metadata["pending_question_id"] = interrupt.question_id
        task.metadata["question_interrupt"] = interrupt.to_dict()
        task.append_update(f"Task parked waiting for answer to question {interrupt.question_id}.")

        with self._connect() as conn:
            self._save_task_checkpoint(conn, task, status="waiting_user")
            conn.execute(
                """
                INSERT INTO v2_questions (
                  question_id, task_id, run_id, thread_id, respondent_user_id,
                  originator_user_id, project_id, message, kind, choices_json, response_schema_json,
                  status, expires_at, answer_json, delivery_metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, NULL, ?, ?, ?)
                """,
                (
                    interrupt.question_id,
                    interrupt.task_id,
                    interrupt.run_id,
                    interrupt.thread_id,
                    interrupt.respondent_user_id,
                    interrupt.originator_user_id,
                    interrupt.project_id,
                    interrupt.message,
                    interrupt.kind,
                    json.dumps([choice.to_dict() for choice in interrupt.choices], sort_keys=True),
                    json.dumps(interrupt.response_schema, sort_keys=True),
                    interrupt.expires_at,
                    json.dumps(dict(delivery_metadata or {}), sort_keys=True),
                    now.isoformat(),
                    now.isoformat(),
                ),
            )
            if child_task_id:
                conn.execute(
                    """
                    INSERT INTO v2_task_dependencies (
                      parent_task_id, child_task_id, question_id, status, created_at, updated_at
                    ) VALUES (?, ?, ?, 'pending', ?, ?)
                    """,
                    (task_id, child_task_id, interrupt.question_id, now.isoformat(), now.isoformat()),
                )
                # A generated child ID must never replace the experimental
                # engine's transactional state, even on an ID collision.
                child_cursor = conn.execute(
                    """
                    INSERT OR REPLACE INTO v2_task_checkpoints (
                      task_id, task_state_json, status, owner_id, project_id, correlation_id,
                      version, created_at, updated_at
                    ) SELECT ?, ?, 'waiting_user', ?, ?, ?, 1, ?, ?
                      WHERE NOT EXISTS (
                        SELECT 1 FROM v2_task_checkpoints
                        WHERE task_id = ? AND CASE WHEN json_valid(task_state_json)
                          AND json_type(task_state_json) = 'object'
                          THEN COALESCE(json_extract(task_state_json, '$.intelligence_engine'), '') = 'single_loop_experimental'
                          ELSE 1 END
                      )
                    """,
                    (
                        child_task_id,
                        json.dumps(
                            {
                                "task_id": child_task_id,
                                "user": respondent,
                                "goal": message,
                                "status": "waiting_user",
                                "metadata": {"parent_task_id": task_id, "question_id": interrupt.question_id},
                            },
                            sort_keys=True,
                        ),
                        respondent,
                        task.project_id,
                        task.correlation_id,
                        now.isoformat(),
                        now.isoformat(),
                        child_task_id,
                    ),
                )
                if child_cursor.rowcount != 1:
                    raise ValueError("task_checkpoint_experimental_writer_required")
        return interrupt

    def bind_delivery_metadata(self, *, question_id: str, metadata: dict[str, Any]) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT delivery_metadata_json FROM v2_questions WHERE question_id = ?",
                (str(question_id or "").strip(),),
            ).fetchone()
            if row is None:
                return False
            existing = _json_object(row["delivery_metadata_json"])
            existing.update(dict(metadata or {}))
            cursor = conn.execute(
                "UPDATE v2_questions SET delivery_metadata_json = ?, updated_at = ? WHERE question_id = ?",
                (json.dumps(existing, sort_keys=True), _now().isoformat(), str(question_id or "").strip()),
            )
            return cursor.rowcount == 1

    def save_task_checkpoint(
        self,
        task: TaskState,
        *,
        status: str | None = None,
        connection: sqlite3.Connection | None = None,
    ) -> int:
        if connection is not None:
            return self._save_task_checkpoint(connection, task, status=status)
        with self._connect() as conn:
            return self._save_task_checkpoint(conn, task, status=status)

    def save_active_browser_checkpoint(self, task: TaskState, *, expected_workflow: Any = None) -> int:
        """Fence a browser writer against a terminal or differently owned task.

        The status check and write share a SQLite write transaction. This does
        not replace the live cancellation check immediately before dispatch.
        """
        task_id = _ensure_task_id(task)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, owner_id, task_state_json, version FROM v2_task_checkpoints WHERE task_id=?", (task_id,)
            ).fetchone()
            if row is not None and (row["status"] != "running"
                                    or row["owner_id"] != str(task.user or "")):
                raise ValueError("browser_checkpoint_not_active")
            if task.status != "running":
                raise ValueError("browser_checkpoint_not_active")
            expected_version = getattr(task, "_checkpoint_version", None)
            if row is not None and expected_version != int(row["version"]):
                raise ValueError("browser_checkpoint_stale")
            persisted = _json_object(row["task_state_json"]) if row is not None else {}
            persisted_metadata = persisted.get("metadata") or {}
            current = persisted_metadata.get("v3_browser_workflow") if isinstance(persisted_metadata, dict) else None
            if current != expected_workflow:
                raise ValueError("browser_checkpoint_stale")
            return self._save_task_checkpoint(conn, task, status="running")

    def claim_browser_resumption(self, task: TaskState) -> bool:
        """Atomically fence a queued browser resumption against stale workers."""
        version = getattr(task, "_checkpoint_version", None)
        if not isinstance(version, int) or not task.task_id or not task.user:
            return False
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE v2_task_checkpoints SET status='running', version=version+1, updated_at=? "
                "WHERE task_id=? AND owner_id=? AND status='queued' AND version=?",
                (_now().isoformat(), task.task_id, task.user, version),
            )
            if cursor.rowcount != 1:
                return False
            task._checkpoint_version = version + 1
            return True

    def save_browser_transition(self, task: TaskState, *, status: str) -> int:
        """Persist a waiting or terminal browser transition only from its current version."""
        allowed = {"waiting_user": {"waiting_user"}, "done": {"running"},
                   "failed": {"running"}, "cancelled": {"running", "waiting_user"}}
        if status not in allowed:
            raise ValueError("browser_checkpoint_transition_invalid")
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT status, owner_id, version FROM v2_task_checkpoints WHERE task_id=?",
                               (task.task_id,)).fetchone()
            if (row is None or row["status"] not in allowed[status] or row["owner_id"] != str(task.user or "")
                    or int(row["version"]) != getattr(task, "_checkpoint_version", None)):
                raise ValueError("browser_checkpoint_stale")
            return self._save_task_checkpoint(conn, task, status=status)

    def _save_task_checkpoint(
        self,
        conn: sqlite3.Connection,
        task: TaskState,
        *,
        status: str | None = None,
    ) -> int:
        task_id = _ensure_task_id(task)
        now = _now().isoformat()
        existing = conn.execute(
            "SELECT version, created_at FROM v2_task_checkpoints WHERE task_id = ?",
            (task_id,),
        ).fetchone()
        version = int(existing["version"]) + 1 if existing is not None else 1
        created_at = str(existing["created_at"]) if existing is not None else now
        checkpoint_status = str(status or task.status or "running")
        # A stale parked writer must not overwrite the queued checkpoint created
        # by an answer. Experimental single-loop snapshots additionally require
        # their version-fenced writer, never this legacy replacement path.
        cursor = conn.execute(
            """
            INSERT OR REPLACE INTO v2_task_checkpoints (
              task_id, task_state_json, status, owner_id, project_id, correlation_id,
              version, created_at, updated_at
            ) SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?
              WHERE NOT EXISTS (SELECT 1 FROM v2_questions WHERE question_id = ? AND status = 'answered')
                AND NOT EXISTS (
                    SELECT 1 FROM v2_task_checkpoints
                    WHERE task_id = ? AND CASE WHEN json_valid(task_state_json)
                      AND json_type(task_state_json) = 'object'
                      THEN COALESCE(json_extract(task_state_json, '$.intelligence_engine'), '') = 'single_loop_experimental'
                      ELSE 1 END
                )
            """,
            (
                task_id,
                json.dumps(task.to_checkpoint_dict(), sort_keys=True),
                checkpoint_status,
                str(task.user or ""),
                task.project_id,
                task.correlation_id,
                version,
                created_at,
                now,
                task.metadata.get("pending_question_id") if checkpoint_status == "waiting_user" else None,
                task_id,
            ),
        )
        if not cursor.rowcount:
            protected = conn.execute(
                "SELECT task_state_json FROM v2_task_checkpoints WHERE task_id = ?", (task_id,),
            ).fetchone()
            if protected is not None:
                try:
                    saved = json.loads(protected["task_state_json"])
                except (TypeError, ValueError):
                    raise ValueError("task_checkpoint_existing_state_invalid") from None
                if not isinstance(saved, dict):
                    raise ValueError("task_checkpoint_existing_state_invalid")
                if saved.get("intelligence_engine") == "single_loop_experimental":
                    raise ValueError("task_checkpoint_experimental_writer_required")
            return version - 1
        task._checkpoint_version = version
        return version

    def list_work_checkpoints(self, *, owner_id: str, view: str = "active", limit: int = 50, offset: int = 0, project_id: str = "") -> list[dict[str, Any]]:
        """Bounded owner-scoped work reads using the persisted lifecycle status."""
        statuses = {
            "active": ("queued", "running", "waiting_user"),
            "attention": ("waiting_user", "failed"),
            "history": ("done", "failed", "cancelled"),
        }
        if view not in statuses:
            raise ValueError("work_view_invalid")
        placeholders = ",".join("?" for _ in statuses[view])
        status_clause = f"status IN ({placeholders})"
        if view == "attention":
            status_clause = (
                f"({status_clause} OR (status IN ('queued','running') AND EXISTS ("
                "SELECT 1 FROM json_each(CASE WHEN json_valid(task_state_json) "
                "THEN json_extract(task_state_json, '$.acceptance_contract.criteria') END) c "
                "WHERE json_extract(c.value, '$.status')='blocked' "
                "AND COALESCE(json_extract(c.value, '$.required'), 1)=1 "
                "AND COALESCE(json_extract(c.value, '$.superseded'), 0)=0)))"
            )
        project_clause = " AND project_id=?" if project_id else ""
        values: list[Any] = [owner_id, *statuses[view]]
        with self._connect() as conn:
            if view in ("active", "attention"):
                active_clause = _live_active_work_clause(conn)
                if view == "attention":
                    active_clause = f"status='failed' OR ({active_clause})"
                status_clause += f" AND ({active_clause})"
                values.append(_now().isoformat())
            if project_id:
                values.append(project_id)
            values.extend((max(1, min(100, limit)), max(0, offset)))
            rows = conn.execute(
                f"SELECT task_id, owner_id, project_id, status, created_at, updated_at, task_state_json "
                f"FROM v2_task_checkpoints WHERE owner_id=? AND {status_clause}{project_clause} "
                "ORDER BY updated_at DESC, task_id LIMIT ? OFFSET ?",
                values,
            ).fetchall()
        return [{**dict(row), "state": _json_object(row["task_state_json"])} for row in rows]

    def work_project_totals(self, *, owner_id: str) -> dict[str, dict[str, int]]:
        """Owner-scoped counts, independent of the task page or view."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT project_id, COUNT(*) AS total, SUM(status='done') AS completed, "
                "SUM(status='failed') AS failed, SUM(status='cancelled') AS cancelled "
                "FROM v2_task_checkpoints WHERE owner_id=? AND COALESCE(project_id, '')!='' "
                f"AND (status IN ('done','failed','cancelled') OR ({_live_active_work_clause(conn)})) GROUP BY project_id",
                (owner_id, _now().isoformat()),
            ).fetchall()
        return {row["project_id"]: {key: int(row[key]) for key in ("total", "completed", "failed", "cancelled")} for row in rows}

    def load_task_checkpoint(self, task_id: str) -> TaskState | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT task_state_json, version FROM v2_task_checkpoints WHERE task_id = ?",
                (str(task_id or "").strip(),),
            ).fetchone()
        if row is None:
            return None
        task = _task_state_cls().from_dict(_json_object(row["task_state_json"]))
        task._checkpoint_version = int(row["version"])
        return task

    def load_single_loop_task_checkpoint(self, task_id: str, *, owner_id: str) -> TaskState | None:
        """Load a matching running candidate checkpoint or fail closed.

        This validates stored identity in one read; it does not authenticate
        the caller, grant task ownership, or make a restart/replay safe.
        """
        if not isinstance(task_id, str) or not task_id.strip() or not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError("candidate_checkpoint_unavailable")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT owner_id, status, task_state_json, version FROM v2_task_checkpoints WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        if row is None:
            return None
        try:
            raw = json.loads(row["task_state_json"])
            metadata = raw.get("metadata") if isinstance(raw, dict) else None
            if (row["owner_id"] != owner_id or row["status"] != "running"
                    or not isinstance(raw, dict) or not isinstance(metadata, dict)
                    or raw.get("task_id") != task_id or raw.get("message_id") != task_id
                    or raw.get("user") != owner_id or raw.get("status") != "running"
                    or raw.get("intelligence_engine") != "single_loop_experimental"
                    or type(raw.get("intelligence_schema_version")) is not int
                    or raw["intelligence_schema_version"] != 1
                    or metadata.get("intelligence_engine", "single_loop_experimental") != "single_loop_experimental"
                    or type(metadata.get("intelligence_schema_version", 1)) is not int
                    or metadata.get("intelligence_schema_version", 1) != 1):
                raise ValueError
            task = _task_state_cls().from_dict(raw)
            task._checkpoint_version = int(row["version"])
            return task
        except (TypeError, ValueError, KeyError):
            raise ValueError("candidate_checkpoint_unavailable") from None

    def mark_task_checkpoint_terminal(self, task_id: str, *, status: str) -> bool:
        normalized = str(status or "").strip().lower()
        if normalized not in {"done", "failed", "cancelled"}:
            raise ValueError("task_checkpoint_terminal_status_invalid")
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE v2_task_checkpoints
                SET status=?, updated_at=?
                WHERE task_id=? AND status IN ('queued','running','waiting_user')
                  AND (? = 'cancelled' OR CASE WHEN json_valid(task_state_json)
                    AND json_type(task_state_json) = 'object'
                    THEN COALESCE(json_extract(task_state_json, '$.intelligence_engine'), '') != 'single_loop_experimental'
                    ELSE 0 END)
                """,
                (normalized, _now().isoformat(), str(task_id or "").strip(), normalized),
            )
        return cursor.rowcount == 1

    def get_question(self, question_id: str) -> QuestionInterrupt | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM v2_questions WHERE question_id = ?",
                (str(question_id or "").strip(),),
            ).fetchone()
        return _question_from_row(row) if row is not None else None

    def list_pending_for_respondent(self, respondent_user_id: str, *, project_id: str | None = None) -> list[QuestionInterrupt]:
        return self._pending(respondent_user_id, project_id=project_id, actionable=True)

    def peek_pending_for_respondent(self, respondent_user_id: str) -> list[QuestionInterrupt]:
        """Read the current input requests without expiring or cancelling any work."""
        return self._pending(respondent_user_id, actionable=True, read_only=True)

    def _pending(self, respondent_user_id: str, *, project_id: str | None = None, actionable: bool,
                 read_only: bool = False) -> list[QuestionInterrupt]:
        if not read_only:
            self.expire_questions()
        project_filter = " AND project_id = ?" if project_id is not None else ""
        values: tuple[str, ...] = (str(respondent_user_id or "").strip(),)
        if project_id is not None:
            values += (str(project_id or "").strip(),)
        if read_only:
            project_filter += " AND expires_at > ?"
            values += (_now().isoformat(),)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM v2_questions
                WHERE respondent_user_id = ? AND status = 'pending'
                  {project_filter}
                  {"AND " + _QUESTION_CAN_RESUME if actionable else ""}
                ORDER BY created_at ASC
                """,
                values,
            ).fetchall()
        return [_question_from_row(row) for row in rows]

    def list_for_conversation(self, respondent_user_id: str, *, project_id: str | None = None) -> list[QuestionInterrupt]:
        """Return questions that belong in the user's conversation, optionally narrowed by project."""
        project_filter = " AND project_id = ?" if project_id is not None else ""
        values: tuple[str, ...] = (str(respondent_user_id or "").strip(),)
        if project_id is not None:
            values += (str(project_id or "").strip(),)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM v2_questions
                WHERE respondent_user_id = ? {project_filter}
                ORDER BY created_at ASC
                """,
                values,
            ).fetchall()
        return [_question_from_row(row) for row in rows]

    def is_pending_correlation_respondent(self, *, correlation_id: str, respondent_user_id: str) -> bool:
        """Whether this user is currently authorized to answer this task correlation."""
        correlation = str(correlation_id or "").strip()
        respondent = str(respondent_user_id or "").strip()
        if not correlation or not respondent:
            return False
        self.expire_questions()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1
                FROM v2_questions question
                JOIN v2_task_checkpoints checkpoint ON checkpoint.task_id = question.task_id
                WHERE checkpoint.correlation_id = ?
                  AND question.respondent_user_id = ?
                  AND question.status = 'pending'
                LIMIT 1
                """,
                (correlation, respondent),
            ).fetchone()
        return row is not None

    def route_answer(
        self,
        *,
        respondent_user_id: str,
        text: str | None = None,
        payload: dict[str, Any] | None = None,
        question_id: str | None = None,
        reply_to_provider_message_id: str | None = None,
        private_browser_ref: str | None = None,
        private_ref_validator: Any | None = None,
    ) -> QuestionAnswerResult:
        respondent = str(respondent_user_id or "").strip()
        if not respondent:
            return QuestionAnswerResult(handled=False)
        question = self._select_question(
            respondent_user_id=respondent,
            question_id=question_id,
            reply_to_provider_message_id=reply_to_provider_message_id,
        )
        if question == "ambiguous":
            return QuestionAnswerResult(
                handled=True,
                ambiguous=True,
                message="You have more than one pending question. Please answer the specific question.",
            )
        if question is None:
            return QuestionAnswerResult(handled=False)

        if (question.metadata.get("delivery") or {}).get("private_browser_value") is True:
            # Raw private answers must never enter normalization, history or SQL.
            # The host supplies an opaque handle and checks its live grant and
            # task/actor binding in the protected store before routing it.
            if (text is not None or not isinstance(private_browser_ref, str)
                    or payload != {"text": private_browser_ref} or not callable(private_ref_validator)):
                return QuestionAnswerResult(handled=True, question=question, invalid=True,
                                            message="Private input is unavailable; use the protected input channel.")
            try:
                valid = private_ref_validator(respondent, question.task_id, private_browser_ref) is True
            except Exception:
                valid = False
            if not valid:
                return QuestionAnswerResult(handled=True, question=question, invalid=True,
                                            message="Private input is unavailable; use the protected input channel.")

        answer = _normalize_answer(question, text=text, payload=payload)
        if answer is None:
            return QuestionAnswerResult(
                handled=True,
                question=question,
                invalid=True,
                message=_invalid_answer_message(question),
            )

        task = self.load_task_checkpoint(question.task_id)
        if task is None:
            return QuestionAnswerResult(handled=True, question=question, invalid=True, message="The waiting task is unavailable. The question has not been answered.")

        # Do not resume historical V3 work under the simple-loop runtime.
        # Keep the question and its associated checkpoint unchanged.
        if task.intelligence_engine == "hierarchical_v3" or "v3_browser_workflow" in task.metadata:
            return QuestionAnswerResult(handled=True, question=question, invalid=True,
                message="This earlier task cannot resume in the current version.")

        task.status = "running"
        task.metadata.pop("pending_question_id", None)
        task.metadata.pop("question_answer", None)
        # Keep the actual question and normalized answer together in the
        # checkpoint, independently of plan compaction or channel changes.
        task.metadata["question_interrupt"] = {
            **question.to_dict(), "status": "answered", "answer": dict(answer),
        }
        _record_question_answer_tool_result(task=task, question=question, answer=answer)
        task.append_update(f"Question {question.question_id} answered; task resumed.")

        now = _now().isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE v2_questions
                SET status = 'answered', answer_json = ?, updated_at = ?
                WHERE question_id = ? AND respondent_user_id = ? AND status = 'pending' AND expires_at > ?
                  AND {_QUESTION_CAN_RESUME}
                """,
                (
                    json.dumps(answer, sort_keys=True),
                    now,
                    question.question_id,
                    respondent,
                    now,
                ),
            )
            if cursor.rowcount != 1:
                return QuestionAnswerResult(handled=False)
            conn.execute(
                """
                UPDATE v2_task_dependencies
                SET status = 'answered', updated_at = ?
                WHERE question_id = ? AND status = 'pending'
                """,
                (now, question.question_id),
            )
            self._save_task_checkpoint(conn, task, status="queued")
        answered = QuestionInterrupt.from_dict({**question.to_dict(), "status": "answered"})
        return QuestionAnswerResult(
            handled=True,
            question=answered,
            resumed_task=task,
            answer=answer,
            message="Question answered; task resumed.",
        )

    def cancel_question(self, question_id: str) -> bool:
        now = _now().isoformat()
        normalized_question_id = str(question_id or "").strip()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT task_id FROM v2_questions WHERE question_id = ? AND status = 'pending'",
                (normalized_question_id,),
            ).fetchone()
            cursor = conn.execute(
                "UPDATE v2_questions SET status = 'cancelled', updated_at = ? WHERE question_id = ? AND status = 'pending'",
                (now, normalized_question_id),
            )
            if cursor.rowcount == 1:
                conn.execute(
                    "UPDATE v2_task_dependencies SET status = 'cancelled', updated_at = ? WHERE question_id = ?",
                    (now, normalized_question_id),
                )
                conn.execute(
                    """
                    UPDATE v2_task_checkpoints SET status='cancelled', updated_at=?
                    WHERE status='waiting_user' AND (
                      (task_id=? AND CASE WHEN json_valid(task_state_json) THEN
                        json_extract(task_state_json, '$.metadata.pending_question_id')=? END)
                      OR task_id IN (
                        SELECT child_task_id FROM v2_task_dependencies WHERE question_id=?
                      )
                    )
                    """,
                    (now, str(row["task_id"]) if row is not None else "", normalized_question_id, normalized_question_id),
                )
            return cursor.rowcount == 1

    def expire_questions(self, *, now: str | None = None) -> list[QuestionInterrupt]:
        current = str(now or _now().isoformat()).strip()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM v2_questions WHERE status = 'pending' AND expires_at <= ?",
                (current,),
            ).fetchall()
            task_ids = [str(row["task_id"]) for row in rows]
            question_ids = [str(row["question_id"]) for row in rows]
            conn.execute(
                "UPDATE v2_questions SET status = 'expired', updated_at = ? WHERE status = 'pending' AND expires_at <= ?",
                (current, current),
            )
            for task_id, question_id in zip(task_ids, question_ids):
                conn.execute(
                    """
                    UPDATE v2_task_checkpoints SET status='cancelled', updated_at=?
                    WHERE status='waiting_user' AND (
                      (task_id=? AND CASE WHEN json_valid(task_state_json) THEN
                        json_extract(task_state_json, '$.metadata.pending_question_id')=? END)
                      OR task_id IN (
                        SELECT child_task_id FROM v2_task_dependencies WHERE question_id=?
                      )
                    )
                    """,
                    (current, task_id, question_id, question_id),
                )
                conn.execute(
                    """
                    UPDATE v2_task_dependencies SET status='expired', updated_at=?
                    WHERE question_id=? AND status='pending'
                    """,
                    (current, question_id),
                )
        return [_question_from_row(row) for row in rows]

    def _select_question(
        self,
        *,
        respondent_user_id: str,
        question_id: str | None,
        reply_to_provider_message_id: str | None,
    ) -> QuestionInterrupt | str | None:
        self.expire_questions()
        qid = str(question_id or "").strip()
        if qid:
            question = self.get_question(qid)
            if question is None or question.status != "pending" or question.respondent_user_id != respondent_user_id:
                return None
            return question

        reply_id = str(reply_to_provider_message_id or "").strip()
        if reply_id:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT * FROM v2_questions
                    WHERE respondent_user_id = ? AND status = 'pending'
                      AND json_extract(delivery_metadata_json, '$.provider_message_id') = ?
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    (respondent_user_id, reply_id),
                ).fetchone()
            if row is not None:
                return _question_from_row(row)

        # A stale question must never redirect an unaddressed answer to a different task.
        pending = self._pending(respondent_user_id, actionable=False)
        if len(pending) == 1:
            return pending[0]
        if len(pending) > 1:
            return "ambiguous"
        return None

    def _connect(self) -> sqlite3.Connection:
        if self._memory_connection is not None:
            return _ConnectionProxy(self._memory_connection)
        path = Path(self.db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return connect_database(path)

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS v2_task_checkpoints (
                  task_id TEXT PRIMARY KEY,
                  task_state_json TEXT NOT NULL,
                  status TEXT NOT NULL,
                  owner_id TEXT,
                  project_id TEXT,
                  correlation_id TEXT,
                  version INTEGER NOT NULL DEFAULT 1,
                  created_at TEXT NOT NULL,
                  updated_at TEXT NOT NULL,
                  CHECK (status IN ('queued', 'running', 'waiting_user', 'done', 'failed', 'cancelled'))
                ) STRICT;

                CREATE TABLE IF NOT EXISTS v2_questions (
                  question_id TEXT PRIMARY KEY,
                  task_id TEXT NOT NULL,
                  run_id TEXT NOT NULL,
                  thread_id TEXT NOT NULL,
                  respondent_user_id TEXT NOT NULL,
                  originator_user_id TEXT NOT NULL,
                  project_id TEXT NOT NULL DEFAULT '',
                  message TEXT NOT NULL,
                  kind TEXT NOT NULL,
                  choices_json TEXT NOT NULL,
                  response_schema_json TEXT NOT NULL,
                  status TEXT NOT NULL,
                  expires_at TEXT NOT NULL,
                  answer_json TEXT,
                  delivery_metadata_json TEXT NOT NULL DEFAULT '{}',
                  created_at TEXT NOT NULL,
                  updated_at TEXT NOT NULL,
                  CHECK (kind IN ('open_text', 'yes_no', 'single_choice', 'multi_choice', 'datetime')),
                  CHECK (status IN ('pending', 'answered', 'expired', 'cancelled'))
                ) STRICT;

                CREATE INDEX IF NOT EXISTS idx_v2_questions_respondent_status
                  ON v2_questions (respondent_user_id, status, created_at);

                CREATE TABLE IF NOT EXISTS v2_task_dependencies (
                  parent_task_id TEXT NOT NULL,
                  child_task_id TEXT NOT NULL,
                  question_id TEXT NOT NULL,
                  status TEXT NOT NULL,
                  created_at TEXT NOT NULL,
                  updated_at TEXT NOT NULL,
                  PRIMARY KEY (parent_task_id, child_task_id, question_id),
                  CHECK (status IN ('pending', 'answered', 'cancelled', 'expired'))
                ) STRICT;
                """
            )
            columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(v2_questions)").fetchall()}
            if "project_id" not in columns:
                conn.execute("ALTER TABLE v2_questions ADD COLUMN project_id TEXT NOT NULL DEFAULT ''")
                conn.execute(
                    """
                    UPDATE v2_questions SET project_id=COALESCE(
                      (SELECT project_id FROM v2_task_checkpoints c WHERE c.task_id=v2_questions.task_id),
                      ''
                    )
                    """
                )
            schema = str(conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='v2_questions'").fetchone()[0] or "")
            if "multi_choice" not in schema or "datetime" not in schema:
                conn.execute("ALTER TABLE v2_questions RENAME TO v2_questions_legacy")
                conn.execute("""CREATE TABLE v2_questions (question_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, run_id TEXT NOT NULL, thread_id TEXT NOT NULL, respondent_user_id TEXT NOT NULL, originator_user_id TEXT NOT NULL, project_id TEXT NOT NULL DEFAULT '', message TEXT NOT NULL, kind TEXT NOT NULL, choices_json TEXT NOT NULL, response_schema_json TEXT NOT NULL, status TEXT NOT NULL, expires_at TEXT NOT NULL, answer_json TEXT, delivery_metadata_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL, updated_at TEXT NOT NULL, CHECK (kind IN ('open_text', 'yes_no', 'single_choice', 'multi_choice', 'datetime')), CHECK (status IN ('pending', 'answered', 'expired', 'cancelled'))) STRICT""")
                conn.execute("INSERT INTO v2_questions SELECT question_id,task_id,run_id,thread_id,respondent_user_id,originator_user_id,project_id,message,kind,choices_json,response_schema_json,status,expires_at,answer_json,delivery_metadata_json,created_at,updated_at FROM v2_questions_legacy")
                conn.execute("DROP TABLE v2_questions_legacy")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_v2_questions_respondent_project_status ON v2_questions(respondent_user_id,project_id,status,created_at)"
            )


class _ConnectionProxy:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection

    def __enter__(self) -> sqlite3.Connection:
        return self._connection

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if exc_type is None:
            self._connection.commit()
        else:
            self._connection.rollback()


def _question_from_row(row: sqlite3.Row) -> QuestionInterrupt:
    return QuestionInterrupt(
        question_id=str(row["question_id"]),
        task_id=str(row["task_id"]),
        run_id=str(row["run_id"]),
        thread_id=str(row["thread_id"]),
        respondent_user_id=str(row["respondent_user_id"]),
        originator_user_id=str(row["originator_user_id"]),
        project_id=str(row["project_id"] or ""),
        message=str(row["message"]),
        kind=_normalize_kind(row["kind"]),
        choices=tuple(_normalize_choices(_json_list(row["choices_json"]), require_for_choice=False)),
        status=_normalize_status(row["status"]),
        expires_at=str(row["expires_at"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
        metadata={"delivery": _json_object(row["delivery_metadata_json"])},
    )


def _record_question_answer_tool_result(
    *,
    task: TaskState,
    question: QuestionInterrupt,
    answer: dict[str, Any],
) -> None:
    calls = _json_list(task.plan_json)
    if not calls:
        calls = []
    delivery = question.metadata.get("delivery") or {}
    safe_answer = ({"private_input_provided": True} if delivery.get("private_browser_value") is True else dict(answer))
    result = {
        "question_id": question.question_id,
        "question_kind": question.kind,
        "answer": safe_answer,
        "answered_by": question.respondent_user_id,
    }
    now = _now().isoformat()
    for index in range(len(calls) - 1, -1, -1):
        call = calls[index]
        if not isinstance(call, dict):
            continue
        if str(call.get("tool_id") or "").strip() != "native.ask_question":
            continue
        execution = call.get("execution")
        if not isinstance(execution, dict):
            continue
        execution_result = execution.get("result")
        if not _execution_matches_question(execution_result, question.question_id):
            continue
        updated_execution = dict(execution)
        updated_execution["status"] = "success"
        updated_execution["result"] = result
        updated_execution["exception"] = ""
        updated_execution["finished_at"] = now
        updated_call = dict(call)
        updated_call["execution"] = updated_execution
        calls[index] = updated_call
        task.plan_json = json.dumps(calls, indent=2, sort_keys=True)
        return

    calls.append(
        {
            "id": f"question-answer-{question.question_id}",
            "tool_id": "native.ask_question",
            "tool_name": "ask_question",
            "arguments": {
                "question": question.message,
                "question_kind": question.kind,
            },
            "internal_state": "Question answer received.",
            "execution": {
                "status": "success",
                "result": result,
                "exception": "",
                "started_at": now,
                "finished_at": now,
            },
        }
    )
    task.plan_json = json.dumps(calls, indent=2, sort_keys=True)


def _execution_matches_question(value: Any, question_id: str) -> bool:
    if not isinstance(value, dict):
        return False
    if str(value.get("question_id") or "").strip() == question_id:
        return True
    interrupt = value.get("question_interrupt")
    if isinstance(interrupt, dict) and str(interrupt.get("question_id") or "").strip() == question_id:
        return True
    return False


def _ensure_task_id(task: TaskState) -> str:
    task_id = str(task.task_id or "").strip()
    if not task_id:
        task_id = str(uuid.uuid4())
        task.task_id = task_id
    return task_id


def _normalize_kind(value: Any) -> QuestionKind:
    rendered = str(value or "open_text").strip().lower()
    if rendered not in {"open_text", "yes_no", "single_choice", "multi_choice", "datetime"}:
        raise ValueError(f"invalid_question_kind: {rendered}")
    return rendered  # type: ignore[return-value]


def _normalize_status(value: Any) -> QuestionStatus:
    rendered = str(value or "pending").strip().lower()
    if rendered not in {"pending", "answered", "expired", "cancelled"}:
        raise ValueError(f"invalid_question_status: {rendered}")
    return rendered  # type: ignore[return-value]


def _normalize_choices(value: Any, *, require_for_choice: bool) -> list[QuestionChoice]:
    if value is None:
        if require_for_choice:
            raise ValueError("choice_choices_required")
        return []
    if not isinstance(value, list):
        raise ValueError("question_choices_must_be_list")
    choices: list[QuestionChoice] = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("question_choice_must_be_object")
        choice_id = str(item.get("id") or "").strip()
        label = str(item.get("label") or "").strip()
        if not choice_id or not label:
            raise ValueError("question_choice_id_and_label_required")
        choices.append(QuestionChoice(id=choice_id, label=label))
    if require_for_choice and not choices:
        raise ValueError("choice_choices_required")
    return choices


def _normalize_answer(
    question: QuestionInterrupt,
    *,
    text: str | None,
    payload: dict[str, Any] | None,
) -> dict[str, Any] | None:
    value = dict(payload or {})
    raw_text = str(text or "").strip()
    if question.kind == "open_text":
        answer_text = str(value.get("text") or raw_text).strip()
        return {"text": answer_text} if answer_text else None
    if question.kind == "yes_no":
        raw_answer = value.get("answer")
        if isinstance(raw_answer, bool):
            return {"answer": raw_answer}
        lowered = str(raw_answer if raw_answer is not None else raw_text).strip().lower()
        if lowered in {"yes", "y", "true", "1", "si", "sí"}:
            return {"answer": True}
        if lowered in {"no", "n", "false", "0"}:
            return {"answer": False}
        return None
    if question.kind == "multi_choice":
        raw_choices = value.get("choice_ids")
        if not isinstance(raw_choices, list) or not raw_choices:
            return None
        valid = {choice.id: choice.label for choice in question.choices}
        selected = [str(item).strip() for item in raw_choices]
        if len(selected) != len(set(selected)) or any(item not in valid for item in selected):
            return None
        return {"choice_ids": selected, "labels": [valid[item] for item in selected]}
    if question.kind == "datetime":
        rendered = str(value.get("datetime") or raw_text).strip()
        try:
            parsed = datetime.fromisoformat(rendered.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            return None
        return {"datetime": parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")}
    raw_choice = str(value.get("choice_id") or raw_text).strip()
    for choice in question.choices:
        if raw_choice == choice.id or raw_choice.lower() == choice.label.lower():
            return {"choice_id": choice.id, "label": choice.label}
    return None


def _invalid_answer_message(question: QuestionInterrupt) -> str:
    if question.kind == "yes_no":
        return "Please answer yes or no."
    if question.kind == "single_choice":
        options = ", ".join(choice.label for choice in question.choices)
        return f"Please choose one of: {options}."
    if question.kind == "multi_choice":
        return "Please choose one or more valid options."
    if question.kind == "datetime":
        return "Please provide a valid date and time."
    return "Please provide a non-empty answer."


def _answer_text(answer: dict[str, Any]) -> str:
    if "text" in answer:
        return str(answer.get("text") or "")
    if "answer" in answer:
        return "yes" if bool(answer.get("answer")) else "no"
    if "label" in answer:
        return str(answer.get("label") or "")
    if "labels" in answer:
        return ", ".join(str(label) for label in answer.get("labels") or [])
    if "datetime" in answer:
        return str(answer.get("datetime") or "")
    return json.dumps(answer, sort_keys=True)


def _json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    try:
        parsed = json.loads(str(value or "{}"))
    except ValueError:
        return {}
    return dict(parsed) if isinstance(parsed, dict) else {}


def _json_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return list(value)
    try:
        parsed = json.loads(str(value or "[]"))
    except ValueError:
        return []
    return list(parsed) if isinstance(parsed, list) else []


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _task_state_cls() -> Any:
    from alphonse.agent_v2.core.intelligence.task_state import TaskState

    return TaskState


def _default_db_path() -> str:
    return str(default_database_path())
