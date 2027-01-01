"""Owner-claim-bound candidate checkpoints in the queue's SQLite database.

This is an experimental persistence boundary, not a registered processor.
The caller must validate read authorization and observation freshness at the
I/O boundary and again before using restored observations. Neither external
calls nor delivery are fenced by a SQLite transaction.
"""
from __future__ import annotations

from copy import deepcopy
from contextlib import contextmanager
import hashlib
import hmac
import json
import os
import re
import secrets
from typing import Any

from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.messages.experimental_claim_checkpoint import _claim_digest
from .candidate_decision_policy import OWNER_REPLY_LANGUAGE_KEY, reply_language_tag
from .owner_mcp_reply import unresolved_delivery_usage, valid_write_reply
from .owner_mcp_inventory import (
    ENABLED_INTEGRATIONS, POST_WRITE_CHECK, compound_write_reply, inventory_followup, verified_power_result, write_followup,
)
from .owner_tool_outcome import (accepts_pending_read, calendar_outcome_scope, device_state_guidance, is_tool_outcome,
                                 owner_history_read_binding, supports_execution_outcome,
                                 valid_calendar_outcome_scope, valid_pending_correlation, withdrawable_read_field,
                                 withdrawable_read_receipt)
from .owner_conversation_coverage import MODEL_VIEW_KEY, valid_projection_gaps
from .owner_status_followup import completed_status_checks, outlook_independent_findings, use_task_status_report
from .owner_household_context import HOUSEHOLD_TOOL_ID, defaults_locked, read_locked
from .owner_integration_inventory import INVENTORY_TOOL_ID, inventory_arguments, inventory_available, inventory_locked
from .single_loop_checkpoint import Checkpoint, CheckpointConflict, ExperimentalCheckpointStore, STATE_KEY, SCHEMA_VERSION
from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_candidate import CandidateState
from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import BudgetExhausted, TaskBudget
from .owner_budget import (
    HOST_ACTION_LIMIT_KEY, HOST_TOKEN_LIMITS_KEY, host_token_limits, owner_action_ceiling,
    respects_owner_budget_limits, retire_legacy_owner_budget,
)

_GMAIL_BATCH_MODEL = 'owner_gmail_batch_model'
_MCP_WRITE_DECISION = 'owner_mcp_write_decision'
_CALENDAR_OUTCOME_SCOPE = 'owner_calendar_outcome_scope'


class OwnerDesktopSourcesWithheld(CheckpointConflict):
    def __init__(self):
        super().__init__('owner_desktop_sources_withheld')


def _archive_schedule_reads(metadata, state, observations):
    """A write supersedes the list it changed. Keep its digest for the audit trail."""
    from .owner_schedules import OWNER_SCHEDULES_TOOL_ID
    prior = metadata.setdefault('owner_schedule_prior_reads', {})
    for index, ref in enumerate(list(state.evidence_sources), start=len(prior)):
        if observations[ref]['tool_id'] == OWNER_SCHEDULES_TOOL_ID:
            prior[ref] = {**observations.pop(ref), 'index': index}
            state.evidence_sources.remove(ref)
    if set(prior).intersection(state.study_assessment.get('source_digests', {})):
        # A criterion based on the old list needs a fresh assessment.
        state.study_assessment = {}


def observation_digest(observation: dict) -> str:
    """Fingerprint canonical observed bytes; this is not source authority."""
    encoded = json.dumps(observation, ensure_ascii=False, sort_keys=True, allow_nan=False,
                         separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def valid_tool_outcome_binding(binding: object, actor: str, context: Any) -> bool:
    """A bounded receipt carries no provider data, grant, or permission to retry."""
    if not isinstance(binding, dict):
        return False
    outcome = binding.get('tool_outcome')
    tool_id = binding.get('tool_id')
    if (not is_tool_outcome(outcome) or binding.get('actor') != actor
            or not isinstance(tool_id, str) or not isinstance(binding.get('arguments'), dict)
            or not supports_execution_outcome(tool_id, outcome['status'], context)):
        return False
    keys = {'actor', 'tool_id', 'arguments', 'observation_sha256', 'tool_outcome'}
    if outcome['status'] == 'withheld':
        keys.add('withheld_observation_sha256')
        from .owner_tool_outcome import withdrawn_read_source

        if withdrawn_read_source(binding) is None:
            return False
    if 'source_scope_sha256' in binding:
        keys.add('source_scope_sha256')
        if (outcome['status'] not in {'denied', 'failed', 'incomplete', 'pending'}
                or not valid_calendar_outcome_scope(tool_id, binding['source_scope_sha256'])):
            return False
    if 'pending_correlation' in binding:
        keys.add('pending_correlation')
        registry = getattr(context, 'tools', None)
        if (outcome['status'] != 'pending' or registry is None or not accepts_pending_read(registry.get(tool_id))
                or not valid_pending_correlation(binding['pending_correlation'])):
            return False
    return set(binding) == keys and binding['observation_sha256'] == observation_digest(outcome)


def _decision_digest(decision: Any) -> str:
    """Bind the exact JSON decision without retaining its private bytes."""
    encoded = json.dumps(decision, ensure_ascii=False, sort_keys=True,
                         separators=(',', ':'), allow_nan=False).encode('utf-8')
    if len(encoded) > 262144:
        raise ValueError('owner_atomic_decision_too_large')
    return hashlib.sha256(encoded).hexdigest()


_DECISION_BINDING_KEYS = frozenset({'reservation_id', 'claim_digest', 'decision_sha256', 'projection_sha256'})


def _matches_decision(marker: Any, receipt: Any, decision: Any, fingerprint: str) -> bool:
    return bool(isinstance(marker, dict)
        and set(marker) in (_DECISION_BINDING_KEYS, _DECISION_BINDING_KEYS | {'recovery_scope'})
        and ('recovery_scope' not in marker or (isinstance(marker['recovery_scope'], str)
                                                and re.fullmatch(r'[0-9a-f]{64}', marker['recovery_scope'])))
        and marker['claim_digest'] == _claim_digest(receipt)
        and isinstance(fingerprint, str) and re.fullmatch(r'[0-9a-f]{64}', fingerprint)
        and marker['projection_sha256'] == fingerprint
        and marker['decision_sha256'] == _decision_digest(decision))


def _steering_claim_in_lineage(metadata: dict, receipt: Any, claimed: str) -> bool:
    """Keep accepted steering bound to its original claim across continuation."""
    valid = {_claim_digest(receipt)}
    if claimed in valid:
        return True
    try:
        lineage = metadata.get('owner_continuation_reclaim')
        if lineage is not None:
            pause = metadata.get('owner_continuation_pause')
            if (not isinstance(lineage, dict) or not isinstance(pause, dict)
                    or lineage.get('current_claim_digest') not in valid
                    or lineage.get('original_claim_digest') != pause.get('claim_digest')
                    or lineage.get('pause_sha256') != _decision_digest(pause)
                    or lineage.get('grant_sha256') != _decision_digest(metadata.get('owner_continuation_grant'))):
                return False
            valid.add(lineage['original_claim_digest'])
        def add_crashes(crashes):
            if not isinstance(crashes, list):
                raise ValueError('invalid continuation lineage')
            for crash in reversed(crashes):
                if (not isinstance(crash, dict) or set(crash) != {'from', 'to', 'grant_sha256'}
                        or crash['to'] not in valid or not isinstance(crash['from'], str)):
                    raise ValueError('invalid continuation lineage')
                valid.add(crash['from'])
        add_crashes(metadata.get('owner_continuation_crash_lineage', []))
        history = metadata.get('owner_continuation_history', [])
        if not isinstance(history, list):
            return False
        for entry in reversed(history):
            if not isinstance(entry, dict):
                return False
            link = entry.get('reclaim')
            if link is not None:
                pause = entry.get('pause')
                if (not isinstance(link, dict) or not isinstance(pause, dict)
                        or link.get('current_claim_digest') not in valid
                        or link.get('original_claim_digest') != pause.get('claim_digest')
                        or link.get('pause_sha256') != _decision_digest(pause)
                        or link.get('grant_sha256') != _decision_digest(entry.get('grant'))):
                    return False
                valid.add(link['original_claim_digest'])
            add_crashes(entry.get('crash_before_pause', []))
        return claimed in valid
    except (KeyError, TypeError, ValueError):
        return False


def verify_finalized_owner_ack(queue: SQLiteMessageQueue, message_id: str, token: str) -> bool:
    """Verify a previously committed owner ack without recreating a claim.

    Caller must authenticate the local peer. A committed acknowledgment is a
    client action, not proof that a human read the response.
    """
    if (type(queue) is not SQLiteMessageQueue or not queue.experimental_claim_fencing
            or not isinstance(message_id, str) or re.fullmatch(r'[0-9a-f]{32}', message_id) is None
            or not isinstance(token, str) or re.fullmatch(r'[0-9a-f]{32}', token) is None):
        return False
    try:
        with queue._connect() as conn:
            conn.execute('BEGIN')
            supplied = hashlib.sha256(token.encode('ascii')).hexdigest()
            return _finalized_owner_reply(conn, message_id, supplied=supplied) is not None
    except Exception:
        return False


def _recorded_reply_language(metadata):
    marker = metadata.get(OWNER_REPLY_LANGUAGE_KEY)
    return reply_language_tag(marker.get('tag')) if isinstance(marker, dict) else None


def _finalized_owner_reply(conn, message_id: str, *, supplied=None, owner=None, include_selected=False):
    """Read the bound finalized reply. Caller authenticates the local owner."""
    if supplied is None and not owner:
        return None
    row = conn.execute("""SELECT o.owner_id,o.peer_uid,o.payload_sha256,o.created_at,
            o.history_version,o.history_event_id,c.task_state_json,c.owner_id AS checkpoint_owner
        FROM v2_trusted_owner_ingress o
        JOIN v2_user_settings s ON s.key='admin_user_id' AND s.value=o.owner_id
        JOIN v2_users u ON u.user_id=o.owner_id AND u.role IN ('admin','owner') AND u.is_active=1
        JOIN v2_task_checkpoints c ON c.task_id=o.message_id AND c.owner_id=o.owner_id
        WHERE o.message_id=? AND NOT EXISTS
            (SELECT 1 FROM v2_inbound_messages q WHERE q.message_id=o.message_id)""", (message_id,)).fetchone()
    if row is None or row['peer_uid'] != os.getuid() or (owner is not None and row['owner_id'] != owner):
        return None
    raw = json.loads(row['task_state_json'])
    metadata = raw['metadata']
    marker = metadata['owner_read_desktop_pickup_started']
    selected = metadata['owner_read_selected_draft']
    state = CandidateState.restore(metadata[STATE_KEY]['state'])
    if (raw.get('task_id') != message_id or raw.get('message_id') != message_id
            or raw.get('user') != row['owner_id'] or raw.get('intelligence_engine') != 'single_loop_experimental'
            or state.task_id != message_id or state.actor != row['owner_id']
            or state.status not in {'completed', 'waiting_user'}
            or selected.get('kind') != ('answer' if state.status == 'completed' else 'question')
            or state.inflight or marker.get('status') != 'client_acknowledged'
            or marker.get('channel') != 'desktop'
            or (owner is not None and marker.get('claim_digest') != selected.get('claim_digest'))
            or not isinstance(marker.get('acknowledgement_sha256'), str)
            or re.fullmatch(r'[0-9a-f]{64}', marker['acknowledgement_sha256']) is None
            or (supplied is not None and not hmac.compare_digest(marker['acknowledgement_sha256'], supplied))
            or marker.get('answer_sha256') != selected.get('answer_sha256')
            or marker.get('answer_sha256') != hashlib.sha256(state.response.encode('utf-8')).hexdigest()):
        return None
    rows = conn.execute("""SELECT * FROM v2_conversation_events
        WHERE source_message_id IN (?,?)""", (f'inbound:{message_id}', f'outbound:owner:{message_id}')).fetchall()
    entries = {item['source_message_id']: (item['role'], item['content'], item['owner_user_id']) for item in rows}
    observations = metadata['owner_read_observations']
    if not isinstance(observations, dict) or selected.get('evidence_bindings_sha256') != _decision_digest(observations):
        return None
    from alphonse.agent_v2.core.messages.sqlite_queue import finalized_owner_history_matches
    if not finalized_owner_history_matches(conn, message_id, row['owner_id'], raw):
        return None
    from .owner_clock import display_response
    from .owner_mcp import report_sources
    sources = report_sources(observations, selected)
    options = dict(preserve_mixed_report=selected.get('preserve_mixed_report') is True,
                   status_question=selected.get('status_question') is True,
                   reply_language=_recorded_reply_language(metadata),
                   continued_status=selected.get('continued_status') is True)
    display = display_response(state.response, sources, **options)
    # Previously the calendar formatter always used the original English
    # receipt. Recompute it from the same bound observations for old history.
    if (entries.get(f'outbound:owner:{message_id}') != ('assistant', display, row['owner_id'])
            and any(b['tool_id'] == 'native.owner_calendar_agenda' for b in sources.values())):
        display = display_response(state.response, sources, legacy_calendar=True, **options)
    # Older verified history included host scheduling notes in English.
    if (entries.get(f'outbound:owner:{message_id}') != ('assistant', display, row['owner_id'])
            and any(b['tool_id'] in {'native.owner_schedules', 'native.scheduled_task'} for b in sources.values())):
        display = display_response(state.response, sources, legacy_schedule=True, legacy_calendar=True, **options)
    if entries != {f'inbound:{message_id}': ('user', raw['goal'], row['owner_id']),
                       f'outbound:owner:{message_id}': ('assistant', display, row['owner_id'])}:
        return None
    return (state, observations, selected, options['reply_language']) if include_selected else (state, observations)


class OwnerAtomicCheckpoint:
    """Persist candidate state, budget and captured read bindings atomically.

    All methods require the same live owner claim. A reservation is not proof
    that a tool is authorized, nor is a captured observation proof it remains
    visible or fresh. An unresolved reservation must not be replayed.
    """

    def __init__(self, queue: SQLiteMessageQueue, store: ExperimentalCheckpointStore, task: Any, receipt: Any, *, clock):
        if (type(queue) is not SQLiteMessageQueue or not isinstance(store, ExperimentalCheckpointStore)
                or not callable(clock) or not os.path.samefile(queue.db_path, store.store.db_path)):
            raise ValueError('owner_atomic_checkpoint_configuration_invalid')
        self.queue, self.store, self.task, self.receipt, self.clock = queue, store, task, receipt, clock
        with queue._connect() as conn:
            table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_schedule_occurrences'").fetchone()
            self.scheduled_origin = bool(table and conn.execute(
                'SELECT 1 FROM v2_owner_schedule_occurrences WHERE message_id=?', (task.message_id,)).fetchone())
            telegram_table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_telegram_ingress'").fetchone()
            self.telegram_origin = bool(telegram_table and conn.execute(
                'SELECT 1 FROM v2_owner_telegram_ingress WHERE message_id=?', (task.message_id,)).fetchone())
            if self.scheduled_origin and self.telegram_origin:
                raise ValueError('owner_atomic_checkpoint_origin_conflict')
        self.version = None
        self._household_view = None
        self._opening_language_candidate = None
        self.reminder_choices = ()
        self.separate_question = None
        self.reminder_context = ()
        self.refused_reply = None
        self.declined_reminder = None
        self.private_gmail_web_summary = None

    def household_defaults(self):
        """Load only the authenticated speaker's short, routine defaults."""
        if self.scheduled_origin or self.telegram_origin or self.task.metadata.get('separate_conversation'):
            raise CheckpointConflict('household_context_access_denied')
        with self._transaction() as conn:
            view = defaults_locked(conn, self.task.user)
        self._household_view = self._defaults_receipt(view)
        return view

    @staticmethod
    def _defaults_receipt(view):
        return {'household_revision': view['household_revision'], 'preference_revision': view['preference_revision'],
                'sha256': observation_digest(view)}

    @staticmethod
    def _check_household(conn, actor, metadata):
        receipt = metadata.get('owner_household_view')
        selected = metadata.get('owner_read_selected_draft', {})
        if ('household_view' in selected and selected['household_view'] != receipt
                or receipt is not None and receipt != OwnerAtomicCheckpoint._defaults_receipt(defaults_locked(conn, actor))):
            raise CheckpointConflict('household_context_changed')
        for item in metadata['owner_read_observations'].values():
            if item.get('tool_id') == HOUSEHOLD_TOOL_ID and 'tool_outcome' not in item:
                if (item.get('actor') != actor or item.get('observation_sha256')
                        != observation_digest(read_locked(conn, actor, item['arguments']))):
                    raise CheckpointConflict('household_context_changed')

    def note_opening_reply_language(self, tag):
        self._opening_language_candidate = reply_language_tag(tag)

    @contextmanager
    def _transaction(self, *, _finalize=None):
        if self.telegram_origin:
            from .owner_telegram_ingress import telegram_owner_claim_transaction
            transaction = telegram_owner_claim_transaction(self.queue, self.receipt, self.task, clock=self.clock, _finalize=_finalize)
        else:
            claim = (self.queue.trusted_scheduled_owner_claim_transaction if self.scheduled_origin
                     else self.queue.trusted_local_owner_claim_transaction)
            transaction = claim(self.receipt, self.task, clock=self.clock, _finalize=_finalize)
        def check(conn):
            exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_continuation_cancellations'").fetchone()
            if exists and conn.execute('SELECT 1 FROM v2_owner_continuation_cancellations WHERE message_id=?',
                                       (self.task.message_id,)).fetchone():
                raise CheckpointConflict('owner_continuation_cancelled')
        with transaction as conn:
            check(conn)
            yield conn
            check(conn)

    def check_claim(self, reservation_id: str, kind: str, *, tool_id: str = '', arguments: dict | None = None) -> bool:
        """Check the claim and exact active action immediately before dispatch.

        The check cannot fence I/O after this transaction releases its lock.
        """
        expected = {'reservation_id': reservation_id, 'kind': kind, 'tool_id': tool_id,
                    'arguments': arguments, 'claim_digest': _claim_digest(self.receipt)}
        try:
            with self._transaction() as conn:
                _, raw, state, budget = self._load(conn, self.version)
                if (tool_id == 'native.owner_disposable_handoff' and conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_steering'").fetchone()
                        and conn.execute('SELECT 1 FROM v2_owner_steering WHERE message_id=? AND owner_id=?',
                                         (self.task.message_id, state.actor)).fetchone()):
                    # Fixture scope is pre-bound to the original authenticated
                    # request; any steering requires a new fixture scope.
                    return False
                pending = budget.to_dict()['reservations'].get(reservation_id)
                return (state.status == 'running' and state.inflight == reservation_id
                        and isinstance(pending, dict) and pending['status'] == 'reserved' and pending['kind'] == kind
                        and json.dumps(raw['metadata'].get('owner_read_pending_action'), sort_keys=True)
                        == json.dumps(expected, sort_keys=True))
        except Exception:
            return False

    def steering_context(self) -> list[str]:
        """Read ordered steer text only under the current verified owner claim."""
        with self._transaction() as conn:
            _, raw, _, _ = self._load(conn, self.version)
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_steering'").fetchone():
                return []
            rows = conn.execute('''SELECT * FROM v2_owner_steering WHERE message_id=? AND owner_id=?
                ORDER BY sequence''', (self.task.message_id, self.task.user)).fetchall()
            result = []
            for row in rows:
                digest = hashlib.sha256((row['id'] + '\0' + row['content']).encode()).hexdigest()
                if (row['peer_uid'] != os.getuid() or not _steering_claim_in_lineage(raw['metadata'], self.receipt, row['claim_digest'])
                        or not hmac.compare_digest(row['content_digest'], digest)):
                    raise CheckpointConflict('owner_steering_binding_unavailable')
                result.append(row['content'])
            return result

    def mark_steering_included(self, decision: dict, fingerprint: str, cancellation_checker) -> None:
        """Record validated model-input inclusion, never task/effect success."""
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, self.version)
            marker = raw['metadata'].get('owner_steering_pending_projection')
            if marker is None:
                return
            selected = raw['metadata'].get('owner_read_pending_decision')
            if (not callable(cancellation_checker) or cancellation_checker() is not False
                    or state.status != 'running' or state.inflight
                    or budget.usage()['unknown_usage'] or not budget.within_work_limits()
                    or not isinstance(marker, dict)
                    or marker.get('projection_sha256') != fingerprint
                    or not _matches_decision(selected, self.receipt, decision, fingerprint)):
                raise CheckpointConflict('owner_steering_projection_unavailable')
            rows = conn.execute('''SELECT * FROM v2_owner_steering WHERE message_id=? AND owner_id=?
                ORDER BY sequence''', (self.task.message_id, self.task.user)).fetchall()
            ids = [item['id'] for item in rows]
            if (ids != marker.get('steering_ids')
                    or _decision_digest([[item['id'], item['content_digest']] for item in rows]) != marker.get('steering_sha256')):
                raise CheckpointConflict('owner_steering_projection_unavailable')
            for item in rows:
                digest = hashlib.sha256((item['id'] + '\0' + item['content']).encode()).hexdigest()
                if (item['peer_uid'] != os.getuid() or not _steering_claim_in_lineage(raw['metadata'], self.receipt, item['claim_digest'])
                        or not hmac.compare_digest(item['content_digest'], digest)):
                    raise CheckpointConflict('owner_steering_binding_unavailable')
            conn.execute("UPDATE v2_owner_steering SET status='included_in_planning' WHERE message_id=? AND owner_id=? AND status='accepted'",
                         (self.task.message_id, self.task.user))
            raw['metadata']['owner_steering_included_projection'] = marker
            del raw['metadata']['owner_steering_pending_projection']
            if cancellation_checker() is not False:
                raise CheckpointConflict('owner_steering_cancelled')
            result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version

    def _load(self, conn, version, *, allow_paused=False):
        row = self.store._row(conn, self.task.task_id)
        raw = self.store._validate_identity(row, self.task.task_id, self.task.user, version)
        if raw.get('message_id') != self.receipt.message_id:
            raise CheckpointConflict('owner_atomic_checkpoint_identity_mismatch')
        if 'owner_continuation_pause' in raw['metadata'] and not allow_paused:
            raise CheckpointConflict('owner_continuation_paused')
        if 'owner_deferred_work' in raw['metadata']:
            raise CheckpointConflict('owner_work_deferred')
        envelope = raw['metadata'].get(STATE_KEY)
        if (not isinstance(envelope, dict) or set(envelope) != {'schema_version', 'state', 'budget'}
                or type(envelope['schema_version']) is not int or envelope['schema_version'] != SCHEMA_VERSION):
            raise CheckpointConflict('owner_atomic_envelope_invalid')
        state = CandidateState.restore(envelope['state'])
        budget = TaskBudget.from_dict(envelope['budget'])
        if not respects_owner_budget_limits(budget, self.task.metadata, raw['metadata']):
            raise CheckpointConflict('owner_budget_limit_mismatch')
        pending = budget.usage()['in_flight']
        expected_pending = {state.inflight} if state.inflight else set()
        if 'paired_cancel_review' in raw['metadata']:
            marker = raw['metadata']['paired_cancel_review']
            review_id = marker.get('reservation_id') if isinstance(marker, dict) else None
            requests = budget.to_dict()['reservations']
            parent = raw['metadata'].get('owner_read_pending_action')
            if (not self.telegram_origin or not state.inflight or not isinstance(review_id, str)
                    or review_id == state.inflight or marker.get('parent_id') != state.inflight
                    or not isinstance(parent, dict) or parent.get('kind') != 'model'
                    or parent.get('reservation_id') != state.inflight
                    or any(requests.get(k, {}).get('kind') != 'model' or requests[k]['lane'] != 'work'
                           for k in (review_id, state.inflight))):
                raise CheckpointConflict('owner_parallel_review_invalid')
            expected_pending.add(review_id)
        if _GMAIL_BATCH_MODEL in raw['metadata']:
            marker = raw['metadata'][_GMAIL_BATCH_MODEL]
            parent = raw['metadata'].get('owner_read_pending_action')
            arguments = parent.get('arguments') if isinstance(parent, dict) else None
            self._check_gmail_batch_parent(raw, state, budget, arguments, allow_terminal=True)
            batch_id = marker.get('reservation_id') if isinstance(marker, dict) else None
            batch = budget.to_dict()['reservations'].get(batch_id, {}) if isinstance(batch_id, str) else {}
            if (batch_id == state.inflight or marker != self._gmail_batch_marker(state.inflight, batch_id, arguments)
                    or batch.get('kind') != 'model' or batch.get('lane') != 'work'):
                raise CheckpointConflict('owner_atomic_gmail_batch_mismatch')
            expected_pending.add(batch_id)
        if (state.task_id != self.task.task_id or state.actor != self.task.user
                or set(pending) != expected_pending):
            raise CheckpointConflict('owner_atomic_state_invalid')
        return row, raw, state, budget

    def initialize(self, state: CandidateState, budget: TaskBudget, *, host_action_limit: int | None = None,
                   token_limits: dict | None = None) -> Checkpoint:
        policy = {HOST_ACTION_LIMIT_KEY: host_action_limit} if host_action_limit is not None else {}
        if token_limits:
            policy[HOST_TOKEN_LIMITS_KEY] = token_limits
        if (state.task_id != self.task.task_id or state.actor != self.task.user
                or state.status != 'running' or state.inflight or state.evidence_sources
                or state.response or state.blocker or budget.revision != 0
                or not respects_owner_budget_limits(budget, self.task.metadata, policy)):
            raise ValueError('owner_atomic_initial_state_invalid')
        CandidateState.restore(state.snapshot())
        TaskBudget.from_dict(budget.to_dict())
        with self._transaction() as conn:
            if self.store._row(conn, state.task_id) is not None:
                raise CheckpointConflict('owner_atomic_checkpoint_already_exists')
            version = self.store.store.save_task_checkpoint(self.task, status='running', connection=conn)
            row = self.store._row(conn, state.task_id)
            raw = self.store._validate_identity(row, state.task_id, state.actor, version)
            raw['metadata']['owner_read_observations'] = {}
            raw['metadata'].update(policy)
            result = self.store._write(conn, row, raw, state, budget)
            if not self.scheduled_origin:
                from alphonse.agent_v2.core.messages.claim_fence import _time
                from .owner_claim_continuity import record_owner_worker_claim

                record_owner_worker_claim(conn, self.receipt, _time(self.clock()))
        self.version = result.version
        return result

    def load(self, *, expected_version: int) -> tuple[Checkpoint, dict]:
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, expected_version, allow_paused=True)
            if 'owner_read_pending_decision' in raw['metadata']:
                raise CheckpointConflict('owner_atomic_pending_decision_unresolved')
            observations = raw['metadata'].get('owner_read_observations')
            if not isinstance(observations, dict) or set(observations) != set(state.evidence_sources):
                raise CheckpointConflict('owner_atomic_observation_bindings_invalid')
            return Checkpoint(row['version'], state, budget), deepcopy(observations)

    def mcp_inventory_followup_bindings(self):
        # Dispatch authorization may run with a pending model selection.
        # Inspect only the previously settled, actor-bound observations.
        with self._transaction() as conn:
            _, raw, state, _ = self._load(conn, self.version)
            observations = raw['metadata'].get('owner_read_observations')
            if not isinstance(observations, dict) or set(observations) != set(state.evidence_sources):
                raise CheckpointConflict('owner_atomic_observation_bindings_invalid')
            return deepcopy(observations) if write_followup(observations) is not None else None

    def mark_ready_handoff(self) -> None:
        """Record a completed cancellation handoff before exposing a draft.

        The caller must hold the daemon's kill-switch handoff lock and its
        single-instance lock. This only records a selected, unpicked draft; it
        does not authorize pickup, settle an effect, or extend the lease.
        """
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, self.version)
            md = raw['metadata']
            selected = md.get('owner_read_selected_draft')
            expected_ready = {
                'schema_version': 1, 'claim_digest': _claim_digest(self.receipt),
                'selected_sha256': _decision_digest(selected),
            } if isinstance(selected, dict) else None
            if (expected_ready is not None and md.get('owner_read_ready_handoff') == expected_ready
                    and 'owner_read_desktop_pickup_started' not in md
                    and state.status in {'completed', 'waiting_user'} and not state.inflight
                    and not budget.usage()['in_flight'] and not unresolved_delivery_usage(budget)
                    and 'owner_read_pending_action' not in md and 'owner_read_pending_decision' not in md
                    and selected.get('claim_digest') == _claim_digest(self.receipt)
                    and selected.get('answer_sha256') == hashlib.sha256(state.response.encode('utf-8')).hexdigest()):
                return
            if (state.status not in {'completed', 'waiting_user'} or state.inflight
                    or budget.usage()['in_flight'] or unresolved_delivery_usage(budget)
                    or 'owner_read_pending_action' in md or 'owner_read_pending_decision' in md
                    or 'owner_read_desktop_pickup_started' in md or 'owner_read_ready_handoff' in md
                    or not isinstance(selected, dict)
                    or selected.get('claim_digest') != _claim_digest(self.receipt)
                    or selected.get('answer_sha256') != hashlib.sha256(state.response.encode('utf-8')).hexdigest()):
                raise CheckpointConflict('owner_ready_handoff_unavailable')
            md['owner_read_ready_handoff'] = {
                'schema_version': 1, 'claim_digest': _claim_digest(self.receipt),
                'selected_sha256': _decision_digest(selected),
            }
            result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version

    def _integration_audit_scope(self, conn, actor):
        connections = inventory_locked(conn, actor, include_health_checks=True)['connections']
        return {observation_digest(item): item for item in connections}

    def _render_integration_audit(self, conn, raw, state, budget, context, *, interruption=None,
                                  connections=None):
        from .owner_failure_recovery import _opening_reply_language
        from .owner_integration_audit import render_inventory_audit

        if self.scheduled_origin or self.telegram_origin or not inventory_available(context):
            raise CheckpointConflict('owner_integration_inventory_unavailable')
        observations = raw['metadata']['owner_read_observations']
        inventories = [item for item in observations.values()
                       if item.get('tool_id') == INVENTORY_TOOL_ID
                       and item.get('arguments') == {'include_health_checks': True}]
        if len(inventories) != 1:
            raise CheckpointConflict('owner_integration_inventory_unavailable')
        inventory = inventories[0].get('inventory_observation')
        if inventory is None or observation_digest(inventory) != inventories[0]['observation_sha256']:
            raise CheckpointConflict('owner_integration_inventory_unavailable')
        receipts = []
        for binding in observations.values():
            field = withdrawable_read_field(binding['tool_id'])
            payload = binding.get(field) if field is not None else None
            if payload is not None:
                if observation_digest(payload) != binding['observation_sha256']:
                    raise CheckpointConflict('owner_integration_inventory_unavailable')
                receipts.append((binding['tool_id'], binding['arguments'], payload))
        return render_inventory_audit(conn, state.actor, inventory, receipts,
                                      language=_opening_reply_language(raw, budget) or 'en',
                                      mcp_service=getattr(context, 'owner_mcp_service', None),
                                      interruption=interruption, current_connections=connections)

    def finish_blocked_integration_audit(self, context):
        """Select a partial report for an interrupted, fully accounted read-only audit."""
        from .owner_integration_audit import AUDIT_REPLY

        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, self.version)
            metadata = raw['metadata']
            if (self.scheduled_origin or self.telegram_origin or state.status != 'blocked'
                    or state.inflight or budget.usage()['in_flight'] or unresolved_delivery_usage(budget)
                    or context.cancellation_checker() is not False
                    or any(key in metadata for key in ('owner_read_pending_decision', 'owner_read_pending_action',
                                                       'owner_read_selected_draft', 'owner_steering_included_projection'))
                    or self._has_steering_locked(conn)):
                return None
            observations = metadata['owner_read_observations']
            self._render_integration_audit(conn, raw, state, budget, context)
            blocker = state.blocker
            if 'budget' in blocker.lower() or blocker in {'candidate_deadline_exceeded', 'candidate_input_reservation_too_small'}:
                interruption = 'budget'
            else:
                # A failed or unavailable model decision gives no direct
                # proof the inference provider itself was out of service.
                interruption = 'loop'
            state.status, state.blocker, state.response = 'completed', '', AUDIT_REPLY
            metadata['owner_read_selected_draft'] = {
                'schema_version': 1, 'kind': 'answer', 'integration_audit': True,
                'audit_interruption': interruption, 'audit_blocker': blocker,
                'claim_digest': _claim_digest(self.receipt),
                'answer_sha256': hashlib.sha256(AUDIT_REPLY.encode('utf-8')).hexdigest(),
                'evidence_refs': list(state.evidence_sources), 'evidence_bindings_sha256': _decision_digest(observations),
            }
            result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version
        return result.state

    def _has_steering_locked(self, conn):
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_steering'").fetchone():
            return False
        return conn.execute('SELECT 1 FROM v2_owner_steering WHERE message_id=? AND owner_id=? LIMIT 1',
                            (self.task.message_id, self.task.user)).fetchone() is not None

    def _withhold_desktop_draft(self, conn, row, raw, state, budget, refs, context, *, picked_up):
        from .owner_partial_report import PARTIAL_REPORT_KEY, withheld_desktop_report

        metadata = raw['metadata']
        selected = metadata['owner_read_selected_draft']
        claim_digest = _claim_digest(self.receipt)
        if (self.scheduled_origin or self.telegram_origin or state.inflight
                or budget.usage()['in_flight'] or unresolved_delivery_usage(budget)
                or context.cancellation_checker() is not False
                or getattr(context, '_owner_authority_required', False) is not False
                or PARTIAL_REPORT_KEY in metadata or 'owner_read_pending_action' in metadata
                or 'owner_read_pending_decision' in metadata
                or selected.get('claim_digest') != claim_digest
                or selected.get('evidence_refs') != state.evidence_sources):
            raise CheckpointConflict('owner_desktop_pickup_unavailable')
        if not picked_up and metadata.get('owner_read_ready_handoff') != {
                'schema_version': 1, 'claim_digest': claim_digest, 'selected_sha256': _decision_digest(selected)}:
            raise CheckpointConflict('owner_desktop_pickup_unavailable')
        bindings = metadata['owner_read_observations']
        if set(bindings) != set(state.evidence_sources) or not refs <= bindings.keys():
            raise CheckpointConflict('owner_desktop_pickup_unavailable')
        for ref in refs:
            self._withdraw_read_locked(conn, state.actor, bindings[ref], context)
        del metadata['owner_read_selected_draft']
        metadata.pop('owner_read_ready_handoff', None)
        state.status = 'blocked'
        state.blocker = 'candidate_evidence_changed_or_revoked'
        state.response = ''
        metadata[PARTIAL_REPORT_KEY] = withheld_desktop_report(conn, state.actor, bindings)
        return self.store._write(conn, row, raw, state, budget)

    def _withdraw_read_locked(self, conn, actor, binding, context):
        tool = binding.get('tool_id')
        field = withdrawable_read_field(tool)
        if not self._active_read_outcome_context(context, tool) or binding.get('actor') != actor:
            raise CheckpointConflict('owner_atomic_withhold_unavailable')
        if field is None:
            if not self._history_read_withdrawn_locked(conn, actor, binding, context):
                raise CheckpointConflict('owner_atomic_withhold_unavailable')
            binding.pop('conversation_window', None)
            binding.pop('conversation_source_ids', None)
            binding.pop('conversation_source_views', None)
        else:
            payload = binding.get(field)
            if (set(binding) != {'actor', 'tool_id', 'arguments', 'observation_sha256', field}
                    or not withdrawable_read_receipt(tool, binding['arguments'], payload)
                    or binding['observation_sha256'] != observation_digest(payload)):
                raise CheckpointConflict('owner_atomic_withhold_unavailable')
            del binding[field]
        outcome = {'status': 'withheld', 'reason': 'evidence_unavailable'}
        binding.update(withheld_observation_sha256=binding['observation_sha256'],
                       observation_sha256=observation_digest(outcome), tool_outcome=outcome)

    def _history_read_withdrawn_locked(self, conn, actor, binding, context):
        from alphonse.agent_v2.conversations import SQLiteConversationStore
        from .owner_private_history import owner_history_bindings_unavailable

        conversation = context.conversation_store
        return (type(conversation) is SQLiteConversationStore
                and os.path.samefile(self.queue.db_path, conversation.db_path)
                and owner_history_bindings_unavailable(conn, actor, (binding,)))

    def history_read_withdrawn(self, ref, context, *, expected_version):
        with self._transaction() as conn:
            _, raw, state, _ = self._load(conn, expected_version)
            if context.cancellation_checker() is not False or ref not in state.evidence_sources:
                return False
            return self._history_read_withdrawn_locked(conn, state.actor, raw['metadata']['owner_read_observations'][ref],
                                                     context)

    def take_desktop_draft(self, context: Any) -> dict:
        """Start one owner-only pickup after revalidating its sources.

        A started pickup is never replayed automatically: a lost IPC response
        leaves delivery uncertain. This does not confirm user receipt, fence
        external I/O, authorize other channels, or enable the normal daemon.
        """
        if self.telegram_origin:
            raise CheckpointConflict('owner_desktop_pickup_unavailable')
        from .owner_authority_bridge import context_authority_active
        from .owner_read_recovery import restore_owner_read_observations
        if not context_authority_active(context):
            raise CheckpointConflict('owner_desktop_pickup_unavailable')
        expected_version = self.version
        withheld = set()
        restore_owner_read_observations(self, context, expected_version=expected_version, allow_completed=True,
                                        withheld_private_reads=withheld if not self.scheduled_origin else None)
        acknowledgement_token = secrets.token_hex(16)
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, expected_version)
            metadata = raw['metadata']
            if 'owner_clarification' in self.task.metadata:
                from .owner_clarification import load_bound_owner_question
                from .owner_monitor import committed_monitor_reply_locked

                binding = self.task.metadata['owner_clarification']
                if not committed_monitor_reply_locked(conn, self.task.message_id, self.task.user, binding, state.response):
                    load_bound_owner_question(conn, self.task.user, binding)
            if 'owner_followup' in self.task.metadata:
                from .owner_clarification import load_bound_owner_followup
                load_bound_owner_followup(conn, self.task.user, self.task.metadata['owner_followup'])
            selected = metadata.get('owner_read_selected_draft')
            observations = metadata.get('owner_read_observations')
            self._check_household(conn, state.actor, metadata)
            steer_marker = metadata.get('owner_steering_included_projection')
            if (steer_marker is None and conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_steering'").fetchone()
                    and conn.execute('SELECT 1 FROM v2_owner_steering WHERE message_id=? AND owner_id=? LIMIT 1',
                                     (self.task.message_id, self.task.user)).fetchone()):
                raise CheckpointConflict('owner_steering_projection_unavailable')
            if steer_marker is not None:
                if not isinstance(steer_marker, dict) or not isinstance(selected, dict):
                    raise CheckpointConflict('owner_steering_projection_unavailable')
                steer_rows = conn.execute('''SELECT * FROM v2_owner_steering WHERE message_id=? AND owner_id=?
                    ORDER BY sequence''', (self.task.message_id, self.task.user)).fetchall()
                if (steer_marker.get('reservation_id') != selected.get('model_reservation_id')
                        or steer_marker.get('projection_sha256') != selected.get('projection_sha256')
                        or steer_marker.get('steering_ids') != [item['id'] for item in steer_rows]
                        or steer_marker.get('steering_sha256') != _decision_digest([[item['id'], item['content_digest']] for item in steer_rows])):
                    raise CheckpointConflict('owner_steering_projection_unavailable')
                for item in steer_rows:
                    digest = hashlib.sha256((item['id'] + '\0' + item['content']).encode()).hexdigest()
                    if (item['status'] != 'included_in_planning' or item['peer_uid'] != os.getuid()
                            or not _steering_claim_in_lineage(metadata, self.receipt, item['claim_digest'])
                            or not hmac.compare_digest(item['content_digest'], digest)):
                        raise CheckpointConflict('owner_steering_binding_unavailable')
            if (state.status not in {'completed', 'waiting_user'} or state.inflight or not state.response.strip()
                    or context.cancellation_checker() is not False
                    or 'owner_read_pending_decision' in metadata or 'owner_read_pending_action' in metadata
                    or 'owner_read_desktop_pickup_started' in metadata
                    or not isinstance(selected, dict) or selected.get('schema_version') != 1
                    or selected.get('kind') != ('answer' if state.status == 'completed' else 'question')
                    or selected.get('claim_digest') != _claim_digest(self.receipt)
                    or selected.get('answer_sha256') != hashlib.sha256(state.response.encode('utf-8')).hexdigest()
                    or selected.get('evidence_refs') != state.evidence_sources
                    or not isinstance(observations, dict) or set(observations) != set(state.evidence_sources)
                    or selected.get('evidence_bindings_sha256') != _decision_digest(observations)):
                raise CheckpointConflict('owner_desktop_pickup_unavailable')
            audit = selected.get('integration_audit') is True
            if audit and (self.scheduled_origin or state.status != 'completed'):
                raise CheckpointConflict('owner_integration_inventory_unavailable')
            from .owner_gmail import OWNER_GMAIL_TOOL_ID
            from .owner_outlook import OWNER_OUTLOOK_TOOL_ID, outlook_inbox_result
            from .owner_calendar import OWNER_CALENDAR_TOOL_ID
            from .owner_calendar_edit import (OWNER_CALENDAR_EDIT_TOOL_ID, calendar_edit_reply_available,
                                               calendar_edit_response)
            from .owner_gmail_search import OWNER_GMAIL_SEARCH_TOOL_ID
            from .owner_private_history import private_card_companion, render_private_card
            from . import owner_mcp
            from .owner_reminder_create import OWNER_REMINDER_CREATE_TOOL_ID, REMINDER_REJECTION, valid_reminder_locked
            from .owner_schedule_create import SCHEDULED_TASK_TOOL_ID, valid_schedule_locked
            from .owner_schedule_cancel import valid_cancel_locked
            from .owner_knowledge_snapshot import OWNER_KNOWLEDGE_TOOL_ID, matches_owner_knowledge_locked
            status_question = (selected.get('status_question') is True and state.status == 'waiting_user'
                               and not self.scheduled_origin and completed_status_checks(observations))
            deferred = metadata.get('owner_deferred_resume')
            historical_refs = frozenset(deferred['evidence_refs']) if deferred else frozenset()
            from datetime import datetime
            delivery_as_of = datetime.fromisoformat(deferred['delivery_as_of']) if deferred and 'delivery_as_of' in deferred else None
            for ref, binding in observations.items():
                if 'tool_outcome' in binding:
                    if not valid_tool_outcome_binding(binding, state.actor, context):
                        raise CheckpointConflict('owner_atomic_tool_outcome_invalid')
                    continue
                if (binding.get('tool_id') == INVENTORY_TOOL_ID
                        and (self.scheduled_origin or self.telegram_origin or not inventory_available(context)
                             or not inventory_arguments(binding.get('arguments'))
                             or (binding['arguments'] == {}
                                 and binding.get('inventory_observation') != inventory_locked(conn, state.actor)))):
                    raise CheckpointConflict('owner_integration_inventory_unavailable')
                if (binding.get('tool_id') == OWNER_KNOWLEDGE_TOOL_ID
                        and (binding.get('arguments') != {} or not matches_owner_knowledge_locked(
                            conn, self.task, binding.get('knowledge_snapshot_digest'),
                            cancellation_checker=context.cancellation_checker, clock=self.clock))):
                    raise CheckpointConflict('owner_knowledge_binding_unavailable')
                if (not self.scheduled_origin and owner_history_read_binding(binding.get('tool_id'))
                        and self._history_read_withdrawn_locked(conn, state.actor, binding, context)):
                    withheld.add(ref)
                if withdrawable_read_field(binding.get('tool_id')) is not None:
                    if (state.status != 'completed' and not status_question
                            or self.scheduled_origin and binding['tool_id'] not in {OWNER_GMAIL_TOOL_ID, OWNER_CALENDAR_TOOL_ID}):
                        raise CheckpointConflict('owner_desktop_pickup_unavailable')
                    if not self._private_read_valid_locked(conn, state.actor, binding, context,
                            historical=ref in historical_refs, presented_at=delivery_as_of):
                        if self.scheduled_origin:
                            raise CheckpointConflict('owner_desktop_pickup_unavailable')
                        withheld.add(ref)
                    elif ref in withheld:
                        raise CheckpointConflict('owner_desktop_pickup_unavailable')
                if binding.get('tool_id') == OWNER_CALENDAR_EDIT_TOOL_ID:
                    proposal = binding.get('calendar_edit_observation')
                    if (self.scheduled_origin or state.status != 'completed'
                            or not calendar_edit_reply_available(conn, self.task, context, proposal)
                            or state.response != calendar_edit_response(proposal)):
                        raise CheckpointConflict('owner_calendar_edit_evidence_unavailable')
                if binding.get('tool_id') in owner_mcp.MCP_TOOLS:
                    tool_id = binding['tool_id']
                    observation = binding.get('mcp_observation')
                    # A reviewed clarification can follow discovery. Revalidate the catalog
                    # at pickup just as for an answer. Provider results still require completion.
                    if (self.scheduled_origin or (state.status != 'completed' and tool_id != owner_mcp.CATALOG_TOOL)
                            or tool_id not in {owner_mcp.READ_TOOL, owner_mcp.CONNECTION_TOOL}
                            and not owner_mcp.valid_binding_locked(
                                conn, tool_id, binding.get('arguments'), observation, self.task, context)
                            or tool_id == owner_mcp.SETUP_TOOL and state.response != owner_mcp.SETUP_MESSAGE
                            or tool_id == owner_mcp.WRITE_TOOL and not owner_mcp.is_lookup_result(observation)
                               and (state.response != compound_write_reply(observations) if write_followup(observations)
                                else not valid_write_reply(state.response, observation, selected, budget))
                            or tool_id == owner_mcp.READ_TOOL and observation['status'] == 'unavailable'
                            and not audit and state.response != owner_mcp.read_unavailable_response(observation)):
                        raise CheckpointConflict('owner_mcp_evidence_unavailable')
                if binding.get('tool_id') == OWNER_REMINDER_CREATE_TOOL_ID:
                    if (binding.get('arguments') == {} and binding.get('reminder_rejection') == REMINDER_REJECTION
                            and binding.get('observation_sha256') == observation_digest(REMINDER_REJECTION)):
                        pass
                    elif not valid_reminder_locked(conn, self.task.user, binding.get('arguments'),
                                                   binding.get('reminder_observation'), task=self.task):
                        raise CheckpointConflict('owner_reminder_unavailable')
                if (binding.get('tool_id') == SCHEDULED_TASK_TOOL_ID
                        and not (valid_cancel_locked if binding.get('arguments', {}).get('operation') == 'cancel'
                                 else valid_schedule_locked)(conn, self.task.user, binding.get('arguments'),
                                                              binding.get('schedule_observation'), task=self.task)):
                    raise CheckpointConflict('owner_schedule_unavailable')
            if audit:
                from .owner_integration_audit import AUDIT_REPLY

                if state.response != AUDIT_REPLY:
                    raise CheckpointConflict('owner_integration_inventory_unavailable')
                for ref in withheld:
                    self._withdraw_read_locked(conn, state.actor, observations[ref], context)
                withheld.clear()
                scope = self._integration_audit_scope(conn, state.actor)
                state.response = self._render_integration_audit(conn, raw, state, budget, context,
                    interruption=selected.get('audit_interruption'), connections=list(scope.values()))
                # The report covers the rows visible at pickup. Save their exact
                # identities so an unrelated addition cannot change delivery.
                selected['audit_scope'] = list(scope)
                selected['answer_sha256'] = hashlib.sha256(state.response.encode('utf-8')).hexdigest()
                selected['evidence_bindings_sha256'] = _decision_digest(observations)
            if withheld:
                result = self._withhold_desktop_draft(conn, row, raw, state, budget, withheld, context, picked_up=False)
            else:
                metadata['owner_read_desktop_pickup_started'] = {
                    'schema_version': 1, 'claim_digest': _claim_digest(self.receipt),
                    'answer_sha256': selected['answer_sha256'], 'channel': 'desktop',
                    'acknowledgement_sha256': hashlib.sha256(acknowledgement_token.encode('ascii')).hexdigest(),
                    'status': 'started_unconfirmed',
                }
                metadata.pop('owner_read_ready_handoff', None)
                result = self.store._write(conn, row, raw, state, budget)
                from .owner_clock import display_response
                report_sources = owner_mcp.report_sources(observations, selected)
                source_bindings = {ref: binding for ref, binding in report_sources.items() if 'tool_outcome' not in binding}
                timezone_provider = context.user_timezone_provider
                timezone_name = (timezone_provider(self.task.user)
                    if callable(timezone_provider) and any(binding.get('tool_id') in {
                        OWNER_OUTLOOK_TOOL_ID, OWNER_GMAIL_SEARCH_TOOL_ID, OWNER_CALENDAR_TOOL_ID,
                    } for binding in source_bindings.values()) else None)
                gmail_summary = selected.get('private_gmail_summary')
                response = {'message_id': self.task.message_id,
                            'message': display_response(state.response, report_sources, private_desktop=True,
                                                        gmail_summary=gmail_summary,
                                                        timezone_name=timezone_name,
                                                        reply_language=_recorded_reply_language(raw['metadata']),
                                                        preserve_mixed_report=selected.get('preserve_mixed_report') is True,
                                                        status_question=status_question,
                                                        continued_status=selected.get('continued_status') is True),
                            'kind': selected['kind'],
                            'delivery_status': 'started_unconfirmed', 'acknowledgement_token': acknowledgement_token}
                language = _recorded_reply_language(raw['metadata'])
                if language:
                    response['reply_language'] = language
                if status_question:
                    response['status_question'] = True
                if selected['kind'] == 'answer':
                    guidance = device_state_guidance(conn, state.actor, observations, getattr(context, 'owner_mcp_service', None))
                    if guidance:
                        response['action_recovery'] = guidance
                card = render_private_card(self.task.message_id,
                    state.response if gmail_summary is None else gmail_summary, source_bindings, timezone_name,
                    language=_recorded_reply_language(raw['metadata']))
                if card is not None:
                    provider, envelopes = card
                    response['private_' + provider] = True
                    response['private_a2ui'] = envelopes
                    report = state.response if (
                        selected.get('continued_status') is True or gmail_summary is not None) else None
                    companion = private_card_companion(report_sources, report=report)
                    if companion is not None:
                        response['private_card_companion'] = companion
                for binding in source_bindings.values():
                    if owner_history_read_binding(binding.get('tool_id')):
                        response['private_history_read'] = True
                    if binding.get('tool_id') == OWNER_GMAIL_TOOL_ID and binding['gmail_observation']['status'] == 'complete':
                        response['private_gmail_count'] = True
                    if binding.get('tool_id') == owner_mcp.SETUP_TOOL:
                        response['mcp_setup_draft'] = owner_mcp.setup_card(binding['mcp_observation'])
                    if (binding.get('tool_id') == owner_mcp.READ_TOOL
                            or binding.get('tool_id') == owner_mcp.WRITE_TOOL
                               and ('output' in binding['mcp_observation'] or owner_mcp.is_lookup_result(binding['mcp_observation']))):
                        response['private_mcp_read'] = True
                    if binding.get('tool_id') == OWNER_OUTLOOK_TOOL_ID:
                        outlook = binding['outlook_observation']
                        if outlook['status'] != 'complete':
                            if not status_question and selected.get('continued_status') is not True:
                                response['outlook_inbox_status'] = outlook['reason']
                        else:
                            response['outlook_inbox_status'] = outlook['status']
                            response['outlook_inbox_result'] = outlook_inbox_result(outlook,
                                locale_hint=state.response, timezone_name=timezone_name)
                            independent = outlook_independent_findings(report_sources)
                            if selected.get('continued_status') is True:
                                response['private_card_companion'] = private_card_companion(
                                    report_sources, report=state.response)
                            elif independent is not None:
                                response['outlook_inbox_result']['independent_findings'] = independent
                            if status_question:
                                response['outlook_inbox_result']['question'] = state.response
                    if (binding.get('tool_id') == SCHEDULED_TASK_TOOL_ID
                            and binding.get('arguments', {}).get('operation') == 'cancel'):
                        effect = binding['schedule_observation']
                        response['committed_effect'] = {'kind': 'scheduled_task_cancelled', 'schedule_id': effect['id'],
                            'name': effect['observed_schedule']['name'],
                            'execution_may_have_started': effect['execution_may_have_started']}
        self.version = result.version
        # The protected claim and local checkpoint live in separate stores.
        # If revocation races pickup, retain the started marker as uncertain
        # and withhold the response; never automatically replay it.
        if not context_authority_active(context):
            raise CheckpointConflict('owner_desktop_pickup_unavailable')
        if withheld:
            raise OwnerDesktopSourcesWithheld()
        return response

    def _private_read_valid_locked(self, conn, actor, binding, context, *, historical=False, presented_at=None):
        from .owner_calendar import OWNER_CALENDAR_TOOL_ID, valid_owner_calendar_locked
        from .owner_gmail import OWNER_GMAIL_TOOL_ID, valid_owner_gmail_locked
        from .owner_gmail_search import OWNER_GMAIL_SEARCH_TOOL_ID, valid_owner_gmail_search_locked
        from .owner_outlook import OWNER_OUTLOOK_TOOL_ID, valid_owner_outlook_locked
        from . import owner_mcp

        tool = binding['tool_id']
        arguments = binding.get('arguments')
        payload = binding.get(withdrawable_read_field(tool))
        if tool == OWNER_GMAIL_TOOL_ID:
            return valid_owner_gmail_locked(conn, actor, payload, context=context,
                                          desktop_pickup=not self.scheduled_origin)
        if tool == OWNER_GMAIL_SEARCH_TOOL_ID:
            return valid_owner_gmail_search_locked(conn, actor, arguments, payload, context=context,
                                                   historical=historical, presented_at=presented_at)
        if tool in {owner_mcp.READ_TOOL, owner_mcp.CONNECTION_TOOL}:
            return owner_mcp.valid_binding_locked(conn, tool, arguments, payload, self.task, context)
        validate = {OWNER_CALENDAR_TOOL_ID: valid_owner_calendar_locked,
                    OWNER_OUTLOOK_TOOL_ID: valid_owner_outlook_locked}[tool]
        return validate(conn, actor, arguments, payload, context=context)

    def acknowledge_desktop_draft(self, context: Any, token: str) -> None:
        """Record a client acknowledgement and conversation in one transaction.

        The acknowledgment does not prove a person read the response. The
        conversation store must share the claim database so the record cannot
        commit independently of the live-claim and checkpoint checks.
        """
        if self.telegram_origin:
            raise CheckpointConflict('owner_desktop_ack_unavailable')
        from alphonse.agent_v2.conversations import SQLiteConversationStore
        if not isinstance(token, str) or re.fullmatch(r'[0-9a-f]{32}', token) is None:
            raise ValueError('owner_desktop_ack_unavailable')
        conversation = getattr(context, 'conversation_store', None)
        try:
            if (type(conversation) is not SQLiteConversationStore
                    or not os.path.samefile(self.queue.db_path, conversation.db_path)):
                raise ValueError('owner_desktop_history_unavailable')
        except (AttributeError, OSError):
            raise ValueError('owner_desktop_history_unavailable') from None
        if verify_finalized_owner_ack(self.queue, self.task.message_id, token):
            return
        from .owner_authority_bridge import context_authority_active
        if not context_authority_active(context):
            raise CheckpointConflict('owner_desktop_ack_unavailable')
        result = None
        withheld = set()

        def finish_claim(conn):
            # This finalizer runs under the same write lock, after the claim,
            # owner, exact ingress and immutable queue row were rechecked.
            if result is None or context.cancellation_checker() is not False:
                raise CheckpointConflict('owner_desktop_ack_unavailable')
            if withheld:
                return  # Keep the uncertain pickup and its claim; no history or replay.
            _, raw, state, budget = self._load(conn, result.version)
            marker = raw['metadata'].get('owner_read_desktop_pickup_started')
            has_outbox = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_outbox'").fetchone()
            if (state.status not in {'completed', 'waiting_user'} or state.inflight or budget.usage()['in_flight']
                    or unresolved_delivery_usage(budget) or not isinstance(marker, dict)
                    or marker.get('status') != 'client_acknowledged'
                    or 'owner_read_pending_decision' in raw['metadata']
                    or 'owner_read_pending_action' in raw['metadata']
                    or not has_outbox or conn.execute('SELECT 1 FROM v2_outbox WHERE task_id=? LIMIT 1',
                                                     (self.receipt.message_id,)).fetchone() is not None
                    or conn.execute('SELECT 1 FROM v2_scheduled_handoffs WHERE message_id=?',
                                    (self.receipt.message_id,)).fetchone() is not None):
                raise CheckpointConflict('owner_desktop_ack_unavailable')
            cursor = conn.execute("""DELETE FROM v2_inbound_messages WHERE message_id=?
                AND user_id=? AND status='processing' AND lease_owner=? AND claim_generation=?""",
                (self.receipt.message_id, self.receipt.user_id, self.receipt.lease_owner,
                 self.receipt.claim_generation))
            if cursor.rowcount != 1:
                raise CheckpointConflict('owner_desktop_ack_unavailable')
        with self._transaction(_finalize=finish_claim) as conn:
            row, raw, state, budget = self._load(conn, self.version)
            marker = raw['metadata'].get('owner_read_desktop_pickup_started')
            selected = raw['metadata'].get('owner_read_selected_draft')
            token_digest = hashlib.sha256(token.encode('ascii')).hexdigest()
            if (state.status not in {'completed', 'waiting_user'} or context.cancellation_checker() is not False
                    or not isinstance(marker, dict) or marker.get('status') not in {'started_unconfirmed', 'client_acknowledged'}
                    or marker.get('claim_digest') != _claim_digest(self.receipt)
                    or not isinstance(marker.get('acknowledgement_sha256'), str)
                    or not hmac.compare_digest(marker['acknowledgement_sha256'], token_digest)
                    or not isinstance(selected, dict) or marker.get('answer_sha256') != selected.get('answer_sha256')
                    or selected.get('kind') != ('answer' if state.status == 'completed' else 'question')
                    or marker.get('answer_sha256') != hashlib.sha256(state.response.encode('utf-8')).hexdigest()
                    or not isinstance(raw['metadata'].get('owner_read_observations'), dict)
                    or selected.get('evidence_bindings_sha256') != _decision_digest(raw['metadata']['owner_read_observations'])):
                raise CheckpointConflict('owner_desktop_ack_unavailable')
            if marker['status'] == 'client_acknowledged':
                return
            from . import owner_mcp

            self._check_household(conn, state.actor, raw['metadata'])
            observations = raw['metadata']['owner_read_observations']
            write = write_followup(observations)
            if write is not None:
                inventory = inventory_followup(observations)
                if (state.response != compound_write_reply(observations)
                        or not owner_mcp.valid_binding_locked(conn, owner_mcp.WRITE_TOOL, write['arguments'],
                                                             write['mcp_observation'], self.task, context)
                        or not inventory_available(context)
                        or (not valid_tool_outcome_binding(inventory, state.actor, context)
                            and inventory.get('inventory_observation') != inventory_locked(conn, state.actor))):
                    raise CheckpointConflict('owner_mcp_inventory_unavailable')
            from datetime import datetime
            deferred = raw['metadata'].get('owner_deferred_resume')
            historical_refs = frozenset(deferred['evidence_refs']) if deferred else frozenset()
            presented_at = datetime.fromisoformat(deferred['delivery_as_of']) if deferred and 'delivery_as_of' in deferred else None
            from .owner_calendar_edit import OWNER_CALENDAR_EDIT_TOOL_ID, calendar_edit_reply_available

            for ref, binding in observations.items():
                if (binding.get('tool_id') == OWNER_CALENDAR_EDIT_TOOL_ID
                        and not calendar_edit_reply_available(
                            conn, self.task, context, binding.get('calendar_edit_observation'))):
                    raise CheckpointConflict('owner_calendar_edit_evidence_unavailable')
                if (owner_history_read_binding(binding.get('tool_id'))
                        and self._history_read_withdrawn_locked(conn, state.actor, binding, context)):
                    withheld.add(ref)
                if (withdrawable_read_field(binding.get('tool_id')) is not None and 'tool_outcome' not in binding
                        and not self._private_read_valid_locked(conn, state.actor, binding, context,
                            historical=ref in historical_refs, presented_at=presented_at)):
                    withheld.add(ref)
                mcp = binding.get('mcp_observation')
                if (isinstance(mcp, dict) and 'reconciliation_read_tool' in mcp
                        and not owner_mcp.valid_binding_locked(conn, binding['tool_id'], binding['arguments'],
                                                              mcp, self.task, context)):
                    raise CheckpointConflict('owner_mcp_evidence_unavailable')
            if withheld:
                result = self._withhold_desktop_draft(conn, row, raw, state, budget, withheld, context, picked_up=True)
            else:
                if selected.get('integration_audit') is True:
                    scope = self._integration_audit_scope(conn, state.actor)
                    disclosed = selected.get('audit_scope')
                    if (not isinstance(disclosed, list)
                            or any(not isinstance(digest, str) or digest not in scope for digest in disclosed)
                            or len(disclosed) != len(set(disclosed))):
                        raise CheckpointConflict('owner_integration_inventory_unavailable')
                    report = self._render_integration_audit(conn, raw, state, budget, context,
                        interruption=selected.get('audit_interruption'),
                        connections=[scope[digest] for digest in disclosed])
                    if state.response != report:
                        raise CheckpointConflict('owner_integration_inventory_unavailable')
                from .owner_private_read_followup import private_read_settings_plan

                if private_read_settings_plan((item['tool_id'], item['arguments'])
                                              for item in observations.values()):
                    inventory = next((item for item in observations.values()
                                      if item['tool_id'] == INVENTORY_TOOL_ID), None)
                    if (inventory is not None and not valid_tool_outcome_binding(inventory, state.actor, context)
                            and (not inventory_available(context)
                                 or inventory.get('inventory_observation') != inventory_locked(conn, state.actor))):
                        raise CheckpointConflict('owner_integration_inventory_unavailable')
                origin = conn.execute('''SELECT history_version,history_event_id FROM v2_trusted_owner_ingress
                    WHERE message_id=? AND owner_id=?''', (self.task.message_id, self.task.user)).fetchone()
                if origin is None:
                    raise CheckpointConflict('owner_desktop_history_unavailable')
                if origin['history_version'] == 1:
                    # The claim transaction checks the version-bound event and its
                    # full payload before and after this block. Never recreate it.
                    incoming = conn.execute('SELECT 1 FROM v2_conversation_events WHERE event_id=?',
                                            (origin['history_event_id'],)).fetchone()
                elif origin['history_version'] == 0 and origin['history_event_id'] == '':
                    # Requests created before history-at-ingress retain their old
                    # acknowledgement behavior. Their origin uses the legacy digest.
                    incoming = conversation.record(owner_user_id=self.task.user, role='user',
                        content=self.task.goal, source='desktop', source_message_id=f'inbound:{self.task.message_id}',
                        connection=conn)
                else:
                    raise CheckpointConflict('owner_desktop_history_unavailable')
                from .owner_clock import display_response
                from .owner_mcp import report_sources
                outgoing = conversation.record(owner_user_id=self.task.user, role='assistant',
                    content=display_response(state.response, report_sources(raw['metadata']['owner_read_observations'], selected),
                                             preserve_mixed_report=selected.get('preserve_mixed_report') is True,
                                             status_question=selected.get('status_question') is True,
                                             reply_language=_recorded_reply_language(raw['metadata']),
                                             continued_status=selected.get('continued_status') is True),
                    source='desktop', source_message_id=f'outbound:owner:{self.task.message_id}',
                    connection=conn)
                if incoming is None or outgoing is None:
                    raise CheckpointConflict('owner_desktop_history_unavailable')
                from .owner_question_retirement import retire_questions_after_gmail_ack
                retire_questions_after_gmail_ack(conn, self.task, context, state, raw['metadata']['owner_read_observations'])
                marker['status'] = 'client_acknowledged'
                result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version
        if withheld:
            raise OwnerDesktopSourcesWithheld()

    def finalize_scheduled_result(self, context: Any) -> None:
        """Record a scheduled response; never claim goal success or delivery.

        The caller holds the cancellation handoff lock. The distinct scheduled
        claim fences provenance and due time; no owner IPC acknowledgement is
        fabricated. The event and occurrence transition share one transaction.
        """
        from alphonse.agent_v2.conversations import SQLiteConversationStore
        from .owner_schedule_origin import finish_schedule_locked
        from .owner_read_recovery import restore_owner_read_observations
        from .owner_clock import display_response
        conversation = getattr(context, 'conversation_store', None)
        if (not self.scheduled_origin or type(conversation) is not SQLiteConversationStore
                or not os.path.samefile(self.queue.db_path, conversation.db_path)
                or context.cancellation_checker() is not False):
            raise CheckpointConflict('owner_schedule_result_unavailable')
        expected_version = self.version
        restore_owner_read_observations(self, context, expected_version=expected_version, allow_completed=True)
        result = None
        def finish_claim(conn):
            if result is None or context.cancellation_checker() is not False:
                raise CheckpointConflict('owner_schedule_result_unavailable')
            _, raw, state, budget = self._load(conn, result.version)
            if (state.status not in {'completed', 'waiting_user'} or state.inflight or budget.usage()['in_flight']
                    or budget.usage()['unknown_usage']
                    or raw['metadata'].get('owner_scheduled_result_recorded') != self.receipt.message_id):
                raise CheckpointConflict('owner_schedule_result_unavailable')
            occurrence_state = 'completed' if state.status == 'completed' else 'failed'
            occurrence = conn.execute('''UPDATE v2_owner_schedule_occurrences SET state=?
                WHERE message_id=? AND owner_id=? AND state='queued' RETURNING schedule_id''',
                (occurrence_state, self.receipt.message_id, self.task.user)).fetchone()
            if occurrence is None:
                raise CheckpointConflict('owner_schedule_result_unavailable')
            updated = finish_schedule_locked(conn, occurrence['schedule_id'], self.task.user, occurrence_state,
                                             now=self.queue._owner_schedule_clock())
            deleted = conn.execute('''DELETE FROM v2_inbound_messages WHERE message_id=? AND user_id=?
                AND status='processing' AND lease_owner=? AND claim_generation=?''',
                (self.receipt.message_id, self.receipt.user_id, self.receipt.lease_owner,
                 self.receipt.claim_generation))
            if updated.rowcount != 1 or deleted.rowcount != 1:
                raise CheckpointConflict('owner_schedule_result_unavailable')
        with self._transaction(_finalize=finish_claim) as conn:
            row, raw, state, budget = self._load(conn, expected_version)
            selected = raw['metadata'].get('owner_read_selected_draft')
            bindings = raw['metadata'].get('owner_read_observations')
            if (state.status not in {'completed', 'waiting_user'} or state.inflight or budget.usage()['in_flight']
                    or budget.usage()['unknown_usage'] or context.cancellation_checker() is not False
                    or not isinstance(selected, dict)
                    or selected.get('kind') != ('answer' if state.status == 'completed' else 'question')
                    or selected.get('claim_digest') != _claim_digest(self.receipt)
                    or selected.get('answer_sha256') != hashlib.sha256(state.response.encode('utf-8')).hexdigest()
                    or not isinstance(bindings, dict) or selected.get('evidence_refs') != state.evidence_sources
                    or selected.get('evidence_bindings_sha256') != _decision_digest(bindings)
                    or 'owner_read_pending_decision' in raw['metadata']
                    or 'owner_read_pending_action' in raw['metadata']):
                raise CheckpointConflict('owner_schedule_result_unavailable')
            # Recheck Gmail's DB-backed account/grant at the exact publication
            # transaction, after the separate source-refresh check above.
            from .owner_gmail import OWNER_GMAIL_TOOL_ID, valid_owner_gmail_locked
            for binding in bindings.values():
                if 'tool_outcome' in binding:
                    if not valid_tool_outcome_binding(binding, state.actor, context):
                        raise CheckpointConflict('owner_atomic_tool_outcome_invalid')
                    continue
                if (owner_history_read_binding(binding.get('tool_id'))
                        and self._history_read_withdrawn_locked(conn, state.actor, binding, context)):
                    raise CheckpointConflict('owner_schedule_result_unavailable')
                if (binding.get('tool_id') == OWNER_GMAIL_TOOL_ID
                        and (state.status != 'completed' or not valid_owner_gmail_locked(
                            conn, self.task.user, binding.get('gmail_observation'), context=context))):
                    raise CheckpointConflict('owner_gmail_authority_unavailable')
            event = conversation.record(owner_user_id=self.task.user, role='assistant', source='scheduled',
                content=display_response(state.response, bindings,
                                         preserve_mixed_report=selected.get('preserve_mixed_report') is True),
                source_message_id='outbound:scheduled:' + self.task.message_id, connection=conn)
            if event is None:
                raise CheckpointConflict('owner_schedule_result_unavailable')
            from alphonse.agent_v2.owner_scheduled_delivery import enqueue_locked
            enqueue_locked(conn, owner_id=self.task.user, message_id=self.task.message_id,
                           event_id=event.event_id, kind=selected['kind'])
            raw['metadata']['owner_scheduled_result_recorded'] = self.receipt.message_id
            result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version

    def retire_default_budget_after_restore(self, cancellation_checker) -> None:
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, self.version)
            if (state.status != 'running' or state.inflight or budget.usage()['unknown_usage']
                    or 'owner_read_pending_decision' in raw['metadata'] or cancellation_checker() is not False):
                raise CheckpointConflict('owner_budget_policy_unavailable')
            if not retire_legacy_owner_budget(budget,
                    explicit_action_limit=owner_action_ceiling(self.task.metadata, raw['metadata']),
                    explicit_token_limits=host_token_limits(raw['metadata'])):
                return
            result = self.store._write(conn, row, raw, state, budget)
            if cancellation_checker() is not False:
                raise CheckpointConflict('owner_budget_policy_unavailable')
        self.version = result.version

    def _select_receipt(self, metadata, state, observations, text):
        state.status, state.blocker, state.response = 'completed', '', text
        metadata.pop(MODEL_VIEW_KEY, None)
        selection = {
            'schema_version': 1, 'kind': 'answer',
            'claim_digest': _claim_digest(self.receipt),
            'answer_sha256': hashlib.sha256(state.response.encode('utf-8')).hexdigest(),
            'evidence_refs': list(state.evidence_sources), 'evidence_bindings_sha256': _decision_digest(observations),
        }
        steering = metadata.get('owner_steering_included_projection')
        if steering is not None:
            selection['model_reservation_id'] = steering['reservation_id']
            selection['projection_sha256'] = steering['projection_sha256']
        metadata['owner_read_selected_draft'] = selection

    def complete_fixed_reply(self, text: str, *, cancellation_checker) -> Checkpoint:
        """Bind a verified host reply to recorded evidence without booking a model call."""
        from . import owner_mcp
        from .owner_calendar_edit import OWNER_CALENDAR_EDIT_TOOL_ID, calendar_edit_response
        from .owner_private_read_followup import private_read_settings_plan

        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, self.version)
            metadata = raw['metadata']
            observations = metadata['owner_read_observations']
            if (state.status != 'running' or state.inflight or not observations
                    or set(state.evidence_sources) != set(observations)
                    or budget.usage()['unknown_usage'] or not budget.within_work_limits()
                    or any(key in metadata for key in ('owner_read_selected_draft', 'owner_read_pending_action',
                           'owner_read_pending_decision', 'owner_steering_pending_projection'))
                    or not callable(cancellation_checker) or cancellation_checker() is not False):
                raise CheckpointConflict('owner_receipt_unavailable')
            scoped = private_read_settings_plan((b['tool_id'], b['arguments']) for b in observations.values())
            # Reconstruct the only permitted text from the sealed observations.
            expected = None
            for ref in state.evidence_sources:
                binding = observations[ref]
                tool = binding['tool_id']
                mcp = binding.get('mcp_observation')
                edit = binding.get('calendar_edit_observation')
                if tool == owner_mcp.SETUP_TOOL and mcp is not None:
                    expected = owner_mcp.SETUP_MESSAGE
                elif tool == owner_mcp.READ_TOOL and mcp is not None:
                    if scoped and owner_mcp.unavailable_lookup(mcp):
                        expected = owner_mcp.READ_UNAVAILABLE
                    elif mcp.get('status') == 'unavailable':
                        expected = owner_mcp.read_unavailable_response(mcp)
                elif tool == OWNER_CALENDAR_EDIT_TOOL_ID and edit and edit.get('status') == 'unavailable':
                    expected = calendar_edit_response(edit)
                elif scoped and 'tool_outcome' in binding and tool != INVENTORY_TOOL_ID:
                    expected = 'The private read could not be verified.'
            if not expected or text != expected or cancellation_checker() is not False:
                raise CheckpointConflict('owner_receipt_unavailable')
            self._select_receipt(metadata, state, observations, expected)
            if not self.scheduled_origin and not self.telegram_origin:
                metadata['owner_read_selected_draft'].update(preserve_mixed_report=True, report_unavailable_lookup=True)
            result = self.store._write(conn, row, raw, state, budget)
            if cancellation_checker() is not False:
                raise CheckpointConflict('owner_receipt_unavailable')
        self.version = result.version
        return result

    def save_state(self, state: CandidateState, *, consume_decision: bool = False,
                   selected_decision: dict | None = None, projection_fingerprint: str = '',
                   unprojected_conversation_gaps: dict | None = None) -> Checkpoint:
        """Save a non-I/O state change without changing evidence or accounting."""
        CandidateState.restore(state.snapshot())
        with self._transaction() as conn:
            row, raw, previous, budget = self._load(conn, self.version)
            # A failed or cancelled run can retain an unresolved reservation.
            # Recording the blocker must neither settle the action nor permit replay.
            if (previous.status != 'running' or state.task_id != previous.task_id or state.actor != previous.actor
                    or state.goal_source != previous.goal_source or state.evidence_sources != previous.evidence_sources
                    or state.inflight != previous.inflight
                    or (state.inflight and (state.status in {'completed', 'waiting_user'} or state.response))):
                raise CheckpointConflict('owner_atomic_state_transition_invalid')
            if unprojected_conversation_gaps:
                if (state.status != 'blocked' or state.blocker != 'candidate_input_reservation_too_small'
                        or not valid_projection_gaps(unprojected_conversation_gaps,
                                                     raw['metadata']['owner_read_observations'], state)):
                    raise CheckpointConflict('owner_conversation_projection_unavailable')
                raw['metadata'][MODEL_VIEW_KEY] = {'projection_sha256': None,
                                                   'gaps': deepcopy(unprojected_conversation_gaps)}
            marker = raw['metadata'].get('owner_read_pending_decision')
            if (state.study_assessment != previous.study_assessment
                    or state.working_checks != previous.working_checks):
                from .study import proposed_study_update
                if (not consume_decision or state.status != 'running' or state.inflight
                        or not isinstance(selected_decision, dict)
                        or not _matches_decision(marker, self.receipt, selected_decision, projection_fingerprint)
                        or not state.study_assessment
                        or state.study_assessment['input_key'] == previous.study_assessment.get('input_key')):
                    raise CheckpointConflict('owner_atomic_study_update_unbound')
                if state.study_assessment['invalid_output']:
                    checks = None
                    assessment = previous.study_assessment.get('assessment')
                    if (state.study_assessment['source_digests'] != previous.study_assessment.get('source_digests', {})
                            or (assessment is not None and state.study_assessment.get('scope_key')
                                != previous.study_assessment.get('scope_key'))):
                        raise CheckpointConflict('owner_atomic_study_update_unbound')
                else:
                    checks, assessment = proposed_study_update(selected_decision)
                if (state.working_checks != (previous.working_checks if checks is None else checks)
                        or state.study_assessment['assessment'] != assessment):
                    raise CheckpointConflict('owner_atomic_study_update_unbound')
            if state.action_rejections != previous.action_rejections:
                from .prerequisite import (DUPLICATE_PROPOSAL_WITHHELD, EVIDENCE_RECHECK_REFUSALS,
                                           MCP_OPERATION_REFUSALS, PARSE_REPAIR_EFFECT_WITHHELD,
                                           QUESTION_PROPOSAL, QUESTION_REFUSALS, READ_DISPATCH_REFUSALS, READ_NOT_DISPATCHED, READ_RETRY_UNCHANGED,
                                           RECOVERY_REFUSALS, STUDY_READ_REFUSALS, proposal_key,
                                           recovery_key, recovery_subject)
                if (not consume_decision or state.status != 'running' or state.inflight
                        or not isinstance(selected_decision, dict)
                        or not _matches_decision(marker, self.receipt, selected_decision, projection_fingerprint)):
                    raise CheckpointConflict('owner_atomic_action_rejection_unbound')
                added = state.action_rejections.keys() - previous.action_rejections.keys()
                if len(added) != 1:
                    raise CheckpointConflict('owner_atomic_action_rejection_unbound')
                key, = added
                rejected = state.action_rejections[key]
                scope_key = rejected.get('scope_key', '')
                reason = rejected['reason']
                if reason in MCP_OPERATION_REFUSALS:
                    from .owner_mcp import WRITE_TOOL

                    valid = (selected_decision.get('kind') == 'tool' and selected_decision.get('tool_id') == WRITE_TOOL
                             and rejected['tool'] == WRITE_TOOL and scope_key == marker.get('recovery_scope')
                             and key == proposal_key(selected_decision, scope_key=scope_key))
                elif reason in RECOVERY_REFUSALS or (reason in READ_DISPATCH_REFUSALS and scope_key):
                    subject = recovery_subject(selected_decision, reason)
                    valid = (subject == rejected['tool'] and scope_key == marker.get('recovery_scope')
                             and key == recovery_key(reason, subject, scope_key))
                    if reason == DUPLICATE_PROPOSAL_WITHHELD:
                        valid = valid and proposal_key(selected_decision) in previous.action_rejections
                    if reason == PARSE_REPAIR_EFFECT_WITHHELD:
                        valid = valid and previous.parse_repair_pending
                else:
                    kind = selected_decision.get('kind')
                    question = kind == 'question'
                    proposal = QUESTION_PROPOSAL if question else selected_decision.get('tool_id')
                    prior_scope = previous.study_assessment.get('scope_key', previous.study_assessment.get('condition_key'))
                    latest = previous.evidence_sources[-1] if previous.evidence_sources else None
                    valid = (kind in ('tool', 'question') and rejected['tool'] == proposal
                             and (reason in QUESTION_REFUSALS) == question
                             and (reason not in STUDY_READ_REFUSALS or bool(scope_key and scope_key == prior_scope))
                             and (reason not in EVIDENCE_RECHECK_REFUSALS or scope_key == projection_fingerprint)
                             and (reason != READ_RETRY_UNCHANGED
                                  or latest is not None and scope_key == hashlib.sha256(latest.encode()).hexdigest())
                             and key == proposal_key(selected_decision, reason=reason if question else '', scope_key=scope_key))
                if ('source_scope_sha256' in rejected or not valid or state.action_rejections != {**previous.action_rejections, key: rejected}):
                    raise CheckpointConflict('owner_atomic_action_rejection_unbound')
                if rejected['reason'] == READ_NOT_DISPATCHED and not self.scheduled_origin and not self.telegram_origin:
                    scope = calendar_outcome_scope(conn, state.actor, rejected['tool'])
                    if scope:
                        rejected['source_scope_sha256'] = scope
            if state.status in {'completed', 'waiting_user'}:
                raw['metadata'].pop(MODEL_VIEW_KEY, None)
                if budget.usage()['unknown_usage'] or not budget.within_work_limits():
                    raise CheckpointConflict('owner_atomic_model_budget_unavailable')
                expected_kind = 'answer' if state.status == 'completed' else 'question'
                if (not consume_decision or not isinstance(selected_decision, dict)
                        or selected_decision.get('kind') != expected_kind
                        or not isinstance(selected_decision.get('text'), str)
                        or selected_decision['text'] != state.response
                        or not _matches_decision(marker, self.receipt, selected_decision, projection_fingerprint)):
                    raise CheckpointConflict('owner_atomic_selected_decision_mismatch')
                observations = raw['metadata'].get('owner_read_observations')
                if (not isinstance(observations, dict) or set(observations) != set(state.evidence_sources)
                        or 'owner_read_selected_draft' in raw['metadata']):
                    raise CheckpointConflict('owner_atomic_observation_bindings_invalid')
                if write_followup(observations) is not None and state.response != compound_write_reply(observations):
                    raise CheckpointConflict('owner_mcp_inventory_unavailable')
                refusal_status = None
                grounded_question = (self.telegram_origin and expected_kind == 'question'
                                     and raw['metadata'].get('owner_cancel_review')
                                     and self.refused_reply is None
                                     and not any(item['tool_id'] == 'native.scheduled_task' for item in observations.values()))
                if self.declined_reminder:
                    # Even a mistaken review cannot publish an unverified save.
                    from .owner_failure_recovery import _opening_reply_language
                    from .owner_reasoning_review import ClarifyAnswer, StandaloneReply, TimeQuestion, decline_review_allowed
                    digest, projection, extra, ask = self.declined_reminder
                    if (not self.telegram_origin or observations or not decline_review_allowed(state)
                            or (digest, projection) != (marker['decision_sha256'], marker['projection_sha256'])
                            or conn.execute('SELECT 1 FROM v2_scheduled_tasks WHERE owner_user_id=? AND idempotency_key=?',
                                            (state.actor, 'owner-schedule:' + state.task_id)).fetchone()):
                        raise CheckpointConflict('owner_reminder_decline_unverified')
                    language = _opening_reply_language(raw, budget) or 'en'
                    if isinstance(extra, (ClarifyAnswer, TimeQuestion)):
                        extra = extra.render(language)
                    if not ask:
                        state.status, state.blocker, expected_kind = 'completed', '', 'answer'
                    state.response = ('No creé ningún recordatorio para esta solicitud.'
                                      if language.split('-')[0] == 'es' else
                                      'I didn’t set a reminder for this request.')
                    from .owner_decline_direction import OwnerDirection
                    if isinstance(extra, OwnerDirection):
                        from datetime import datetime
                        received = conn.execute(
                            'SELECT m.timestamp, t.timezone FROM v2_inbound_messages m '
                            'LEFT JOIN v2_user_timezones t ON t.user_id=m.user_id '
                            'WHERE m.message_id=? AND m.user_id=?',
                            (self.task.message_id, state.actor)).fetchone()
                        if not received:
                            raise CheckpointConflict('owner_reminder_decline_unverified')
                        extra = extra.render_at(language.split('-')[0] == 'es',
                                                received=datetime.fromisoformat(received[0]),
                                                now=self.queue._owner_schedule_clock(), zone=received[1])
                    if extra is None:
                        extra = ('No pude verificar la respuesta a tu otra pregunta.'
                                 if language.split('-')[0] == 'es' else
                                 'I couldn’t verify the answer to your other question.')
                    if isinstance(extra, StandaloneReply):
                        state.response = extra.text
                    elif extra:
                        state.response = (state.response + ' ' + extra if ask else extra + ' ' + state.response)
                elif self.telegram_origin and expected_kind == 'question' and self.separate_question:
                    digest, projection, independent = self.separate_question
                    if ((digest, projection) != (marker['decision_sha256'], marker['projection_sha256'])
                            or self.reminder_choices or self.reminder_context or self.refused_reply):
                        raise CheckpointConflict('owner_reminder_question_mismatch')
                    state.response = independent
                elif (grounded_question and not self.reminder_choices
                        and self.reminder_context == (raw['metadata']['owner_cancel_review']['target'],)):
                    # A single verified refusal with no offered choices has
                    # no selection to make. Recheck this status at handoff.
                    from .owner_telegram_handoff import _failed_change_text
                    refusal_status = _failed_change_text(
                        conn, raw, self.task, self.queue._owner_schedule_clock(), selecting=True)
                    if not refusal_status:
                        raise CheckpointConflict('owner_cancel_review_unavailable')
                    state.status, state.blocker, state.response = 'completed', '', refusal_status
                    expected_kind = 'answer'
                elif grounded_question:
                    # An omitted claim can also hide in a follow-up question.
                    # Keep the clarification, never its unverified preamble.
                    from .owner_failure_recovery import _opening_reply_language
                    from .owner_reminder_choices import cancellation_question
                    language = _opening_reply_language(raw, budget)
                    spanish = language and language.split('-')[0] == 'es'
                    state.response = cancellation_question(conn, self.task, self.reminder_choices,
                                                           self.queue._owner_schedule_clock(), spanish)
                    if not self.reminder_choices and not self.reminder_context:
                        self.reminder_context = (raw['metadata']['owner_cancel_review']['target'],)
                elif (self.telegram_origin and self.refused_reply
                        and raw['metadata'].get('owner_cancel_review')):
                    # Even an approved reply with no declared changes could
                    # contain an omitted success claim. Author the status from
                    # the matching live receipt, never the proposed wording.
                    from .owner_telegram_handoff import _failed_change_text
                    digest, projection, independent = self.refused_reply
                    if digest != marker['decision_sha256'] or projection != marker['projection_sha256']:
                        raise CheckpointConflict('owner_cancel_review_mismatch')
                    refusal_status = _failed_change_text(
                        conn, raw, self.task, self.queue._owner_schedule_clock(), selecting=True)
                    if not refusal_status:
                        raise CheckpointConflict('owner_cancel_review_unavailable')
                    from .owner_reasoning_review import TimeQuestion
                    if isinstance(independent, TimeQuestion):
                        from .owner_failure_recovery import _opening_reply_language
                        independent = independent.render(_opening_reply_language(raw, budget) or 'en')
                    if expected_kind == 'question' and not independent:
                        from .owner_failure_recovery import _opening_reply_language
                        state.status, state.blocker, expected_kind = 'completed', '', 'answer'
                        tag = _opening_reply_language(raw, budget) or 'en'
                        independent = ('No pude verificar la pregunta de seguimiento.' if tag.split('-')[0] == 'es'
                                       else 'I couldn’t verify the follow-up question.')
                    if independent is None:
                        from .owner_failure_recovery import _opening_reply_language
                        language = _opening_reply_language(raw, budget) or 'en'
                        independent = ('No pude verificar la respuesta a tu otra pregunta.'
                                       if language.split('-')[0] == 'es' else
                                       'I couldn’t verify the answer to your other question.')
                    state.response = ' '.join(filter(None, (refusal_status, independent)))
                # This records provenance of an undelivered selection only.
                # It does not establish semantic support or current access to
                # external sources, and is never a publication capability.
                raw['metadata']['owner_read_selected_draft'] = {
                    'schema_version': 1, 'kind': expected_kind,
                    'decision_sha256': marker['decision_sha256'],
                    'answer_sha256': hashlib.sha256(state.response.encode('utf-8')).hexdigest(),
                    'projection_sha256': marker['projection_sha256'],
                    'model_reservation_id': marker['reservation_id'],
                    'claim_digest': marker['claim_digest'],
                    'evidence_refs': list(state.evidence_sources),
                    'evidence_bindings_sha256': _decision_digest(observations),
                }
                if self.telegram_origin and expected_kind == 'question' and self.reminder_choices:
                    raw['metadata']['owner_read_selected_draft']['reminder_choices'] = list(self.reminder_choices)
                    if grounded_question:
                        raw['metadata']['owner_read_selected_draft']['grounded_question'] = True
                if self.telegram_origin and expected_kind == 'question' and self.reminder_context:
                    raw['metadata']['owner_read_selected_draft']['reminder_context'] = list(self.reminder_context)
                if refusal_status:
                    raw['metadata']['owner_read_selected_draft']['refusal_status_length'] = len(refusal_status)
                if self._household_view is not None and 'owner_household_view' in raw['metadata']:
                    self._check_household(conn, state.actor, raw['metadata'])
                    raw['metadata']['owner_read_selected_draft']['household_view'] = raw['metadata']['owner_household_view']
                if not self.scheduled_origin and not self.telegram_origin and expected_kind == 'answer':
                    from .owner_integration_audit import AUDIT_REPLY
                    from .owner_private_read_followup import private_gmail_web_plan

                    if private_gmail_web_plan((item['tool_id'], item['arguments']) for item in observations.values()):
                        summary = self.private_gmail_web_summary
                        if summary is not None and (
                                summary[0] not in observations
                                or 'gmail_search_observation' not in observations[summary[0]]
                                or not isinstance(summary[1], str) or len(summary[1].encode('utf-8')) > 4096):
                            raise CheckpointConflict('owner_gmail_web_summary_unavailable')
                        raw['metadata']['owner_read_selected_draft']['private_gmail_summary'] = summary[1] if summary else ''
                    if (state.response == AUDIT_REPLY and any(item.get('tool_id') == INVENTORY_TOOL_ID
                            and item.get('arguments') == {'include_health_checks': True}
                            and 'inventory_observation' in item for item in observations.values())):
                        raw['metadata']['owner_read_selected_draft']['integration_audit'] = True
                    raw['metadata']['owner_read_selected_draft']['preserve_mixed_report'] = True
                    raw['metadata']['owner_read_selected_draft']['report_unavailable_lookup'] = True
                    if use_task_status_report(state, (
                            (item['tool_id'], item['arguments']) for item in observations.values())):
                        raw['metadata']['owner_read_selected_draft']['continued_status'] = True
                if (expected_kind == 'question' and not self.scheduled_origin and not self.telegram_origin
                        and completed_status_checks(observations)):
                    raw['metadata']['owner_read_selected_draft']['status_question'] = True
            if consume_decision:
                raw['metadata'].pop('owner_steering_pending_projection', None)
                if marker is not None:
                    if not isinstance(marker, dict) or marker.get('claim_digest') != _claim_digest(self.receipt):
                        raise CheckpointConflict('owner_atomic_pending_decision_unavailable')
                    del raw['metadata']['owner_read_pending_decision']
            result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version
        return result

    def pause_for_continuation(self, *, expected_version: int, metric: str, interval: int,
                               last_checkpoint: int, cancellation_checker,
                               progress_assessment: str = 'unknown') -> Checkpoint:
        """Fence a quiescent checkpoint. This does not release or resume a claim.

        The recorded counter comes from the durable ledger, not the caller.
        Delivery, authenticated continuation and a fresh-claim handoff are not
        implemented here; an active marker prevents further reservations.
        """
        if (metric not in {'actions', 'model_calls', 'input_tokens', 'output_tokens'}
                or type(interval) is not int or interval <= 0
                or type(last_checkpoint) is not int or last_checkpoint < 0
                or not callable(cancellation_checker)
                or progress_assessment not in {'progress', 'no_progress', 'unknown'}):
            raise ValueError('owner_pause_invalid')
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, expected_version)
            md = raw['metadata']
            usage = budget.usage()
            current = usage['charged'][metric]
            if (cancellation_checker() is not False or state.status != 'running'
                    or state.inflight or usage['in_flight'] or usage['unknown_usage']
                    or current < last_checkpoint or current - last_checkpoint < interval
                    or any(key in md for key in ('owner_read_pending_action', 'owner_read_pending_decision',
                        'owner_read_selected_draft', 'owner_read_desktop_pickup_started',
                        'owner_read_ready_handoff', 'owner_bash_dispatch_started',
                        'owner_bash_return_unreconciled', 'owner_continuation_pause'))):
                raise CheckpointConflict('owner_pause_unavailable')
            observations = md.get('owner_read_observations')
            if not isinstance(observations, dict) or set(observations) != set(state.evidence_sources):
                raise CheckpointConflict('owner_pause_unavailable')
            paused_at = self.clock()
            if paused_at.tzinfo is None or paused_at.utcoffset() is None:
                raise CheckpointConflict('owner_pause_unavailable')
            md['owner_continuation_pause'] = {
                'schema_version': 2, 'claim_digest': _claim_digest(self.receipt),
                'metric': metric, 'interval': interval, 'counter': current,
                'previous_counter': last_checkpoint,
                'paused_at_ms': int(paused_at.timestamp() * 1000),
                'observations_sha256': _decision_digest(observations),
                'state_sha256': _decision_digest(state.snapshot()),
                'progress_assessment': progress_assessment,
                'evidence_refs': list(state.evidence_sources),
            }
            result = self.store._write(conn, row, raw, state, budget)
            if cancellation_checker() is not False:
                raise CheckpointConflict('owner_pause_unavailable')
        self.version = result.version
        return result

    def reserve(self, *, expected_version: int, reservation_id: str, kind: str,
                amounts: dict, now_ms: int, tool_id: str = '', arguments: dict | None = None,
                selected_decision: dict | None = None, projection_fingerprint: str = '',
                conversation_projection_gaps: dict | None = None, pair=None) -> Checkpoint:
        if (not isinstance(reservation_id, str) or not reservation_id.strip()
                or kind not in {'model', 'tool'}
                or (kind == 'model' and (tool_id or arguments is not None))
                or (kind == 'tool' and (not isinstance(tool_id, str) or not tool_id.strip()
                                        or not isinstance(arguments, dict)))):
            raise ValueError('owner_atomic_reservation_invalid')
        rejection = None
        result = None
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, expected_version)
            if state.status != 'running' or state.inflight or 'owner_read_pending_action' in raw['metadata']:
                raise CheckpointConflict('owner_atomic_inflight_requires_reconciliation')
            pending_decision = raw['metadata'].get('owner_read_pending_decision')
            if budget.usage()['unknown_usage']:
                raise CheckpointConflict('owner_atomic_unknown_usage')
            # A reasoning review charges a model call against the already
            # selected proposal while leaving its original selection intact.
            reviewing = kind == 'model' and selected_decision is not None
            if (kind == 'tool' or reviewing) and pending_decision is None:
                raise CheckpointConflict('owner_atomic_pending_decision_unresolved')
            if pending_decision is not None:
                if (not isinstance(selected_decision, dict)
                        or not _matches_decision(pending_decision, self.receipt, selected_decision, projection_fingerprint)):
                    raise CheckpointConflict('owner_atomic_pending_decision_unresolved')
                if kind == 'tool' and (selected_decision.get('kind') != 'tool'
                        or selected_decision.get('tool_id') != tool_id
                        or json.dumps(selected_decision.get('arguments'), sort_keys=True, allow_nan=False)
                           != json.dumps(arguments, sort_keys=True, allow_nan=False)):
                    raise CheckpointConflict('owner_atomic_pending_decision_unresolved')
            old_revision = budget.revision
            try:
                if pair is None:
                    budget.reserve(reservation_id, kind=kind, amounts=amounts, now_ms=now_ms)
                else:
                    if (not self.telegram_origin or kind != 'model' or reviewing
                            or budget.usage()['charged']['model_calls']):
                        raise CheckpointConflict('owner_parallel_review_invalid')
                    pair.active = budget.reserve_planner_and_review(
                        reservation_id, amounts, pair.id, pair.amounts, now_ms=now_ms)
                    if pair.active:
                        raw['metadata']['paired_cancel_review'] = pair.marker(reservation_id, projection_fingerprint)
            except BudgetExhausted as exc:
                rejection = exc
                if budget.revision != old_revision:
                    result = self.store._write(conn, row, raw, state, budget)
            else:
                state.inflight = reservation_id
                if self._household_view is not None:
                    if kind == 'model' and not reviewing:
                        raw['metadata'].setdefault('owner_household_view', self._household_view)
                    self._check_household(conn, state.actor, raw['metadata'])
                if conversation_projection_gaps is not None:
                    if (kind != 'model' or reviewing or re.fullmatch(r'[0-9a-f]{64}', projection_fingerprint) is None
                            or not valid_projection_gaps(conversation_projection_gaps,
                                                         raw['metadata']['owner_read_observations'], state)):
                        raise CheckpointConflict('owner_conversation_projection_unavailable')
                    if conversation_projection_gaps:
                        raw['metadata'][MODEL_VIEW_KEY] = {
                            'projection_sha256': projection_fingerprint,
                            'gaps': deepcopy(conversation_projection_gaps),
                        }
                    else:
                        raw['metadata'].pop(MODEL_VIEW_KEY, None)
                if pending_decision is not None and not reviewing:
                    del raw['metadata']['owner_read_pending_decision']
                    from .owner_mcp import WRITE_TOOL
                    if tool_id == WRITE_TOOL:
                        raw['metadata'][_MCP_WRITE_DECISION] = {
                            key: pending_decision[key] for key in _DECISION_BINDING_KEYS
                        }
                if kind == 'model' and conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_steering'").fetchone():
                    steer_rows = conn.execute('''SELECT id,content,content_digest FROM v2_owner_steering
                        WHERE message_id=? AND owner_id=? ORDER BY sequence''', (self.task.message_id, self.task.user)).fetchall()
                    if steer_rows:
                        if not re.fullmatch(r'[0-9a-f]{64}', projection_fingerprint):
                            raise CheckpointConflict('owner_steering_projection_unavailable')
                        raw['metadata']['owner_steering_model_projection'] = {
                            'reservation_id': reservation_id, 'projection_sha256': projection_fingerprint,
                            'steering_sha256': _decision_digest([[item['id'], item['content_digest']] for item in steer_rows]),
                            'steering_ids': [item['id'] for item in steer_rows],
                        }
                raw['metadata']['owner_read_pending_action'] = {
                    'reservation_id': reservation_id, 'kind': kind,
                    'tool_id': tool_id, 'arguments': deepcopy(arguments), 'claim_digest': _claim_digest(self.receipt),
                }
                if kind == 'tool' and not self.scheduled_origin and not self.telegram_origin:
                    scope = calendar_outcome_scope(conn, state.actor, tool_id)
                    if scope:
                        raw['metadata'][_CALENDAR_OUTCOME_SCOPE] = scope
                # A separate, bounded presentation record preserves the exact
                # dispatch contract. It is never used to authorize the tool.
                raw['metadata'].pop('owner_activity_intent', None)
                if kind == 'tool':
                    from .candidate_decision_policy import ACTIVITY_INTENTS
                    intent = selected_decision.get('activity_intent')
                    decision_keys = {'kind', 'tool_id', 'arguments', 'text', 'activity_intent'}
                    usage = selected_decision.get('usage')
                    valid_usage = (usage is None and 'usage' not in selected_decision) or (
                        isinstance(usage, dict) and set(usage) == {'input_tokens', 'output_tokens'}
                        and all(value is None or (type(value) is int and value >= 0) for value in usage.values()))
                    if (isinstance(intent, str) and intent in ACTIVITY_INTENTS
                            and selected_decision.get('text') is None and valid_usage
                            and set(selected_decision) in (decision_keys, decision_keys | {'usage'})):
                        raw['metadata']['owner_activity_intent'] = {
                            'schema_version': 1, 'actor': state.actor, 'task_id': state.task_id,
                            'reservation_id': reservation_id, 'tool_id': tool_id,
                            'claim_digest': _claim_digest(self.receipt),
                            'decision_sha256': _decision_digest(selected_decision),
                            'projection_sha256': projection_fingerprint, 'intent': intent,
                            'usage': deepcopy(usage),
                            'selection': {key: pending_decision[key] for key in _DECISION_BINDING_KEYS},
                        }
                result = self.store._write(conn, row, raw, state, budget)
        if result is not None:
            self.version = result.version
        if rejection is not None:
            raise rejection
        assert result is not None
        return result

    def settle_model(self, *, expected_version: int, reservation_id: str, outcome: str,
                     input_tokens: int | None, output_tokens: int | None, decision: Any = None,
                     projection_fingerprint: str = '', parse_stage: str | None = None,
                     reviewed_decision: dict | None = None, recovery_scope: str = '', pair=None) -> Checkpoint:
        if outcome not in {'success', 'failure', 'timeout'}:
            raise ValueError('owner_atomic_outcome_invalid')
        decision_digest = _decision_digest(decision)
        language, self._opening_language_candidate = self._opening_language_candidate, None
        if projection_fingerprint and (not isinstance(projection_fingerprint, str)
                                       or re.fullmatch(r'[0-9a-f]{64}', projection_fingerprint) is None):
            raise ValueError('owner_atomic_projection_invalid')
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, expected_version)
            expected = {'reservation_id': reservation_id, 'kind': 'model', 'tool_id': '', 'arguments': None,
                        'claim_digest': _claim_digest(self.receipt)}
            if (state.status != 'running' or state.inflight != reservation_id
                    or raw['metadata'].get('owner_read_pending_action') != expected):
                raise CheckpointConflict('owner_atomic_reservation_mismatch')
            pending_decision = raw['metadata'].get('owner_read_pending_decision')
            if (reviewed_decision is not None or pending_decision is not None) and (
                    reviewed_decision is None or not _matches_decision(
                        pending_decision, self.receipt, reviewed_decision, projection_fingerprint)):
                raise CheckpointConflict('owner_atomic_pending_decision_unresolved')
            budget.settle(reservation_id, outcome=outcome, input_tokens=input_tokens, output_tokens=output_tokens,
                          parse_stage=parse_stage)
            if pair is not None or 'paired_cancel_review' in raw['metadata']:
                if (not pair or not pair.active or reviewed_decision is not None
                        or raw['metadata'].pop('paired_cancel_review', None) != pair.marker(reservation_id, projection_fingerprint)):
                    raise CheckpointConflict('owner_parallel_review_invalid')
                budget.settle(pair.id, **pair.settlement)
                if pair.matches(decision):
                    from .prerequisite import proposal_key
                    raw['metadata']['owner_cancel_review'] = {
                        'target': pair.action['scheduled_task_id'], 'reservation_id': pair.id,
                        'binding': _decision_digest([self.task.message_id, self.task.user, pair.id, proposal_key(decision)])}
                elif (outcome == 'success' and isinstance(decision, dict)
                      and budget.usage()['unknown_usage'] == [pair.id]):
                    # Preserve no answer or proposed effect. A failure notice
                    # can explain why the unrelated turn must be retried.
                    raw['metadata']['discarded_cancel_review'] = _decision_digest(
                        [self.task.message_id, self.task.user, self.task.goal, reservation_id, pair.id])
            # Preserve a locator only. A failed review proves no effect and
            # recovery must re-read the exact authorized check before reporting.
            if (self.telegram_origin and reviewed_decision
                    and reviewed_decision.get('tool_id') == 'native.scheduled_task'):
                args = reviewed_decision.get('arguments') or {}
                if outcome == 'failure' and args.get('operation') in ('revise', 'retire'):
                    raw['metadata']['owner_failed_reminder_review'] = args.get('scheduled_task_id')
                # A successfully metered review can still refuse the change.
                # Bind only a locator. Recovery checks the actual rejection
                # and current delivery ledger under the dispatch transaction.
                if (args.get('operation') == 'cancel' and args.get('request_quote') == self.task.goal
                        and set(args) == {'operation', 'request_quote', 'scheduled_task_id'}):
                    from .prerequisite import proposal_key
                    target = args['scheduled_task_id']
                    raw['metadata']['owner_cancel_review'] = {
                        'target': target, 'reservation_id': reservation_id,
                        'binding': _decision_digest([self.task.message_id, self.task.user,
                                                     reservation_id, proposal_key(reviewed_decision)])}
                # Even a successful review may race a withdrawn grant before
                # commit or handoff. Keep identities only, never proposed text.
                if 'reminder_grant' in args:
                    locator = dict(version=args['reminder_grant'], target=args.get('scheduled_task_id'),
                                   reservation_id=reservation_id)
                    raw['metadata']['owner_reminder_grant_review'] = {
                        **locator, 'binding': _decision_digest([self.task.message_id, self.task.user, locator])}
            state.inflight = ''
            del raw['metadata']['owner_read_pending_action']
            raw['metadata'].pop('owner_activity_intent', None)
            # A steer accepted while this model call was outstanding makes
            # its decision stale. Settlement still accounts for usage, but no
            # selected decision survives to authorize a tool or final answer.
            has_table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_steering'").fetchone()
            steering = conn.execute('''SELECT * FROM v2_owner_steering WHERE message_id=? AND owner_id=?
                ORDER BY sequence''', (self.task.message_id, self.task.user)).fetchall() if has_table else []
            for item in steering:
                digest = hashlib.sha256((item['id'] + '\0' + item['content']).encode()).hexdigest()
                if (item['peer_uid'] != os.getuid() or not _steering_claim_in_lineage(raw['metadata'], self.receipt, item['claim_digest'])
                        or not hmac.compare_digest(item['content_digest'], digest)):
                    raise CheckpointConflict('owner_steering_binding_unavailable')
            stale = any(item['reservation_id'] == reservation_id and item['status'] == 'accepted' for item in steering)
            projection_marker = raw['metadata'].pop('owner_steering_model_projection', None)
            if projection_marker is None and any(item['reservation_id'] != reservation_id for item in steering):
                raise CheckpointConflict('owner_steering_projection_unavailable')
            if projection_marker is not None:
                if not isinstance(projection_marker, dict) or not isinstance(projection_marker.get('steering_ids'), list):
                    raise CheckpointConflict('owner_steering_projection_unavailable')
                included = [item for item in steering if item['id'] in projection_marker.get('steering_ids', [])]
                if (set(projection_marker) != {'reservation_id', 'projection_sha256', 'steering_sha256', 'steering_ids'}
                        or projection_marker['reservation_id'] != reservation_id
                        or projection_marker['projection_sha256'] != projection_fingerprint
                        or projection_marker['steering_ids'] != [item['id'] for item in included]
                        or projection_marker['steering_ids'] != [item['id'] for item in steering if item['reservation_id'] != reservation_id]
                        or projection_marker['steering_sha256'] != _decision_digest([[item['id'], item['content_digest']] for item in included])):
                    raise CheckpointConflict('owner_steering_projection_unavailable')
            if (language is not None and not steering and not stale and outcome == 'success'
                    and reviewed_decision is None and not state.evidence_sources and not budget.usage()['unknown_usage']
                    and isinstance(decision, dict) and decision.get('kind') in {'answer', 'question', 'tool'}):
                raw['metadata'].setdefault(OWNER_REPLY_LANGUAGE_KEY, {
                    'tag': language, 'reservation_id': reservation_id, 'goal_sha256': _decision_digest(raw['goal']),
                })
            if recovery_scope and not (isinstance(recovery_scope, str) and re.fullmatch(r'[0-9a-f]{64}', recovery_scope)):
                raise ValueError('owner_atomic_recovery_scope_invalid')
            if parse_stage is not None and recovery_scope and not stale:
                state.request_parse_repair(budget, recovery_scope)
            if stale:
                raw['metadata'].pop('owner_read_pending_decision', None)
                raw['metadata'].pop('owner_steering_pending_projection', None)
            elif parse_stage is None and reviewed_decision is None and outcome == 'success':
                raw['metadata']['owner_read_pending_decision'] = {
                    'reservation_id': reservation_id, 'claim_digest': _claim_digest(self.receipt),
                    'decision_sha256': decision_digest, 'projection_sha256': projection_fingerprint,
                }
                if recovery_scope:
                    raw['metadata']['owner_read_pending_decision']['recovery_scope'] = recovery_scope
                if projection_marker is not None:
                    raw['metadata']['owner_steering_pending_projection'] = projection_marker
            result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version
        self.steering_decision_stale = stale
        return result

    def _check_gmail_batch_parent(self, raw, state, budget, arguments, *, allow_terminal=False):
        from .owner_gmail_search import OWNER_GMAIL_SEARCH_TOOL_ID

        expected = {'reservation_id': state.inflight, 'kind': 'tool', 'tool_id': OWNER_GMAIL_SEARCH_TOOL_ID,
                    'arguments': arguments, 'claim_digest': _claim_digest(self.receipt)}
        parent = budget.to_dict()['reservations'].get(state.inflight, {})
        statuses = {'running', 'blocked', 'cancelled'} if allow_terminal else {'running'}
        if (self.scheduled_origin or self.telegram_origin or state.status not in statuses or not state.inflight
                or not isinstance(arguments, dict) or parent.get('kind') != 'tool' or parent.get('status') != 'reserved'
                or json.dumps(raw['metadata'].get('owner_read_pending_action'), sort_keys=True)
                != json.dumps(expected, sort_keys=True)):
            raise CheckpointConflict('owner_atomic_gmail_batch_parent_mismatch')

    def _gmail_batch_marker(self, parent_id, reservation_id, arguments):
        return {'reservation_id': reservation_id, 'parent_reservation_id': parent_id,
                'claim_digest': _claim_digest(self.receipt), 'arguments_sha256': _decision_digest(arguments)}

    def reserve_gmail_batch_model(self, *, arguments: dict, reservation_id: str, amounts: dict,
                                  now_ms: int) -> Checkpoint:
        """Account for one private evidence review inside the active Gmail read."""
        result = rejection = None
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, self.version)
            self._check_gmail_batch_parent(raw, state, budget, arguments)
            if _GMAIL_BATCH_MODEL in raw['metadata']:
                raise CheckpointConflict('owner_atomic_gmail_batch_unresolved')
            revision = budget.revision
            try:
                budget.reserve(reservation_id, kind='model', amounts=amounts, now_ms=now_ms)
            except BudgetExhausted as exc:
                rejection = exc
                if budget.revision != revision:
                    result = self.store._write(conn, row, raw, state, budget)
            else:
                raw['metadata'][_GMAIL_BATCH_MODEL] = self._gmail_batch_marker(state.inflight, reservation_id, arguments)
                result = self.store._write(conn, row, raw, state, budget)
        if result is not None:
            self.version = result.version
        if rejection is not None:
            raise rejection
        return result

    def settle_gmail_batch_model(self, *, arguments: dict, reservation_id: str, outcome: str,
                                 input_tokens: int | None, output_tokens: int | None) -> Checkpoint:
        """Settle usage without selecting a decision or closing the Gmail read."""
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, self.version)
            self._check_gmail_batch_parent(raw, state, budget, arguments)
            if raw['metadata'].get(_GMAIL_BATCH_MODEL) != self._gmail_batch_marker(state.inflight, reservation_id, arguments):
                raise CheckpointConflict('owner_atomic_gmail_batch_mismatch')
            budget.settle(reservation_id, outcome=outcome, input_tokens=input_tokens, output_tokens=output_tokens)
            del raw['metadata'][_GMAIL_BATCH_MODEL]
            result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version
        return result

    def mcp_readback_target(self, *, reservation_id, arguments, context):
        """Select a still-open effect under this exact granted read reservation."""
        from alphonse.agent_v2.core.messages.claim_fence import _time
        from .owner_mcp import READ_TOOL
        from .owner_mcp_effect_fence import readback_target

        expected = {'reservation_id': reservation_id, 'kind': 'tool', 'tool_id': READ_TOOL,
                    'arguments': arguments, 'claim_digest': _claim_digest(self.receipt)}
        with self._transaction() as conn:
            _, raw, state, budget = self._load(conn, self.version)
            pending = budget.to_dict()['reservations'].get(reservation_id)
            if (state.status != 'running' or state.inflight != reservation_id
                    or not isinstance(pending, dict) or pending['status'] != 'reserved' or pending['kind'] != 'tool'
                    or raw['metadata'].get('owner_read_pending_action') != expected
                    or context.is_cancelled() is not False):
                raise CheckpointConflict('owner_mcp_readback_authority_unavailable')
            return readback_target(conn, context.owner_mcp_service, state.actor, arguments,
                                   now=_time(self.clock()).isoformat(), lease_owner=self.receipt.lease_owner)

    def settle_read(self, *, expected_version: int, reservation_id: str, tool_id: str,
                    arguments: dict, evidence_ref: str, observation: dict,
                    knowledge_snapshot_digest: str | None = None, cancellation_checker=None,
                    read_context=None, mcp_readback=None) -> Checkpoint:
        """Store an already-validated read result, action binding, and budget together.

        A bounded read outcome settles the attempt as a failure without storing
        provider data. The host establishes and revalidates access to source data.
        """
        from .owner_mcp import WRITE_TOOL
        if tool_id in ('native.bash', WRITE_TOOL):
            raise ValueError('owner_atomic_shell_not_read' if tool_id == 'native.bash' else 'owner_atomic_mcp_not_read')
        return self._settle_tool_observation(expected_version=expected_version, reservation_id=reservation_id,
            tool_id=tool_id, arguments=arguments, evidence_ref=evidence_ref, observation=observation,
            knowledge_snapshot_digest=knowledge_snapshot_digest, cancellation_checker=cancellation_checker,
            read_context=read_context, mcp_readback=mcp_readback)

    def settle_mcp_write(self, *, expected_version, reservation_id, arguments, evidence_ref, observation, context,
                         selected_decision=None, projection_fingerprint=''):
        """Record a provider acknowledgement or unconfirmed outcome without inferring an effect."""
        from .owner_mcp import WRITE_TOOL
        return self._settle_tool_observation(expected_version=expected_version, reservation_id=reservation_id,
            tool_id=WRITE_TOOL, arguments=arguments, evidence_ref=evidence_ref, observation=observation,
            mcp_write_context=context, mcp_write_decision=selected_decision,
            mcp_write_fingerprint=projection_fingerprint)

    def execution_refusal(self, tool_id, arguments, *, context=None):
        """Protect outstanding provider work independently of model judgment."""
        from .owner_deferred_work import deferred_web_url, matches_deferred_web_url
        from .owner_mcp import WRITE_TOOL
        from .owner_mcp_effect_fence import current_blocker
        from .prerequisite import EFFECT_RECONCILIATION_REQUIRED, PENDING_RESULT_OUTSTANDING

        with self._transaction() as conn:
            _, raw, _, _ = self._load(conn, self.version)
            web_url = (deferred_web_url(raw['goal'], raw['metadata'].get('owner_deferred_resume'))
                       if tool_id == 'native.web_fetch' else None)
            for binding in raw['metadata']['owner_read_observations'].values():
                outcome = binding.get('tool_outcome')
                if not is_tool_outcome(outcome) or observation_digest(outcome) != binding.get('observation_sha256'):
                    continue
                if outcome['status'] == 'unconfirmed' and tool_id == 'native.bash':
                    return EFFECT_RECONCILIATION_REQUIRED
                if (tool_id == WRITE_TOOL and binding['tool_id'] == WRITE_TOOL
                        and binding['arguments'] == arguments
                        and outcome['reason'] == EFFECT_RECONCILIATION_REQUIRED
                        and current_blocker(conn, getattr(context, 'owner_mcp_service', None), raw['user'], arguments,
                                            task_id=self.task.message_id)):
                    return EFFECT_RECONCILIATION_REQUIRED
                if (outcome['status'] == 'pending' and binding['tool_id'] == tool_id
                        and (('pending_correlation' in binding and binding['arguments'] == arguments)
                             or (matches_deferred_web_url(web_url, arguments)
                                 and matches_deferred_web_url(web_url, binding['arguments'])))):
                    return PENDING_RESULT_OUTSTANDING
        return None

    def mcp_lookup_denial_only(self, context):
        """Distinguish a blocked proposal from a lookup with provider evidence."""
        from .owner_mcp import RECONCILIATION_DENIAL, WRITE_TOOL

        with self._transaction() as conn:
            _, raw, state, _ = self._load(conn, self.version)
            bindings = raw['metadata']['owner_read_observations']
            return (self.telegram_origin and set(bindings) == set(state.evidence_sources)
                    and all(item.get('tool_id') == WRITE_TOOL and item.get('tool_outcome') == RECONCILIATION_DENIAL
                            and valid_tool_outcome_binding(item, state.actor, context) for item in bindings.values()))

    def settle_scoped_outcome(self, *, reservation_id, tool_id, arguments, evidence_ref, observation,
                              context, undispatched=False, pending_correlation=None):
        """Settle one action without attributing provider content or a side effect."""
        return self._settle_tool_observation(expected_version=self.version, reservation_id=reservation_id,
            tool_id=tool_id, arguments=arguments, evidence_ref=evidence_ref, observation=observation,
            read_context=context, undispatched=undispatched, pending_correlation=pending_correlation)

    def _active_read_outcome_context(self, context, tool_id, status='failed'):
        cancellation_checker = getattr(context, 'cancellation_checker', None)
        return (getattr(context, 'messages', None) is self.queue
                and getattr(context, 'claim_receipt', None) is self.receipt
                and callable(cancellation_checker) and cancellation_checker() is False
                and supports_execution_outcome(tool_id, status, context))

    def withhold_read_observation(self, *, evidence_ref: str, tool_id: str, arguments: dict,
                                  observation: dict | None, context: Any) -> Checkpoint:
        if self.scheduled_origin or self.telegram_origin:
            raise CheckpointConflict('owner_atomic_withhold_unavailable')
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, self.version)
            metadata = raw['metadata']
            observations = metadata.get('owner_read_observations')
            previous = observations.get(evidence_ref) if isinstance(observations, dict) else None
            if (state.status != 'running' or state.inflight or evidence_ref not in state.evidence_sources
                    or 'owner_read_selected_draft' in metadata or 'owner_read_pending_decision' in metadata
                    or 'owner_read_pending_action' in metadata or _GMAIL_BATCH_MODEL in metadata
                    or not isinstance(previous, dict) or previous.get('tool_id') != tool_id
                    or _decision_digest(previous.get('arguments')) != _decision_digest(arguments)):
                raise CheckpointConflict('owner_atomic_withhold_unavailable')
            if not owner_history_read_binding(tool_id):
                if withdrawable_read_field(tool_id) is None:
                    raise CheckpointConflict('owner_atomic_withhold_unavailable')
                if (previous.get('observation_sha256') != observation_digest(observation)
                        or self._private_read_valid_locked(conn, state.actor, previous, context)):
                    raise CheckpointConflict('owner_atomic_withhold_still_available')
            self._withdraw_read_locked(conn, state.actor, previous, context)
            result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version
        return result

    def _settle_tool_observation(self, *, expected_version, reservation_id, tool_id, arguments, evidence_ref,
                                 observation, knowledge_snapshot_digest=None, cancellation_checker=None,
                                 mcp_write_context=None, mcp_write_decision=None, mcp_write_fingerprint='',
                                 read_context=None, undispatched=False,
                                 pending_correlation=None, mcp_readback=None):
        if (not isinstance(evidence_ref, str) or not evidence_ref.strip()
                or not isinstance(observation, dict) or not isinstance(arguments, dict)):
            raise ValueError('owner_atomic_observation_invalid')
        # Reject unserializable or oversized content before opening the lock.
        serialized = json.dumps(observation, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':'))
        if len(serialized.encode('utf-8')) > 262144:
            raise ValueError('owner_atomic_observation_too_large')
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, expected_version)
            expected = {'reservation_id': reservation_id, 'kind': 'tool', 'tool_id': tool_id, 'arguments': arguments,
                        'claim_digest': _claim_digest(self.receipt)}
            observations = raw['metadata'].get('owner_read_observations')
            if (state.status != 'running' or state.inflight != reservation_id
                    or _GMAIL_BATCH_MODEL in raw['metadata']
                    or json.dumps(raw['metadata'].get('owner_read_pending_action'), sort_keys=True) != json.dumps(expected, sort_keys=True)
                    or not isinstance(observations, dict) or evidence_ref == state.goal_source
                    or evidence_ref in observations or evidence_ref in state.evidence_sources):
                raise CheckpointConflict('owner_atomic_observation_binding_mismatch')
            from .owner_knowledge_snapshot import (OWNER_KNOWLEDGE_TOOL_ID, owner_knowledge_projection,
                                                   snapshot_owner_knowledge_locked)
            if tool_id == OWNER_KNOWLEDGE_TOOL_ID:
                if arguments != {} or not callable(cancellation_checker):
                    raise CheckpointConflict('owner_knowledge_binding_unavailable')
                snapshot = snapshot_owner_knowledge_locked(conn, self.task, cancellation_checker=cancellation_checker,
                                                          clock=self.clock)
                if (snapshot.status != 'available' or not isinstance(knowledge_snapshot_digest, str)
                        or not hmac.compare_digest(snapshot.digest, knowledge_snapshot_digest)
                        or owner_knowledge_projection(snapshot) != observation):
                    raise CheckpointConflict('owner_knowledge_binding_unavailable')
            elif knowledge_snapshot_digest is not None:
                raise CheckpointConflict('owner_knowledge_binding_unavailable')
            from .owner_web import WEB_TOOL_IDS, is_web_failure_observation
            from . import owner_mcp
            from .owner_calendar_edit import (OWNER_CALENDAR_EDIT_TOOL_ID, calendar_edit_reply_available,
                                               calendar_edit_response, valid_calendar_edit_observation)

            failed_web_read = is_web_failure_observation(tool_id, observation)
            bounded_outcome = is_tool_outcome(observation) and not failed_web_read
            telegram_lookup_denial = (tool_id == owner_mcp.WRITE_TOOL and observation == owner_mcp.RECONCILIATION_DENIAL
                                      and isinstance(arguments.get('tool_name'), str)
                                      and owner_mcp.is_live_context(arguments['tool_name']))
            if bounded_outcome and (observation['status'] == 'withheld' or self.scheduled_origin
                    or self.telegram_origin and not telegram_lookup_denial
                    or not self._active_read_outcome_context(read_context, tool_id, observation['status'])):
                raise CheckpointConflict('owner_atomic_tool_outcome_invalid')
            if undispatched != (bounded_outcome and observation['status'] == 'denied'):
                raise CheckpointConflict('owner_atomic_dispatch_status_invalid')
            if pending_correlation is not None and (
                    not bounded_outcome or observation['status'] != 'pending'
                    or not accepts_pending_read(read_context.tools.get(tool_id))
                    or not valid_pending_correlation(pending_correlation)):
                raise CheckpointConflict('owner_atomic_pending_correlation_invalid')
            if (tool_id == HOUSEHOLD_TOOL_ID and not bounded_outcome
                    and (self.scheduled_origin or self.telegram_origin or self.task.metadata.get('separate_conversation')
                         or read_locked(conn, state.actor, arguments) != observation)):
                raise CheckpointConflict('household_context_changed')
            if (tool_id == INVENTORY_TOOL_ID and not bounded_outcome
                    and (self.scheduled_origin or self.telegram_origin or not inventory_arguments(arguments)
                         or not self._active_read_outcome_context(read_context, tool_id)
                         or not inventory_available(read_context)
                         or inventory_locked(conn, state.actor, include_health_checks=bool(arguments)) != observation)):
                raise CheckpointConflict('owner_integration_inventory_unavailable')
            from .owner_gmail_search import OWNER_GMAIL_SEARCH_TOOL_ID, valid_owner_gmail_search_locked
            if tool_id == OWNER_GMAIL_SEARCH_TOOL_ID and not bounded_outcome and read_context is not None:
                origin = None
                if self.telegram_origin:
                    from .owner_telegram_ingress import verified_telegram_origin_locked

                    origin = verified_telegram_origin_locked(conn, self.receipt.message_id)
                if ((self.telegram_origin and origin is None) or read_context.is_cancelled()
                        or not valid_owner_gmail_search_locked(conn, state.actor, arguments, observation,
                                                              context=read_context, telegram_origin=origin)):
                    raise CheckpointConflict('gmail_acquisition_grant_changed')
            if observation.get('status') in ('failed', 'pending', 'withheld') and not (failed_web_read or bounded_outcome):
                raise CheckpointConflict('owner_atomic_failed_observation_invalid')
            if (tool_id == owner_mcp.CONNECTION_TOOL and not bounded_outcome
                    and (self.scheduled_origin or self.telegram_origin
                         or not self._active_read_outcome_context(read_context, tool_id)
                         or not owner_mcp.valid_binding_locked(conn, tool_id, arguments, observation,
                                                              self.task, read_context))):
                raise CheckpointConflict('owner_mcp_evidence_unavailable')
            if mcp_readback is not None:
                if (tool_id != owner_mcp.READ_TOOL or bounded_outcome or read_context is None
                        or read_context.is_cancelled() is not False
                        or not owner_mcp.valid_binding_locked(conn, tool_id, arguments, observation,
                                                             self.task, read_context, telegram=self.telegram_origin)):
                    raise CheckpointConflict('owner_mcp_readback_authority_unavailable')
                from .owner_mcp_effect_fence import settle_readback

                settle_readback(conn, read_context.owner_mcp_service, state.actor, state.task_id, arguments, mcp_readback)
            mcp_write = tool_id == owner_mcp.WRITE_TOOL
            followup_inventory = False
            terminal_write = mcp_write and not bounded_outcome and not owner_mcp.is_lookup_result(observation)
            if mcp_write and not bounded_outcome:
                write_decision = raw['metadata'].get(_MCP_WRITE_DECISION)
                if (self.scheduled_origin or mcp_write_context is None
                        or mcp_write_context.is_cancelled() is not False
                        or not isinstance(write_decision, dict) or write_decision.get('claim_digest') != _claim_digest(self.receipt)
                        or 'owner_read_selected_draft' in raw['metadata']
                        or not owner_mcp.valid_binding_locked(conn, tool_id, arguments, observation,
                                                             self.task, mcp_write_context, telegram=self.telegram_origin)):
                    raise CheckpointConflict('owner_mcp_evidence_unavailable')
                from .owner_mcp_effect_fence import settle_write

                settle_write(conn, state.actor, state.task_id, reservation_id, arguments, observation)
                if (terminal_write and not self.telegram_origin and isinstance(mcp_write_decision, dict)
                        and mcp_write_decision.get(POST_WRITE_CHECK) == ENABLED_INTEGRATIONS
                        and verified_power_result(observation) and inventory_available(mcp_write_context)):
                    if not _matches_decision(write_decision, self.receipt, mcp_write_decision, mcp_write_fingerprint):
                        raise CheckpointConflict('owner_mcp_inventory_unavailable')
                    followup_inventory = True
                    terminal_write = False
                if terminal_write:
                    raw['metadata'].pop(MODEL_VIEW_KEY, None)
                    state.status = 'completed'
                    state.response = owner_mcp.write_response(observation)
            failed = (bounded_outcome or failed_web_read
                      or tool_id == owner_mcp.CONNECTION_TOOL and observation['status'] == 'unavailable'
                      or mcp_write and (observation['status'] == 'unconfirmed'
                                        or observation.get('coverage') == 'unavailable'))
            if undispatched:
                budget.release_undispatched(reservation_id)
            else:
                budget.settle(reservation_id, outcome='failure' if failed else 'success')
            observations[evidence_ref] = {'actor': state.actor, 'tool_id': tool_id,
                                          'arguments': deepcopy(arguments),
                                          'observation_sha256': observation_digest(observation)}
            scope = raw['metadata'].pop(_CALENDAR_OUTCOME_SCOPE, None)
            if bounded_outcome:
                observations[evidence_ref]['tool_outcome'] = deepcopy(observation)
                if valid_calendar_outcome_scope(tool_id, scope):
                    observations[evidence_ref]['source_scope_sha256'] = scope
                if pending_correlation is not None:
                    observations[evidence_ref]['pending_correlation'] = pending_correlation
            else:
                from .owner_conversation_coverage import conversation_source_ids, conversation_window
                window = conversation_window(state.actor, tool_id, arguments, observation)
                if window is not None:
                    observations[evidence_ref]['conversation_window'] = window
                    observations[evidence_ref]['conversation_source_ids'] = conversation_source_ids(tool_id, observation)
                    from .owner_private_history import checked_conversation_source_views
                    source_views = checked_conversation_source_views(conn, state.actor, tool_id, observation)
                    if source_views:
                        observations[evidence_ref]['conversation_source_views'] = source_views
                if tool_id == INVENTORY_TOOL_ID:
                    observations[evidence_ref]['inventory_observation'] = deepcopy(observation)
                if tool_id == OWNER_KNOWLEDGE_TOOL_ID:
                    observations[evidence_ref]['knowledge_snapshot_digest'] = knowledge_snapshot_digest
                from .owner_clock import OWNER_CLOCK_TOOL_ID
                if tool_id == OWNER_CLOCK_TOOL_ID:
                    observations[evidence_ref]['clock_observation'] = deepcopy(observation)
                from .owner_gmail import OWNER_GMAIL_TOOL_ID
                if tool_id == OWNER_GMAIL_TOOL_ID:
                    observations[evidence_ref]['gmail_observation'] = deepcopy(observation)
                from .owner_outlook import OWNER_OUTLOOK_TOOL_ID
                if tool_id == OWNER_OUTLOOK_TOOL_ID:
                    observations[evidence_ref]['outlook_observation'] = deepcopy(observation)
                from .owner_calendar import OWNER_CALENDAR_TOOL_ID
                if tool_id == OWNER_CALENDAR_TOOL_ID:
                    observations[evidence_ref]['calendar_observation'] = deepcopy(observation)
                if tool_id == OWNER_CALENDAR_EDIT_TOOL_ID:
                    if self.scheduled_origin or self.telegram_origin or not valid_calendar_edit_observation(observation):
                        raise CheckpointConflict('owner_calendar_edit_evidence_unavailable')
                    observations[evidence_ref]['calendar_edit_observation'] = deepcopy(observation)
                from .owner_gmail_search import OWNER_GMAIL_SEARCH_TOOL_ID
                if tool_id == OWNER_GMAIL_SEARCH_TOOL_ID:
                    observations[evidence_ref]['gmail_search_observation'] = deepcopy(observation)
                if tool_id in owner_mcp.MCP_TOOLS:
                    if self.scheduled_origin or (self.telegram_origin and tool_id == owner_mcp.SETUP_TOOL):
                        raise CheckpointConflict('owner_mcp_evidence_unavailable')
                    observations[evidence_ref]['mcp_observation'] = deepcopy(observation)
                    if followup_inventory:
                        observations[evidence_ref][POST_WRITE_CHECK] = ENABLED_INTEGRATIONS
                if tool_id in WEB_TOOL_IDS:
                    observations[evidence_ref]['web_observation'] = deepcopy(observation)
            if tool_id == OWNER_GMAIL_SEARCH_TOOL_ID:
                from .owner_gmail_acquisition import clear_gmail_acquisition_locked

                clear_gmail_acquisition_locked(conn, state.task_id)
            state.evidence_sources.append(evidence_ref)
            if terminal_write:
                raw['metadata']['owner_read_selected_draft'] = {
                    'schema_version': 1, 'kind': 'answer', 'decision_sha256': write_decision['decision_sha256'],
                    'answer_sha256': hashlib.sha256(state.response.encode('utf-8')).hexdigest(),
                    'projection_sha256': write_decision['projection_sha256'],
                    'model_reservation_id': write_decision['reservation_id'], 'claim_digest': write_decision['claim_digest'],
                    'evidence_refs': list(state.evidence_sources), 'evidence_bindings_sha256': _decision_digest(observations),
                }
                if not self.telegram_origin:
                    raw['metadata']['owner_read_selected_draft']['report_unavailable_lookup'] = True
            if tool_id == OWNER_CALENDAR_EDIT_TOOL_ID and observation['status'] == 'review_required':
                metadata = raw['metadata']
                if (read_context is None or read_context.is_cancelled() is not False
                        or budget.usage()['unknown_usage'] or not budget.within_work_limits()
                        or 'owner_read_selected_draft' in metadata
                        or not calendar_edit_reply_available(conn, self.task, read_context, observation)):
                    raise CheckpointConflict('owner_calendar_edit_evidence_unavailable')
                self._select_receipt(metadata, state, observations, calendar_edit_response(observation))
            if mcp_write:
                del raw['metadata'][_MCP_WRITE_DECISION]
            state.inflight = ''
            del raw['metadata']['owner_read_pending_action']
            raw['metadata'].pop('owner_activity_intent', None)
            result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version
        return result

    def settle_disposable_handoff(self, *, reservation_id, arguments, observation, context):
        """Settle an independently recorded fixture handoff without claiming a change."""
        from .owner_disposable_handoff import DisposableHandoffService, OWNER_DISPOSABLE_HANDOFF_TOOL_ID

        service = getattr(context, '_dojo_handoff_service', None)
        if (type(service) is not DisposableHandoffService or context.messages is not self.queue
                or context.claim_receipt is not self.receipt or context.is_cancelled() is not False
                or not service.valid_observation(actor=self.task.user, parent_id=self.task.task_id,
                                                 observation=observation)):
            raise CheckpointConflict('owner_disposable_handoff_unavailable')
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, self.version)
            expected = {'reservation_id': reservation_id, 'kind': 'tool', 'tool_id': OWNER_DISPOSABLE_HANDOFF_TOOL_ID,
                        'arguments': arguments, 'claim_digest': _claim_digest(self.receipt)}
            observations = raw['metadata'].get('owner_read_observations')
            if (state.status != 'running' or state.inflight != reservation_id or context.is_cancelled() is not False
                    or raw['metadata'].get('owner_read_pending_action') != expected
                    or not isinstance(observations, dict) or set(observations) != set(state.evidence_sources)
                    or any(item.get('tool_id') == OWNER_DISPOSABLE_HANDOFF_TOOL_ID for item in observations.values())
                    or observation['effect_status'] != 'not_requested'
                    or any(observation.get(key) != arguments[key] for key in ('worker', 'target', 'operation'))):
                raise CheckpointConflict('owner_disposable_handoff_unavailable')
            budget.settle(reservation_id, outcome='success' if observation['status'] in {'accepted', 'completed'} else 'failure')
            ref = 'owner-handoff:' + reservation_id.removeprefix('tool-')
            observations[ref] = {'actor': state.actor, 'tool_id': OWNER_DISPOSABLE_HANDOFF_TOOL_ID,
                'arguments': deepcopy(arguments), 'observation_sha256': observation_digest(observation),
                'handoff_observation': deepcopy(observation)}
            state.evidence_sources.append(ref)
            state.inflight = ''
            del raw['metadata']['owner_read_pending_action']
            raw['metadata'].pop('owner_activity_intent', None)
            result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version
        return state, ref

    def settle_dojo_bash(self, *, expected_version: int, reservation_id: str,
                         arguments: dict, evidence_ref: str, observation: dict,
                         session_id: str, context: Any) -> Checkpoint:
        """Persist a disposable fixture observation, never a host-effect receipt.

        Only the in-process Dojo session may consume this record. An interrupted
        call remains in flight; recovery cannot recreate or replay its container.
        """
        from .dojo_bash_guard import valid_dojo_observation, valid_dojo_session
        if (not valid_dojo_session(context, session_id) or not valid_dojo_observation(observation)
                or not isinstance(arguments, dict) or not isinstance(observation, dict)
                or not isinstance(evidence_ref, str) or not evidence_ref.strip()
                or len(json.dumps(observation, ensure_ascii=False).encode()) > 100000):
            raise ValueError('owner_atomic_dojo_bash_invalid')
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, expected_version)
            expected = {'reservation_id': reservation_id, 'kind': 'tool', 'tool_id': 'native.bash',
                        'arguments': arguments, 'claim_digest': _claim_digest(self.receipt)}
            observations = raw['metadata'].get('owner_read_observations')
            if (state.status != 'running' or state.inflight != reservation_id
                    or raw['metadata'].get('owner_read_pending_action') != expected
                    or not isinstance(observations, dict) or evidence_ref == state.goal_source
                    or evidence_ref in observations or evidence_ref in state.evidence_sources):
                raise CheckpointConflict('owner_atomic_dojo_bash_unavailable')
            budget.settle(reservation_id, outcome='success')
            observations[evidence_ref] = {'actor': state.actor, 'tool_id': 'native.bash',
                'arguments': deepcopy(arguments), 'observation_sha256': observation_digest(observation),
                'dojo_bash_observation': deepcopy(observation), 'dojo_session_id': session_id}
            state.evidence_sources.append(evidence_ref)
            state.inflight = ''
            del raw['metadata']['owner_read_pending_action']
            raw['metadata'].pop('owner_activity_intent', None)
            result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version
        return result

    def mark_host_bash_dispatch(self, *, expected_version: int, reservation_id: str, arguments: dict) -> Checkpoint:
        """Record a single possible host-shell dispatch before starting it.

        A crash after this marker leaves an uncertain action, even if the
        process never started. The marker is not permission to execute: the
        caller must separately validate the actor, live claim and scope.
        """
        if not isinstance(reservation_id, str) or not reservation_id.strip() or not isinstance(arguments, dict):
            raise ValueError('owner_atomic_bash_dispatch_invalid')
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, expected_version)
            metadata = raw['metadata']
            expected = {'reservation_id': reservation_id, 'kind': 'tool', 'tool_id': 'native.bash',
                        'arguments': arguments, 'claim_digest': _claim_digest(self.receipt)}
            if (state.status != 'running' or state.inflight != reservation_id
                    or reservation_id not in budget.usage()['in_flight']
                    or metadata.get('owner_read_pending_action') != expected
                    or 'owner_bash_dispatch_started' in metadata
                    or 'owner_bash_return_unreconciled' in metadata):
                raise CheckpointConflict('owner_atomic_bash_dispatch_unavailable')
            metadata['owner_bash_dispatch_started'] = {
                'schema_version': 1, 'reservation_id': reservation_id,
                'claim_digest': _claim_digest(self.receipt), 'arguments_sha256': _decision_digest(arguments),
            }
            result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version
        return result

    def record_bash_return(self, *, expected_version: int, reservation_id: str,
                           arguments: dict, exit_code: int, timed_out: bool,
                           cancelled: bool, stdout: str, stderr: str,
                           output_bindings=None) -> Checkpoint:
        """Record bounded, caller-reported shell facts without settling effects.

        This unwired foundation never authorizes or dispatches a command and a
        process exit is not proof of an authorized effect. Only digests and
        lengths of output are stored by default. A trusted executor may opt in
        to storing output after redaction with its exact ExecutionBindings;
        the owner's existing checkpoint database then contains private output.
        Only a claim- and authorization-checked caller may read it. The action
        and reservation remain in
        flight, so restart cannot replay it or publish a successful outcome.
        A later actor-authorized reconciliation contract must determine the
        effects and settle it. The caller's report is not independent evidence.
        """
        if (not isinstance(reservation_id, str) or not reservation_id.strip()
                or not isinstance(arguments, dict) or type(exit_code) is not int
                or type(timed_out) is not bool or type(cancelled) is not bool
                or (timed_out and cancelled) or ((timed_out or cancelled) and exit_code != -1)
                or not isinstance(stdout, str) or not isinstance(stderr, str)
                # The executor caps characters, not UTF-8 bytes, and appends a
                # truncation marker. Preserve bounded multibyte output receipts.
                or len(stdout.encode('utf-8')) > 65536 or len(stderr.encode('utf-8')) > 65536):
            raise ValueError('owner_atomic_bash_return_invalid')
        redacted_output = None
        if output_bindings is not None:
            from alphonse.agent_v2.skill_bindings import ExecutionBindings
            if type(output_bindings) is not ExecutionBindings:
                raise ValueError('owner_atomic_bash_output_redactor_invalid')
            # The executor must supply the bindings used for the action, not a
            # model-supplied redactor. Redaction can expand strings; bound both
            # stored strings again before touching the database.
            redacted_output = output_bindings.redact({'stdout': stdout, 'stderr': stderr})
            if (not isinstance(redacted_output, dict) or set(redacted_output) != {'stdout', 'stderr'}
                    or any(not isinstance(value, str) or len(value.encode('utf-8')) > 65536
                           for value in redacted_output.values())):
                raise ValueError('owner_atomic_bash_output_invalid')
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, expected_version)
            pending = {'reservation_id': reservation_id, 'kind': 'tool', 'tool_id': 'native.bash',
                       'arguments': arguments, 'claim_digest': _claim_digest(self.receipt)}
            if (state.status != 'running' or state.inflight != reservation_id
                    or raw['metadata'].get('owner_read_pending_action') != pending
                    or 'owner_bash_return_unreconciled' in raw['metadata']):
                raise CheckpointConflict('owner_atomic_bash_return_unavailable')
            raw['metadata']['owner_bash_return_unreconciled'] = {
                'schema_version': 1, 'reservation_id': reservation_id,
                'claim_digest': _claim_digest(self.receipt), 'arguments_sha256': _decision_digest(arguments),
                'exit_code': exit_code, 'timed_out': timed_out, 'cancelled': cancelled,
                'stdout_sha256': hashlib.sha256(stdout.encode('utf-8')).hexdigest(),
                'stderr_sha256': hashlib.sha256(stderr.encode('utf-8')).hexdigest(),
                'stdout_bytes': len(stdout.encode('utf-8')), 'stderr_bytes': len(stderr.encode('utf-8')),
                'effect_status': 'unverified',
            }
            if redacted_output is not None:
                raw['metadata']['owner_bash_return_unreconciled']['redacted_output'] = redacted_output
                raw['metadata']['owner_bash_return_unreconciled']['redacted_output_sha256'] = _decision_digest(redacted_output)
            result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version
        return result

    def read_bash_return(self, *, expected_version: int, reservation_id: str, arguments: dict,
                         authorize, cancellation_checker) -> dict:
        """Read retained process facts under the same live claim, without settling.

        `authorize` is a trusted host callback that must revalidate the actor's
        access to the command's sources and any selected bindings. This is a
        point-in-time check, not proof that arbitrary effects were authorized or
        verified, nor a replacement-claim recovery or effect-reconciliation API.
        """
        if (not isinstance(reservation_id, str) or not reservation_id.strip()
                or not isinstance(arguments, dict) or not callable(authorize)
                or not callable(cancellation_checker)):
            raise ValueError('owner_atomic_bash_read_invalid')
        def permitted():
            try:
                return (cancellation_checker() is False
                        and authorize(self.task.user, self.task.task_id, deepcopy(arguments)) is True)
            except Exception:
                return False
        if not permitted():
            raise CheckpointConflict('owner_atomic_bash_read_unavailable')
        with self._transaction() as conn:
            _, raw, state, budget = self._load(conn, expected_version)
            metadata = raw['metadata']
            marker = metadata.get('owner_bash_return_unreconciled')
            pending = {'reservation_id': reservation_id, 'kind': 'tool', 'tool_id': 'native.bash',
                       'arguments': arguments, 'claim_digest': _claim_digest(self.receipt)}
            if (state.status != 'running' or state.inflight != reservation_id
                    or reservation_id not in budget.usage()['in_flight']
                    or metadata.get('owner_read_pending_action') != pending
                    or not isinstance(marker, dict) or marker.get('schema_version') != 1
                    or marker.get('reservation_id') != reservation_id
                    or marker.get('claim_digest') != _claim_digest(self.receipt)
                    or marker.get('arguments_sha256') != _decision_digest(arguments)
                    or marker.get('effect_status') != 'unverified'):
                raise CheckpointConflict('owner_atomic_bash_read_unavailable')
            output = marker.get('redacted_output')
            if (not isinstance(output, dict) or set(output) != {'stdout', 'stderr'}
                    or any(not isinstance(value, str) or len(value.encode('utf-8')) > 65536
                           for value in output.values())
                    or marker.get('redacted_output_sha256') != _decision_digest(output)
                    or type(marker.get('exit_code')) is not int
                    or type(marker.get('timed_out')) is not bool or type(marker.get('cancelled')) is not bool):
                raise CheckpointConflict('owner_atomic_bash_read_unavailable')
            result = {'exit_code': marker['exit_code'], 'timed_out': marker['timed_out'],
                      'cancelled': marker['cancelled'], 'effect_status': 'unverified', **deepcopy(output)}
            marker_digest = _decision_digest(marker)
        if not permitted():
            raise CheckpointConflict('owner_atomic_bash_read_unavailable')
        # The authorization callback can perform external I/O. A live claim at
        # the first read is not sufficient if it changes while that callback
        # runs. Bracket it with a second fenced snapshot and compare the exact
        # action and receipt before returning private output.
        with self._transaction() as conn:
            _, raw, state, budget = self._load(conn, expected_version)
            marker = raw['metadata'].get('owner_bash_return_unreconciled')
            if (state.status != 'running' or state.inflight != reservation_id
                    or reservation_id not in budget.usage()['in_flight']
                    or raw['metadata'].get('owner_read_pending_action') != pending
                    or not isinstance(marker, dict) or _decision_digest(marker) != marker_digest):
                raise CheckpointConflict('owner_atomic_bash_read_unavailable')
        try:
            cancelled = cancellation_checker() is not False
        except Exception:
            cancelled = True
        if cancelled:
            raise CheckpointConflict('owner_atomic_bash_read_unavailable')
        return result

    def settle_host_bash_return(self, *, expected_version: int, reservation_id: str,
                                arguments: dict, evidence_ref: str, authorize,
                                cancellation_checker) -> Checkpoint:
        """Settle the process return, leaving its effects explicitly unverified.

        This opt-in foundation does not authorize dispatch or publication. A
        caller must enforce access to the historical output each time it is
        used, and independently verify any claimed effect. The host must not
        automatically replay a started action after an interruption.
        """
        if not isinstance(evidence_ref, str) or not evidence_ref.strip():
            raise ValueError('owner_atomic_bash_observation_invalid')
        observation = self.read_bash_return(expected_version=expected_version,
            reservation_id=reservation_id, arguments=arguments, authorize=authorize,
            cancellation_checker=cancellation_checker)
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, expected_version)
            metadata = raw['metadata']
            pending = {'reservation_id': reservation_id, 'kind': 'tool', 'tool_id': 'native.bash',
                       'arguments': arguments, 'claim_digest': _claim_digest(self.receipt)}
            marker = metadata.get('owner_bash_return_unreconciled')
            dispatch = metadata.get('owner_bash_dispatch_started')
            observations = metadata.get('owner_read_observations')
            history = metadata.get('owner_host_bash_history', [])
            if (state.status != 'running' or state.inflight != reservation_id
                    or reservation_id not in budget.usage()['in_flight']
                    or metadata.get('owner_read_pending_action') != pending
                    or not isinstance(marker, dict) or not isinstance(dispatch, dict)
                    or dispatch != {'schema_version': 1, 'reservation_id': reservation_id,
                                    'claim_digest': _claim_digest(self.receipt),
                                    'arguments_sha256': _decision_digest(arguments)}
                    or marker.get('reservation_id') != reservation_id
                    or marker.get('claim_digest') != _claim_digest(self.receipt)
                    or marker.get('arguments_sha256') != _decision_digest(arguments)
                    or marker.get('effect_status') != 'unverified'
                    or any(type(marker.get(key)) is not type(observation[key]) or marker[key] != observation[key]
                           for key in ('exit_code', 'timed_out', 'cancelled'))
                    or marker.get('redacted_output_sha256') != _decision_digest(
                        {'stdout': observation['stdout'], 'stderr': observation['stderr']})
                    or not isinstance(observations, dict) or not isinstance(history, list)
                    or evidence_ref == state.goal_source or evidence_ref in observations
                    or evidence_ref in state.evidence_sources
                    or any(item.get('reservation_id') == reservation_id for item in history if isinstance(item, dict))):
                raise CheckpointConflict('owner_atomic_bash_observation_unavailable')
            budget.settle(reservation_id, outcome='success')  # the process returned, not task success
            observations[evidence_ref] = {'actor': state.actor, 'tool_id': 'native.bash',
                'arguments': deepcopy(arguments), 'observation_sha256': observation_digest(observation),
                'host_bash_observation': deepcopy(observation)}
            history.append({'reservation_id': reservation_id, 'claim_digest': _claim_digest(self.receipt),
                            'arguments_sha256': _decision_digest(arguments),
                            'observation_sha256': observation_digest(observation),
                            'effect_status': 'unverified'})
            metadata['owner_host_bash_history'] = history
            state.evidence_sources.append(evidence_ref)
            state.inflight = ''
            del metadata['owner_read_pending_action']
            metadata.pop('owner_activity_intent', None)
            del metadata['owner_bash_dispatch_started']
            del metadata['owner_bash_return_unreconciled']
            result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version
        return result

    def commit_owner_reminder(self, *, context, decision, projection_fingerprint, now_ms,
                              reviewed_proposal=None, check_context=None, continue_on_rejection=False):
        """Atomically commit a receipt and close only a verified complete request.

        The caller must serialize this entire operation with owner cancellation.
        The database transaction fences the live claim, selected decision,
        reminder insertion, budget settlement and terminal checkpoint together.
        """
        from datetime import datetime, timezone
        from .owner_clock import OWNER_CLOCK_TOOL_ID, valid_clock_observation
        from .owner_reminder_create import (
            OWNER_REMINDER_CREATE_TOOL_ID, REMINDER_REJECTION, reminder_confirmation,
            valid_reminder_locked, validate_reminder_request,
        )
        from .prerequisite import ActionRejected, MissingPrerequisite, REJECTION_FEEDBACK
        from alphonse.agent_v2.owner_desktop_reminders import OwnerDesktopReminders
        from alphonse.agent_v2 import desktop_reminder_series as series

        if (self.scheduled_origin or self.telegram_origin or context.messages is not self.queue
                or context.claim_receipt is not self.receipt
                or context.is_cancelled() is not False or not isinstance(decision, dict)
                or decision.get('kind') != 'tool' or decision.get('tool_id') != OWNER_REMINDER_CREATE_TOOL_ID
                or not isinstance(decision.get('arguments'), dict)):
            raise CheckpointConflict('owner_reminder_unavailable')
        args = decision['arguments']
        # Canonical user timezone is stored alongside the queue; a separate
        # external settings store cannot be fenced by this transaction.
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, self.version)
            marker = raw['metadata'].get('owner_read_pending_decision')
            observations = raw['metadata'].get('owner_read_observations')
            if (state.status != 'running' or state.inflight or context.is_cancelled() is not False
                    or not _matches_decision(marker, self.receipt, decision, projection_fingerprint)
                    or not isinstance(observations, dict) or set(observations) != set(state.evidence_sources)):
                raise CheckpointConflict('owner_reminder_unavailable')
            receipts = []
            for item in observations.values():
                receipt = item.get('reminder_observation')
                if receipt is not None:
                    if not valid_reminder_locked(conn, self.task.user, item['arguments'], receipt, task=self.task):
                        raise CheckpointConflict('owner_reminder_unavailable')
                    receipts.append(receipt)
            clock_bindings = [item for item in observations.values() if item.get('tool_id') == OWNER_CLOCK_TOOL_ID]
            execution = context.tool_execution_context(self.task)
            if not clock_bindings:
                # Nothing has been mutated: let the loop request the missing
                # observation and retry under the same claim and cancellation fence.
                raise MissingPrerequisite('owner_clock')
            clock = clock_bindings[-1].get('clock_observation')
            if not valid_clock_observation(self.task.user, {}, clock, context=execution):
                raise CheckpointConflict('owner_reminder_clock_required')
            zone_row = conn.execute('SELECT timezone FROM v2_user_timezones WHERE user_id=?', (self.task.user,)).fetchone()
            setting = conn.execute("SELECT value FROM v2_user_settings WHERE key='timezone'").fetchone()
            zone = str((zone_row[0] if zone_row and zone_row[0] else None) or (setting[0] if setting else None) or 'UTC')
            if zone != clock['timezone']:
                raise CheckpointConflict('owner_reminder_clock_required')
            if self.task.metadata.get('owner_clarification') is not None:
                # Preserve the distinct actor-bound turns and recheck their
                # provenance in the same transaction as any future effect.
                # This is not yet authority to interpret a follow-up as a
                # reminder: the existing validator remains in force.
                from .owner_clarification import load_bound_owner_exchange
                load_bound_owner_exchange(conn, self.task)
            try:
                canonical = validate_reminder_request(self.task, args, zone, observed_at=clock['observed_at_utc'])
                if (not isinstance(reviewed_proposal, tuple) or len(reviewed_proposal) != 3
                        or reviewed_proposal[:2] != (clock, canonical) or type(reviewed_proposal[2]) is not bool
                        or not callable(check_context) or check_context(conn) is not True):
                    raise ValueError('owner_reminder_scope_unconfirmed')
            except ValueError as exc:
                if len(exc.args) != 1 or not isinstance(exc.args[0], str) or exc.args[0] not in REJECTION_FEEDBACK:
                    raise
                if continue_on_rejection is not True:
                    raise ActionRejected(exc.args[0]) from None
                reservation = 'reminder-' + secrets.token_hex(16)
                budget.reserve(reservation, kind='tool',
                    amounts={'actions': 1, 'model_calls': 0, 'input_tokens': 0, 'output_tokens': 0}, now_ms=now_ms)
                budget.settle(reservation, outcome='failure')
                ref = 'owner-reminder-rejected:' + reservation.removeprefix('reminder-')
                observations[ref] = {'actor': state.actor, 'tool_id': OWNER_REMINDER_CREATE_TOOL_ID,
                    'arguments': {}, 'observation_sha256': observation_digest(REMINDER_REJECTION),
                    'reminder_rejection': deepcopy(REMINDER_REJECTION)}
                state.evidence_sources.append(ref)
                del raw['metadata']['owner_read_pending_decision']
                raw['metadata'].pop('owner_steering_pending_projection', None)
                result = self.store._write(conn, row, raw, state, budget)
            else:
                now = datetime.now(timezone.utc)
                due = datetime.fromisoformat(canonical['due_at'])
                # Time spent interpreting the request counts against a relative
                # duration. Never save an already-expired reminder, but do not
                # reject a future one merely because less than a minute remains.
                if due <= now:
                    raise ActionRejected('owner_reminder_time_expired')
                reservation = 'reminder-' + secrets.token_hex(16)
                budget.reserve(reservation, kind='tool', amounts={'actions': 1, 'model_calls': 0,
                    'input_tokens': 0, 'output_tokens': 0}, now_ms=now_ms)
                OwnerDesktopReminders.ensure_table(conn)
                existing = conn.execute('SELECT 1 FROM owner_desktop_reminders WHERE owner_id=? AND request_id=? '
                                        'AND message=? AND due_at=?', (self.task.user, self.task.message_id,
                                        canonical['message'], canonical['due_at'])).fetchone()
                if existing is not None:
                    raise ActionRejected('owner_reminder_already_saved')
                effect = OwnerDesktopReminders.create_locked(conn, self.task.user, canonical['message'],
                    canonical['due_at'], self.task.message_id, now=now, multiple=True)
                if effect['state'] != 'pending' or context.is_cancelled() is not False:
                    raise CheckpointConflict('owner_reminder_unavailable')
                observation = {'id': effect['id'], 'message': canonical['message'],
                               'due_at': effect['due_at'], 'state': effect['state']}
                if 'local_time' in canonical:
                    series_id = series.attach(conn, self.task.user, effect['id'], canonical['message'],
                                              effect['due_at'], zone, canonical.get('weekdays', []),
                                              canonical['local_time'], month_day=canonical.get('month_day'))
                    cadence = 'month_day' if 'month_day' in canonical else 'weekdays'
                    observation.update(series_id=series_id, timezone=zone, local_time=canonical['local_time'])
                    observation[cadence] = canonical[cadence]
                ref = 'owner-reminder:' + effect['id']
                observations[ref] = {'actor': state.actor, 'tool_id': OWNER_REMINDER_CREATE_TOOL_ID,
                    'arguments': deepcopy(args), 'observation_sha256': observation_digest(observation),
                    'reminder_observation': deepcopy(observation)}
                state.evidence_sources.append(ref)
                budget.settle(reservation, outcome='success')
                del raw['metadata']['owner_read_pending_decision']
                if reviewed_proposal[2]:
                    receipts.append(observation)
                    raw['metadata'].pop(MODEL_VIEW_KEY, None)
                    state.status = 'completed'
                    state.response = reminder_confirmation(receipts, zone, _recorded_reply_language(raw['metadata']))
                    raw['metadata']['owner_read_selected_draft'] = {
                        'schema_version': 1, 'kind': 'answer', 'decision_sha256': marker['decision_sha256'],
                        'answer_sha256': hashlib.sha256(state.response.encode('utf-8')).hexdigest(),
                        'projection_sha256': marker['projection_sha256'], 'model_reservation_id': marker['reservation_id'],
                        'claim_digest': marker['claim_digest'], 'evidence_refs': list(state.evidence_sources),
                        'evidence_bindings_sha256': _decision_digest(observations),
                    }
                    raw['metadata']['owner_read_ready_handoff'] = {
                        'schema_version': 1, 'claim_digest': _claim_digest(self.receipt),
                        'selected_sha256': _decision_digest(raw['metadata']['owner_read_selected_draft']),
                    }
                result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version
        return state

    def close_superseded_cancellation(self, *, context, decision, projection_fingerprint,
                                      hold, reviewed_updates, target):
        """Finish only this vetoed proposal. Its replacement keeps its own pending claim."""
        from .owner_schedule_cancel import chat_cancel_snapshot_locked, overlapping_hold_locked, subsequent_updates_locked
        from .prerequisite import ActionRejected, proposal_key

        def unavailable():
            raise ActionRejected('owner_cancel_new_input')

        def consume(conn):
            changed = conn.execute("""DELETE FROM v2_inbound_messages WHERE message_id=? AND user_id=?
                AND status='processing' AND lease_owner=? AND claim_generation=?""",
                (self.receipt.message_id, self.receipt.user_id, self.receipt.lease_owner, self.receipt.claim_generation))
            if changed.rowcount != 1:
                unavailable()

        args = decision['arguments']
        if (not self.telegram_origin or not hold or not reviewed_updates
                or context.messages is not self.queue or context.claim_receipt is not self.receipt
                or decision.get('kind') != 'tool' or decision.get('tool_id') != 'native.scheduled_task'
                or set(args) != {'operation', 'scheduled_task_id', 'request_quote'}
                or args['operation'] != 'cancel' or args['request_quote'] != self.task.goal):
            unavailable()
        with self._transaction(_finalize=consume) as conn:
            row, raw, state, budget = self._load(conn, self.version)
            md = raw['metadata']
            marker = md.get('owner_read_pending_decision')
            successor = reviewed_updates[0][0]
            # A further correction may already have arrived. Never consume
            # its turn, redirect this one, or rely on a removed/changed veto.
            if (context.is_cancelled() is not False or state.status != 'running' or state.inflight
                    or state.evidence_sources or state.action_rejections or md.get('owner_read_observations') != {}
                    or self._has_steering_locked(conn) or not _matches_decision(
                        marker, self.receipt, decision, projection_fingerprint)
                    or overlapping_hold_locked(conn, self.task) != hold
                    or subsequent_updates_locked(conn, self.task)[:len(reviewed_updates)] != reviewed_updates
                    or not conn.execute("""SELECT 1 FROM v2_inbound_messages
                        WHERE message_id=? AND user_id=? AND status='pending'""", (successor, self.task.user)).fetchone()
                    or conn.execute('SELECT 1 FROM v2_owner_telegram_replies WHERE message_id=?',
                                    (self.task.message_id,)).fetchone()
                    or not target or chat_cancel_snapshot_locked(conn, self.task, args['scheduled_task_id'],
                        context.messages._owner_schedule_clock()) != target):
                unavailable()
            state.action_rejections[proposal_key(decision)] = {
                'tool': decision['tool_id'], 'reason': 'owner_cancel_new_input'}
            state.status, state.blocker = 'cancelled', 'owner_cancel_new_input'
            md['owner_superseded_cancellation'] = {
                'schema_version': 1, 'hold_message_id': hold, 'replacement_message_id': successor,
                'schedule_id': args['scheduled_task_id'], 'decision': md.pop('owner_read_pending_decision')}
            result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version
        return result.state

    def _select_schedule_reply(self, raw, state, marker, observations, *, late_receipt=None):
        """Bind a complete reviewed reply to its exact effects and original proposal."""
        raw['metadata']['owner_read_selected_draft'] = {
            'schema_version': 1, 'kind': 'answer', 'decision_sha256': marker['decision_sha256'],
            'answer_sha256': hashlib.sha256(state.response.encode('utf-8')).hexdigest(),
            'projection_sha256': marker['projection_sha256'], 'model_reservation_id': marker['reservation_id'],
            'claim_digest': marker['claim_digest'], 'evidence_refs': list(state.evidence_sources),
            'evidence_bindings_sha256': _decision_digest(observations),
        }
        if late_receipt:
            raw['metadata']['owner_read_selected_draft']['late_cancellation'] = late_receipt
        raw['metadata']['owner_read_ready_handoff'] = {
            'schema_version': 1, 'claim_digest': _claim_digest(self.receipt),
            'selected_sha256': _decision_digest(raw['metadata']['owner_read_selected_draft']),
        }

    def amend_owner_schedule(self, *, context, decision, projection_fingerprint, now_ms, observed,
                             reviewed_commitments=None, reviewed_updates=(), reviewed_confirmation=None):
        """Change a single observed owner schedule and checkpoint the result atomically."""
        from .owner_schedule_create import (SCHEDULED_TASK_TOOL_ID, active_commitments_locked,
                                            record_completion_locked, valid_schedule_locked)
        from .owner_schedule_cancel import cancel_schedule_locked, valid_cancel_locked
        from .owner_schedules import OWNER_SCHEDULES_TOOL_ID
        if (self.scheduled_origin or context.messages is not self.queue or context.claim_receipt is not self.receipt
                or context.is_cancelled() is not False or not isinstance(decision, dict)
                or decision.get('kind') != 'tool' or decision.get('tool_id') != SCHEDULED_TASK_TOOL_ID
                or not isinstance(decision.get('arguments'), dict)
                or not isinstance(observed, tuple) or len(observed) != 2):
            raise CheckpointConflict('owner_schedule_cancel_unavailable')
        args = decision['arguments']
        from .owner_commitments import REVIEW, recover_locked
        recovery = args.get('operation') == 'recover'
        if recovery and self.telegram_origin:
            raise CheckpointConflict('recovery_forbidden')
        evidence_ref, snapshot = observed
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, self.version)
            marker = raw['metadata'].get('owner_read_pending_decision')
            observations = raw['metadata'].get('owner_read_observations')
            binding = observations.get(evidence_ref) if isinstance(observations, dict) else None
            chat_cancel = self.telegram_origin and args.get('operation') == 'cancel'
            if not (chat_cancel and evidence_ref is None) and (
                    not isinstance(binding, dict) or binding.get('actor') != state.actor
                    or binding.get('tool_id') != OWNER_SCHEDULES_TOOL_ID
                    or binding.get('arguments') != (REVIEW if recovery else {})
                    or binding.get('observation_sha256') != observation_digest(snapshot)):
                raise CheckpointConflict('owner_schedule_cancel_unavailable')
            if (state.status != 'running' or state.inflight or context.is_cancelled() is not False
                    or not _matches_decision(marker, self.receipt, decision, projection_fingerprint)
                    or not isinstance(observations, dict) or set(observations) != set(state.evidence_sources)):
                raise CheckpointConflict('owner_schedule_cancel_unavailable')
            completion = args.get('operation') == 'record_completion'
            refusal = None
            if chat_cancel:
                from .owner_schedule_cancel import (
                    cancel_race_reason, chat_cancel_snapshot_locked, sole_active_target, subsequent_updates_locked,
                )
                from .owner_telegram_reminders import change_review_current_locked
                from .prerequisite import ActionRejected
                now = self.queue._owner_schedule_clock()
                target_id = args.get('scheduled_task_id')
                current = chat_cancel_snapshot_locked(conn, self.task, target_id, now, include_dispatch=True)
                if reviewed_commitments is not None:
                    refusal = cancel_race_reason(self.task, args, snapshot, current)
                if not refusal and subsequent_updates_locked(conn, self.task) != reviewed_updates:
                    raise ActionRejected('owner_cancel_new_input')
                if not refusal and ((evidence_ref is None and (not current or current != snapshot))
                                    or not change_review_current_locked(conn, state.actor, target_id,
                                                                        reviewed_commitments, now)):
                    raise ActionRejected('owner_schedule_reconcile')
            if completion and (self.telegram_origin or active_commitments_locked(conn, state.actor) != reviewed_commitments):
                raise CheckpointConflict('owner_completion_unavailable')
            reservation = ('completion-' if completion else 'schedule-cancel-') + secrets.token_hex(16)
            budget.reserve(reservation, kind='tool', amounts={'actions': 1, 'model_calls': 0,
                'input_tokens': 0, 'output_tokens': 0}, now_ms=now_ms)
            if refusal:
                # The reviewed check crossed dispatch. Retire the now-stale list
                # and keep this as a failed proposal, never a committed effect.
                ref = effect = None
            elif recovery:
                effect = recover_locked(conn, self.task, args, snapshot, self.queue._owner_schedule_clock())
                verify = valid_schedule_locked
                ref = 'owner-recovery:' + effect['id'] if effect else None
                if effect is None:
                    refusal = 'owner_recovery_changed'
            elif completion:
                effect = record_completion_locked(conn, self.task, args, snapshot, self.queue._owner_schedule_clock())
                verify = valid_schedule_locked
                ref = 'owner-completion:' + effect['id'] + ':' + effect['completed_on']
            else:
                effect = cancel_schedule_locked(conn, self.task, args, snapshot)
                verify = valid_cancel_locked
                ref = 'owner-schedule-cancel:' + effect['id']
            if context.is_cancelled() is not False or (
                    not refusal and not verify(conn, state.actor, args, effect, task=self.task)):
                raise CheckpointConflict('owner_schedule_change_unavailable')
            _archive_schedule_reads(raw['metadata'], state, observations)
            raw['metadata'].pop(MODEL_VIEW_KEY, None)
            if refusal:
                from .prerequisite import proposal_key
                state.action_rejections[proposal_key(decision)] = {
                    'tool': SCHEDULED_TASK_TOOL_ID, 'reason': refusal}
            else:
                observations[ref] = {'actor': state.actor, 'tool_id': SCHEDULED_TASK_TOOL_ID,
                    'arguments': deepcopy(args), 'observation_sha256': observation_digest(effect),
                    'schedule_observation': deepcopy(effect)}
                state.evidence_sources.append(ref)
            budget.settle(reservation, outcome='failure' if refusal else 'success')
            del raw['metadata']['owner_read_pending_decision']
            if (refusal == 'owner_cancel_provider_accepted' and reviewed_confirmation and not reviewed_updates
                    and evidence_ref is None and len(reviewed_commitments) == 1
                    and sole_active_target(reviewed_commitments, target_id) and not state.evidence_sources
                    and len(state.action_rejections) == 1 and 'owner_media' not in self.task.metadata):
                from .owner_failure_recovery import _opening_reply_language
                from .owner_schedule_cancel import (
                    cancellation_confirmation, late_cancellation_notice, late_cancellation_receipt_locked,
                )
                language = _opening_reply_language(raw, budget)
                late = late_cancellation_receipt_locked(conn, self.task, target_id, now)
                if late and reviewed_confirmation == cancellation_confirmation(language):
                    # Keep the refusal and failed tool accounting. The answer
                    # reports the alert's acceptance, never a cancellation.
                    state.status, state.response = 'completed', late_cancellation_notice(language)
                    self._select_schedule_reply(raw, state, marker, observations, late_receipt=late)
            if (chat_cancel and not refusal and reviewed_confirmation and not reviewed_updates
                    and evidence_ref is None and sole_active_target(reviewed_commitments, target_id)
                    and not state.action_rejections and state.evidence_sources == [ref]
                    and 'owner_media' not in self.task.metadata and effect['execution_may_have_started'] is False):
                from .owner_failure_recovery import _opening_reply_language
                from .owner_schedule_cancel import cancellation_confirmation
                if reviewed_confirmation == cancellation_confirmation(_opening_reply_language(raw, budget)):
                    state.status, state.response = 'completed', reviewed_confirmation
                    self._select_schedule_reply(raw, state, marker, observations)
            result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version
        return state, ref, effect

    def manage_owner_reminder(self, *, context, decision, projection_fingerprint, now_ms,
                              reviewed_commitments, reviewed_grant, reviewed_target):
        """Commit the reviewed change, origin, receipt and budget under the same owner claim."""
        from .owner_schedule_create import SCHEDULED_TASK_TOOL_ID, valid_schedule_locked
        from .owner_reminder_management import manage_locked

        if (not self.telegram_origin or self.scheduled_origin or context.messages is not self.queue
                or context.claim_receipt is not self.receipt or context.is_cancelled() is not False
                or not isinstance(decision, dict) or decision.get('kind') != 'tool'
                or decision.get('tool_id') != SCHEDULED_TASK_TOOL_ID or not isinstance(decision.get('arguments'), dict)):
            raise CheckpointConflict('owner_schedule_change_unavailable')
        args = decision['arguments']
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, self.version)
            marker = raw['metadata'].get('owner_read_pending_decision')
            observations = raw['metadata'].get('owner_read_observations')
            if (state.status != 'running' or state.inflight or context.is_cancelled() is not False
                    or not _matches_decision(marker, self.receipt, decision, projection_fingerprint)
                    or not isinstance(observations, dict) or set(observations) != set(state.evidence_sources)):
                raise CheckpointConflict('owner_schedule_change_unavailable')
            reservation = 'schedule-change-' + secrets.token_hex(16)
            budget.reserve(reservation, kind='tool', amounts={'actions': 1, 'model_calls': 0,
                'input_tokens': 0, 'output_tokens': 0}, now_ms=now_ms)
            effect = manage_locked(conn, self.task, args, self.queue._owner_schedule_clock(),
                store=context.owner_schedule_store, reviewed_commitments=reviewed_commitments,
                reviewed_grant=reviewed_grant, reviewed_target=reviewed_target)
            if (context.is_cancelled() is not False
                    or not valid_schedule_locked(conn, state.actor, args, effect, task=self.task)):
                raise CheckpointConflict('owner_schedule_change_unavailable')
            _archive_schedule_reads(raw['metadata'], state, observations)
            raw['metadata'].pop(MODEL_VIEW_KEY, None)
            ref = 'owner-schedule-change:' + effect['id']
            observations[ref] = {'actor': state.actor, 'tool_id': SCHEDULED_TASK_TOOL_ID,
                'arguments': deepcopy(args), 'observation_sha256': observation_digest(effect),
                'schedule_observation': deepcopy(effect)}
            state.evidence_sources.append(ref)
            budget.settle(reservation, outcome='success')
            del raw['metadata']['owner_read_pending_decision']
            result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version
        return state, ref, effect

    def commit_owner_schedule(self, *, context, decision, projection_fingerprint, now_ms,
                              reviewed_clarification=None, confirmation_language=None, reviewed_commitments=None,
                              reviewed_grant=None, reviewed_confirmation=None):
        """Commit one owner-origin schedule, provenance and verifiable receipt together."""
        from .owner_schedule_create import active_commitments_locked
        from datetime import datetime, timezone
        from zoneinfo import ZoneInfo
        from .owner_clock import OWNER_CLOCK_TOOL_ID, execute_owner_clock, valid_clock_observation
        from .prerequisite import ActionRejected, MissingPrerequisite
        from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER
        from .owner_schedule_create import (SCHEDULED_TASK_TOOL_ID, format_linked_schedule_confirmation,
            owner_schedule_timezone_locked, schedule_clock_is_fresh,
            telegram_reminder_arguments, validate_schedule_request, valid_schedule_locked)
        from .owner_schedule_clarification import schedule_clarification
        from .owner_schedule_origin import create_schedule_origin_locked

        if (context.messages is not self.queue or context.claim_receipt is not self.receipt
                or context.is_cancelled() is not False or not isinstance(decision, dict)
                or decision.get('kind') != 'tool' or decision.get('tool_id') != SCHEDULED_TASK_TOOL_ID
                or not isinstance(decision.get('arguments'), dict)):
            raise CheckpointConflict('owner_schedule_unavailable')
        args = decision['arguments']
        with self._transaction() as conn:
            row, raw, state, budget = self._load(conn, self.version)
            marker = raw['metadata'].get('owner_read_pending_decision')
            observations = raw['metadata'].get('owner_read_observations')
            if (state.status != 'running' or state.inflight or context.is_cancelled() is not False
                    or not _matches_decision(marker, self.receipt, decision, projection_fingerprint)
                    or not isinstance(observations, dict) or set(observations) != set(state.evidence_sources)):
                raise CheckpointConflict('owner_schedule_unavailable')
            exchange = None
            if self.task.metadata.get('owner_clarification') is not None:
                candidate = schedule_clarification(conn, self.task, args)
                if candidate != reviewed_clarification or reply_language_tag(confirmation_language) is None:
                    raise ActionRejected('owner_schedule_clarification_unverified')
                exchange = candidate.exchange
            work = self.task.goal if exchange is None else exchange.prior_user_message
            clock = next((observations[ref].get('clock_observation') for ref in reversed(state.evidence_sources)
                          if observations[ref].get('tool_id') == OWNER_CLOCK_TOOL_ID), None)
            execution = context.tool_execution_context(self.task)
            zone = owner_schedule_timezone_locked(conn, self.task.user)
            clock_verified = valid_clock_observation(self.task.user, {}, clock, context=execution)
            now = datetime.now(timezone.utc)
            if (not clock_verified or zone != clock['timezone']
                    or not schedule_clock_is_fresh(clock['observed_at_utc'], now=now)):
                # The host owns this read-only prerequisite. It is recorded
                # as evidence, budgeted, and committed with the effect; no
                # model-chosen action or owner permission is fabricated.
                clock_reservation = 'prerequisite-clock-' + secrets.token_hex(16)
                budget.reserve(clock_reservation, kind='tool', amounts={'actions': 1, 'model_calls': 0,
                    'input_tokens': 0, 'output_tokens': 0}, now_ms=now_ms)
                clock = execute_owner_clock({}, context=execution)
                clock_verified = valid_clock_observation(self.task.user, {}, clock, context=execution)
                now = datetime.now(timezone.utc)
                if (not clock_verified or zone != clock['timezone']
                        or not schedule_clock_is_fresh(clock['observed_at_utc'], now=now)
                        or context.is_cancelled() is not False):
                    raise CheckpointConflict('owner_schedule_clock_required')
                clock_ref = 'owner-clock:' + secrets.token_hex(16)
                observations[clock_ref] = {'actor': state.actor, 'tool_id': OWNER_CLOCK_TOOL_ID,
                    'arguments': {}, 'observation_sha256': observation_digest(clock), 'clock_observation': deepcopy(clock)}
                state.evidence_sources.append(clock_ref)
                budget.settle(clock_reservation, outcome='success')
            try:
                due = validate_schedule_request(self.task, args, zone, observed_at=clock['observed_at_utc'], now=now)
            except ValueError as exc:
                if str(exc) == 'owner_schedule_time_invalid':
                    raise MissingPrerequisite('owner_schedule_time') from None
                if str(exc) == 'owner_schedule_request_invalid':
                    raise ActionRejected('owner_schedule_request_invalid') from None
                raise
            reminder = telegram_reminder_arguments(args, optional_draft=True)
            if reminder is not None and not self.telegram_origin:
                raise CheckpointConflict('telegram_reminder_unavailable')
            channel = {}
            if 'reminder_grant' in args:
                from .owner_reminder_grants import conflicting_check, current_grant
                grant = current_grant(conn, self.task, now)
                if (not grant or grant != reviewed_grant or grant['version'] != args['reminder_grant']
                        or (grant['expires_at'] and datetime.fromisoformat(due) >= datetime.fromisoformat(grant['expires_at']))
                        or conflicting_check(conn, self.task, due)):
                    raise ActionRejected('owner_schedule_request_invalid')
                channel['reminder_grant'] = grant['version']
            daily = args.get('recurrence') == 'daily'
            if daily and (exchange is not None or self.telegram_origin):
                raise ActionRejected('owner_schedule_request_invalid')
            if exchange is None:
                existing = active_commitments_locked(conn, state.actor)
                if existing != reviewed_commitments or any(
                        item['prompt'] == work and (item['next_run_at'] == due or
                            daily and json.loads(item['schedule_json']).get('rrule') == 'FREQ=DAILY')
                        for item in existing):
                    raise ActionRejected('owner_schedule_reconcile')
            reservation = 'schedule-' + secrets.token_hex(16)
            budget.reserve(reservation, kind='tool', amounts={'actions': 1, 'model_calls': 0,
                'input_tokens': 0, 'output_tokens': 0}, now_ms=now_ms)
            effect = context.owner_schedule_store.create_task(owner_user_id=self.task.user,
                name=work[:100], prompt=work, schedule_kind='rrule' if daily else 'once',
                run_at=None if daily else due, rrule='FREQ=DAILY' if daily else None,
                dtstart=due if daily else None,
                timezone_name=zone, idempotency_key='owner-schedule:' + self.task.message_id,
                job_kind=OWNER_TELEGRAM_REMINDER if reminder else 'prompt', origin_channel=channel,
                payload={'message': reminder['message']} if reminder else None,
                delivery_mode='direct' if reminder else 'pdca', now=now, connection=conn)
            create_schedule_origin_locked(conn, self.task, effect, exchange=exchange)
            observation = {'id': effect.scheduled_task_id, 'run_at': due, 'prompt': work}
            if daily:
                observation.update(recurrence='daily', timezone=zone)
            if reminder:
                observation['reminder'] = reminder['message']
            elif exchange is not None:
                observation['clarification_language'] = confirmation_language
            if context.is_cancelled() is not False or not valid_schedule_locked(conn, state.actor, args, observation, task=self.task):
                raise CheckpointConflict('owner_schedule_unavailable')
            _archive_schedule_reads(raw['metadata'], state, observations)
            ref = 'owner-schedule:' + effect.scheduled_task_id
            observations[ref] = {'actor': state.actor, 'tool_id': SCHEDULED_TASK_TOOL_ID,
                'arguments': deepcopy(args), 'observation_sha256': observation_digest(observation),
                'schedule_observation': deepcopy(observation)}
            state.evidence_sources.append(ref)
            raw['metadata'].pop(MODEL_VIEW_KEY, None)
            budget.settle(reservation, outcome='success')
            del raw['metadata']['owner_read_pending_decision']
            # Release the reviewed draft only for the exact verified receipt. A changed
            # local time or any other work still requires Planner after the save.
            confirmed = False
            if self.telegram_origin and reminder and reviewed_confirmation and 'owner_media' not in self.task.metadata:
                from .owner_schedule_create import reminder_confirmation
                confirmed = reviewed_confirmation == reminder_confirmation(args, observation['run_at'], zone)
            if (self.telegram_origin and reminder is None) or exchange is not None or confirmed:
                state.status = 'completed'
                if confirmed:
                    state.response = reviewed_confirmation
                elif exchange is not None:
                    state.response = format_linked_schedule_confirmation(work, due, zone, confirmation_language)
                else:
                    state.response = f"Task scheduled for {datetime.fromisoformat(due).astimezone(ZoneInfo(zone)).isoformat()} ({zone})."
                self._select_schedule_reply(raw, state, marker, observations)
            result = self.store._write(conn, row, raw, state, budget)
        self.version = result.version
        return state
