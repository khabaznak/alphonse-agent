"""Simple-loop candidate with narrowly scoped injected host controls.

Ordinary read paths and the owner reminder have separate production host
guards. A disposable evaluation host can explicitly supply a Bash callback;
it must enforce isolation and is not a household effect boundary.
An in-flight operation on restart blocks rather than replaying it.
"""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import logging
import sqlite3
from dataclasses import asdict, dataclass, field
from typing import Any, Callable
from uuid import uuid4

from alphonse.agent_v2.core.inference.model_context import ModelContext
from alphonse.agent_v2.core.inference.models import ModelContextRejected, ModelResponseParseError
from alphonse.agent_v2.core.intelligence.context_projection import ContextBudgetExceeded
from .evidence_projection import EvidenceAccessError, EvidenceSource, project_evidence
from .task_budget import BudgetExhausted, SQLiteTaskBudgetStore, SyntheticEvaluationBudgetStore
from .prerequisite import (
    ANSWER_NOT_VERIFIED, ANSWER_REFUSALS, DECISION_FORMAT_INVALID, DUPLICATE_PROPOSAL_WITHHELD, EVIDENCE_RECHECK_REFUSALS,
    PARSE_REPAIR_EFFECT_WITHHELD,
    MCP_OPERATION_NOT_AUTHORIZED, MCP_OPERATION_REVIEW_UNAVAILABLE, MCP_QUERY_REQUIRES_LIVE_CONTEXT,
    READ_DISPATCH_REFUSALS, RECOVERY_REFUSALS,
    ActionRejected, FEEDBACK, MissingPrerequisite, PENDING_RESULT_OUTSTANDING, QUESTION_AUTHORITY_CHANGED, QUESTION_PROPOSAL,
    QUESTION_REFUSALS, QUESTION_REJECTED, READ_ALREADY_PENDING, READ_NOT_DISPATCHED, READ_RETRY_UNCHANGED,
    REJECTION_FEEDBACK, STUDY_READ_REFUSALS, proposal_key, recovery_key,
)
from .owner_disposable_handoff import OWNER_DISPOSABLE_HANDOFF_TOOL_ID
from .owner_reasoning_review import DecisionSuperseded, ReasoningReviewUnavailable, ReviewContextExceeded
from .study import (REVISE_CHECKS_TOOL_ID, STUDY_HANDOFF, STUDY_INSTRUCTIONS,
                    STUDY_ONLY_INSTRUCTIONS, StudyInputs, StudyTarget, proposed_study_update,
                    valid_study_checkpoint, valid_working_checks)
from alphonse.agent_v2.core.tools.invocation import ToolInvocationService


logger = logging.getLogger(__name__)


_CHOOSER_FAILURES = {
    'candidate_router_input_exceeds_reservation': 'input_exceeds_reservation',
    'candidate_router_output_exceeds_reservation': 'output_exceeds_reservation',
    'candidate_router_source_progress_unavailable': 'source_progress_unavailable',
    'candidate_router_result_invalid': 'result_invalid',
    'candidate_router_cancelled': 'cancelled',
    'candidate_router_unavailable': 'provider_unavailable',
    **{'candidate_router_provider_' + category: 'provider_' + category for category in (
        'model_not_configured', 'cli_missing', 'subscription_auth_unverified',
        'authentication_required', 'cli_upgrade_required', 'provider_timeout',
        'provider_usage_quota', 'empty_response', 'invalid_response', 'cancelled')},
}


def _chooser_failure_category(exc: Exception) -> str:
    if type(exc) is ValueError and len(exc.args) == 1 and type(exc.args[0]) is str:
        return _CHOOSER_FAILURES.get(exc.args[0], 'chooser_error')
    return 'chooser_error'


@dataclass
class CandidateState:
    task_id: str
    actor: str
    goal_source: str
    evidence_sources: list[str] = field(default_factory=list)
    status: str = 'running'
    response: str = ''
    blocker: str = ''
    inflight: str = ''
    unsupported_retries: int = 0
    recovery_pending: bool = False
    invalid_decision_retries: int = 0
    decision_format_pending: bool = False
    answer_review_state: str = 'not_started'
    prerequisite_feedback: str = ''
    prerequisite_retries: int = 0
    retry_feedback_pending: bool = False
    parse_repair_pending: bool = False
    # Preserve progress metadata in checkpoints written by development builds.
    progress_reviewed_count: int = 0
    progress_assessment: str = 'unknown'
    reused_web_fetch_ref: str = ''
    action_rejections: dict[str, dict[str, str]] = field(default_factory=dict)
    working_checks: list[str] = field(default_factory=list)
    study_assessment: dict[str, Any] = field(default_factory=dict)

    def has_withheld_question(self) -> bool:
        return any(item['reason'] == QUESTION_REJECTED for item in self.action_rejections.values())

    def note_recovery_refusal(self, reason: str, subject: str, scope: str) -> bool:
        key = recovery_key(reason, subject, scope)
        if key in self.action_rejections:
            return False
        self.action_rejections[key] = {'tool': subject, 'reason': reason, 'scope_key': scope}
        return True

    def request_format_repair(self, scope: str, *, parse: bool = False) -> bool:
        if not self.note_recovery_refusal(DECISION_FORMAT_INVALID, 'model decision', scope):
            return False
        self.invalid_decision_retries = 1  # Legacy snapshot field. Admission uses the scoped refusal.
        self.decision_format_pending = True
        self.parse_repair_pending = self.parse_repair_pending or parse
        return True

    def request_parse_repair(self, budget, scope: str) -> bool:
        if budget.usage()['unknown_usage'] or not budget.within_work_limits():
            return False
        return self.request_format_repair(scope, parse=True)

    def snapshot(self) -> dict[str, Any]:
        data = asdict(self)
        if self.study_assessment:
            return {'schema_version': 11, **data}
        data.pop('study_assessment')
        if not self.action_rejections and not self.working_checks:
            # Existing continuation receipts bind the exact v9 snapshot.
            data.pop('action_rejections')
            data.pop('working_checks')
            return {'schema_version': 9, **data}
        return {'schema_version': 10, **data}

    @classmethod
    def restore(cls, snapshot: dict[str, Any]) -> 'CandidateState':
        if not isinstance(snapshot, dict):
            raise ValueError('candidate_checkpoint_invalid')
        version = snapshot.get('schema_version')
        base = {'schema_version', 'task_id', 'actor', 'goal_source', 'evidence_sources', 'status', 'response', 'blocker', 'inflight'}
        if type(version) is not int or version not in range(1, 12):
            raise ValueError('candidate_checkpoint_version_unsupported')
        expected = base if version == 1 else base | {'unsupported_retries', 'recovery_pending'}
        if version >= 3:
            expected |= {'invalid_decision_retries', 'decision_format_pending'}
        if version >= 4:
            expected |= {'answer_review_state'}
        if version >= 5:
            expected |= {'prerequisite_feedback', 'prerequisite_retries'}
        if version >= 6:
            expected |= {'retry_feedback_pending'}
        if version >= 7:
            expected |= {'parse_repair_pending'}
        if version >= 8:
            expected |= {'progress_reviewed_count', 'progress_assessment'}
        if version >= 9:
            expected |= {'reused_web_fetch_ref'}
        if version >= 10:
            expected |= {'action_rejections', 'working_checks'}
        if version >= 11:
            expected.add('study_assessment')
        if set(snapshot) != expected:
            raise ValueError('candidate_checkpoint_invalid')
        state = cls(**{key: deepcopy(value) for key, value in snapshot.items() if key != 'schema_version'})
        if (not all(isinstance(x, str) and x.strip() for x in (state.task_id, state.actor, state.goal_source))
                or state.status not in {'running', 'completed', 'waiting_user', 'blocked', 'cancelled'}
                or not isinstance(state.evidence_sources, list)
                or any(not isinstance(x, str) or not x.strip() for x in state.evidence_sources)
                or len(set(state.evidence_sources)) != len(state.evidence_sources)
                or type(state.progress_reviewed_count) is not int
                or not 0 <= state.progress_reviewed_count <= len(state.evidence_sources)
                or state.progress_assessment not in ('progress', 'no_progress', 'unknown')
                or any(not isinstance(x, str) for x in (state.response, state.blocker, state.inflight))
                or type(state.unsupported_retries) is not int or not 0 <= state.unsupported_retries <= 2
                or type(state.recovery_pending) is not bool
                or (state.recovery_pending and state.unsupported_retries == 0)
                or type(state.invalid_decision_retries) is not int or not 0 <= state.invalid_decision_retries <= 1
                or type(state.decision_format_pending) is not bool
                or (state.decision_format_pending and state.invalid_decision_retries == 0)
                or type(state.parse_repair_pending) is not bool
                or (state.parse_repair_pending and not state.decision_format_pending)
                or not isinstance(state.answer_review_state, str)
                or state.answer_review_state not in {'not_started', 'pending', 'used'}):
            raise ValueError('candidate_checkpoint_invalid')
        if (state.prerequisite_feedback not in {'', *FEEDBACK}
                or type(state.prerequisite_retries) is not int or not 0 <= state.prerequisite_retries <= 2
                or (state.prerequisite_feedback and not state.prerequisite_retries)
                or type(state.retry_feedback_pending) is not bool
                or not isinstance(state.reused_web_fetch_ref, str)
                or (state.reused_web_fetch_ref and state.reused_web_fetch_ref not in state.evidence_sources)):
            raise ValueError('candidate_checkpoint_invalid')
        from .owner_tool_outcome import valid_calendar_outcome_scope
        if (not valid_study_checkpoint(state.study_assessment, state.evidence_sources)
                or not valid_working_checks(state.working_checks) or not isinstance(state.action_rejections, dict)
                or any(not isinstance(key, str) or len(key) != 64
                       or any(letter not in '0123456789abcdef' for letter in key)
                       or not isinstance(item, dict)
                       or set(item) - {'source_scope_sha256'} != ({'tool', 'reason', 'scope_key'}
                                        if 'scope_key' in item else {'tool', 'reason'})
                       or not isinstance(item.get('reason'), str)
                       or ('source_scope_sha256' in item and (
                           item['reason'] != READ_NOT_DISPATCHED
                           or not valid_calendar_outcome_scope(item.get('tool'), item['source_scope_sha256'])))
                       or (item['reason'] not in READ_DISPATCH_REFUSALS and
                           ('scope_key' in item) != (item['reason'] in STUDY_READ_REFUSALS | RECOVERY_REFUSALS
                                                    | EVIDENCE_RECHECK_REFUSALS | {READ_RETRY_UNCHANGED}))
                       or ('scope_key' in item and (not isinstance(item['scope_key'], str)
                           or len(item['scope_key']) != 64
                           or any(letter not in '0123456789abcdef' for letter in item['scope_key'])))
                       or not isinstance(item['tool'], str) or not item['tool']
                       or not isinstance(item['reason'], str) or item['reason'] not in REJECTION_FEEDBACK
                       for key, item in state.action_rejections.items())):
            raise ValueError('candidate_checkpoint_invalid')
        return state


@dataclass(frozen=True)
class FixedReply:
    """A host-rendered receipt. Never accepted from a provider decision."""
    text: str


@dataclass(frozen=True)
class CandidateHost:
    """Injected test host. All access and grounding callbacks fail closed.

    checkpoint and record_evidence must durably persist before returning; the
    host must serialize exclusive task ownership. Their atomicity with budget
    persistence is not implemented. The prototype does not expose a real user
    question or message sink, and does not own any actor authorization policy.
    `choose(text, max_output_tokens)` must honor its cap and include every input
    byte in the reserved bound. This prototype cannot enforce provider limits.
    """
    task: Any
    context: Any
    budgets: SQLiteTaskBudgetStore
    checkpoint: Callable[[dict[str, Any]], None]
    choose: Callable[[str, int], dict[str, Any]]
    authorize_source: Callable[[str, str], bool]
    load_source: Callable[[str, str], str]
    authorize_read: Callable[[str, str, dict[str, Any]], bool]
    record_evidence: Callable[[str, dict[str, Any]], str]
    verify_response: Callable[[str, str, tuple[str, ...]], bool]
    now_ms: Callable[[], int]
    input_reservation: int = 512
    output_reservation: int = 128
    projection_budget: int | None = 4096
    model_context: ModelContext | None = None
    deadline_checker: Callable[[], bool] | None = None
    # Only the dedicated synthetic comparison store may opt in. Provider usage
    # remains unknown and full reservations are charged; never enable for users.
    synthetic_allow_unreported_usage: bool = False
    remaining_advertised_evidence: Callable[[str, tuple[str, ...]], bool] | None = None
    # Give the owner host one budgeted chance to reconsider a rejected answer.
    # This never changes the verification, authority, cancellation or effect gates.
    retry_unverified_answer: bool = False
    # Evaluation-only self-review, not independent verification or authority.
    synthetic_preanswer_review: bool = False
    # A real read may have an operation-specific completion contract instead
    # of the synthetic candidate_complete marker. This only validates the
    # observation shape; it is not authority or a publication fence.
    validate_observation: Callable[[str, str, dict[str, Any], dict[str, Any]], bool] | None = None
    # Optional action-bound recording for real read hosts. It must persist the
    # actor, tool, exact arguments and result before returning the evidence ref.
    # A ref alone does not authorize reuse or prove the observation is current.
    record_bound_observation: Callable[[str, str, dict[str, Any], dict[str, Any]], str] | None = None
    # Experimental shared-claim checkpoint protocol. Default execution keeps
    # the existing budget/checkpoint behavior and is not production enabled.
    atomic_checkpoint: Any | None = None
    # Narrow host-owned local mutation. The callback atomically commits the
    # effect, budget and terminal checkpoint; it never dispatches generic tools.
    commit_owner_reminder: Callable[[Any, dict, str], Any] | None = None
    commit_owner_schedule: Callable[[Any, dict, str], Any] | None = None
    commit_owner_timer: Callable[[Any, dict, str], Any] | None = None
    commit_owner_monitor: Callable[[Any, dict, str], Any] | None = None
    commit_disposable_handoff: Callable[[Any, dict, str], Any] | None = None
    review_named_skill: Callable[[dict, str], bool] | None = None
    review_mcp_operation: Callable[[dict, str], bool] | None = None
    execute_mcp_write: Callable[[str, dict[str, Any], str], dict[str, Any]] | None = None
    execute_mcp_read: Callable[[dict[str, Any], str], tuple[dict[str, Any], Any]] | None = None
    allow_question: Callable[[dict, str], bool | str] | None = None
    verify_selected_answer: Callable[[CandidateState, dict, str], bool | str] | None = None
    # Trusted owner host only. Neither callback is supplied by the model.
    read_private_knowledge: Callable[[], Any] | None = None
    record_private_knowledge: Callable[[str, str, dict, dict, str], str] | None = None
    # Disposable evaluation host only; these callbacks grant no household access.
    # Successful invocation conveys an observation, not verified task success;
    # a completed nonzero command can be observed for model recovery. Callback
    # exceptions preserve unknown in-flight work. The callback must enforce its
    # own cancellation, isolation, cleanup, bounded output and timeout controls.
    authorize_disposable_tool: Callable[[str, str, dict[str, Any]], bool] | None = None
    execute_disposable_tool: Callable[[str, str, dict[str, Any]], dict[str, Any]] | None = None
    # Non-persistent Dojo session only. Never enable for a household shell.
    disposable_atomic_session: str = ''
    # Explicit trusted-owner host adapter. A returned process is evidence of
    # process output, not verification that its requested effects occurred.
    authorize_host_bash: Callable[[str, str, dict[str, Any]], bool] | None = None
    execute_host_bash: Callable[[str, dict[str, Any], str], dict[str, Any]] | None = None
    defer_identical_failed_read: Callable[[str, str, dict[str, Any], tuple[str, ...]], bool] | None = None
    covered_web_fetch: Callable[[str, str, dict[str, Any], tuple[str, ...]], str | None] | None = None
    web_fetch_expansion_limit: Callable[[str, str, tuple[str, ...]], int | None] | None = None
    # The host may durably pause at a quiescent boundary. It must persist and
    # fence the pause before returning True; this callback grants no authority.
    checkpoint_pause: Callable[[CandidateState], bool] | None = None
    pause_gmail_acquisition: Callable[[dict[str, Any]], bool] | None = None
    prepare_choice: Callable[[str, int], Callable[[], dict] | FixedReply] | None = None
    prepare_progress_choice: Callable[[str, int, bool, bool, StudyInputs], Callable[[], dict] | FixedReply] | None = None
    prepare_recall_choice: Callable[[str, int], Callable[[], dict] | None] | None = None
    pending_observation: Callable[[str], bool] | None = None
    study_observation_identity: Callable[[str], str | None] | None = None
    study_evidence_delta: Callable[[Any, str | None], tuple[str, bool]] | None = None
    study_targets: Callable[[tuple[str, ...]], tuple[StudyTarget, ...]] | None = None
    study_read_refusal: Callable[[str, str, dict, StudyInputs, dict], str | None] | None = None
    may_run_study_phase: Callable[[], bool] | None = None
    study_after_effect: Callable[[str], bool] | None = None
    defer_work: Callable[[dict, str], None] | None = None
    resumed_work: dict[str, str] | None = None
    compact_source: Callable[[str, str, int], str] | None = None
    coalesce_observations: Callable[[dict[str, str]], dict[str, str]] | None = None
    record_projection_coverage: Callable[[Any], dict] | None = None
    prepare_cancel_review: Callable | None = None
    observe_tool_outcomes: bool = False
    refresh_observations: Callable[[], None] | None = None
    # Host-owned opt-in for narrowly scoped, current reads. Their dispatch
    # authority is checked independently of unrelated decision context.
    reads_live_scope: Callable[[str, dict], bool] | None = None


def _save(host: CandidateHost, state: CandidateState, *, consume_decision: bool = False,
          selected_decision: dict | None = None, projection_fingerprint: str = '',
          unprojected_conversation_gaps: dict | None = None) -> None:
    if host.atomic_checkpoint is not None:
        host.atomic_checkpoint.save_state(state, consume_decision=consume_decision,
            selected_decision=selected_decision, projection_fingerprint=projection_fingerprint,
            **({'unprojected_conversation_gaps': unprojected_conversation_gaps} if unprojected_conversation_gaps else {}))
    else:
        host.checkpoint(state.snapshot())


def _settle_scoped_outcome(host: CandidateHost, state: CandidateState, *, tool_id: str,
                           arguments: dict, observation: dict, undispatched: bool = False,
                           pending_correlation: str | None = None) -> None:
    ref = host.record_bound_observation(state.actor, tool_id, arguments, {'result': observation})
    if not isinstance(ref, str) or not ref.strip() or ref == state.goal_source or ref in state.evidence_sources:
        raise ValueError('candidate_evidence_reference_invalid')
    host.atomic_checkpoint.settle_scoped_outcome(reservation_id=state.inflight, tool_id=tool_id,
        arguments=arguments, evidence_ref=ref, observation=observation, context=host.context,
        undispatched=undispatched, pending_correlation=pending_correlation)
    state.evidence_sources.append(ref)
    state.inflight = ''


def _terminal(host: CandidateHost, state: CandidateState, status: str, reason: str = '', response: str = '', *,
              selected_decision: dict | None = None, projection_fingerprint: str = '',
              unprojected_conversation_gaps: dict | None = None) -> CandidateState:
    state.status, state.blocker, state.response = status, reason, response
    _save(host, state, consume_decision=True, selected_decision=selected_decision,
          projection_fingerprint=projection_fingerprint, unprojected_conversation_gaps=unprojected_conversation_gaps)
    return state


def _cancelled(host: CandidateHost) -> bool:
    # Missing/erroring cancellation controls cannot authorize dispatch.
    try:
        return host.context.is_cancelled() is not False
    except Exception:
        return True


def _deadline_elapsed(host: CandidateHost) -> bool:
    # Optional deadline controls are deterministic host policy, not model
    # judgments. Missing controls preserve existing prototype behavior; a
    # configured but erroring or ambiguous control fails closed.
    if host.deadline_checker is None:
        return False
    try:
        return host.deadline_checker() is not False
    except Exception:
        return True


def _mark_steering_included(host: CandidateHost, decision: dict, fingerprint: str) -> bool:
    if host.atomic_checkpoint is None:
        return True
    try:
        host.atomic_checkpoint.mark_steering_included(decision, fingerprint, host.context.cancellation_checker)
        return True
    except Exception:
        return False


def _project(host: CandidateHost, state: CandidateState, compact_limit: int = 0):
    sources = [EvidenceSource(state.goal_source, 'goal')]
    sources.extend(EvidenceSource(ref, 'observation', required=True) for ref in state.evidence_sources)
    def compact(ref, content):
        # Preserve the requested page when other observations can be shortened
        # enough. The smallest tier remains available for large pages.
        if ref == state.reused_web_fetch_ref and compact_limit > 512:
            return content
        return host.compact_source(ref, content, compact_limit)
    return project_evidence(sources, actor=state.actor, budget=host.projection_budget,
                            authorize=host.authorize_source, load=host.load_source,
                            compact=compact if compact_limit else None, coalesce=host.coalesce_observations)


def _projection_fingerprint(projection) -> str:
    # Include actual visible bytes and coverage metadata, not just source IDs:
    # authorized sources may change without changing their stable identities.
    payload = {'text': projection.text, 'coverage': projection.manifest.get('coverage')}
    if 'compacted_source_digests' in projection.manifest:
        payload['compacted_source_digests'] = projection.manifest['compacted_source_digests']
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def _freshness_blocker(host: CandidateHost, state: CandidateState, expected: str, compact_limit: int = 0) -> str:
    try:
        actual = _projection_fingerprint(_project(host, state, compact_limit))
    except EvidenceAccessError as exc:
        if str(exc) == 'required_evidence_denied':
            return 'candidate_evidence_access_unverified'
        if str(exc) == 'required_evidence_storage_unavailable':
            return 'candidate_evidence_storage_unavailable'
        return 'candidate_evidence_recheck_failed'
    except sqlite3.Error:
        return 'candidate_evidence_storage_unavailable'
    except Exception:
        return 'candidate_evidence_recheck_failed'
    return '' if actual == expected else 'candidate_evidence_changed_or_revoked'


def _is_fresh(host: CandidateHost, state: CandidateState, expected: str, compact_limit: int = 0) -> bool:
    return not _freshness_blocker(host, state, expected, compact_limit)


def run_candidate(state: CandidateState, host: CandidateHost) -> CandidateState:
    """Run a single task loop over synthetic read-only tool calls and answers.

    Model usage is settled per call; a missing usage value remains unknown in
    the budget ledger. Failed/incomplete tool outputs are not answer evidence.
    On exhaustion the prototype returns a deterministic blocked state, without
    fabricating completion. Host integrations remain deliberately out of scope.
    """
    if state.status != 'running':
        return state
    if (type(host.synthetic_allow_unreported_usage) is not bool or
            (host.synthetic_allow_unreported_usage and type(host.budgets) is not SyntheticEvaluationBudgetStore)):
        return _terminal(host, state, 'blocked', 'candidate_synthetic_usage_policy_invalid')
    if (type(host.synthetic_preanswer_review) is not bool or
            (not host.synthetic_preanswer_review and state.answer_review_state != 'not_started')):
        return _terminal(host, state, 'blocked', 'candidate_answer_review_policy_invalid')
    if (not state.task_id or not state.actor or state.actor != getattr(host.task, 'user', None)
            or state.task_id != getattr(host.task, 'task_id', None)):
        return _terminal(host, state, 'blocked', 'candidate_actor_mismatch')
    if state.inflight:
        return _terminal(host, state, 'blocked', 'candidate_unresolved_inflight')
    if _cancelled(host):
        return _terminal(host, state, 'cancelled', 'cancelled')
    failed_before_model = ''
    retry_after = 0
    rejected_size = None
    while state.status == 'running':
        # A prior step's checkpoint or an external actor may have cancelled
        # before this iteration. Do not load sources or reserve another model
        # call after cancellation is already observable.
        if _cancelled(host):
            return _terminal(host, state, 'cancelled', 'cancelled')
        if host.refresh_observations is not None:
            try:
                host.refresh_observations()
            except Exception:
                return _terminal(host, state, 'blocked', 'candidate_evidence_recheck_failed')
        if host.checkpoint_pause is not None:
            # An exception must escape rather than dispatching more work or
            # overwriting a pause that may already have been committed.
            paused = host.checkpoint_pause(deepcopy(state))
            if type(paused) is not bool:
                raise ValueError('candidate_pause_result_invalid')
            if paused:
                return state
        repairing_parse = state.parse_repair_pending
        repair_failure = 'candidate_model_response_invalid' if repairing_parse else ''
        if repairing_parse and _deadline_elapsed(host):
            return _terminal(host, state, 'blocked', repair_failure)
        try:
            # A chooser that adds framing must declare a full-input cap no
            # larger than the durable input reservation. This is only a local
            # accounting check; external transport enforcement is separate.
            chooser_cap = getattr(host.choose, 'max_input_tokens', None)
            if chooser_cap is not None and (type(chooser_cap) is not int or chooser_cap <= 0
                                            or chooser_cap > host.input_reservation):
                return _terminal(host, state, 'blocked', repair_failure or 'candidate_chooser_input_cap_exceeds_reservation')
            # The projection length is only part of the input. A chooser may
            # add framing, tool schemas or other material; its complete cap and
            # the output cap must be enforced by the external transport.
            decision_input = ''
            if host.resumed_work:
                decision_input += ('\nThis same task resumed at its wake-up time. Recheck the condition in the '
                                   'following checkpoint data before retrying the blocked action. Keep the '
                                   'original goal, scope and work allowance.\n'
                                   + json.dumps(host.resumed_work, ensure_ascii=False))
            rejections = {(item['tool'], item['reason']) for item in state.action_rejections.values()
                          if item['reason'] not in STUDY_READ_REFUSALS | RECOVERY_REFUSALS}
            if rejections and not repairing_parse:
                decision_input += '\nThe host withheld these proposals. They did not make a change.\n'
                decision_input += '\n'.join(f'- {tool}: {REJECTION_FEEDBACK[reason]}' for tool, reason in sorted(rejections))
                decision_input += ('\nStudy which outcomes are already verified, what caused the refusal, and '
                                   'what evidence would establish the remaining outcomes. Revise the working '
                                   'checks if the evidence calls for it. Planner can try a corrected '
                                   'action or another authorized route. When you cannot proceed now, explain the condition '
                                   'needed to resume. Change a refused action before proposing it again. '
                                   'If a question was held for a missing prerequisite, check the prerequisite '
                                   'before proposing the question again.')
            if state.prerequisite_feedback:
                decision_input += '\n' + FEEDBACK[state.prerequisite_feedback]
            if state.retry_feedback_pending:
                decision_input += ('\nThe previous identical read failed, so its immediate repeat was not dispatched. '
                                   'Consider another available route or explain what remains unavailable.')
            if state.reused_web_fetch_ref:
                decision_input += f'\nA requested page is already recorded at {state.reused_web_fetch_ref}. '
                expansion = (host.web_fetch_expansion_limit(state.actor, state.reused_web_fetch_ref,
                             tuple(state.evidence_sources)) if host.web_fetch_expansion_limit else None)
                if expansion is not None:
                    decision_input += ('That snapshot is truncated. If more of the page could resolve an open '
                                       'question, call native.web_fetch with the same URL and '
                                       f'max_chars set to {expansion}. An identical retry reuses the snapshot.')
                else:
                    decision_input += ('Use the recorded text. If it leaves a material gap, choose a different source '
                                       'or explain what remains uncertain. Repeating the same fetch now cannot add evidence.')
                if host.resumed_work:
                    decision_input += (' This is a snapshot from its original check. A later wake can '
                                       'make one fresh check of its exact saved URL if the owner authorized that check.')
            if repairing_parse:
                decision_input += ('\nThe previous model response could not be decoded. Follow the current response schema '
                                   'and explain any limits of the evidence. Only use a read-only check if offered. '
                                   'Do not repeat a command, propose an effect, or claim that one occurred.')
            elif state.decision_format_pending:
                decision_input += ('\nThe previous decision had an invalid format and was not executed. '
                                   'Return one decision allowed by the current response schema.')
            reviewing = state.answer_review_state == 'pending'
            if reviewing:
                decision_input += ('\nA proposed answer has not been delivered. Review the request and observed '
                                   'evidence: which facts does the request depend on, and could any relevant '
                                   'unexamined authorized source materially change the answer? Read a relevant '
                                   'source if needed, ask if essential information remains unavailable, or '
                                   'give a supported answer. Do not read unrelated sources just to exhaust '
                                   'the catalog.')
            prepared = None
            limits = (0, 4096, 1536, 512) if host.compact_source else (0,)
            attempts = [(limit, False) for limit in limits]
            if host.prepare_recall_choice is not None and state.evidence_sources:
                attempts.extend((limit, True) for limit in limits)
            # After an accounted provider refusal, advance through the existing
            # smaller views. Never retry an equal/larger request or a tool action.
            for attempt_index, (compact_limit, recall_only) in enumerate(attempts[retry_after:], retry_after):
                try:
                    projection = _project(host, state, compact_limit)
                except ContextBudgetExceeded as exc:
                    logger.info('candidate_input_preflight phase=%s stage=projection '
                                'required_evidence_bytes=%s compact_bytes=%d ceiling_bytes=%d',
                                'conversation_recovery' if recall_only else 'normal',
                                exc.required_bytes, compact_limit, host.projection_budget)
                    if host.compact_source is None:
                        raise
                    continue
                study_inputs, force_study, offer_study = None, False, False
                study_input = ''
                inputs = StudyInputs.from_projection(
                    state, projection, resumed_work=host.resumed_work,
                    pending_observation=host.pending_observation or (lambda ref: False),
                    observation_identity=host.study_observation_identity or (lambda ref: None),
                    project_targets=host.study_targets)
                recovery_scope = inputs.recovery_scope
                answer_feedback = ''
                if state.recovery_pending:
                    answer_refusal = state.action_rejections.get(
                        recovery_key(ANSWER_NOT_VERIFIED, 'proposed answer', recovery_scope), {})
                    code = answer_refusal.get('reason')
                    reason = REJECTION_FEEDBACK.get(code) if code != ANSWER_NOT_VERIFIED else None
                    answer_feedback = ('\nA previous answer was not verified. '
                                       + (reason + ' ' if reason else 'The reason may be unknown. ')
                                       + 'Use the current authorized evidence. If a gap remains material, look for '
                                       'evidence that could resolve it or explain what you can verify and what remains open.')
                prior = None
                if recall_only:
                    study_inputs = inputs
                    prior = inputs.prior_assessment(state)
                    study_input = ('\nUse the authorized sources that could change the answer. Searches with '
                                   'overlapping results and repeats of an unchanged check add no support.')
                    if state.study_assessment.get('invalid_output'):
                        study_input += '\nStudy could not record a supported assessment. Use the authorized observations here.'
                elif not repairing_parse and host.prepare_progress_choice is not None:
                    study_inputs = inputs
                    offer_study = study_inputs.key != state.study_assessment.get('input_key')
                    latest = state.evidence_sources[-1] if state.evidence_sources else None
                    prior = study_inputs.prior_assessment(state)
                    scope_changed = prior is not None and not study_inputs.same_scope(state)
                    new_evidence_for_open_criterion = (prior is not None and latest in study_inputs.fresh_refs
                                                       and latest not in state.study_assessment['source_digests']
                                                       and any(row['status'] == 'open' for row in prior['criteria']))
                    latest_pending = latest in study_inputs.pending_refs
                    new_pending = latest_pending and latest not in state.study_assessment.get('source_digests', {})
                    force_study = (offer_study and host.may_run_study_phase is not None and host.may_run_study_phase()
                                   and (new_evidence_for_open_criterion or new_pending
                                        # Changing the size of a history excerpt can change the
                                        # projection key without changing a settled effect. Once
                                        # Study has cited its receipt, return control to Planner.
                                        or (latest and host.study_after_effect and host.study_after_effect(latest)
                                            and latest not in state.study_assessment.get('source_digests', {}))
                                        or (not scope_changed and (study_inputs.repeated_result or latest_pending))))
                    delta, overlap = (host.study_evidence_delta(projection, latest)
                                      if host.study_evidence_delta is not None else ('', False))
                    if delta:
                        study_input += '\n' + delta
                    invalid_study = not offer_study and state.study_assessment.get('invalid_output')
                    inconclusive = (prior is not None and not scope_changed
                                    and prior['status'] in {'waiting', 'stagnant', 'unknown'})
                    if not force_study and (invalid_study or inconclusive or overlap or study_inputs.repeated_result):
                        study_input += STUDY_HANDOFF
                    study_scope = state.study_assessment.get('scope_key', state.study_assessment.get('condition_key'))
                    scoped_refusals = {(item['tool'], item['reason']) for item in state.action_rejections.values()
                                       if item.get('scope_key') == study_scope and item['reason'] in STUDY_READ_REFUSALS}
                    if prior is not None and not scope_changed and scoped_refusals:
                        study_input += '\nThe host kept these reads from being dispatched in the current scope.\n'
                        study_input += '\n'.join(f'- {tool}: {REJECTION_FEEDBACK[reason]}'
                                                for tool, reason in sorted(scoped_refusals))
                    if study_inputs.targets:
                        study_input += ('\nAuthorized check targets and host-observed dispositions. '
                                        'Use the id to associate an existing criterion with its target.\n'
                                        + json.dumps([asdict(item) for item in study_inputs.targets], ensure_ascii=False))
                    if scope_changed:
                        study_input += ('\nThe owner context or an observed target condition changed. Reconsider '
                                        'which earlier observation is still current before choosing an action.')
                    if prior is not None:
                        study_input += ('\nPrevious Study assessment. Use its evidence and open criteria '
                                        'to decide what could change the outcome.\n'
                                        + json.dumps(prior, ensure_ascii=False))
                    elif state.working_checks:
                        study_input += ('\nWorking progress checks proposed for this task. Use the original goal '
                                        'and verified observations to assess them.\n'
                                        + json.dumps(state.working_checks, ensure_ascii=False))
                    if invalid_study:
                        study_input += '\nStudy could not record a supported assessment for this evidence.'
                    if force_study:
                        study_input += STUDY_INSTRUCTIONS
                    elif not offer_study and state.evidence_sources:
                        study_input += '\nStudy the observations already assessed before selecting the next action.'
                    if study_inputs.repeated_result:
                        study_input += ('\nThe latest observation repeats an unchanged outcome already observed. '
                                        'Its new reference adds no evidence by itself. If no distinct source '
                                        'or changed condition could resolve an open criterion, report the verified '
                                        'findings and the specific gap on this turn.')
                    if not scope_changed and latest in study_inputs.pending_refs:
                        study_input += ('\nThe latest observation records an operation still pending. '
                                        'Repeating a pending operation does not establish the outcome. '
                                        'Look for a distinct source or await a change in its condition.')
                    if force_study:
                        study_input += STUDY_ONLY_INSTRUCTIONS
                prompt = projection.text + decision_input + answer_feedback + study_input
                evidence_bytes = len(projection.text.encode('utf-8'))
                prompt_bytes = len(prompt.encode('utf-8'))
                phase = 'conversation_recovery' if recall_only else 'study' if force_study else 'planner'
                # The owner chooser measures the complete request, including tools,
                # instructions and schema. Byte limits remain for explicit legacy hosts.
                if host.model_context is None and prompt_bytes > host.input_reservation:
                    logger.info('candidate_input_preflight phase=%s stage=projection_and_instructions '
                                'evidence_bytes=%d loop_instructions_bytes=%d compact_bytes=%d ceiling_bytes=%d',
                                phase, evidence_bytes, prompt_bytes - evidence_bytes, compact_limit,
                                host.input_reservation)
                    continue
                prepare = host.prepare_recall_choice if recall_only else host.prepare_choice
                try:
                    if recall_only:
                        prepared = prepare(prompt, host.output_reservation)
                        if prepared is None:
                            break
                    elif study_inputs is not None:
                        prepared = host.prepare_progress_choice(
                            prompt, host.output_reservation, offer_study, force_study, study_inputs)
                    else:
                        prepared = (prepare(prompt, host.output_reservation)
                                    if prepare else lambda: host.choose(prompt, host.output_reservation))
                except ValueError as exc:
                    category = _chooser_failure_category(exc)
                    if category == 'input_exceeds_reservation':
                        logger.info('candidate_input_preflight phase=%s stage=envelope '
                                    'evidence_bytes=%d loop_instructions_bytes=%d compact_bytes=%d',
                                    phase, evidence_bytes, prompt_bytes - evidence_bytes, compact_limit)
                        continue
                    if category == 'cancelled' and _cancelled(host):
                        return _terminal(host, state, 'cancelled', 'cancelled')
                    raise
                if (rejected_size is not None and host.model_context is not None
                        and host.model_context.request_tokens >= rejected_size):
                    prepared = None
                    continue
                break
            if prepared is None:
                if rejected_size is not None:
                    return _terminal(host, state, 'blocked', 'candidate_provider_context_exceeded')
                omissions = (host.record_projection_coverage(None)
                             if not repair_failure and host.record_projection_coverage is not None else None)
                return _terminal(host, state, 'blocked', repair_failure or 'candidate_input_reservation_too_small',
                                 unprojected_conversation_gaps=omissions)
            fingerprint = _projection_fingerprint(projection)
            if prepare is not None or study_inputs is not None:
                blocker = _freshness_blocker(host, state, fingerprint, compact_limit)
                if blocker:
                    if (host.observe_tool_outcomes and not failed_before_model and not _deadline_elapsed(host)
                            and host.authorize_source(state.actor, state.goal_source) is True):
                        # Build a fresh view before sending anything. A second
                        # failure without a model decision is a current blocker.
                        failed_before_model = blocker
                        logger.info('model_input_recheck category=%s', blocker)
                        continue
                    return _terminal(host, state, 'blocked', blocker)
            failed_before_model = ''
            if recall_only:
                logger.info('candidate_input_recovered phase=conversation_recovery evidence_bytes=%d compact_bytes=%d',
                            evidence_bytes, compact_limit)
            projection_coverage = (host.record_projection_coverage(projection)
                                   if host.record_projection_coverage is not None else None)
            if isinstance(prepared, FixedReply):
                if host.atomic_checkpoint is None or host.verify_selected_answer is None or force_study:
                    return _terminal(host, state, 'blocked', 'candidate_verification_unavailable')
                reply = {'kind': 'answer', 'text': prepared.text}
                if host.verify_selected_answer(state, reply, fingerprint) is not True:
                    return _terminal(host, state, 'blocked', 'candidate_answer_unsupported')
                if blocker := _freshness_blocker(host, state, fingerprint, compact_limit):
                    return _terminal(host, state, 'blocked', blocker)
                if _cancelled(host):
                    return _terminal(host, state, 'cancelled', 'cancelled')
                if _deadline_elapsed(host):
                    return _terminal(host, state, 'blocked', 'candidate_deadline_exceeded')
                return host.atomic_checkpoint.complete_fixed_reply(
                    prepared.text, cancellation_checker=host.context.cancellation_checker).state
            call_id = 'model-' + uuid4().hex
            pair = None
            forecast = host.model_context.request_tokens if host.model_context else host.input_reservation
            if host.model_context:
                host.model_context.decision_tokens = forecast
            amounts = {'actions': 0, 'model_calls': 1, 'input_tokens': forecast,
                       'output_tokens': host.output_reservation}
            if host.atomic_checkpoint is None:
                budget = host.budgets.load(state.task_id)
                if budget.usage()['in_flight']:
                    return _terminal(host, state, 'blocked', 'candidate_unresolved_reservation')
                host.budgets.reserve(state.task_id, expected_revision=budget.revision, reservation_id=call_id,
                                     kind='model', amounts=amounts, now_ms=host.now_ms())
            else:
                if host.prepare_cancel_review:
                    pair = host.prepare_cancel_review()
                host.atomic_checkpoint.reserve(expected_version=host.atomic_checkpoint.version,
                    reservation_id=call_id, kind='model', amounts=amounts, now_ms=host.now_ms(),
                    **({'pair': pair} if pair else {}),
                    projection_fingerprint=fingerprint,
                    **({'conversation_projection_gaps': projection_coverage} if projection_coverage is not None else {}))
            state.inflight = call_id
            # Consume the single review before dispatch and persist together
            # with the model marker. Crashes cannot silently replay it.
            if reviewing:
                state.answer_review_state = 'used'
            _save(host, state)
        except (BudgetExhausted, EvidenceAccessError, ValueError, KeyError) as exc:
            return _terminal(host, state, 'blocked', repair_failure or type(exc).__name__ + ':' + str(exc))
        if _cancelled(host):
            # Proven undispatched here; retain the reservation conservatively.
            return _terminal(host, state, 'cancelled', 'cancelled')
        if _deadline_elapsed(host):
            return _terminal(host, state, 'blocked', 'candidate_deadline_exceeded')
        if host.atomic_checkpoint is not None and not host.atomic_checkpoint.check_claim(call_id, 'model'):
            return _terminal(host, state, 'blocked', 'candidate_claim_unavailable')
        chooser_failure = ''
        parse_error = None
        refusal = None
        try:
            if pair and pair.active:
                decision = pair.run(prepared, host.atomic_checkpoint, call_id)
            else:
                decision = prepared()
        except ModelContextRejected as exc:
            refusal = exc
            decision = None
        except ModelResponseParseError as exc:
            parse_error = exc
            decision = None
        except Exception as exc:
            chooser_failure = _chooser_failure_category(exc)
            logger.warning('simple_loop_decision_failed category=%s', chooser_failure)
            decision = None
        usage = decision.get('usage', {}) if isinstance(decision, dict) else {}
        if refusal is not None:
            usage = refusal.usage
        if parse_error is not None:
            usage = parse_error.usage
        parse_stage = parse_error.response_stage if parse_error is not None else None
        if not isinstance(usage, dict):
            usage = {}
        try:
            outcome = 'success' if isinstance(decision, dict) else 'failure'
            retry_parse = False
            repair_key = recovery_key(DECISION_FORMAT_INVALID, 'model decision', recovery_scope)
            repair_already_offered = repair_key in state.action_rejections
            if host.atomic_checkpoint is None:
                budget = host.budgets.load(state.task_id)
                revision = budget.revision
                budget.settle(call_id, outcome=outcome, input_tokens=usage.get('input_tokens'),
                              output_tokens=usage.get('output_tokens'), parse_stage=parse_stage)
                host.budgets.save(state.task_id, budget, expected_revision=revision)
                if parse_error is not None:
                    retry_parse = state.request_parse_repair(budget, recovery_scope)
            else:
                settled = host.atomic_checkpoint.settle_model(expected_version=host.atomic_checkpoint.version,
                    reservation_id=call_id, outcome=outcome, input_tokens=usage.get('input_tokens'),
                    output_tokens=usage.get('output_tokens'), decision=decision, projection_fingerprint=fingerprint,
                    parse_stage=parse_stage, recovery_scope=recovery_scope,
                    **({'pair': pair} if pair and pair.active else {}))
                budget = settled.budget
                if parse_error is not None:
                    # The refusal and opportunity to repair share settlement.
                    state = settled.state
                    retry_parse = not repair_already_offered and repair_key in state.action_rejections
        except (ValueError, KeyError):
            return _terminal(host, state, 'blocked', 'candidate_model_settlement_unavailable')
        state.inflight = ''
        if host.atomic_checkpoint is None:
            _save(host, state)
        if _cancelled(host):
            return _terminal(host, state, 'cancelled', 'cancelled')
        stale = host.atomic_checkpoint is not None and getattr(host.atomic_checkpoint, 'steering_decision_stale', False)
        if refusal is not None:
            if (host.model_context is None or budget.usage()['unknown_usage']
                    or not budget.within_work_limits() or reviewing or repairing_parse):
                return _terminal(host, state, 'blocked', 'candidate_provider_context_exceeded')
            retry_after = attempt_index + 1
            rejected_size = forecast
            continue
        retry_after, rejected_size = 0, None
        if parse_error is not None:
            if retry_parse or (stale and not budget.usage()['unknown_usage'] and budget.within_work_limits()):
                continue
            return _terminal(host, state, 'blocked', 'candidate_model_response_invalid')
        if not isinstance(decision, dict):
            if repairing_parse:
                return _terminal(host, state, 'blocked', repair_failure)
            reasons = {
                'input_exceeds_reservation': 'candidate_input_reservation_too_small',
                'output_exceeds_reservation': 'candidate_output_reservation_too_small',
                'result_invalid': 'candidate_model_response_invalid',
                'provider_model_not_configured': 'candidate_model_not_configured',
                'provider_cli_missing': 'candidate_model_cli_missing',
                'provider_subscription_auth_unverified': 'candidate_model_auth_unverified',
                'provider_authentication_required': 'candidate_model_auth_required',
                'provider_cli_upgrade_required': 'candidate_model_cli_upgrade_required',
                'provider_provider_timeout': 'candidate_model_timeout',
                'provider_provider_usage_quota': 'candidate_model_provider_quota',
                'provider_empty_response': 'candidate_model_empty_response',
                'provider_invalid_response': 'candidate_model_response_invalid',
            }
            return _terminal(host, state, 'blocked', reasons.get(chooser_failure, 'candidate_model_unavailable'))
        if any((value is not None and (type(value) is not int or value < 0))
               or (value is None and not host.synthetic_allow_unreported_usage)
               for value in (usage.get('input_tokens'), usage.get('output_tokens'))):
            return _terminal(host, state, 'blocked', repair_failure or 'candidate_model_usage_unknown_or_overrun')
        if pair and pair.active and budget.usage()['unknown_usage']:
            return _terminal(host, state, 'blocked', 'candidate_model_usage_unknown_or_overrun')
        if not budget.within_work_limits():
            return _terminal(host, state, 'blocked', repair_failure or 'candidate_model_usage_overrun')
        if stale:
            # Usage was settled, but a user correction arrived during the
            # model call. The atomic checkpoint intentionally kept no selected
            # decision; re-project the current goal before any action.
            continue
        kind = decision.get('kind')
        from .owner_mcp import (CONNECTION_TOOL, MCP_NOT_DISPATCHED, MCP_RECONCILIATION_REQUIRED, MCP_TOOLS,
                                READ_TOOL, RECONCILIATION_DENIAL, WRITE_TOOL, is_live_context,
                                is_reconnect_receipt, snapshot_granted, unsupported_wrapper_query)

        is_tool = (kind == 'tool' and isinstance(decision.get('tool_id'), str)
                   and isinstance(decision.get('arguments'), dict))
        live_scope = bool(is_tool and host.reads_live_scope is not None
                          and host.reads_live_scope(decision['tool_id'], decision['arguments']))
        # A still-authorized source may nevertheless have changed during inference.
        blocker = '' if live_scope else _freshness_blocker(host, state, fingerprint, compact_limit)
        if blocker:
            if (is_tool and host.atomic_checkpoint is not None and host.atomic_checkpoint.telegram_origin
                    and blocker == 'candidate_evidence_changed_or_revoked'
                    and decision['tool_id'] in {READ_TOOL, WRITE_TOOL}
                    and host.authorize_read(state.actor, decision['tool_id'], decision['arguments']) is False
                    and (not state.evidence_sources or host.atomic_checkpoint.mcp_lookup_denial_only(host.context))):
                return _terminal(host, state, 'blocked', MCP_NOT_DISPATCHED)
            if (is_tool and host.observe_tool_outcomes and not _deadline_elapsed(host)
                    and host.authorize_source(state.actor, state.goal_source) is True):
                # One reconsideration for this proposal and evidence view. The
                # reservation ledger already accounts for the model decision.
                key = proposal_key(decision, scope_key=fingerprint)
                if key not in state.action_rejections:
                    state.action_rejections[key] = {'tool': decision['tool_id'], 'reason': blocker,
                                                    'scope_key': fingerprint}
                    _save(host, state, consume_decision=True, selected_decision=decision,
                          projection_fingerprint=fingerprint)
                    continue
            return _terminal(host, state, 'blocked', blocker)
        if force_study and decision.get('tool_id') != REVISE_CHECKS_TOOL_ID:
            state.study_assessment = study_inputs.record_invalid(state)
            _save(host, state, consume_decision=True, selected_decision=decision, projection_fingerprint=fingerprint)
            continue
        valid_shape = (isinstance(kind, str) and (kind in {'answer', 'question'} or
                       (kind == 'tool' and isinstance(decision.get('tool_id'), str)
                        and isinstance(decision.get('arguments'), dict))))
        if not valid_shape:
            # Repair one refusal in the same verified context. The invalid
            # bytes never become a tool argument or follow-up prompt.
            if state.request_format_repair(recovery_scope):
                _save(host, state, consume_decision=True, selected_decision=decision, projection_fingerprint=fingerprint)
                continue
            return _terminal(host, state, 'blocked', repair_failure or 'candidate_decision_invalid')
        if state.decision_format_pending and not repairing_parse:
            state.decision_format_pending = False
            state.parse_repair_pending = False
            _save(host, state)
        if kind in {'answer', 'question'}:
            text = decision.get('text')
            if not isinstance(text, str) or not text.strip():
                return _terminal(host, state, 'blocked', repair_failure or 'candidate_empty_communication')
            if kind == 'question':
                if host.allow_question is not None:
                    # Identify repeated proposals without storing their unchecked wording.
                    if proposal_key(decision) in state.action_rejections:
                        return _terminal(host, state, 'blocked', QUESTION_REJECTED)
                    try:
                        allowed_question = host.allow_question(decision, fingerprint)
                    except DecisionSuperseded:
                        continue
                    except BudgetExhausted as exc:
                        return _terminal(host, state, 'blocked', 'BudgetExhausted:' + str(exc))
                    except Exception:
                        if _cancelled(host):
                            return _terminal(host, state, 'cancelled', 'cancelled')
                        return _terminal(host, state, 'blocked', 'candidate_question_review_unavailable')
                    if _cancelled(host):
                        return _terminal(host, state, 'cancelled', 'cancelled')
                    if allowed_question == QUESTION_AUTHORITY_CHANGED:
                        return _terminal(host, state, 'blocked', QUESTION_AUTHORITY_CHANGED)
                    if blocker := _freshness_blocker(host, state, fingerprint, compact_limit):
                        return _terminal(host, state, 'blocked', blocker)
                    if allowed_question is not True:
                        reason = (allowed_question if isinstance(allowed_question, str)
                                  and allowed_question in QUESTION_REFUSALS else QUESTION_REJECTED)
                        question_key = proposal_key(decision, reason=reason)
                        state.action_rejections[question_key] = {'tool': QUESTION_PROPOSAL, 'reason': reason}
                        _save(host, state, consume_decision=True, selected_decision=decision,
                              projection_fingerprint=fingerprint)
                        if repairing_parse and reason == QUESTION_REJECTED:
                            return _terminal(host, state, 'blocked', reason)
                        continue
                if _deadline_elapsed(host):
                    return _terminal(host, state, 'blocked', 'candidate_deadline_exceeded')
                if not _mark_steering_included(host, decision, fingerprint):
                    return _terminal(host, state, 'blocked', 'candidate_steering_unavailable')
                return _terminal(host, state, 'waiting_user', 'question_delivery_not_integrated', text,
                                 selected_decision=decision, projection_fingerprint=fingerprint)
            if not repairing_parse and host.synthetic_preanswer_review and state.answer_review_state == 'not_started':
                # Hold the proposal; do not persist, return, or pass its text as
                # evidence. The next budgeted decision sees only the current
                # authorized projection and the neutral review request.
                state.answer_review_state = 'pending'
                _save(host, state, consume_decision=True)
                continue
            try:
                # Re-read under the current actor before accepting any response.
                if host.verify_selected_answer is not None:
                    verification = host.verify_selected_answer(state, decision, fingerprint)
                else:
                    verification = host.verify_response(state.actor, text, tuple(state.evidence_sources))
            except DecisionSuperseded:
                continue
            except ReasoningReviewUnavailable as exc:
                if _cancelled(host):
                    return _terminal(host, state, 'cancelled', 'cancelled')
                return _terminal(host, state, 'blocked', 'candidate_provider_context_exceeded'
                                 if isinstance(exc, ReviewContextExceeded) else 'candidate_model_unavailable')
            except BudgetExhausted as exc:
                return _terminal(host, state, 'blocked', 'BudgetExhausted:' + str(exc))
            except Exception:
                return _terminal(host, state, 'blocked', 'candidate_verification_unavailable')
            if _cancelled(host):
                return _terminal(host, state, 'cancelled', 'cancelled')
            if blocker := _freshness_blocker(host, state, fingerprint, compact_limit):
                return _terminal(host, state, 'blocked', blocker)
            if _cancelled(host):
                return _terminal(host, state, 'cancelled', 'cancelled')
            if _deadline_elapsed(host):
                return _terminal(host, state, 'blocked', 'candidate_deadline_exceeded')
            if verification is not True:
                reason = (verification if isinstance(verification, str) and verification in ANSWER_REFUSALS
                          else ANSWER_NOT_VERIFIED)
                missing = host.retry_unverified_answer
                if host.remaining_advertised_evidence is not None:
                    try:
                        missing = host.remaining_advertised_evidence(state.actor, tuple(state.evidence_sources)) is True
                    except Exception:
                        missing = False
                if missing and state.note_recovery_refusal(reason, 'proposed answer', recovery_scope):
                    state.unsupported_retries = min(state.unsupported_retries + 1, 2)
                    state.recovery_pending = True
                    _save(host, state, consume_decision=True, selected_decision=decision,
                          projection_fingerprint=fingerprint)
                    continue
                return _terminal(host, state, 'blocked', repair_failure or 'candidate_answer_unsupported')
            if not _mark_steering_included(host, decision, fingerprint):
                return _terminal(host, state, 'blocked', 'candidate_steering_unavailable')
            return _terminal(host, state, 'completed', response=text, selected_decision=decision,
                             projection_fingerprint=fingerprint)
        if kind != 'tool' or not isinstance(decision.get('tool_id'), str) or not isinstance(decision.get('arguments'), dict):
            return _terminal(host, state, 'blocked', 'candidate_decision_invalid')
        tool_id, args = decision['tool_id'], deepcopy(decision['arguments'])
        registry = getattr(host.context, 'tools', None)
        descriptor = registry.get(tool_id) if registry is not None else None
        from .owner_tool_outcome import can_record_tool_outcome, is_tool_outcome

        if repairing_parse and not (descriptor is not None and descriptor.tool_id == tool_id
                                    and can_record_tool_outcome(descriptor)):
            if state.note_recovery_refusal(PARSE_REPAIR_EFFECT_WITHHELD, 'proposed tool', recovery_scope):
                _save(host, state, consume_decision=True, selected_decision=decision, projection_fingerprint=fingerprint)
            return _terminal(host, state, 'blocked', repair_failure)
        from .owner_deferred_work import DEFER_TOOL_ID
        if tool_id == DEFER_TOOL_ID:
            if _cancelled(host):
                return _terminal(host, state, 'cancelled', 'cancelled')
            if host.defer_work is None or _deadline_elapsed(host):
                return _terminal(host, state, 'blocked', 'owner_defer_unavailable')
            action_key = proposal_key(decision)
            if action_key in state.action_rejections:
                _save(host, state, consume_decision=True)
                continue
            try:
                host.defer_work(decision, fingerprint)
            except ActionRejected as exc:
                if _cancelled(host):
                    return _terminal(host, state, 'cancelled', 'cancelled')
                if blocker := _freshness_blocker(host, state, fingerprint, compact_limit):
                    return _terminal(host, state, 'blocked', blocker)
                state.action_rejections[action_key] = {'tool': tool_id, 'reason': exc.code}
                _save(host, state, consume_decision=True, selected_decision=decision, projection_fingerprint=fingerprint)
                continue
            except BudgetExhausted as exc:
                return _terminal(host, state, 'blocked', 'BudgetExhausted:' + str(exc))
            except Exception:
                return _terminal(host, state, 'blocked', 'owner_defer_unavailable')
            return state
        if tool_id == REVISE_CHECKS_TOOL_ID:
            if not offer_study or _cancelled(host) or _deadline_elapsed(host):
                return _terminal(host, state, 'blocked', 'candidate_study_unavailable')
            try:
                checks, assessment = proposed_study_update(decision)
                if force_study and assessment is None:
                    raise ValueError('candidate_study_assessment_required')
                study = study_inputs.record(assessment, state)
            except ValueError:
                checks, study = None, study_inputs.record_invalid(state)
            state.study_assessment = study
            if checks is not None:
                state.working_checks = checks
            _save(host, state, consume_decision=True, selected_decision=decision, projection_fingerprint=fingerprint)
            continue
        if host.covered_web_fetch is not None and tool_id == 'native.web_fetch':
            try:
                covered = host.covered_web_fetch(state.actor, tool_id, deepcopy(args), tuple(state.evidence_sources))
                if covered is not None and (not isinstance(covered, str) or covered not in state.evidence_sources):
                    raise ValueError('covered_web_fetch_invalid')
            except Exception:
                return _terminal(host, state, 'blocked', 'candidate_retry_policy_unavailable')
            if covered is not None:
                state.reused_web_fetch_ref = covered
                _save(host, state, consume_decision=True)
                continue
        if host.defer_identical_failed_read is not None:
            try:
                defer = host.defer_identical_failed_read(state.actor, tool_id, deepcopy(args), tuple(state.evidence_sources))
                if type(defer) is not bool:
                    raise ValueError('retry_policy_invalid')
            except Exception:
                return _terminal(host, state, 'blocked', 'candidate_retry_policy_unavailable')
            if defer:
                if _cancelled(host):
                    return _terminal(host, state, 'cancelled', 'cancelled')
                if not state.evidence_sources or not _is_fresh(host, state, fingerprint, compact_limit):
                    return _terminal(host, state, 'blocked', 'candidate_retry_policy_unavailable')
                scope = hashlib.sha256(state.evidence_sources[-1].encode()).hexdigest()
                key = proposal_key(decision, scope_key=scope)
                if state.retry_feedback_pending or key in state.action_rejections:
                    return _terminal(host, state, 'blocked', 'candidate_retry_deferred')
                state.action_rejections[key] = {'tool': tool_id, 'reason': READ_RETRY_UNCHANGED, 'scope_key': scope}
                _save(host, state, consume_decision=True, selected_decision=decision,
                      projection_fingerprint=fingerprint)
                continue
        if state.retry_feedback_pending:
            state.retry_feedback_pending = False
            _save(host, state)
        from .owner_knowledge_snapshot import OWNER_KNOWLEDGE_TOOL_ID
        if (tool_id == OWNER_KNOWLEDGE_TOOL_ID and
                (host.atomic_checkpoint is None or args != {} or descriptor is None
                 or descriptor.metadata.get('sensitive_content') is not True
                 or not callable(host.read_private_knowledge) or not callable(host.record_private_knowledge))):
            return _terminal(host, state, 'blocked', 'candidate_private_read_unavailable')
        mutation = {
            'native.owner_reminder_create': (host.commit_owner_reminder, 'owner_reminder_unavailable'),
            'native.scheduled_task': (host.commit_owner_schedule, 'owner_schedule_unavailable'),
            'native.owner_timer': (host.commit_owner_timer, 'owner_timer_unavailable'),
            'native.owner_monitor': (host.commit_owner_monitor, 'owner_monitor_unavailable'),
            OWNER_DISPOSABLE_HANDOFF_TOOL_ID: (host.commit_disposable_handoff, 'owner_disposable_handoff_unavailable'),
        }.get(tool_id)
        if mutation is not None:
            commit, unavailable = mutation
            if (host.atomic_checkpoint is None or not callable(commit)
                    or (tool_id != OWNER_DISPOSABLE_HANDOFF_TOOL_ID
                        and (descriptor is None or descriptor.read_only is not False))
                    or _cancelled(host) or _deadline_elapsed(host)
                    or not _is_fresh(host, state, fingerprint, compact_limit)):
                return _terminal(host, state, 'blocked', unavailable)
            action_key = proposal_key(decision)
            if action_key in state.action_rejections:
                if not state.note_recovery_refusal(DUPLICATE_PROPOSAL_WITHHELD, tool_id, recovery_scope):
                    return _terminal(host, state, 'blocked', 'candidate_action_proposal_unchanged')
                _save(host, state, consume_decision=True, selected_decision=decision, projection_fingerprint=fingerprint)
                continue
            try:
                if not _mark_steering_included(host, decision, fingerprint):
                    return _terminal(host, state, 'blocked', 'candidate_steering_unavailable')
                committed = commit(state, decision, fingerprint)
                if isinstance(committed, CandidateState) and committed.status == 'running':
                    state = committed
                    continue
                return committed
            except MissingPrerequisite as exc:
                if _cancelled(host):
                    return _terminal(host, state, 'cancelled', 'cancelled')
                if blocker := _freshness_blocker(host, state, fingerprint, compact_limit):
                    return _terminal(host, state, 'blocked', blocker)
                if not state.note_recovery_refusal(exc.code, tool_id, recovery_scope):
                    blocker = ('candidate_schedule_time_unavailable' if
                               tool_id == 'native.scheduled_task' and exc.code == 'owner_schedule_time'
                               else 'candidate_prerequisite_unavailable')
                    return _terminal(host, state, 'blocked', blocker)
                state.prerequisite_feedback = exc.code
                state.prerequisite_retries = min(state.prerequisite_retries + 1, 2)
                _save(host, state, consume_decision=True, selected_decision=decision, projection_fingerprint=fingerprint)
                continue
            except ActionRejected as exc:
                if _cancelled(host):
                    return _terminal(host, state, 'cancelled', 'cancelled')
                if blocker := _freshness_blocker(host, state, fingerprint, compact_limit):
                    return _terminal(host, state, 'blocked', blocker)
                state.action_rejections[action_key] = {'tool': tool_id, 'reason': exc.code}
                _save(host, state, consume_decision=True, selected_decision=decision, projection_fingerprint=fingerprint)
                continue
            except DecisionSuperseded:
                continue
            except ReasoningReviewUnavailable as exc:
                if _cancelled(host):
                    return _terminal(host, state, 'cancelled', 'cancelled')
                return _terminal(host, state, 'blocked', 'candidate_provider_context_exceeded'
                                 if isinstance(exc, ReviewContextExceeded) else 'candidate_model_unavailable')
            except BudgetExhausted as exc:
                return _terminal(host, state, 'blocked', 'BudgetExhausted:' + str(exc))
            except Exception:
                return _terminal(host, state, 'blocked', unavailable)
        disposable = (tool_id == 'native.bash' and descriptor is not None
                      and descriptor.read_only is False
                      and (host.atomic_checkpoint is None or
                           (isinstance(host.disposable_atomic_session, str) and bool(host.disposable_atomic_session)))
                      and callable(host.authorize_disposable_tool) and callable(host.execute_disposable_tool))
        host_bash = (tool_id == 'native.bash' and not disposable and descriptor is not None
                     and descriptor.read_only is False and host.atomic_checkpoint is not None
                     and callable(host.authorize_host_bash) and callable(host.execute_host_bash))
        from .owner_mcp_effect_fence import UnreconciledMcpEffect
        mcp_write = (tool_id == WRITE_TOOL and descriptor is not None and descriptor.read_only is False
                     and descriptor.metadata.get('sensitive_content') is True
                     and host.atomic_checkpoint is not None and callable(host.execute_mcp_write))
        from .owner_tool_outcome import (PendingOwnerRead, accepts_pending_read, can_record_tool_outcome,
                                         is_tool_outcome)
        ordinary_read = host.observe_tool_outcomes and can_record_tool_outcome(descriptor)
        scoped_mcp_write = host.observe_tool_outcomes and mcp_write
        telegram_legacy_lookup = (mcp_write and host.atomic_checkpoint.telegram_origin
                                  and isinstance(args.get('tool_name'), str) and is_live_context(args['tool_name']))
        scoped_disposition = ordinary_read or scoped_mcp_write
        if (descriptor is None or getattr(getattr(descriptor, 'kind', None), 'value', '') != 'native'
                or (descriptor.read_only is not True and not (disposable or host_bash or mcp_write))):
            return _terminal(host, state, 'blocked', 'candidate_requires_read_only_native_tool')
        refusal = (host.atomic_checkpoint.execution_refusal(tool_id, args, context=host.context)
                   if state.evidence_sources and (scoped_disposition or telegram_legacy_lookup or
                      (host.observe_tool_outcomes and (host_bash or disposable))) else None)
        if refusal is not None:
            if _cancelled(host):
                return _terminal(host, state, 'cancelled', 'cancelled')
            if blocker := _freshness_blocker(host, state, fingerprint, compact_limit):
                return _terminal(host, state, 'blocked', blocker)
            rejected = {'tool': tool_id, 'reason': refusal}
            scope_key = ''
            if (refusal == PENDING_RESULT_OUTSTANDING and study_inputs is not None and prior is not None
                    and study_inputs.same_scope(state)):
                scope_key = state.study_assessment.get('scope_key', state.study_assessment.get('condition_key'))
                rejected.update(reason=READ_ALREADY_PENDING, scope_key=scope_key)
            action_key = proposal_key(decision, scope_key=scope_key)
            if action_key in state.action_rejections:
                return _terminal(host, state, 'blocked', 'candidate_repeated_rejected_action')
            state.action_rejections[action_key] = rejected
            _save(host, state, consume_decision=True, selected_decision=decision, projection_fingerprint=fingerprint)
            continue

        def permitted_action():
            if disposable:
                return host.authorize_disposable_tool(state.actor, tool_id, deepcopy(args)) is True
            if host_bash:
                return host.authorize_host_bash(state.actor, host.task.task_id, deepcopy(args)) is True
            return host.authorize_read(state.actor, tool_id, args) is True
        try:
            permitted = permitted_action()
        except Exception:
            permitted = False
        if not permitted:
            if _cancelled(host):
                return _terminal(host, state, 'cancelled', 'cancelled')
            if not scoped_disposition or _deadline_elapsed(host):
                reason = (MCP_NOT_DISPATCHED if tool_id in {READ_TOOL, WRITE_TOOL} and not scoped_disposition
                          else 'candidate_read_denied')
                return _terminal(host, state, 'blocked', reason)
            if not live_scope and (blocker := _freshness_blocker(host, state, fingerprint, compact_limit)):
                return _terminal(host, state, 'blocked', blocker)
            reason = (MCP_QUERY_REQUIRES_LIVE_CONTEXT if tool_id == READ_TOOL and unsupported_wrapper_query(args)
                      else READ_NOT_DISPATCHED)
            if not state.note_recovery_refusal(reason, tool_id, recovery_scope):
                return _terminal(host, state, 'blocked', 'candidate_read_denied')
            _save(host, state, consume_decision=True, selected_decision=decision, projection_fingerprint=fingerprint)
            continue
        if _cancelled(host):
            return _terminal(host, state, 'cancelled', 'cancelled')
        from .owner_named_skill import OWNER_NAMED_SKILL_TOOL_ID, read_reviewed_skill
        if tool_id == OWNER_NAMED_SKILL_TOOL_ID:
            if host.atomic_checkpoint is None or host.review_named_skill is None:
                return _terminal(host, state, 'blocked', 'candidate_read_denied')
            try:
                requested = host.review_named_skill(decision, fingerprint) is True
            except DecisionSuperseded:
                continue
            except ReasoningReviewUnavailable as exc:
                if _cancelled(host):
                    return _terminal(host, state, 'cancelled', 'cancelled')
                return _terminal(host, state, 'blocked', 'candidate_provider_context_exceeded'
                                 if isinstance(exc, ReviewContextExceeded) else 'candidate_model_unavailable')
            except BudgetExhausted as exc:
                return _terminal(host, state, 'blocked', 'BudgetExhausted:' + str(exc))
            if _cancelled(host):
                return _terminal(host, state, 'cancelled', 'cancelled')
            if blocker := _freshness_blocker(host, state, fingerprint, compact_limit):
                return _terminal(host, state, 'blocked', blocker)
            if not requested:
                if not state.note_recovery_refusal(READ_NOT_DISPATCHED, tool_id, recovery_scope):
                    return _terminal(host, state, 'blocked', 'candidate_read_denied')
                _save(host, state, consume_decision=True, selected_decision=decision, projection_fingerprint=fingerprint)
                continue
        if mcp_write and host.review_mcp_operation is not None:
            key = proposal_key(decision, scope_key=recovery_scope)
            if key in state.action_rejections:
                return _terminal(host, state, 'blocked', 'candidate_repeated_rejected_action')
            try:
                reviewed = host.review_mcp_operation(decision, fingerprint) is True
                reason = MCP_OPERATION_NOT_AUTHORIZED
            except DecisionSuperseded:
                continue
            except ReasoningReviewUnavailable:
                reviewed, reason = False, MCP_OPERATION_REVIEW_UNAVAILABLE
            except BudgetExhausted as exc:
                return _terminal(host, state, 'blocked', 'BudgetExhausted:' + str(exc))
            if _cancelled(host):
                return _terminal(host, state, 'cancelled', 'cancelled')
            if blocker := _freshness_blocker(host, state, fingerprint, compact_limit):
                return _terminal(host, state, 'blocked', blocker)
            if not reviewed:
                state.action_rejections[key] = {'tool': tool_id, 'reason': reason, 'scope_key': recovery_scope}
                _save(host, state, consume_decision=True, selected_decision=decision, projection_fingerprint=fingerprint)
                continue
        if (ordinary_read and study_inputs is not None and host.study_read_refusal is not None
                and study_inputs.same_scope(state) and prior is not None
                and (prior['status'] in {'waiting', 'stagnant'}
                     or set(prior['evidence_refs']) & study_inputs.pending_refs)):
            try:
                reason = host.study_read_refusal(state.actor, tool_id, args, study_inputs, prior)
            except (TypeError, ValueError, KeyError):
                return _terminal(host, state, 'blocked', 'candidate_retry_policy_unavailable')
            if reason is not None:
                if _cancelled(host):
                    return _terminal(host, state, 'cancelled', 'cancelled')
                if reason not in STUDY_READ_REFUSALS:
                    return _terminal(host, state, 'blocked', 'candidate_retry_policy_unavailable')
                if blocker := _freshness_blocker(host, state, fingerprint, compact_limit):
                    return _terminal(host, state, 'blocked', blocker)
                study_scope = state.study_assessment.get('scope_key', state.study_assessment.get('condition_key'))
                action_key = proposal_key(decision, scope_key=study_scope)
                state.action_rejections.setdefault(action_key, {'tool': tool_id, 'reason': reason,
                                                                'scope_key': study_scope})
                _save(host, state, consume_decision=True, selected_decision=decision, projection_fingerprint=fingerprint)
                continue
        if not _mark_steering_included(host, decision, fingerprint):
            return _terminal(host, state, 'blocked', 'candidate_steering_unavailable')
        action_id = 'tool-' + uuid4().hex
        try:
            amounts = {'actions': 1, 'model_calls': 0, 'input_tokens': 0, 'output_tokens': 0}
            if host.atomic_checkpoint is None:
                budget = host.budgets.load(state.task_id)
                host.budgets.reserve(state.task_id, expected_revision=budget.revision, reservation_id=action_id,
                    kind='tool', amounts=amounts, now_ms=host.now_ms())
            else:
                host.atomic_checkpoint.reserve(expected_version=host.atomic_checkpoint.version,
                    reservation_id=action_id, kind='tool', amounts=amounts, now_ms=host.now_ms(),
                    tool_id=tool_id, arguments=args, selected_decision=decision,
                    projection_fingerprint=fingerprint)
            state.inflight = action_id
            _save(host, state)
        except (BudgetExhausted, ValueError, KeyError) as exc:
            return _terminal(host, state, 'blocked', type(exc).__name__ + ':' + str(exc))
        if _cancelled(host):
            return _terminal(host, state, 'cancelled', 'cancelled')
        # Re-check revocation at dispatch; native tool invocation applies its own
        # validation/context but does not substitute for host authorization.
        try:
            permitted = permitted_action()
        except Exception:
            permitted = False
        if not permitted:
            if not scoped_disposition or _deadline_elapsed(host):
                return _terminal(host, state, 'blocked', 'candidate_read_denied')
            _settle_scoped_outcome(host, state, tool_id=tool_id, arguments=args,
                observation={'status': 'denied', 'reason': 'not_dispatched'}, undispatched=True)
            continue
        blocker = '' if live_scope else _freshness_blocker(host, state, fingerprint, compact_limit)
        if blocker:
            if not scoped_disposition or host.authorize_source(state.actor, state.goal_source) is not True:
                return _terminal(host, state, 'blocked', blocker)
            _settle_scoped_outcome(host, state, tool_id=tool_id, arguments=args,
                observation={'status': 'denied', 'reason': blocker}, undispatched=True)
            continue
        if _cancelled(host):
            return _terminal(host, state, 'cancelled', 'cancelled')
        if _deadline_elapsed(host):
            return _terminal(host, state, 'blocked', 'candidate_deadline_exceeded')
        if host.atomic_checkpoint is not None and not host.atomic_checkpoint.check_claim(
                action_id, 'tool', tool_id=tool_id, arguments=args):
            return _terminal(host, state, 'blocked', 'candidate_claim_unavailable')
        private_digest = None
        mcp_readback = None
        # The read-only outcome contract excludes staged effects, and the
        # dispatch checks above bind this attempt to the authorized claim.
        read_wait = getattr(host.context, 'owner_read_wait', nullcontext) if ordinary_read else nullcontext
        from .owner_calendar import OWNER_CALENDAR_TOOL_ID
        from .owner_household_context import HOUSEHOLD_TOOL_ID
        from .owner_integration_inventory import INVENTORY_TOOL_ID
        from .owner_calendar_edit import OWNER_CALENDAR_EDIT_TOOL_ID
        from .owner_gmail_search import (OWNER_GMAIL_SEARCH_TOOL_ID, gmail_search_credential_advanced,
                                        is_gmail_reconnect_result, owner_gmail_search_authority)
        from .owner_outlook import OWNER_OUTLOOK_TOOL_ID
        gmail_search = tool_id == OWNER_GMAIL_SEARCH_TOOL_ID
        gmail_authority = (owner_gmail_search_authority(
            state.actor, args, context=host.context.tool_execution_context(host.task))
                           if gmail_search else None)
        gmail_acquisition = getattr(host.context, 'owner_gmail_acquisition', None) if gmail_search else None
        if tool_id == OWNER_NAMED_SKILL_TOOL_ID:
            try:
                with read_wait():
                    payload = read_reviewed_skill(args, context=host.context.tool_execution_context(host.task))
                result = {'status': 'success', 'result': payload}
            except Exception:
                result = {'status': 'failed', 'result': None}
        elif tool_id == OWNER_KNOWLEDGE_TOOL_ID:
            from .owner_private_knowledge_read import PrivateKnowledgeRead
            try:
                private = host.read_private_knowledge()
                if (type(private) is not PrivateKnowledgeRead or not isinstance(private.observation, dict)
                        or not isinstance(private.binding_digest, str) or len(private.binding_digest) != 64
                        or any(ch not in '0123456789abcdef' for ch in private.binding_digest)):
                    raise ValueError('private_read_invalid')
                private_digest = private.binding_digest
                result = {'status': 'success', 'result': deepcopy(private.observation)}
            except Exception:
                result = {'status': 'failed', 'result': None}
        elif mcp_write:
            try:
                result = {'status': 'success', 'result': host.execute_mcp_write(state.actor, deepcopy(args), action_id)}
            except UnreconciledMcpEffect:
                if _cancelled(host):
                    return _terminal(host, state, 'cancelled', 'cancelled')
                if not scoped_mcp_write and not (telegram_legacy_lookup and snapshot_granted(
                        host.context.owner_mcp_service, state.actor, args)):
                    return _terminal(host, state, 'blocked', MCP_RECONCILIATION_REQUIRED)
                _settle_scoped_outcome(host, state, tool_id=tool_id, arguments=args, undispatched=True,
                    observation=RECONCILIATION_DENIAL)
                continue
            except Exception:
                if _cancelled(host):
                    return _terminal(host, state, 'cancelled', 'cancelled')
                if not scoped_mcp_write:
                    return _terminal(host, state, 'blocked', 'candidate_mcp_effect_unconfirmed')
                result = {'status': 'failed', 'result': {'status': 'unconfirmed', 'reason': 'effect_unconfirmed'}}
        elif (tool_id in MCP_TOOLS | {HOUSEHOLD_TOOL_ID, INVENTORY_TOOL_ID, OWNER_CALENDAR_TOOL_ID, OWNER_CALENDAR_EDIT_TOOL_ID,
                                     OWNER_GMAIL_SEARCH_TOOL_ID, OWNER_OUTLOOK_TOOL_ID}
              or ordinary_read and accepts_pending_read(descriptor)):
            # Keep provider details outside generic result events, memory and telemetry.
            if host.atomic_checkpoint is None or descriptor.metadata.get('sensitive_content') is not True:
                return _terminal(host, state, 'blocked', 'candidate_private_read_unavailable')
            try:
                with read_wait():
                    if tool_id == READ_TOOL and host.execute_mcp_read is not None:
                        payload, mcp_readback = host.execute_mcp_read(deepcopy(args), action_id)
                    else:
                        payload = ToolInvocationService(context=host.context, task=host.task).execute_or_raise(tool_id, args)
            except Exception:
                if (tool_id == OWNER_GMAIL_SEARCH_TOOL_ID and host.pause_gmail_acquisition is not None
                        and host.pause_gmail_acquisition(args)):
                    return state
                if _cancelled(host):
                    return _terminal(host, state, 'cancelled', 'cancelled')
                if not ordinary_read:
                    return _terminal(host, state, 'blocked', 'candidate_private_read_unavailable')
                result = {'status': 'failed', 'result': {'status': 'failed', 'reason': 'read_unavailable'}}
            else:
                result = {'status': 'success', 'result': payload}
        elif disposable:
            try:
                result = host.execute_disposable_tool(state.actor, tool_id, deepcopy(args))
                if (not isinstance(result, dict) or result.get('status') not in {'success', 'failed'}
                        or not isinstance(result.get('result'), dict)):
                    raise ValueError('invalid_disposable_result')
            except Exception:
                # An effect may have occurred. Retain the in-flight marker and
                # reservation rather than settling or replaying unknown work.
                return _terminal(host, state, 'blocked', 'candidate_disposable_effect_unconfirmed')
        elif host_bash:
            try:
                result = {'status': 'success', 'result': host.execute_host_bash(state.actor, deepcopy(args), action_id)}
            except Exception:
                # A process may have started. Preserve the durable dispatch
                # marker and reservation for explicit recovery, never replay.
                return _terminal(host, state, 'blocked', 'candidate_host_bash_effect_unconfirmed')
        else:
            with read_wait():
                result = ToolInvocationService(context=host.context, task=host.task).invoke(
                    tool_id, args, call_id=action_id, protect_diagnostics=ordinary_read)
        if host.atomic_checkpoint is None:
            budget = host.budgets.load(state.task_id)
            revision = budget.revision
            budget.settle(action_id, outcome='success' if result.get('status') == 'success' else 'failure')
            host.budgets.save(state.task_id, budget, expected_revision=revision)
        # Retain the in-flight marker until the verified observation and its
        # source reference are checkpointed. A crash after settlement must not
        # silently repeat the read or discard its result on resume.
        if _cancelled(host):
            if (tool_id == OWNER_GMAIL_SEARCH_TOOL_ID and host.pause_gmail_acquisition is not None
                    and host.pause_gmail_acquisition(args)):
                return state
            return _terminal(host, state, 'cancelled', 'cancelled')
        if gmail_acquisition is not None and gmail_acquisition.record_access_change():
            return _terminal(host, state, 'blocked', 'candidate_read_revoked')
        # Safe reconnect diagnostics still go through exact receipt and owner
        # validation. A failed command never grants another tool call.
        reconnect_receipt = (mcp_write and result.get('status') == 'success'
                             and is_reconnect_receipt(result.get('result')))
        # Failed Gmail renewal removes the account's labels from the projection.
        # Record only the content-free diagnostic under the current claim. The
        # next decision builds and authorizes a fresh projection before delivery.
        gmail_reconnect = (host.atomic_checkpoint is not None and tool_id == OWNER_GMAIL_SEARCH_TOOL_ID
                           and result.get('status') == 'success' and is_gmail_reconnect_result(result.get('result')))
        pending_correlation = None
        from .integration_diagnostics import automatic_maintenance_matches, valid_receipt
        from .owner_gmail import OWNER_GMAIL_TOOL_ID

        # This exact credential operation can invalidate historical context
        # while the provider result is in flight. Settle its scope-validated
        # receipt, then rebuild the projection before the next model decision.
        count_result = result.get('result')
        count_diagnostic = count_result.get('diagnostic') if isinstance(count_result, dict) else None
        gmail_maintenance = (tool_id == OWNER_GMAIL_TOOL_ID and result.get('status') == 'success'
                            and valid_receipt(count_diagnostic)
                            and (automatic_maintenance_matches(count_result)
                                 or (count_diagnostic['phase'] == 'preflight'
                                     and count_diagnostic['disposition'] == 'reconnect_required')))
        # Search can renew the same scope while acquiring mail. Older diagnostics
        # then drop out of the projection. Settle only the revalidated read and
        # let the next planner decision use current context.
        gmail_search_renewed = (gmail_search and result.get('status') == 'success'
                                and gmail_search_credential_advanced(gmail_authority, result.get('result')))
        if ordinary_read and accepts_pending_read(descriptor) and type(result.get('result')) is PendingOwnerRead:
            pending_correlation = result['result'].correlation
            result = {'status': 'success', 'result': {'status': 'pending', 'reason': 'pending'}}
        failure = None
        if scoped_mcp_write and is_tool_outcome(result.get('result')):
            failure = result['result']
        elif result.get('status') != 'success':
            from .owner_web import web_failure_observation
            failure = web_failure_observation(tool_id, result)
            if failure is None and ordinary_read:
                failure = ({'status': 'pending', 'reason': 'pending'} if result.get('status') == 'waiting'
                           else {'status': 'failed', 'reason': 'read_unavailable'})
            if failure is not None:
                result = {**result, 'result': failure}

        def may_record():
            if scoped_disposition and is_tool_outcome(result.get('result')):
                # A content-free receipt grants no source access. The exact
                # owner and action claim still fence its settlement.
                return host.authorize_source(state.actor, state.goal_source) is True
            return reconnect_receipt or permitted_action()

        try:
            permitted = may_record()
        except Exception:
            permitted = False
        if not permitted:
            if not ordinary_read or host.authorize_source(state.actor, state.goal_source) is not True:
                return _terminal(host, state, 'blocked', 'candidate_read_revoked')
            _settle_scoped_outcome(host, state, tool_id=tool_id, arguments=args,
                observation={'status': 'incomplete', 'reason': 'candidate_evidence_access_unverified'})
            continue
        blocker = ('' if live_scope or gmail_reconnect or gmail_maintenance or gmail_search_renewed
                   else _freshness_blocker(host, state, fingerprint, compact_limit))
        if blocker:
            if not ordinary_read or host.authorize_source(state.actor, state.goal_source) is not True:
                return _terminal(host, state, 'blocked', blocker)
            _settle_scoped_outcome(host, state, tool_id=tool_id, arguments=args,
                observation={'status': 'incomplete', 'reason': blocker})
            continue
        payload = result.get('result')
        if result.get('status') != 'success' and failure is None:
            return _terminal(host, state, 'blocked', 'candidate_tool_failed_or_waiting')
        # Tool-specific coverage/partial semantics must be verified by the host;
        # this prototype only accepts a deliberately explicit fixture contract.
        try:
            complete = (isinstance(payload, dict) and
                (payload.get('candidate_complete') is True if host.validate_observation is None
                 else host.validate_observation(state.actor, tool_id, deepcopy(args), deepcopy(payload)) is True))
        except Exception:
            complete = False
        if not complete:
            if not ordinary_read:
                return _terminal(host, state, 'blocked', 'candidate_observation_incomplete')
            payload = {'status': 'incomplete', 'reason': 'invalid_result'}
            result = {'status': 'failed', 'result': payload}
        # Validation may itself perform I/O. Its success does not preserve the
        # authority, deadline, cancellation or earlier evidence state that was
        # checked before it began. Recheck before recording an observation.
        if _cancelled(host):
            return _terminal(host, state, 'cancelled', 'cancelled')
        if _deadline_elapsed(host):
            return _terminal(host, state, 'blocked', 'candidate_deadline_exceeded')
        try:
            permitted = may_record()
        except Exception:
            permitted = False
        if not permitted:
            if not ordinary_read or host.authorize_source(state.actor, state.goal_source) is not True:
                return _terminal(host, state, 'blocked', 'candidate_read_revoked')
            _settle_scoped_outcome(host, state, tool_id=tool_id, arguments=args,
                observation={'status': 'incomplete', 'reason': 'candidate_evidence_access_unverified'})
            continue
        blocker = ('' if live_scope or gmail_reconnect or gmail_maintenance or gmail_search_renewed
                   else _freshness_blocker(host, state, fingerprint, compact_limit))
        if blocker:
            if not ordinary_read or host.authorize_source(state.actor, state.goal_source) is not True:
                return _terminal(host, state, 'blocked', blocker)
            _settle_scoped_outcome(host, state, tool_id=tool_id, arguments=args,
                observation={'status': 'incomplete', 'reason': blocker})
            continue
        if is_tool_outcome(payload) and scoped_disposition:
            _settle_scoped_outcome(host, state, tool_id=tool_id, arguments=args, observation=payload,
                pending_correlation=pending_correlation)
            continue
        try:
            ref = (host.record_private_knowledge(state.actor, tool_id, deepcopy(args), deepcopy(result), private_digest)
                   if private_digest is not None else
                   host.record_evidence(state.actor, result) if host.record_bound_observation is None
                   else host.record_bound_observation(state.actor, tool_id, deepcopy(args), deepcopy(result)))
        except Exception:
            return _terminal(host, state, 'blocked', 'candidate_evidence_recording_unavailable')
        if not isinstance(ref, str) or not ref.strip() or ref == state.goal_source or ref in state.evidence_sources:
            return _terminal(host, state, 'blocked', 'candidate_evidence_reference_invalid')
        if host.atomic_checkpoint is not None:
            extra = ({'knowledge_snapshot_digest': private_digest,
                      'cancellation_checker': host.context.cancellation_checker} if private_digest is not None else {})
            if disposable:
                host.atomic_checkpoint.settle_dojo_bash(expected_version=host.atomic_checkpoint.version,
                    reservation_id=action_id, arguments=args, evidence_ref=ref, observation=payload,
                    session_id=host.disposable_atomic_session, context=host.context)
            elif host_bash:
                host.atomic_checkpoint.settle_host_bash_return(expected_version=host.atomic_checkpoint.version,
                    reservation_id=action_id, arguments=args, evidence_ref=ref,
                    authorize=host.authorize_host_bash, cancellation_checker=host.context.cancellation_checker)
            elif mcp_write:
                saved = host.atomic_checkpoint.settle_mcp_write(expected_version=host.atomic_checkpoint.version,
                    reservation_id=action_id, arguments=args, evidence_ref=ref, observation=payload, context=host.context,
                    selected_decision=decision, projection_fingerprint=fingerprint)
                state = saved.state
                if state.status != 'running':
                    return state
                continue
            else:
                if (tool_id in {INVENTORY_TOOL_ID, CONNECTION_TOOL, OWNER_CALENDAR_EDIT_TOOL_ID} or mcp_readback is not None
                        or gmail_acquisition is not None or gmail_search_renewed):
                    extra['read_context'] = host.context
                if mcp_readback is not None:
                    extra['mcp_readback'] = mcp_readback
                saved = host.atomic_checkpoint.settle_read(expected_version=host.atomic_checkpoint.version,
                    reservation_id=action_id, tool_id=tool_id, arguments=args, evidence_ref=ref, observation=payload, **extra)
                if saved.state.status != 'running':
                    return saved.state
        state.evidence_sources.append(ref)
        if (state.prerequisite_feedback in {'owner_clock', 'owner_schedule_time'} and tool_id == 'native.owner_clock'
                or state.prerequisite_feedback == 'owner_schedules' and tool_id == 'native.owner_schedules'):
            state.prerequisite_feedback = ''
        # Reading one source does not establish that the prior answer was
        # supported. Preserve the generic feedback until a terminal outcome.
        state.inflight = ''
        _save(host, state)
    return state
