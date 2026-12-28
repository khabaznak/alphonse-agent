"""Read-only, bounded and sanitized owner activity from claim-bound checkpoints."""
from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import date, datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from alphonse.agent_v2.accounts import exact_gmail_label_id, valid_gmail_label_name
from alphonse.agent_v2.core.inference.models import RESPONSE_PARSE_STAGES
from alphonse.agent_v2.core.messages.sqlite_queue import finalized_owner_history_matches
from alphonse.agent_v2.core.messages.claim_fence import ClaimReceipt
from alphonse.agent_v2.core.messages.experimental_claim_checkpoint import _claim_digest
from .owner_atomic_checkpoint import observation_digest, _decision_digest
from .owner_failure_diagnostics import public_failure_code
from .owner_gmail import OWNER_GMAIL_TOOL_ID, owner_gmail_failure_message
from .owner_outlook import OWNER_OUTLOOK_TOOL_ID, owner_outlook_failure_message
from .owner_gmail_search import OWNER_GMAIL_SEARCH_TOOL_ID
from .owner_household_context import HOUSEHOLD_TOOL_ID
from .owner_integration_inventory import INVENTORY_TOOL_ID, inventory_arguments
from .owner_disposable_handoff import OWNER_DISPOSABLE_HANDOFF_TOOL_ID
from .owner_reminder_create import OWNER_REMINDER_CREATE_TOOL_ID, REMINDER_REJECTION
from .owner_schedule_cancel import valid_cancel_locked
from .owner_schedule_create import SCHEDULED_TASK_TOOL_ID, valid_schedule_locked
from .owner_schedule_origin import verified_schedule_origin_locked
from .owner_web import WEB_TOOL_IDS, is_web_failure_observation
from .owner_tool_outcome import (denied_read_sources, device_state_guidance, is_tool_outcome, scoped_read_source,
                                 valid_calendar_outcome_scope, valid_pending_correlation)
from .study import valid_study_checkpoint
from .candidate_decision_policy import ACTIVITY_INTENTS
from .owner_mcp import CONNECTION_TOOL, WRITE_TOOL, connection_grant, valid_tool_result
from .prerequisite import RECOVERY_REFUSALS, QUESTION_AUTHORITY_CHANGED, QUESTION_PROPOSAL, QUESTION_REFUSALS

_LABELS = {
    'native.search_memory': 'Searched conversation history',
    'native.read_memory_source': 'Read a conversation source',
    'native.web_search': 'Searched the web',
    'native.web_fetch': 'Read a web source',
    'native.bash': 'Local command',
    'native.owner_clock': 'Checked the clock',
    'native.owner_schedules': 'Checked schedules',
    SCHEDULED_TASK_TOOL_ID: 'Schedule change',
    HOUSEHOLD_TOOL_ID: 'Checked household settings',
    INVENTORY_TOOL_ID: 'Read enabled integration settings',
    'native.owner_gmail_unread': 'Checked unread mail',
    OWNER_OUTLOOK_TOOL_ID: 'Checked Outlook Inbox',
    OWNER_GMAIL_SEARCH_TOOL_ID: 'Searched Gmail',
    'native.owner_calendar_agenda': 'Checked Google Calendar',
    'native.skill_catalog': 'Checked available skills',
    'native.owner_named_skill': 'Checked a named skill',
    OWNER_REMINDER_CREATE_TOOL_ID: 'Checked the reminder request',
    OWNER_DISPOSABLE_HANDOFF_TOOL_ID: 'Requested a Codex handoff',
    CONNECTION_TOOL: 'MCP connection check',
}

# These describe the recorded tool, not the assistant's purpose or its effect.
_TOOL_KINDS = {
    'native.search_memory': 'conversation_search',
    'native.read_memory_source': 'conversation_source',
    'native.web_search': 'web_search',
    'native.web_fetch': 'web_source',
    'native.bash': 'local_command',
    'native.owner_clock': 'clock',
    'native.owner_schedules': 'schedules',
    SCHEDULED_TASK_TOOL_ID: 'schedule_change',
    HOUSEHOLD_TOOL_ID: 'household_context',
    INVENTORY_TOOL_ID: 'integration_settings',
    'native.owner_gmail_unread': 'mail',
    OWNER_OUTLOOK_TOOL_ID: 'mail',
    OWNER_GMAIL_SEARCH_TOOL_ID: 'mail_search',
    'native.owner_calendar_agenda': 'calendar',
    'native.skill_catalog': 'skills',
    'native.owner_named_skill': 'named_skill',
    OWNER_REMINDER_CREATE_TOOL_ID: 'reminder',
    OWNER_DISPOSABLE_HANDOFF_TOOL_ID: 'worker_handoff',
    CONNECTION_TOOL: 'mcp_connection',
}

_HANDOFF_OUTCOMES = {
    'accepted': 'Worker accepted; result pending',
    'completed': 'Worker result verified',
    'failed': 'Worker reported a failure',
    'blocked': 'Handoff blocked',
    'unknown': 'Handoff unconfirmed',
}


def _handoff_status(item: dict) -> str:
    observation = item.get('handoff_observation')
    if (isinstance(observation, dict) and isinstance(observation.get('status'), str)
            and observation['status'] in _HANDOFF_OUTCOMES
            and item.get('observation_sha256') == observation_digest(observation)):
        return observation['status']
    return 'unknown'


def _reminder_rejected(item: dict) -> bool:
    return (item.get('arguments') == {} and item.get('reminder_rejection') == REMINDER_REJECTION
            and item.get('observation_sha256') == observation_digest(REMINDER_REJECTION))

_WEB_FAILURE_DETAILS = {
    'searxng_timeout': 'timeout',
    'searxng_http_error': 'http_error',
    'searxng_invalid_json': 'invalid_response',
    'searxng_upstream_unavailable': 'upstream_search_failed',
    'web_fetch_timeout': 'timeout',
    'web_fetch_http_error': 'http_error',
    'web_fetch_unresolvable_host': 'unresolvable_host',
    'web_fetch_output_too_large': 'output_too_large',
    'web_fetch_output_invalid': 'invalid_response',
}


def _pending_intent(actor: str, task_id: str, state: dict, pending: object, marker: object) -> str | None:
    """Return only a bounded, action-bound model intention, never raw text."""
    keys = {'schema_version', 'actor', 'task_id', 'reservation_id', 'tool_id',
            'claim_digest', 'decision_sha256', 'projection_sha256', 'intent', 'usage', 'selection'}
    if (not isinstance(marker, dict) or set(marker) != keys
            or type(marker['schema_version']) is not int or marker['schema_version'] != 1
            or not isinstance(pending, dict) or pending.get('kind') != 'tool'
            or state.get('status') != 'running' or not isinstance(state.get('inflight'), str)
            or not state['inflight'] or state['inflight'] != pending.get('reservation_id')
            or marker['reservation_id'] != pending.get('reservation_id')
            or marker['tool_id'] != pending.get('tool_id')
            or not isinstance(pending.get('arguments'), dict)
            or marker['claim_digest'] != pending.get('claim_digest')
            or marker['actor'] != actor or marker['task_id'] != task_id
            or not isinstance(marker['intent'], str) or marker['intent'] not in ACTIVITY_INTENTS
            or any(not isinstance(marker[key], str) or re.fullmatch(r'[0-9a-f]{64}', marker[key]) is None
                   for key in ('claim_digest', 'decision_sha256', 'projection_sha256'))):
        return None
    selection = marker['selection']
    if (not isinstance(selection, dict)
            or set(selection) != {'reservation_id', 'claim_digest', 'decision_sha256', 'projection_sha256'}
            or not isinstance(selection['reservation_id'], str) or not selection['reservation_id']
            or any(selection[key] != marker[key]
                   for key in ('claim_digest', 'decision_sha256', 'projection_sha256'))):
        return None
    usage = marker['usage']
    if (usage is not None and (not isinstance(usage, dict)
            or set(usage) != {'input_tokens', 'output_tokens'}
            or any(value is not None and (type(value) is not int or value < 0) for value in usage.values()))):
        return None
    decision = {'kind': 'tool', 'tool_id': pending['tool_id'], 'arguments': pending['arguments'],
                'text': None, 'activity_intent': marker['intent']}
    if usage is not None:
        decision['usage'] = usage
    try:
        if _decision_digest(decision) != marker['decision_sha256']:
            return None
    except (TypeError, ValueError):
        return None
    return marker['intent']


def _active_claim(conn, task_id: str, actor: str) -> ClaimReceipt | None:
    """Find the current unexpired processing claim for the owner turn."""
    try:
        row = conn.execute('''SELECT user_id,status,lease_owner,claim_generation,lease_expires_at
                              FROM v2_inbound_messages WHERE message_id=?''', (task_id,)).fetchone()
        if row is None or row['user_id'] != actor or row['status'] != 'processing':
            return None
        expiry = datetime.fromisoformat(row['lease_expires_at'])
        if expiry.tzinfo is None or expiry <= datetime.now(timezone.utc):
            return None
        return ClaimReceipt(task_id, actor, row['lease_owner'], row['claim_generation'])
    except (sqlite3.Error, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return None


def _claim_matches_marker(claim: ClaimReceipt | None, marker: object) -> bool:
    return claim is not None and isinstance(marker, dict) and marker.get('claim_digest') == _claim_digest(claim)


_SCOPED_OUTCOMES = {
    'denied': ('not_dispatched', 'The tool did not run because its prerequisites or access checks did not pass'),
    'pending': ('source_pending', 'Source reported a pending result'),
    'failed': ('source_failed', 'The check failed'),
    'incomplete': ('source_incomplete', 'The check returned an incomplete result'),
    'unconfirmed': ('effect_unconfirmed', 'The action may have run. Its effect is unconfirmed'),
    'withheld': ('source_withheld', 'Earlier evidence is unavailable'),
}


def _scoped_outcome(item: dict) -> str | None:
    outcome = item.get('tool_outcome')
    if not (is_tool_outcome(outcome) and isinstance(item.get('arguments'), dict)
            and item.get('observation_sha256') == observation_digest(outcome)):
        return None
    status = outcome['status']
    fields = {'actor', 'tool_id', 'arguments', 'observation_sha256', 'tool_outcome'}
    if status == 'pending' and valid_pending_correlation(item.get('pending_correlation')):
        fields.add('pending_correlation')
    if status == 'withheld':
        fields.add('withheld_observation_sha256')
    if valid_calendar_outcome_scope(item.get('tool_id'), item.get('source_scope_sha256')):
        fields.add('source_scope_sha256')
    return status if set(item) == fields else None


def _reported_pending(item: dict) -> bool:
    return _scoped_outcome(item) == 'pending'


def _recent_read_progress(conn, actor: str, refs: list, observations: dict, state: dict) -> str | None:
    """Expose only recent public-read status; an older receipt may be superseded."""
    if not refs or state.get('status') != 'running':
        return None
    ref = refs[-1]
    item = observations[ref]
    if _reported_pending(item) and scoped_read_source(conn, actor, item) != 'withheld':
        return 'source_pending'
    study = state.get('study_assessment')
    if not study or not valid_study_checkpoint(study, refs) or study['invalid_output']:
        return None
    assessment = study.get('assessment')
    web = item.get('web_observation')
    if (assessment and assessment['status'] == 'stagnant' and assessment['basis'] == 'unchanged'
            and ref in assessment['evidence_refs'] and isinstance(item.get('tool_id'), str)
            and item['tool_id'] in WEB_TOOL_IDS and isinstance(web, dict)
            and item.get('observation_sha256') == observation_digest(web)):
        return 'unchanged'
    return None


def _gmail_scope(item: dict) -> dict[str, str]:
    """Use only the recorded provider scope for an observed search."""
    mail = item.get('gmail_search_observation')
    if (not isinstance(mail, dict) or mail.get('status') not in ('complete', 'partial')
            or item.get('observation_sha256') != observation_digest(mail)):
        return {}
    authority = mail.get('authority')
    if not isinstance(authority, dict) or not authority.get('grant_id'):
        return {}
    resource = authority.get('resource', 'INBOX')
    name = authority.get('label_name')
    if resource == 'INBOX' and name is None:
        return {'gmail_label': 'Inbox'}
    if resource != 'INBOX' and exact_gmail_label_id(resource) and valid_gmail_label_name(name):
        return {'gmail_label': name}
    return {}


def _connection_status(conn, actor, item, service, *, acknowledged):
    observation = item.get('mcp_observation')
    arguments = item.get('arguments')
    if (not valid_tool_result(CONNECTION_TOOL, observation, arguments=arguments)
            or item.get('observation_sha256') != observation_digest(observation)):
        return None
    if not acknowledged and not connection_grant(service, actor, arguments, connection=conn):
        return 'withheld'
    return observation['status']


_SCHEDULE_OUTCOMES = {
    'once': 'Saved a one-time task',
    'daily': 'Saved a daily task',
    'cancelled': 'Cancelled a task',
    'logged': 'Recorded a completion',
    'already_logged': 'Completion was already recorded',
}


def _schedule_change(conn, task, item):
    """Read the committed effect in this transaction. Never expose the task text or ID."""
    args = item.get('arguments')
    receipt = item.get('schedule_observation')
    if (item.get('actor') != task.user or not isinstance(args, dict) or not isinstance(receipt, dict)
            or item.get('observation_sha256') != observation_digest(receipt)):
        return None
    operation = args.get('operation', 'create')
    if operation == 'cancel':
        if valid_cancel_locked(conn, task.user, args, receipt, task=task):
            return {'action': 'cancelled', 'execution_may_have_started': receipt['execution_may_have_started']}
        return None
    if not valid_schedule_locked(conn, task.user, args, receipt, task=task, historical=True):
        return None
    if operation == 'retire':
        return {'action': 'cancelled', 'execution_may_have_started': False}
    if operation == 'revise':
        row = verified_schedule_origin_locked(conn, receipt['replacement_id'])
        return {'action': 'once', 'run_at': receipt['run_at'], 'timezone': row['timezone'],
                'status': row['status']} if row else None
    if operation == 'record_completion':
        try:
            day = date.fromisoformat(receipt['completed_on']).isoformat()
        except (TypeError, ValueError):
            return None
        return {'action': 'logged' if receipt['created'] else 'already_logged', 'completed_on': day}
    row = verified_schedule_origin_locked(conn, receipt['id'])
    if operation != 'create' or row is None or row['status'] not in {'active', 'paused', 'completed', 'cancelled', 'failed'}:
        return None
    try:
        zone = ZoneInfo(row['timezone'])
    except (ZoneInfoNotFoundError, TypeError, ValueError):
        return None
    return {'action': receipt.get('recurrence', 'once'), 'run_at': receipt['run_at'],
            'timezone': zone.key, 'status': row['status']}


def _activity(conn, actor: str, refs: list, observations: dict, pending: object, *,
              task_id: str = '', state: dict | None = None, intent_marker: object = None,
              live: bool = False, connection_statuses: dict | None = None, schedule_changes=None) -> dict:
    """Summarize retained observations without interpreting arguments or output.

    A reservation can survive interruption and is not evidence of execution.
    A process exit code is not evidence that any intended effect occurred.
    """
    latest = None
    unconfirmed_effect_count = 0
    outcome_counts = {}
    for ref in refs:
        item = observations[ref]
        if not isinstance(item, dict) or item.get('actor') != actor:
            raise ValueError('owner_work_log_unavailable')
        tool = item.get('tool_id')
        kind = _TOOL_KINDS.get(tool, 'other') if isinstance(tool, str) else 'other'
        outcome, effects = 'recorded', 'not_reported'
        scoped = _scoped_outcome(item)
        if scoped:
            source = scoped_read_source(conn, actor, item)
            if source == 'withheld':
                scoped = 'withheld'
            if scoped == 'withheld' and tool != CONNECTION_TOOL:
                kind = {'calendar': 'calendar', 'gmail': 'gmail', 'outlook': 'outlook',
                        'mcp': 'approved_integration', 'conversation': 'conversation_source'}.get(source, 'other')
            elif tool == 'native.owner_calendar_agenda' and source != 'calendar':
                kind = 'other'
            elif tool == WRITE_TOOL and scoped == 'denied':
                kind = 'mcp_tool'
            outcome = _SCOPED_OUTCOMES[scoped][0]
            if scoped == 'unconfirmed':
                unconfirmed_effect_count += 1
                effects = 'unconfirmed'
        elif tool == SCHEDULED_TASK_TOOL_ID:
            change = (schedule_changes or {}).get(ref)
            if change:
                outcome, effects = change['action'], 'verified'
            else:
                outcome, effects = 'effect_unconfirmed', 'unconfirmed'
                unconfirmed_effect_count += 1
        elif tool == CONNECTION_TOOL:
            outcome = {'complete': 'recorded', 'unavailable': 'source_failed',
                       'withheld': 'source_withheld'}.get((connection_statuses or {}).get(ref), 'unknown')
        elif tool == 'native.bash':
            unconfirmed_effect_count += 1
            effects, outcome = 'unconfirmed', 'unknown'
            shell = item.get('host_bash_observation')
            if isinstance(shell, dict):
                if shell.get('timed_out') is True:
                    outcome = 'timed_out'
                elif shell.get('cancelled') is True:
                    outcome = 'interrupted'
                elif type(shell.get('exit_code')) is int and -255 <= shell['exit_code'] <= 255:
                    outcome = 'exit_zero' if shell['exit_code'] == 0 else 'exit_nonzero'
        elif tool in ('native.web_search', 'native.web_fetch'):
            web = item.get('web_observation')
            if isinstance(web, dict) and web.get('status') == 'failed':
                outcome = 'source_failed'
            elif tool == 'native.web_search' and isinstance(web, dict) and web.get('partial') is True:
                outcome = 'partial'
            elif (tool == 'native.web_search' and isinstance(web, dict)
                  and type(web.get('result_count')) is int and web['result_count'] == 0 and not web.get('answers')):
                outcome = 'no_results'
        elif tool == OWNER_GMAIL_TOOL_ID and owner_gmail_failure_message(item.get('gmail_observation')):
            outcome = 'source_failed'
        elif tool == OWNER_OUTLOOK_TOOL_ID and owner_outlook_failure_message(item.get('outlook_observation')):
            outcome = 'source_failed'
        elif tool == OWNER_GMAIL_SEARCH_TOOL_ID:
            mail = item.get('gmail_search_observation')
            if isinstance(mail, dict) and mail.get('status') == 'unavailable':
                outcome = 'source_failed'
        elif tool == OWNER_REMINDER_CREATE_TOOL_ID and _reminder_rejected(item):
            outcome = 'blocked'
        elif tool == OWNER_DISPOSABLE_HANDOFF_TOOL_ID:
            outcome = _handoff_status(item)
        latest = {'tool_kind': kind, 'outcome': outcome, 'effects': effects}
        if tool == OWNER_GMAIL_SEARCH_TOOL_ID:
            latest.update(_gmail_scope(item))
        key = (kind, outcome)
        outcome_counts[key] = outcome_counts.get(key, 0) + 1
        # Only expose a bounded reason explicitly reported by a native web
        # tool and bound to the recorded bytes. Never include remote text.
        if tool in ('native.web_search', 'native.web_fetch'):
            web = item.get('web_observation')
            if (is_web_failure_observation(tool, web)
                    and item.get('observation_sha256') == observation_digest(web)):
                latest['detail'] = _WEB_FAILURE_DETAILS[web['error_code']]
    progress = _recent_read_progress(conn, actor, refs, observations, state or {}) if live else None
    return {'recorded_action_count': len(refs),
            'unconfirmed_effect_count': unconfirmed_effect_count,
            **({'progress': progress} if progress is not None else {}),
            'pending_tool': isinstance(pending, dict) and pending.get('kind') == 'tool',
            'pending_intent': _pending_intent(actor, task_id, state or {}, pending, intent_marker),
            'outcome_counts': [{'tool_kind': kind, 'outcome': outcome, 'count': count}
                               for (kind, outcome), count in outcome_counts.items()],
            'latest': latest}


def _events(conn, actor: str, refs: list, observations: dict, pending: object, *,
            connection_statuses: dict | None = None, for_failure_explanation: bool = False,
            schedule_changes=None) -> list[dict]:
    from .owner_mcp import write_work_log

    events = []
    for ref in refs:
        item = observations[ref]
        if not isinstance(item, dict) or item.get('actor') != actor:
            raise ValueError('owner_work_log_unavailable')
        tool = item.get('tool_id')
        scoped = _scoped_outcome(item)
        if scoped:
            source = scoped_read_source(conn, actor, item)
            if source == 'withheld':
                scoped = 'withheld'
            if scoped == 'withheld' and tool != CONNECTION_TOOL:
                label = {'calendar': 'Google Calendar check', 'gmail': 'Gmail check', 'outlook': 'Outlook / Hotmail check',
                         'mcp': 'Approved integration check', 'conversation': 'Conversation source'}.get(source, 'Tool action')
            elif tool in {CONNECTION_TOOL, WRITE_TOOL}:
                label = _LABELS.get(tool, 'MCP tool')
            elif tool == 'native.owner_calendar_agenda' or scoped == 'denied':
                label = 'Google Calendar check' if source == 'calendar' else 'Tool action'
            elif tool == 'native.web_fetch':
                label = 'Web source check'
            elif tool == 'native.web_search':
                label = 'Web search'
            else:
                label = _LABELS.get(tool, 'Tool action')
            events.append({'label': label, 'outcome': _SCOPED_OUTCOMES[scoped][1]})
            continue
        if tool == SCHEDULED_TASK_TOOL_ID and not for_failure_explanation:
            change = (schedule_changes or {}).get(ref)
            if change:
                events.append({'label': _LABELS[tool], 'outcome': _SCHEDULE_OUTCOMES[change['action']],
                               'schedule_change': change})
            else:
                events.append({'label': _LABELS[tool], 'outcome': _SCOPED_OUTCOMES['unconfirmed'][1]})
            continue
        if tool == WRITE_TOOL:
            if for_failure_explanation:
                events.append({'label': 'Integration action', 'outcome': 'Observation recorded'})
                continue
            observation = item.get('mcp_observation')
            if isinstance(observation, dict) and item.get('observation_sha256') == observation_digest(observation):
                details = write_work_log(item.get('arguments'), observation)
                if details:
                    events.extend(details)
                    continue
        if tool not in _LABELS:
            events.append({'label': 'Used an available tool', 'outcome': 'Observation recorded'})
            continue
        outcome = 'Observation recorded'
        if tool == INVENTORY_TOOL_ID:
            inventory = item.get('inventory_observation')
            if (inventory_arguments(item.get('arguments')) and isinstance(inventory, dict)
                    and inventory.get('status') == 'complete'
                    and item.get('observation_sha256') == observation_digest(inventory)):
                outcome = 'Configuration read. Provider health requires a separate check'
            else:
                outcome = 'Settings read could not be verified'
        if tool == CONNECTION_TOOL:
            outcome = {'complete': 'Server returned a tool catalog', 'unavailable': 'Connection check failed',
                       'withheld': _SCOPED_OUTCOMES['withheld'][1]}.get(
                (connection_statuses or {}).get(ref), 'Outcome is unknown')
        if tool == 'native.bash':
            shell = item.get('host_bash_observation')
            if isinstance(shell, dict) and shell.get('timed_out') is True:
                outcome = 'Command timed out; effects are unconfirmed'
            elif isinstance(shell, dict) and shell.get('cancelled') is True:
                outcome = 'Command was interrupted; effects are unconfirmed'
            elif isinstance(shell, dict) and type(shell.get('exit_code')) is int and -255 <= shell['exit_code'] <= 255:
                outcome = f"Command returned exit code {shell['exit_code']}; effects are unconfirmed"
            else:
                outcome = 'Command returned; effects are unconfirmed'
        elif tool in {'native.web_search', 'native.web_fetch'}:
            web = item.get('web_observation')
            if isinstance(web, dict) and web.get('status') == 'failed':
                outcome = ('Upstream search engines failed'
                           if is_web_failure_observation(tool, web) and web['error_code'] == 'searxng_upstream_unavailable'
                           else 'The source could not be read')
            elif tool == 'native.web_search' and isinstance(web, dict) and web.get('partial') is True:
                outcome = 'Partial results returned because some search engines failed'
            elif (tool == 'native.web_search' and isinstance(web, dict)
                  and web.get('result_count') == 0 and not web.get('answers')):
                outcome = 'No results returned'
        elif tool == OWNER_GMAIL_TOOL_ID and owner_gmail_failure_message(item.get('gmail_observation')):
            events.append({'label': 'Attempted an unread mail check', 'outcome': 'The Inbox count could not be verified'})
            continue
        elif tool == OWNER_OUTLOOK_TOOL_ID and owner_outlook_failure_message(item.get('outlook_observation')):
            events.append({'label': 'Attempted an Outlook Inbox check', 'outcome': 'The unread count could not be verified'})
            continue
        elif tool == OWNER_REMINDER_CREATE_TOOL_ID and _reminder_rejected(item):
            outcome = 'Request blocked; no reminder created'
        elif tool == OWNER_REMINDER_CREATE_TOOL_ID:
            receipt = item.get('reminder_observation')
            if isinstance(receipt, dict) and item.get('observation_sha256') == observation_digest(receipt):
                events.append({'label': 'Saved a Desktop reminder', 'outcome': 'Save receipt recorded'})
                continue
        elif tool == OWNER_DISPOSABLE_HANDOFF_TOOL_ID:
            outcome = _HANDOFF_OUTCOMES[_handoff_status(item)]
        event = {'label': _LABELS[tool], 'outcome': outcome}
        if tool == OWNER_GMAIL_SEARCH_TOOL_ID and not for_failure_explanation:
            event.update(_gmail_scope(item))
        events.append(event)
    if isinstance(pending, dict) and pending.get('kind') == 'tool':
        events.append({'label': 'Tool action', 'outcome': 'Reserved; execution or effects are unconfirmed'})
    return events


def _observation_trace(actor, message_id, state, metadata):
    refs = state['evidence_sources']
    observations = metadata.get('owner_read_observations', {})
    if (state.get('task_id') != message_id or state.get('actor') != actor
            or not isinstance(refs, list) or not isinstance(observations, dict)
            or len(refs) > 100 or len(set(refs)) != len(refs)
            or set(refs) != set(observations)):
        raise ValueError('owner_work_log_unavailable')
    # The write supersedes the list as live evidence, but it remains a historical read.
    prior = metadata.get('owner_schedule_prior_reads', {})
    if prior:
        if (not isinstance(prior, dict) or len(refs) + len(prior) > 100 or set(prior).intersection(refs)
                or any(not isinstance(item, dict) or item.get('actor') != actor
                       or item.get('tool_id') != 'native.owner_schedules' or type(item.get('index')) is not int
                       for item in prior.values()) or len({item['index'] for item in prior.values()}) != len(prior)):
            raise ValueError('owner_work_log_unavailable')
        refs = list(refs)
        observations = dict(observations)
        for ref, item in sorted(prior.items(), key=lambda pair: pair[1]['index']):
            if not 0 <= item['index'] <= len(refs):
                raise ValueError('owner_work_log_unavailable')
            refs.insert(item['index'], ref)
            observations[ref] = {'actor': actor, 'tool_id': item['tool_id']}
    return refs, observations


def failure_activity_locked(conn, actor: str, message_id: str, state: dict, metadata: dict) -> dict:
    """Project existing receipts from an already authenticated failed turn.

    A follow-up needs historical dispositions. Keep provider details out of
    this view, and leave a pending action unconfirmed.
    """
    try:
        refs, observations = _observation_trace(actor, message_id, state, metadata)
        events = _events(conn, actor, refs, observations, metadata.get('owner_read_pending_action'),
                         for_failure_explanation=True)
    except (KeyError, TypeError, ValueError, AttributeError, sqlite3.Error):
        return {'recorded_activity': 'unavailable'}
    return {'recorded_activity': events[-10:], 'earlier_activity_omitted': len(events) > 10}


def owner_work_log(queue, message_id: str, *, mcp_service=None) -> dict:
    """Return safe facts only after matching owner ingress and durable history.

    This is a projection of retained checkpoint data, not a complete audit log.
    Unknown, in-flight and shell effects are never represented as verified.
    """
    if not isinstance(message_id, str) or not re.fullmatch(r'[0-9a-f]{32}', message_id):
        raise ValueError('owner_work_log_unavailable')
    with queue._connect() as conn:
        conn.execute('BEGIN')
        row = conn.execute('''SELECT c.task_state_json, c.owner_id FROM v2_task_checkpoints c
            JOIN v2_trusted_owner_ingress o ON o.message_id=c.task_id AND o.owner_id=c.owner_id
            JOIN v2_user_settings s ON s.key='admin_user_id' AND s.value=c.owner_id
            JOIN v2_users u ON u.user_id=c.owner_id AND u.role IN ('admin','owner') AND u.is_active=1
            WHERE c.task_id=? AND o.peer_uid=? AND o.history_version=1''',
            (message_id, os.getuid())).fetchone()
        if row is None:
            raise ValueError('owner_work_log_unavailable')
        try:
            raw = json.loads(row['task_state_json'])
            actor = row['owner_id']
            if (raw.get('task_id') != message_id or raw.get('message_id') != message_id
                    or raw.get('user') != actor or not finalized_owner_history_matches(conn, message_id, actor, raw)):
                raise ValueError('owner_work_log_unavailable')
            metadata = raw['metadata']
            checkpoint = metadata['single_loop_checkpoint']
            state = checkpoint['state']
            refs, observations = _observation_trace(actor, message_id, state, metadata)
            # A settled probe can appear in the work log before the Desktop acknowledges the draft.
            # Apply the same current grant during that window, using this projection's transaction.
            acknowledged = (metadata.get('owner_read_desktop_pickup_started') or {}).get('status') == 'client_acknowledged'
            connection_statuses = {ref: _connection_status(conn, actor, item, mcp_service, acknowledged=acknowledged)
                                   for ref, item in observations.items()
                                   if isinstance(item, dict) and item.get('tool_id') == CONNECTION_TOOL
                                   and 'mcp_observation' in item}
            task = SimpleNamespace(user=actor, message_id=message_id, goal=raw['goal'])
            schedule_changes = {ref: _schedule_change(conn, task, item) for ref, item in observations.items()
                                if isinstance(item, dict) and item.get('tool_id') == SCHEDULED_TASK_TOOL_ID}
            events = _events(conn, actor, refs, observations, metadata.get('owner_read_pending_action'),
                             connection_statuses=connection_statuses, schedule_changes=schedule_changes)
            claim = _active_claim(conn, message_id, actor)
            marker = metadata.get('owner_activity_intent')
            activity = _activity(conn, actor, refs, observations, metadata.get('owner_read_pending_action'),
                                 task_id=message_id, state=state, live=claim is not None,
                                 connection_statuses=connection_statuses, schedule_changes=schedule_changes,
                                 intent_marker=marker if _claim_matches_marker(claim, marker) else None)
            status = state.get('status')
            if status not in {'running', 'blocked', 'completed', 'waiting_user', 'cancelled'}:
                raise ValueError('owner_work_log_unavailable')
            if status == 'cancelled':
                from .owner_failure_recovery import confirmed_owner_cancellation
                if not confirmed_owner_cancellation(conn, raw):
                    # Retain the recorded observations without claiming a
                    # settled outcome for an interrupted action or delivery.
                    status = 'interrupted'
            failure = public_failure_code(state.get('blocker')) if status == 'blocked' else None
            reservations = checkpoint.get('budget', {}).get('reservations', {})
            parse_stages = sorted({stage for row in reservations.values()
                                   if isinstance(row, dict) and row.get('kind') == 'model'
                                   and row.get('status') == 'settled' and row.get('outcome') == 'failure'
                                   and type(stage := row.get('parse_stage')) is str and stage in RESPONSE_PARSE_STAGES})
            rejections = state.get('action_rejections', {})
            for source in sorted(denied_read_sources(conn, actor, rejections)):
                label = 'Google Calendar check' if source == 'calendar' else 'Tool action'
                scoped = 'withheld' if source == 'withheld' else 'denied'
                events.append({'label': label, 'outcome': _SCOPED_OUTCOMES[scoped][1]})
            guidance = device_state_guidance(conn, actor, observations, mcp_service)
            question_reasons = {reason for item in rejections.values()
                if isinstance(item, dict) and item.get('tool') == QUESTION_PROPOSAL
                and isinstance(reason := item.get('reason'), str) and reason in QUESTION_REFUSALS}
            recovery_refusals = sorted({reason for item in rejections.values()
                if isinstance(item, dict) and isinstance(reason := item.get('reason'), str)
                and (reason in RECOVERY_REFUSALS or (
                    item.get('tool') == 'native.scheduled_task' and reason in {
                        'owner_schedule_reply_time_unresolved', 'owner_schedule_clarification_already_used',
                    }))})
            if state.get('blocker') == QUESTION_AUTHORITY_CHANGED:
                question_reasons.add(QUESTION_AUTHORITY_CHANGED)
            return {'status': status, 'failure_code': failure, 'events': events, 'activity': activity,
                    **({'action_recovery': guidance} if guidance else {}),
                    **({'model_parse_stages': parse_stages} if parse_stages else {}),
                    **({'question_withheld_reasons': sorted(question_reasons)} if question_reasons else {}),
                    **({'recovery_refusals': recovery_refusals} if recovery_refusals else {}),
                    'notice': 'This log shows recorded tool observations; it may not include every activity.'}
        except (KeyError, TypeError, ValueError, AttributeError):
            raise ValueError('owner_work_log_unavailable') from None
