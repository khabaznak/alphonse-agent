"""Bind a timing reply to the one owner task it answers."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hmac
import json
from zoneinfo import ZoneInfo

from .owner_clarification import (
    BoundOwnerExchange, load_bound_owner_exchange, load_finalized_owner_exchange, owner_question_is_dismissed,
)
from .owner_schedule_create import explicit_schedule_instant, owner_schedule_timezone_locked
from .prerequisite import ActionRejected, MissingPrerequisite

SCHEDULE_CLARIFICATION_INSTRUCTIONS = (
    'Verify that the original owner message asked for a one-time scheduled task, the acknowledged '
    'assistant question asks only for the timing of that task, and the current owner reply gives '
    'an explicit time for that same task. A reply may also restate the same task. Reject refusal, '
    'negation, a hypothetical or a quotation, an unrelated or changed task, a different instant, '
    'a recurring request, or any uncertainty about current consent. The assistant question alone '
    'does not authorize a task. Return confirmed only when both owner messages establish the '
    'same authorized task and the reply establishes the proposed time. Return time_unresolved '
    'only if the original request, timing question and current reply all support that exact '
    'same task and one essential timing detail in the reply is missing or ambiguous. If the '
    'owner already supplied a precise time that differs from the proposal, the question is '
    'unrelated, the scope changes, or consent is unclear, return scope_unverified instead. '
    'Return the BCP 47 language tag for the confirmation. Honor the owner’s latest explicit language '
    'preference, otherwise use the current owner wording or the original request for a timestamp-only reply. '
    'Resolve relative wording '
    'against the recorded owner local time when the reply arrived. Use the owner’s timezone when '
    'the reply does not specify a different one. Require one exact instant. Reject a missing '
    'date, time or needed timezone, a range, or a repeated or nonexistent local time unless the '
    'owner’s explicit offset disambiguates it.'
)


@dataclass(frozen=True)
class ScheduleClarification:
    exchange: BoundOwnerExchange
    run_at: str
    received_local_time: str
    timezone_name: str


def _schedule_reply_received_at(conn, owner, exchange):
    row = conn.execute('''SELECT c.task_state_json, reply.created_at FROM v2_task_checkpoints c
        JOIN v2_trusted_owner_ingress prior ON prior.message_id=c.task_id AND prior.owner_id=c.owner_id
        JOIN v2_trusted_owner_ingress reply ON reply.message_id=? AND reply.owner_id=c.owner_id
        WHERE c.task_id=? AND c.owner_id=? AND prior.history_version=1 AND reply.history_version=1''',
        (exchange.reply_message_id, exchange.prior_message_id, owner)).fetchone()
    if row is None:
        return None
    metadata = json.loads(row['task_state_json'])['metadata']
    if (any(key in metadata for key in ('owner_clarification', 'owner_followup', 'owner_failed_request'))
            or owner_question_is_dismissed(conn, owner, exchange.prior_message_id, exchange.question_sha256)):
        return None
    if (conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_steering'").fetchone()
            and conn.execute('SELECT 1 FROM v2_owner_steering WHERE message_id=? AND owner_id=? LIMIT 1',
                             (exchange.reply_message_id, owner)).fetchone()):
        return None
    received = datetime.fromisoformat(row['created_at'])
    return received if received.utcoffset() is not None else None


def schedule_clarification_clock(conn, task):
    """Project the bound reply's local receipt time before Planner proposes an instant."""
    try:
        exchange = load_bound_owner_exchange(conn, task)
        received = _schedule_reply_received_at(conn, task.user, exchange)
        if received is None:
            return None
        zone = ZoneInfo(owner_schedule_timezone_locked(conn, task.user))
        local = received.astimezone(zone)
        return {'reply_received_local_time': local.isoformat(), 'owner_timezone': zone.key,
                'reply_received_local_date': local.date().isoformat(),
                'next_local_calendar_date': (local.date() + timedelta(days=1)).isoformat()}
    except (KeyError, TypeError, ValueError):
        return None


def schedule_clarification(conn, task, arguments):
    """Check current reply and the exact acknowledged question before reviewing a proposal."""
    if arguments.get('request_quote') != task.goal:
        raise ActionRejected('owner_schedule_request_invalid')
    try:
        exchange = load_bound_owner_exchange(conn, task)
        received = _schedule_reply_received_at(conn, task.user, exchange)
        if received is None:
            raise ValueError
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ActionRejected('owner_schedule_clarification_unverified') from None
    if (conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_schedule_clarifications'").fetchone()
            and conn.execute('SELECT 1 FROM v2_owner_schedule_clarifications WHERE prior_message_id=?',
                             (exchange.prior_message_id,)).fetchone()):
        raise ActionRejected('owner_schedule_clarification_already_used')
    try:
        proposed = datetime.fromisoformat(arguments['run_at'])
        supplied = explicit_schedule_instant(exchange.owner_reply)
        if proposed.utcoffset() is None or (supplied is not None and supplied != proposed):
            raise ValueError
        due = proposed.astimezone(timezone.utc)
        if due <= received:
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError):
        raise MissingPrerequisite('owner_schedule_time') from None
    zone = ZoneInfo(owner_schedule_timezone_locked(conn, task.user))
    local_due = due.astimezone(zone)
    if supplied is None and local_due.replace(fold=1 - local_due.fold).utcoffset() != local_due.utcoffset():
        raise MissingPrerequisite('owner_schedule_time')
    return ScheduleClarification(exchange, due.isoformat(), received.astimezone(zone).isoformat(), zone.key)


def stored_schedule_clarification(conn, row):
    """Restore the acknowledged exchange and validate its exact due instant."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_schedule_clarifications'").fetchone():
        return None
    record = conn.execute('''SELECT prior_message_id, exchange_sha256 FROM v2_owner_schedule_clarifications
        WHERE scheduled_task_id=?''', (row['scheduled_task_id'],)).fetchone()
    if record is None:
        return None
    exchange = load_finalized_owner_exchange(conn, row['owner_user_id'], row['request_message_id'])
    supplied = explicit_schedule_instant(exchange.owner_reply)
    due = datetime.fromisoformat(json.loads(row['schedule_json'])['run_at'])
    received = _schedule_reply_received_at(conn, row['owner_user_id'], exchange)
    if (record['prior_message_id'] != exchange.prior_message_id
            or not hmac.compare_digest(record['exchange_sha256'], exchange.sha256)
            or exchange.prior_user_message != row['prompt']
            or received is None or due.utcoffset() is None or due <= received
            or (supplied is not None and supplied != due)):
        raise ValueError('owner_schedule_origin_unavailable')
    return exchange
