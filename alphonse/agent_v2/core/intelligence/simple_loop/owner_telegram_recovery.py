"""Close interrupted Telegram turns without resuming tools or replaying a send."""
from datetime import datetime, timezone

from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.messages.claim_fence import ClaimFenceUnavailable, _time
from alphonse.agent_v2.core.messages.experimental_claim_checkpoint import _claim_digest
from alphonse.agent_v2.core.messages.sqlite_queue import _claim_mode_conflict, _row_to_message

from .owner_claim_continuity import _rebind
from .owner_telegram_handoff import send_failure_reply
from .owner_telegram_ingress import telegram_cancelled_locked, verified_telegram_origin_locked
from .single_loop_checkpoint import CheckpointConflict


def notify_interrupted_telegram(queue, store, *, integration_id, lease_owner, cancelled, send):
    """Recover only the right to notify, never the previous worker's authority.

    Called between turns by the single foreground worker. Require its recorded
    generation so upgrades never send notices for the old unbound backlog.
    Once dispatch starts, even an uncertain send stays in manual recovery.
    """
    if not queue.experimental_claim_fencing:
        return
    with queue._connect() as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='v2_owner_worker_claims'").fetchone():
            return
        candidates = conn.execute("""SELECT q.message_id FROM v2_owner_telegram_ingress i
            JOIN v2_inbound_messages q ON i.message_id=q.message_id
            JOIN v2_owner_worker_claims w ON w.message_id=q.message_id
            LEFT JOIN v2_owner_telegram_replies r ON r.message_id=q.message_id
            WHERE i.integration_id=? AND q.status='processing' AND q.lease_expires_at<=?
            AND (r.status IS NULL OR r.status='pending') ORDER BY q.sequence""",
            (integration_id, datetime.now(timezone.utc).isoformat())).fetchall()
    for row in candidates:
        mid = row['message_id']
        if cancelled(mid):
            continue
        try:
            with queue._connect() as conn:
                conn.execute('BEGIN IMMEDIATE')
                now = datetime.now(timezone.utc)
                origin = verified_telegram_origin_locked(conn, mid)
                if (origin is None or origin['integration_id'] != integration_id
                        or telegram_cancelled_locked(conn, mid) or _claim_mode_conflict(conn, fenced=True)
                        or conn.execute("""SELECT 1 FROM v2_owner_telegram_replies
                            WHERE message_id=? AND status!='pending'""", (mid,)).fetchone()):
                    continue
                prior = conn.execute("""SELECT q.*, w.claim_digest, w.renewed_at FROM v2_inbound_messages q
                    JOIN v2_owner_worker_claims w ON w.message_id=q.message_id
                    WHERE q.message_id=? AND q.status='processing'""", (mid,)).fetchone()
                if prior is None:
                    continue
                old = _row_to_message(prior, include_claim=True)
                start, renewed, expires = (_time(datetime.fromisoformat(prior[key]))
                    for key in ('processing_at', 'renewed_at', 'lease_expires_at'))
                if not start <= renewed < expires <= now or prior['claim_digest'] != _claim_digest(old.claim_receipt):
                    continue
                task = TaskState.from_message(old.message, message_id=mid)
                task.task_id = mid
                saved = store._row(conn, mid)
                if saved is None:
                    continue
                raw = store._validate_identity(saved, mid, task.user, saved['version'])
                if raw.get('message_id') != mid or raw.get('goal') != task.goal or cancelled(mid):
                    continue
                claim = _rebind(conn, prior, task, lease_owner, now)
        except (ClaimFenceUnavailable, CheckpointConflict, ValueError, TypeError, KeyError):
            continue
        # The original tool reservation and effect uncertainty are preserved.
        # Only the existing one-shot reply path sees the replacement claim.
        return send_failure_reply(queue, claim, task, cancelled=lambda: cancelled(mid), send=send)
