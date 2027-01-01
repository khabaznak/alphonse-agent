"""Recheck the options in a Telegram cancellation question before sending it."""
from datetime import datetime

from .owner_schedule_cancel import chat_cancel_snapshot_locked, subsequent_updates_locked
from .prerequisite import ActionRejected


def changed_question_text(conn, task, selected, now, spanish=False):
    """Never infer which omitted reminders a question might have meant."""
    context = selected.get('reminder_context', ())
    choices = (*selected.get('reminder_choices', ()), *context)
    if choices:
        return changed_choice_text(conn, task, choices, now, spanish, unlisted=bool(context))
    return None


def cancellation_question(conn, task, choices, now, spanish=False):
    """Name only reviewed options that remain private and actionable."""
    question = '¿Qué aviso quieres cancelar?' if spanish else 'Which reminder do you want to cancel?'
    pending = []
    if not choices or changed_choice_text(conn, task, choices, now, spanish, pending=pending):
        return question
    labels = [f'«{text}»' if spanish else f'“{text}”' for text in pending]
    if len(labels) == 1:
        return f'¿Quieres cancelar {labels[0]}?' if spanish else f'Do you want to cancel {labels[0]}?'
    return '\n'.join([question, *labels])


def changed_choice_text(conn, task, choices, now, spanish=False, *, pending=None, unlisted=False):
    """None means every choice is still actionable. Never substitute a cancellation."""
    try:
        newer = subsequent_updates_locked(conn, task)
    except ActionRejected:
        newer = True
    if newer:
        return ('Recibí otro mensaje. Dejé pendiente la cancelación.' if spanish else
                'I received another message. I left the cancellation on hold.')

    if pending is None:
        pending = []
    accepted = uncertain = 0
    for key in choices:
        current = chat_cancel_snapshot_locked(conn, task, key, now, include_dispatch=True)
        if not current:
            return ('Las opciones cambiaron. No pude verificar qué avisos se pueden cancelar.' if spanish else
                    'The choices changed. I couldn’t verify which reminders can still be cancelled.')
        item, = current['schedules']
        receipt = conn.execute('SELECT * FROM v2_owner_telegram_replies WHERE message_id=?', (key,)).fetchone()
        # chat_cancel_snapshot_locked validates a present digest, but older
        # receipts without one cannot prove acceptance of this particular alert.
        if (item.get('delivery') == 'accepted' and receipt and receipt['reminder_receipt_sha256']
                and receipt['scheduled_due_at'] == item['due_at']):
            accepted += 1
        elif (item.get('delivery') or datetime.fromisoformat(item['next_run_at']) <= now
              or receipt and (receipt['status'] != 'pending' or receipt['reply_provider_message_id']
                              or receipt['acceptance_observed_at'] is not None
                              or receipt['reminder_receipt_sha256'] is not None
                              or receipt['scheduled_due_at'] not in (None, item['next_run_at']))):
            uncertain += 1
        else:
            pending.append(item['message'])
    if len(pending) == len(choices):
        return None

    parts = []
    if accepted:
        if spanish:
            parts.append('Telegram ya aceptó un aviso.' if accepted == 1 else f'Telegram ya aceptó {accepted} avisos.')
        else:
            parts.append('Telegram already accepted one alert.' if accepted == 1 else
                         f'Telegram already accepted {accepted} alerts.')
    if uncertain:
        if spanish:
            parts.append('Un aviso puede haber salido sin confirmación.' if uncertain == 1 else
                         f'{uncertain} avisos pueden haber salido sin confirmación.')
        else:
            parts.append('One alert may have gone out without confirmation.' if uncertain == 1 else
                         f'{uncertain} alerts may have gone out without confirmation.')
    if unlisted:
        # The reviewed IDs may have been incomplete. Give counts for the
        # checked set only, without naming a private or misidentified choice.
        parts.append('No pude verificar si tu solicitud se refiere a uno de esos avisos.' if spanish else
                     'I couldn’t verify whether your request refers to one of those reminders.')
    if len(pending) == 1 and not unlisted:
        parts.append(f'Este aviso sigue pendiente\n«{pending[0]}»\nPara cancelarlo, menciónalo en tu respuesta.'
                     if spanish else f'One reminder is still pending\n“{pending[0]}”\nTo cancel it, name it in your reply.')
    elif pending:
        if spanish:
            parts.append('Queda un aviso pendiente.' if len(pending) == 1 else
                         f'Quedan {len(pending)} avisos pendientes.')
            parts.append('Si quieres cancelar uno, dime cuál.')
        else:
            parts.append('One reminder is still pending.' if len(pending) == 1 else
                         f'{len(pending)} reminders are still pending.')
            parts.append('If you want to cancel one, please name it.')
    else:
        parts.append('Ya no puedo cancelar esos avisos.' if spanish else
                     'I can no longer cancel those reminders.')
    return ' '.join(parts)
