"""A reply timeout after cancellation must neither hide nor invent an effect."""
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

import pytest

from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerAtomicCheckpoint
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_cancel import chat_cancel_snapshot_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_create import active_commitments_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_handoff import _contrasting_labels, send_failure_reply
from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_candidate import CandidateState
from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import BudgetLimits, TaskBudget
from test_owner_cancel_updates import _later
from test_owner_reminder_grants import update
from test_owner_reminder_snapshot import create
from test_owner_reminder_timing import pending
from test_owner_telegram_handoff import ready


def _claim(queue, source, uid, prompt, *, chat=123):
    mid = _later(queue, uid, prompt, chat=chat)
    claim = queue.claim_next()
    task = TaskState.from_message(claim.message, message_id=mid)
    task.task_id = mid
    return OwnerAtomicCheckpoint(queue, source.store, task, claim.claim_receipt, clock=lambda: datetime.now(timezone.utc))


def _timeout(ready, *, delegated=False, language='en', pair=None, before=False, prompt=None, other_chat=123):
    queue, source, _ = ready
    if pair:
        due = datetime.now(timezone.utc) + timedelta(minutes=5)
        key = pending(queue, source, due, pair[0]).scheduled_task_id
        other = _claim(queue, source, 44, 'Another reminder', chat=other_chat)
        pending(queue, other, due + timedelta(seconds=20), pair[1])
        grant = None
    else:
        _, key, grant = create(ready, delegated=delegated)
    prompt = prompt or ('Cancela el recordatorio.' if language == 'es-MX' else 'Cancel the reminder.')
    atomic = _claim(queue, source, 43, prompt)
    task, mid = atomic.task, atomic.task.message_id

    def vector(a, m, i, o):
        return dict(actions=a, model_calls=m, input_tokens=i, output_tokens=o)

    budget = TaskBudget(BudgetLimits(vector(3, 3, 1000, 300), vector(0, 1, 100, 50), 100000, 0), started_at_ms=100)
    start = atomic.initialize(CandidateState(mid, task.user, 'goal'), budget)
    reserved = atomic.reserve(expected_version=start.version, reservation_id='choice', kind='model',
                              amounts=vector(0, 1, 100, 50), now_ms=101)
    atomic.note_opening_reply_language(language)
    args = dict(operation='cancel', request_quote=task.goal, scheduled_task_id=key)
    decision = dict(kind='tool', tool_id='native.scheduled_task', arguments=args, usage=vector(0, 1, 3, 2))
    projection = 'a' * 64
    atomic.settle_model(expected_version=reserved.version, reservation_id='choice', outcome='success',
                        input_tokens=3, output_tokens=2, decision=decision, projection_fingerprint=projection)
    context = SimpleNamespace(messages=queue, claim_receipt=atomic.receipt, is_cancelled=lambda: False)
    with atomic._transaction() as conn:
        proposal = chat_cancel_snapshot_locked(conn, task, key, queue._owner_schedule_clock())
        commitments = active_commitments_locked(conn, task.user)
    if not before:
        atomic.amend_owner_schedule(context=context, decision=decision, projection_fingerprint=projection, now_ms=102,
                                    observed=(None, proposal), reviewed_commitments=commitments, reviewed_updates=())
    final = atomic.reserve(expected_version=atomic.version, reservation_id='answer', kind='model',
                           amounts=vector(0, 1, 100, 50), now_ms=103, selected_decision=decision if before else None,
                           projection_fingerprint=projection)
    result = atomic.settle_model(expected_version=final.version, reservation_id='answer',
                                 outcome='failure' if before else 'timeout', input_tokens=None, output_tokens=None,
                                 reviewed_decision=decision if before else None, projection_fingerprint=projection)
    result.state.status = 'blocked'
    result.state.blocker = 'candidate_model_unavailable'
    atomic.save_state(result.state)
    return atomic, key, grant


def _send(atomic):
    sent = []
    assert send_failure_reply(atomic.queue, atomic.receipt, atomic.task, cancelled=lambda: False,
                              send=lambda **kw: sent.append(kw) or '733') == 'provider_accepted'
    reply, = sent
    assert reply['chat_id'] == '123'
    assert all(label not in reply['text'] for label in ('oven', 'scheduled_task_', 'Meal preparation'))
    return reply['text']


@pytest.mark.parametrize('language,delegated', [('en', False), ('es-MX', True)])
def test_post_commit_timeout_confirms_only_the_verified_cancellation(ready, language, delegated):
    atomic, _, _ = _timeout(ready, delegated=delegated, language=language)
    assert _send(atomic) == ('Cancelé el recordatorio antes de enviarlo.' if delegated else
                             'I cancelled the reminder before it was sent.')


@pytest.mark.parametrize('damage', [None, 'chat', 'text', 'receipt', 'acceptance_time'])
def test_only_matching_undispatched_staging_is_safe(ready, damage):
    atomic, key, _ = _timeout(ready)
    with atomic.queue._connect() as conn:
        conn.execute("""INSERT INTO v2_owner_telegram_replies
            (message_id,owner_id,integration_id,provider_user_id,chat_id,provider_message_id,text,
             status,reply_provider_message_id,acceptance_observed_at)
            VALUES (?,?,'telegram-test','123',?,'9',?,'pending',?,?)""",
            (key, atomic.task.user, '456' if damage == 'chat' else '123',
             'Other' if damage == 'text' else 'Check the oven', '777' if damage == 'receipt' else '',
             datetime.now(timezone.utc).isoformat() if damage == 'acceptance_time' else None))
    assert _send(atomic) == ('I couldn’t finish this request or confirm the outcome.' if damage else
                             'I cancelled the reminder before it was sent.')


@pytest.mark.parametrize('damage', ['missing', 'digest', 'source', 'task', 'actor', 'reference', 'origin',
                                    'stale', 'revoked', 'started', 'accepted'])
def test_unproven_cancellation_never_claimed(ready, damage):
    atomic, key, grant = _timeout(ready, delegated=True)
    mid = atomic.task.message_id
    if damage == 'revoked':
        update(atomic.queue, grant, 'revoke')
    with atomic.queue._connect() as conn:
        if damage == 'missing':
            conn.execute('DELETE FROM v2_owner_schedule_cancellations WHERE request_id=?', (mid,))
        elif damage == 'source':
            conn.execute("UPDATE v2_owner_schedule_cancellations SET source_observation_sha256='' WHERE request_id=?", (mid,))
        elif damage == 'origin':
            conn.execute('DELETE FROM v2_owner_schedule_telegram_origins WHERE scheduled_task_id=?', (key,))
        elif damage == 'stale':
            conn.execute("UPDATE v2_scheduled_tasks SET status='active' WHERE scheduled_task_id=?", (key,))
        elif damage in ('started', 'accepted'):
            conn.execute("""INSERT INTO v2_owner_telegram_replies
                (message_id,owner_id,integration_id,provider_user_id,chat_id,provider_message_id,text,status,reply_provider_message_id)
                VALUES (?,?,'telegram-test','123','123','9','Check the oven',?,?)""",
                (key, atomic.task.user, 'provider_accepted' if damage == 'accepted' else 'started_unconfirmed',
                 '777' if damage == 'accepted' else ''))
        elif damage != 'revoked':
            raw = json.loads(conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (mid,)).fetchone()[0])
            md = raw['metadata']
            binding, = md['owner_read_observations'].values()
            if damage == 'digest':
                binding['observation_sha256'] = 'f' * 64
            elif damage == 'actor':
                binding['actor'] = 'other'
            elif damage == 'task':
                raw['task_id'] = 'other'
            elif damage == 'reference':
                md['single_loop_checkpoint']['state']['evidence_sources'] = []
            conn.execute('UPDATE v2_task_checkpoints SET task_state_json=? WHERE task_id=?', (json.dumps(raw), mid))
    assert _send(atomic) == 'I couldn’t finish this request or confirm the outcome.'


@pytest.mark.parametrize('before', [True, False])
@pytest.mark.parametrize('spanish', [True, False])
def test_failed_reply_names_only_verifiable_owner_words(ready, before, spanish):
    prompt = ('Deja el aviso de la sala azul y cancela únicamente el de la verde.' if spanish else
              'Cancel the green room reminder, not the blue one.')
    pair = (('Revisa el proyector de la sala verde.', 'Recuerda revisar el proyector de la sala azul.') if spanish else
            ('Check projector in green room', 'Remember to test projector in blue room'))
    atomic, _, _ = _timeout(ready, language='es-MX' if spanish else 'en', pair=pair, prompt=prompt, before=before)
    reply = _send(atomic)
    if spanish:
        assert reply == ('No pude verificar el cambio. Los recordatorios que mencionan «sala verde» y «sala azul» '
                         'siguen activos y aún pueden llegar.' if before else
                         'Cancelé el recordatorio que menciona «sala verde» antes de enviarlo. '
                         'El que menciona «sala azul» sigue activo.')
    else:
        assert reply == ('I couldn’t verify the change. The reminders mentioning “green room” and “blue room” '
                         'are both still active and may still arrive.' if before else
                         'I cancelled the reminder mentioning “green room” before it was sent. '
                         'The one mentioning “blue room” is still active.')


@pytest.mark.parametrize('goal', [
    'Cancel it.', 'Green room.', 'greenish or blue room', 'green room and @blue', 'green room and https://example.org/blue',
    'green room, blue, projector', 'blue_1 and green room', 'blue@example.org or green room', 'green room or blue or blue',
])
def test_no_guess_from_unverified_or_ambiguous_labels(goal):
    assert _contrasting_labels(goal, 'Projector in green room', 'Check blue room') is None


@pytest.mark.parametrize('goal,target,other', [
    ('Cancel the first and keep a reminder.', 'Check the projector in red.', 'Check a projector in green.'),
    ('Cancel the projector reminder and keep a second reminder.',
     'Check the projector in red.', 'Check a projector in green.'),
    ('Cancela el primero y deja un recordatorio.', 'Revisa el proyector de arriba.', 'Revisa un proyector de abajo.'),
    ('Cancela el proyector y deja un recordatorio.', 'Revisa el proyector de arriba.', 'Revisa un proyector de abajo.'),
    ('Cancel the one excluding green, keep the one excluding blue.',
     'Check all projectors except the green one.', 'Check all projectors except the blue one.'),
    ('Cancel green room, keep blue.', 'Check green room projector.', 'Check blue room speakers.'),
    ('Cancel green, keep blue.', 'Check green room.', 'Check blue room.'),
])
def test_no_article_or_context_free_word_as_reminder_label(goal, target, other):
    assert _contrasting_labels(goal, target, other) is None


@pytest.mark.parametrize('before', [True, False])
def test_stale_companion_never_claimed(ready, before):
    atomic, key, _ = _timeout(ready, pair=('Check green room', 'Check blue room'), prompt='Keep blue room, cancel green.', before=before)
    with atomic.queue._connect() as conn:
        conn.execute("UPDATE v2_scheduled_tasks SET payload_json='{}' WHERE scheduled_task_id<>?", (key,))
    assert _send(atomic) == ('I couldn’t verify the change. The original reminder is still active and may still arrive.'
                             if before else 'I cancelled the reminder before it was sent.')


@pytest.mark.parametrize('before', [True, False])
def test_companion_changed_after_staging_blocks_dispatch(ready, before, monkeypatch):
    from alphonse.agent_v2.core.intelligence.simple_loop import owner_telegram_handoff as handoff

    atomic, key, _ = _timeout(ready, pair=('Check green room', 'Check blue room'), prompt='Keep blue room, cancel green.', before=before)
    dispatch = handoff.dispatch_once
    sent = []

    def intercept(path, mid, **options):
        with atomic.queue._connect() as conn:
            staged = conn.execute('SELECT text FROM v2_owner_telegram_replies WHERE message_id=?', (mid,)).fetchone()
            assert '“blue room”' in staged['text']
            conn.execute("UPDATE v2_scheduled_tasks SET status='cancelled' WHERE scheduled_task_id<>?", (key,))
        return dispatch(path, mid, **options)

    monkeypatch.setattr(handoff, 'dispatch_once', intercept)
    with pytest.raises(handoff.TelegramReplyUnavailable, match='telegram_reply_unavailable'):
        send_failure_reply(atomic.queue, atomic.receipt, atomic.task, cancelled=lambda: False,
                           send=lambda **kw: sent.append(kw) or '733')
    assert not sent
    monkeypatch.setattr(handoff, 'dispatch_once', dispatch)
    assert 'blue' not in _send(atomic)


def test_missing_acknowledgement_never_replays_named_reply(ready):
    atomic, _, _ = _timeout(ready, pair=('Check green room', 'Check blue room'), prompt='Keep blue room, cancel green.')
    sent = []
    for _ in range(2):
        assert send_failure_reply(atomic.queue, atomic.receipt, atomic.task, cancelled=lambda: False,
                                  send=lambda **kw: sent.append(kw)) == 'started_unconfirmed'
    reply, = sent
    assert '“green room”' in reply['text'] and '“blue room”' in reply['text']


@pytest.mark.parametrize('before', [True, False])
def test_private_companion_in_different_chat_cannot_supply_labels(ready, before):
    from alphonse.agent_v2.users import V2UserStore

    queue, source, _ = ready
    V2UserStore(queue.db_path).bind_address(user_id=source.task.user, integration_id='telegram-test',
                                           provider_key='telegram', provider_user_id='456')
    atomic, _, _ = _timeout(ready, pair=('Check green room', 'Check blue room'), prompt='Keep blue room, cancel green.',
                             other_chat=456, before=before)
    reply = _send(atomic)
    assert 'blue' not in reply and 'green' not in reply
