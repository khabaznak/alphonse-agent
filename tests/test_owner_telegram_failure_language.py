"""Private Telegram language continuity when inference stops before a usable reply."""
import json

import pytest

from alphonse.agent_v2.core.intelligence.simple_loop import owner_telegram_handoff as handoff
from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import _decision_digest
from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_candidate import CandidateState
from alphonse.agent_v2.users import V2UserStore
from test_owner_atomic_checkpoint import make_budget
from test_owner_telegram_cancel_failure import _claim
from test_owner_telegram_handoff import ready

ES = 'No pude terminar esta solicitud ni confirmar el resultado.'
EN = 'I couldn’t finish this request or confirm the outcome.'


def _finish(ready, language='es-MX'):
    queue, source, context = ready
    with queue._connect() as conn:
        raw = json.loads(conn.execute('SELECT task_state_json FROM v2_task_checkpoints').fetchone()[0])
        raw['metadata']['owner_reply_language'] = dict(
            goal_sha256=_decision_digest(raw['goal']), reservation_id='model-selection', tag=language)
        conn.execute('UPDATE v2_task_checkpoints SET task_state_json=?', (json.dumps(raw),))
    handoff.stage_telegram_reply(source, context)
    handoff.dispatch_telegram_reply(source, context, send=lambda **_: '71')
    handoff.finalize_telegram_reply(source, context)
    assert handoff.verify_finalized_telegram_reply(queue, source.task.message_id)


def _failed(ready, *, outcome='timeout', chat=123, switch=None, uid=43, blocker='candidate_model_unavailable'):
    queue, source, _ = ready
    prompt = {'en-US': 'Please answer in English.', 'es-MX': 'Responde en español.'}.get(switch, '¿Y el otro?')
    atomic = _claim(queue, source, uid, prompt, chat=chat)
    start = atomic.initialize(CandidateState(atomic.task.message_id, atomic.task.user, 'goal'), make_budget())
    reserved = atomic.reserve(expected_version=start.version, reservation_id='choice', kind='model',
                              amounts=dict(actions=0, model_calls=1, input_tokens=100, output_tokens=50), now_ms=101)
    if switch:
        atomic.note_opening_reply_language(switch)
        decision = dict(kind='tool', tool_id='native.owner_clock', arguments={})
        projection = 'a' * 64
        atomic.settle_model(expected_version=reserved.version, reservation_id='choice', outcome='success',
                            input_tokens=3, output_tokens=2, decision=decision, projection_fingerprint=projection)
        reserved = atomic.reserve(expected_version=atomic.version, reservation_id='review', kind='model',
                                  amounts=dict(actions=0, model_calls=1, input_tokens=100, output_tokens=50),
                                  now_ms=102, selected_decision=decision, projection_fingerprint=projection)
    if outcome in ('failure', 'success'):
        atomic.note_opening_reply_language('en')
    unmetered = dict(kind='answer', text='Discard this unverified choice.') if outcome == 'success' else None
    result = atomic.settle_model(expected_version=reserved.version, reservation_id='review' if switch else 'choice',
                                 outcome=outcome, input_tokens=None, output_tokens=None, decision=unmetered,
                                 reviewed_decision=decision if switch else None,
                                 projection_fingerprint=projection if switch else '')
    result.state.status = 'blocked'
    result.state.blocker = blocker
    atomic.save_state(result.state, consume_decision=bool(unmetered), selected_decision=unmetered)
    return atomic


def _send(atomic):
    sent = []
    status = handoff.send_failure_reply(atomic.queue, atomic.receipt, atomic.task, cancelled=lambda: False,
                                        send=lambda **kw: sent.append(kw) or '733')
    assert status == 'provider_accepted'
    reply, = sent
    return reply['text']


@pytest.mark.parametrize('outcome', ['timeout', 'failure'])
def test_early_failure_reuses_the_verified_chat_language(ready, outcome):
    _finish(ready)
    assert _send(_failed(ready, outcome=outcome)) == ES


def test_settled_current_language_wins(ready):
    _finish(ready)
    assert _send(_failed(ready, switch='en-US')) == EN


def test_successive_interruptions_preserve_the_latest_settled_language(ready):
    _finish(ready)
    for uid, outcome in enumerate(('timeout', 'success', 'failure'), 43):
        assert _send(_failed(ready, uid=uid, outcome=outcome)) == ES
    for uid, language, expected in [(46, 'en-US', EN), (49, 'es-MX', ES)]:
        assert _send(_failed(ready, uid=uid, switch=language)) == expected
        assert _send(_failed(ready, uid=uid + 1)) == expected
        assert _send(_failed(ready, uid=uid + 2, outcome='failure')) == expected


@pytest.mark.parametrize('change', [
    'DELETE FROM v2_owner_telegram_ingress',
    "UPDATE v2_owner_telegram_ingress SET chat_id='987'",
    "UPDATE v2_owner_telegram_ingress SET integration_id='other'",
])
def test_missing_intermediate_switch_breaks_the_failure_chain(ready, change):
    queue, _, _ = ready
    _finish(ready)
    assert _send(_failed(ready)) == ES
    switched = _failed(ready, uid=44, switch='en-US')
    assert _send(switched) == EN
    assert _send(_failed(ready, uid=45)) == EN
    with queue._connect() as conn:
        assert conn.execute(change + ' WHERE message_id=?', (switched.task.message_id,)).rowcount == 1
    assert _send(_failed(ready, uid=46)) == EN


def test_language_does_not_cross_a_settled_turn_without_a_reliable_tag(ready):
    _finish(ready)
    assert _send(_failed(ready, switch='invalid?')) == ES
    assert _send(_failed(ready, uid=44)) == EN


@pytest.mark.parametrize('damage', ['owner_user_id', 'project_id', 'memory_session_id', 'shared_with', 'visibility',
                                    'content', 'reply_provider_message_id', 'status', 'checkpoint', 'revocation',
                                    'origin_owner', 'origin_goal', 'detached'])
def test_damaged_failure_blocks_older_language(ready, damage):
    queue, _, _ = ready
    _finish(ready)
    failed = _failed(ready)
    assert _send(failed) == ES
    mid = failed.task.message_id
    assert not handoff.verify_finalized_telegram_reply(queue, mid)
    with queue._connect() as conn:
        if damage == 'checkpoint':
            conn.execute("""UPDATE v2_task_checkpoints SET task_state_json=json_remove(task_state_json,
                '$.metadata.owner_telegram_failure_sha256') WHERE task_id=?""", (mid,))
        elif damage == 'revocation':
            conn.execute('UPDATE v2_integrations SET credential_generation=2')
        elif damage == 'origin_owner':
            conn.execute("UPDATE v2_owner_telegram_ingress SET owner_id='other' WHERE message_id=?", (mid,))
        elif damage == 'origin_goal':
            conn.execute("UPDATE v2_conversation_events SET content='changed' WHERE source_message_id=?", ('inbound:' + mid,))
        elif damage == 'detached':
            conn.execute("UPDATE v2_owner_telegram_ingress SET payload_sha256='changed' WHERE message_id=?", (mid,))
        elif damage in ('status', 'reply_provider_message_id'):
            conn.execute(f'UPDATE v2_owner_telegram_replies SET {damage}=? WHERE message_id=?',
                         ('started_unconfirmed', mid))
        else:
            conn.execute(f'UPDATE v2_conversation_events SET {damage}=? WHERE source_message_id=?',
                         ({'shared_with': '["someone"]', 'visibility': 'shared'}.get(damage, 'other'),
                          'outbound:owner-failure:' + mid))
    assert _send(_failed(ready, uid=44)) == EN


@pytest.mark.parametrize('damage', ['receipt', 'goal', 'source', 'shared', 'revocation', 'other_chat'])
def test_language_requires_verified_private_reply_in_same_chat(ready, damage):
    queue, source, _ = ready
    _finish(ready)
    if damage == 'other_chat':
        V2UserStore(queue.db_path).bind_address(user_id=source.task.user, integration_id='telegram-test',
                                                provider_key='telegram', provider_user_id='456')
    else:
        with queue._connect() as conn:
            conn.execute({
                'receipt': "UPDATE v2_owner_telegram_replies SET reply_provider_message_id='unverified'",
                'goal': "UPDATE v2_task_checkpoints SET task_state_json=json_set(task_state_json, '$.metadata.owner_reply_language.goal_sha256', 'invalid')",
                'source': "UPDATE v2_task_checkpoints SET task_state_json=json_set(task_state_json, '$.metadata.owner_reply_language.reservation_id', 'missing')",
                'shared': """UPDATE v2_conversation_events SET shared_with='["someone"]' WHERE role='assistant'""",
                'revocation': "UPDATE v2_integrations SET credential_generation=2",
            }[damage])
    assert _send(_failed(ready, chat=456 if damage == 'other_chat' else 123)) == EN


@pytest.mark.parametrize('after_failure', [False, True])
def test_recheck_before_dispatch_suppresses_stale_language(ready, monkeypatch, after_failure):
    _finish(ready)
    queue, source, _ = ready
    if after_failure:
        assert _send(_failed(ready)) == ES
    atomic = _failed(ready, uid=44)
    dispatch = handoff.dispatch_once

    def intercept(path, mid, **options):
        with queue._connect() as conn:
            assert conn.execute('SELECT text FROM v2_owner_telegram_replies WHERE message_id=?', (mid,)).fetchone()[0] == ES
            conn.execute("UPDATE v2_owner_telegram_replies SET reply_provider_message_id='changed' WHERE message_id=?",
                         (source.task.message_id,))
        return dispatch(path, mid, **options)

    monkeypatch.setattr(handoff, 'dispatch_once', intercept)
    with pytest.raises(handoff.TelegramReplyUnavailable):
        _send(atomic)
    monkeypatch.setattr(handoff, 'dispatch_once', dispatch)
    assert _send(atomic) == EN


def test_retry_prompt_limited_to_initial_timeout(ready):
    _finish(ready)
    timeout = 'candidate_model_timeout'
    assert 'reenvía la solicitud' in _send(_failed(ready, blocker=timeout))
    assert _send(_failed(ready, switch='en-US', blocker=timeout, uid=44)) == EN
