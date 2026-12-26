"""Exercise private presentation and widget controls through disposable owner fixtures."""
from datetime import timedelta

import pytest

from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_delivery import stage_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_handoff import _telegram_history_text, _telegram_text
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_reminders import _due_reply_locked, deliver_due_reminders
from alphonse.agent_v2.ipc import V2DaemonServer
from alphonse.agent_v2.owner_media import spoken_reply
from alphonse.agent_v2.users import V2UserStore
from test_owner_reminder_snapshot import create
from test_owner_telegram_handoff import ready
from test_owner_telegram_recovery_visibility import recovery_daemon, recovery_request


def test_clock_kept_for_audit_without_adding_desktop_disclaimer_to_telegram():
    time = '2026-12-26T01:51:00+00:00'
    clock = {'tool_id': 'native.owner_clock', 'arguments': {}, 'clock_observation': {
        'observed_at_utc': time, 'local_time': '2026-12-25T19:51:00-06:00', 'timezone': 'America/Mexico_City'}}
    body = 'Ya pasaron las 19:47. No pude confirmar el envío. Revisa solo el panel C.'
    observations = {'a': clock}
    assert _telegram_text(body, observations) == body
    audit = _telegram_history_text(body, observations)
    assert time in audit and body in audit
    assert _telegram_text(body, observations, legacy=True) == audit
    observations['b'] = {'tool_id': 'native.owner_schedules', 'arguments': {}}
    assert _telegram_text(body, observations) == body
    assert 'Desktop' not in _telegram_history_text(body, observations)
    assert 'Desktop' in _telegram_text(body, observations, legacy=True)
    assert _telegram_text('Host clock observed as of: a quotation', {}) == 'Host clock observed as of: a quotation'


@pytest.mark.parametrize('source,spoken', [
    ('-3 °C\n+5 °C', '-3 °C\n+5 °C'),
    ('**Ahora:** espera hasta las 19:51.\n- No abras el horno.', 'Ahora: espera hasta las 19:51.\nNo abras el horno.'),
    ('### Check C\n* Only **C** needs checking. -3 °C, 2 × 4.', 'Check C\nOnly C needs checking. -3 °C, 2 × 4.'),
    ('Revisa [el panel](https://example.org/test) at 8:15. A_B, 4 * 5.', 'Revisa el panel at 8:15. A_B, 4 * 5.'),
])
def test_speech_keeps_actions_negations_and_times(source, spoken):
    assert spoken_reply(source) == spoken


@pytest.mark.parametrize('text', ['[[rate 99]] Do not skip the warning.', '- 3 °C', 'Wait\n- 3 minutes', '+ 5 °C'])
def test_ambiguous_or_unsupported_speech_uses_the_text_fallback(text):
    with pytest.raises(ValueError):
        spoken_reply(text)


@pytest.mark.parametrize('state', ['open', 'pending', 'started_unconfirmed', 'provider_accepted', 'expired', 'revoked'])
def test_widget_cancellation_and_snapshot_share_delivery_authority(ready, state):
    queue, atomic, context = ready
    owner = atomic.task.user
    due, key, _ = create(ready)
    daemon = recovery_daemon(queue)
    daemon.runtime.user_store = V2UserStore(queue.db_path)
    daemon.experimental_owner_only = True
    server = V2DaemonServer(daemon, experimental_owner_ingress=True)

    def snapshot(**params):
        return recovery_request(server, 'owner_reminder_snapshot', **params)['items']

    def cancel():
        return recovery_request(server, 'experimental_owner_cancel_schedule', scheduled_task_id=key)

    assert snapshot(user=owner)[0]['id'] == key
    for params in [{}, {'user': 'other'}, {'user': owner, 'chat_id': '123'}]:
        with pytest.raises(RuntimeError):
            snapshot(**params)
    queue._owner_schedule_clock = lambda: due
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        if state in {'pending', 'started_unconfirmed', 'provider_accepted'}:
            stage_locked(conn, _due_reply_locked(conn, key, due),
                         verify=lambda db, reply: reply == _due_reply_locked(db, key, due))
            conn.execute('UPDATE v2_owner_telegram_replies SET status=?,reply_provider_message_id=? WHERE message_id=?',
                         (state, 'accepted' if state == 'provider_accepted' else '', key))
        if state == 'expired':
            queue._owner_schedule_clock = lambda: due + timedelta(minutes=2)
        if state == 'revoked':
            conn.execute('UPDATE v2_user_addresses SET is_active=0')
    if state in {'open', 'pending'}:
        assert cancel() == dict(status='cancelled', scheduled_task_id=key, execution_may_have_started=False)
        assert snapshot(user=owner) == []
    else:
        with pytest.raises(RuntimeError):
            cancel()
        if state in {'expired', 'revoked'}:
            assert not snapshot(user=owner)
        else:
            assert snapshot(user=owner)[0]['state'] == ('accepted' if state == 'provider_accepted' else 'unconfirmed')
    sent = []
    deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
                          send=lambda **kwargs: sent.append(kwargs), stopping=lambda: False)
    assert not sent
