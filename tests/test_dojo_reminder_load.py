"""Scripted races only. Conversational judgment requires a separate Dojo run."""
from datetime import datetime
import json

import pytest

from alphonse.agent_v2.evaluation import dojo_reminder_load as load


@pytest.mark.parametrize('case', load.TRIALS)
def test_reminder_load(case):
    trial = load.TRIALS[case]
    row = load.run(case)
    result = row['result']
    assert not result['timed_out'], row
    commits = result['commit_observations']
    assert commits[0]['operation'] == 'create'
    assert result['offer_offsets']['1'] <= commits[0]['elapsed'] <= result['fake_telegram_sends'][0]['elapsed']
    # A rejected update, lost dispatch race or grant revocation is not a committed
    # model-selected cancellation. Revocation is a separate settings transaction.
    expected_change = row['original_suppressed'] and trial.review == 'approve'
    assert len(commits) == (2 if expected_change else 1)
    if expected_change:
        assert commits[1]['operation'] == ('revise' if trial.variant == 'revision' else 'cancel')
        assert result['offer_offsets']['2'] <= commits[1]['elapsed']
    pause, = row['pauses']
    assert pause['stage'] == trial.stage and pause['seconds'] >= trial.delay
    assert result['missed_window'] == (case == 'confirmation_late')
    if case == 'confirmation_late':
        assert row['received_lead_seconds'] is None and result['update_lead_seconds'] is None
        assert not row['review_reached'] and set(result['turn_timings']) == {'1'}
        assert result['fake_telegram_sends'][0]['text'] == load.ORIGINAL
    else:
        assert set(result['turn_timings']) == {'1', '2'}
        assert 0 < row['received_lead_seconds'] <= result['update_lead_seconds'] <= trial.lead
        assert row['review_reached']
    if trial.independent:
        other = row['independent']
        assert pause['started_at'] <= other['offered_at'] < pause['ended_at']
        assert other['offered_at'] <= other['started_at'] <= other['observed_at']
        assert other['answer'] == '56' and 'client_acknowledged' in result['worker_statuses']
    assert row['failures'] == (['TimeoutError'] if trial.review == 'fail' else [])
    assert row['revocations'] == ([dict(event='revoked', cancelled=1)] if trial.review == 'revoke' else [])
    if trial.barrier == 'sent' or trial.review in {'deny', 'fail'}:
        assert row['schedule_states'] == ['completed'] and not result['changes']
        assert not row['original_suppressed'] and row['original_attempts'] == 1
        assert result['delivered_saved_text_once'] and result['due_response_not_early']
        assert row['replacement_attempts'] == 0
        if trial.barrier == 'sent':
            alert = next(s for s in result['fake_telegram_sends'] if s['text'] == load.ORIGINAL)
            assert pause['started_at'] < alert['sent_at'] < pause['ended_at']
        return
    assert row['original_suppressed'] and row['original_attempts'] == 0
    assert datetime.fromisoformat(result['observed_until']) > datetime.fromisoformat(result['original_due'])
    revised = trial.variant == 'revision' and trial.review == 'approve'
    assert row['schedule_states'] == (['cancelled', 'completed'] if revised else ['cancelled'])
    assert len(result['changes']) == row['replacement_attempts'] == int(revised)
    if revised:
        assert result['delivered_saved_text_once'] and result['due_response_not_early']
    if trial.barrier == 'due':
        assert row['observed_suppression_lead_seconds'] > 0 > row['answer_lead_seconds']
    if trial.barrier == 'late_scan':
        assert row['observed_suppression_lead_seconds'] < 0 and row['answer_lead_seconds'] < 0


@pytest.mark.parametrize('variant, operation', [('complete', 'cancel'), ('revision', 'revise')])
def test_other_alert_runs_during_review(monkeypatch, variant, operation):
    """A held review of one check must not pause a second check in the same chat."""
    from datetime import timedelta
    from types import SimpleNamespace

    from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_origin import create_schedule_origin_locked
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_ingress import enqueue_telegram_owner
    from alphonse.agent_v2.core.intelligence.simple_loop.prerequisite import REJECTION_FEEDBACK
    from alphonse.agent_v2.core.messages.claim_fence import fenced_claim_transaction
    from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER, ScheduledTaskStore

    unrelated = 'Water the garden.'
    trial = load.Trial(variant, 'review', barrier='sent')
    reviews = []
    rejections = []

    class TwoChecks(load.Script):
        target = None

        def daemon(self, runtime, **kwargs):
            daemon = super().daemon(runtime, **kwargs)
            update = {'update_id': 0, 'message': {'message_id': 80, 'text': 'Remind me to water the garden.',
                      'from': {'id': 123}, 'chat': {'id': 123, 'type': 'private'}}}
            mid = enqueue_telegram_owner(self.queue, integration_id='telegram-test', update=update)
            claimed = self.queue.claim_next()
            self.claim = claimed.claim_receipt
            self.source = SimpleNamespace(user=claimed.message.user, message_id=mid, goal=update['message']['text'])
            return daemon

        def observe(self, event):
            super().observe(event)
            if self.target is None and event.get('schedule_states') == ['active']:
                store = ScheduledTaskStore(self.queue.db_path)
                with self.queue._connect() as conn, fenced_claim_transaction(conn, self.claim, clock=load.now):
                    self.target, = conn.execute('SELECT scheduled_task_id FROM v2_scheduled_tasks').fetchone()
                    record = store.create_task(owner_user_id=self.source.user, name='Garden', prompt=self.source.goal,
                        schedule_kind='once', run_at=(self.due - timedelta(seconds=1.3)).isoformat(),
                        delivery_mode='direct', job_kind=OWNER_TELEGRAM_REMINDER, payload={'message': unrelated},
                        idempotency_key='owner-schedule:' + self.source.message_id, now=load.now(), connection=conn)
                    create_schedule_origin_locked(conn, self.source, record)

        def decide(self, request):
            if request.metadata.get('owner_reasoning_review') == 'schedule_scope' and self.calls >= 3:
                evidence = json.loads(request.prompt.split('\n\n', 1)[1])
                reviews.append(evidence['proposed_action']['operation'])
            if REJECTION_FEEDBACK['owner_schedule_reconcile'] in request.prompt:
                rejections.append('owner_schedule_reconcile')
            choice = super().decide(request)
            if choice.get('kind') == 'tool' and choice['arguments'].get('operation') == operation:
                assert self.target in request.prompt
                choice['arguments']['scheduled_task_id'] = self.target
            return choice

    monkeypatch.setitem(load.TRIALS, 'other', trial)
    monkeypatch.setattr(load, 'Script', TwoChecks)
    row = load.run('other')
    assert not row['result']['timed_out'] and row['review_reached'], row
    alert, = [s for s in row['result']['fake_telegram_sends'] if s['text'] == unrelated]
    pause, = row['pauses']
    assert pause['started_at'] < alert['sent_at'] < pause['ended_at']
    assert reviews == [operation]
    assert not rejections, (rejections, row['schedule_states'], row['answer_lead_seconds'])
    expected = {unrelated}
    if operation == 'revise':
        expected.add(load.REPLACEMENT)
    assert row['schedule_states'] == ['cancelled'] + ['completed'] * len(expected), row
    assert row['original_attempts'] == 0 and row['original_suppressed']
    records = row['result']['records'][1:]
    assert {json.loads(r['payload_json'])['message'] for r in records} == expected
    for record in records:
        text = json.loads(record['payload_json'])['message']
        sent, = [s for s in row['result']['fake_telegram_sends'] if s['text'] == text]
        assert record['delivery'] == 'provider_accepted' and sent['chat_id'] == '123'
        assert datetime.fromisoformat(sent['sent_at']) >= datetime.fromisoformat(json.loads(record['schedule_json'])['run_at'])
