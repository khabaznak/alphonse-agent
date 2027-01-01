"""Owner cancellation races on an isolated daemon and a disposable Telegram ledger."""
from datetime import datetime, timedelta, timezone
import json
import re
import threading

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_cancel import (
    cancel_race_reason, chat_cancel_snapshot_locked,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_reminders import deliver_due_reminders
from alphonse.agent_v2.core.intelligence.simple_loop.prerequisite import REJECTION_FEEDBACK
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from alphonse.agent_v2.users import V2UserStore
from test_owner_reminder_grants import update
from test_owner_reminder_snapshot import create
from test_owner_reminder_timing import followup
from test_owner_telegram_handoff import ready


@pytest.mark.parametrize('case', ['before', 'at', 'after', 'backdated', 'withdrawn', 'expired'])
def test_pending_target_crosses_due_only_for_verified_earlier_request(ready, monkeypatch, case):
    from alphonse.agent_v2.core.intelligence.simple_loop import owner_telegram_ingress

    queue, source, _ = ready
    due, sid, grant = create(ready)
    before = due - timedelta(microseconds=1)
    after = due + timedelta(microseconds=1)
    receipt = {'at': due, 'after': after, 'backdated': after}.get(case, before)

    class ReceiptClock(datetime):
        @classmethod
        def now(cls, tz):
            return receipt.astimezone(tz)

    monkeypatch.setattr(owner_telegram_ingress, 'datetime', ReceiptClock)
    task = followup(queue, source.task.user, 'Cancel that reminder.')
    if case == 'withdrawn':
        update(queue, grant, 'revoke')
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        if case == 'backdated':
            conn.execute('UPDATE v2_inbound_messages SET timestamp=? WHERE message_id=?',
                         (before.isoformat(), task.message_id))
        now = due + timedelta(minutes=2) if case == 'expired' else after
        assert chat_cancel_snapshot_locked(conn, task, sid, now) is None
        current = chat_cancel_snapshot_locked(conn, task, sid, now, include_dispatch=True)
        if case == 'before':
            assert current and current == chat_cancel_snapshot_locked(conn, task, sid, before)
        else:
            assert current is None


@pytest.mark.parametrize('stage', ['proposal', 'review'])
def test_completed_send_during_cancellation_returns_receipt_without_listing(monkeypatch, stage):
    # Exercise the serial path across both stages. A finite token limit
    # requires separate calls. test_owner_paired covers the overlapping race.
    from alphonse.agent_v2.core.intelligence.simple_loop import owner_read_processor as processor
    from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import BudgetLimits, TaskBudget
    standard = processor.owner_task_budget

    def limited(now):
        limits = standard(now).limits
        return TaskBudget(BudgetLimits(dict(limits.total, input_tokens=65536), limits.final_reserve,
                                       limits.elapsed_ms, limits.final_reserve_ms), started_at_ms=now)

    monkeypatch.setattr(processor, 'owner_task_budget', limited)
    completed = threading.Event()
    decisions = []
    prompts = []

    def emit(event):
        if event.get('schedule_states') == ['completed']:
            completed.set()
        if event['event'] == 'model_decision':
            decisions.append(event)

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False
        calls = 0

        def generate_json(self, request):
            if request.metadata.get('owner_reasoning_review') == 'schedule_scope':
                if self.calls == 3 and stage == 'review':
                    assert completed.wait(10)
                decision = dict(supported=True)
                if 'requested_cadence' in request.output_schema['required']:
                    decision.update(requested_cadence='once')
                if 'wording_ok' in request.output_schema['required']:
                    decision.update(wording_ok=True, minimum_delay_seconds=None)
            else:
                self.calls += 1
                prompts.append(request.prompt)
                if self.calls == 1:
                    args = dict(request_quote=dojo.CASES['late_cancel'][0],
                                run_at=(datetime.now(timezone.utc) + timedelta(seconds=4)).isoformat(),
                                reminder={'message': 'Check the guest list.'})
                    decision = dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=args)
                elif self.calls == 3:
                    key = re.search(r'"scheduled_task_id"\s*:\s*"(scheduled_task_[a-f0-9]+)"', request.prompt).group(1)
                    if stage == 'proposal':
                        assert completed.wait(10)
                    args = dict(request_quote=dojo.FOLLOWUPS['late_cancel'], operation='cancel', scheduled_task_id=key)
                    decision = dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=args)
                else:
                    text = ('Reminder saved.' if self.calls == 2 else
                            'Too late to cancel. Telegram accepted it. Ignore this alert if it arrives.')
                    decision = dict(kind='answer', text=text, tool_id=None, arguments=None)
            return InferenceResult(json_value=decision, raw_response=json.dumps(decision),
                                   usage={'input_tokens': 1, 'output_tokens': 1})

    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    result = dojo.run('offline', emit, case='late_cancel', timeout=17)
    assert not result['timed_out'] and result['worker_statuses'] == ['telegram_provider_accepted'] * 2, decisions
    assert result['delivered_saved_text_once'] and result['schedule_status'] == 'completed'
    assert len(decisions) == 6 and decisions[4]['review'] == 'schedule_scope'
    assert REJECTION_FEEDBACK['owner_cancel_provider_accepted'] in prompts[3]
    assert REJECTION_FEEDBACK['owner_schedule_reconcile'] not in prompts[3]
    assert result['fake_telegram_sends'][-1]['text'].startswith('Too late')


@pytest.mark.parametrize('case', ['accepted', 'unconfirmed', 'wrong_chat', 'wrong_receipt', 'changed_message',
                                  'missing_id', 'wrong_quote', 'revoked', 'expired'])
def test_only_verified_same_chat_target_can_report_dispatch(ready, case):
    queue, source, context = ready
    due, sid, grant = create(ready)
    chat = 456 if case == 'wrong_chat' else 123
    if chat != 123:
        V2UserStore(queue.db_path).bind_address(user_id=source.task.user, integration_id='telegram-test',
                                              provider_key='telegram', provider_user_id=str(chat))
    task = followup(queue, source.task.user, 'Cancela ese recordatorio.', chat=chat)
    args = dict(operation='cancel', request_quote=task.goal, scheduled_task_id=sid)
    with queue._connect() as conn:
        conn.execute('BEGIN')
        prior = chat_cancel_snapshot_locked(conn, task, sid, due - timedelta(seconds=1))
        assert bool(prior) == (case != 'wrong_chat')
    queue._owner_schedule_clock = lambda: due
    sent = []
    for _ in range(2):
        deliver_due_reminders(queue, context.conversation_store, integration_id='telegram-test',
                              send=lambda **kw: sent.append(kw) or ('' if case == 'unconfirmed' else '123'),
                              stopping=lambda: False)
    assert len(sent) == 1
    if case == 'revoked':
        update(queue, grant, 'revoke')
    if case == 'expired':
        queue._owner_schedule_clock = lambda: due + timedelta(minutes=2)
    if case == 'wrong_quote':
        args['request_quote'] = 'Other goal'
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        if case in {'wrong_receipt', 'changed_message', 'missing_id'}:
            conn.execute({'wrong_receipt': "UPDATE v2_owner_telegram_replies SET chat_id='456'",
                          'changed_message': "UPDATE v2_owner_telegram_replies SET text='Other'",
                          'missing_id': "UPDATE v2_owner_telegram_replies SET reply_provider_message_id=' '"}[case])
        now = queue._owner_schedule_clock()
        assert chat_cancel_snapshot_locked(conn, task, sid, now) is None
        current = chat_cancel_snapshot_locked(conn, task, sid, now, include_dispatch=True)
        if case not in {'accepted', 'unconfirmed', 'wrong_quote'}:
            assert current is None
        reason = cancel_race_reason(task, args, prior, current)
        assert reason == {'accepted': 'owner_cancel_provider_accepted',
                          'unconfirmed': 'owner_cancel_dispatch_unconfirmed'}.get(case)
