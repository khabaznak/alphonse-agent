"""Cancellation scope, metering and refusal tests without an inference provider."""

from datetime import datetime, timedelta, timezone
import json
import re
import time
import threading
from types import SimpleNamespace
import pytest
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner, _ledger
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait
from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import (
    TaskBudget,
    BudgetLimits,
    BudgetExhausted,
)


@pytest.mark.parametrize(
    'case',
    [
        'cancel',
        'spanish',
        'decline',
        'unrelated',
        'quoted',
        'veto',
        'failure',
        'plan_failure',
        'killed',
        'early',
        'late',
        'missing',
        'restart',
        'overlap_missing',
        'overlap_known',
        'matched_question',
        'plain_question',
        'short_question',
        'partial',
        'clauses',
        'corrected',
        'overrun',
    ],
)
def test_cancellation(monkeypatch, case, tmp_path):
    prompt = 'In ten minutes remind me to check the guest list.'
    correction = 'Wait, keep the guest list reminder active.'
    questions = ('matched_question', 'plain_question', 'short_question', 'partial', 'clauses')
    overlap = case in ('overlap_missing', 'overlap_known')
    cancel = {
        'overlap_missing': 'Count words in the guest list reminder',
        'overlap_known': 'Count words in the guest list reminder',
        'short_question': 'Count the guest list',
        'plain_question': 'How many words are in the guest list',
        'partial': 'Count the guest arrivals',
        'clauses': 'Read the guest list, then count the words.',
        'matched_question': 'How many words are in “guest list”?',
        'unrelated': 'Who painted Guernica?',
        'quoted': 'Translate “Cancel the guest list reminder.”',
        'decline': 'Please do not cancel my guest list reminder.',
        'spanish': 'Cancela el aviso de la lista de invitados.',
    }.get(case, 'Please cancel the guest list reminder now.')
    alert = 'Revisar la lista de invitados.' if case == 'spanish' else 'Check the guest list.'
    calls = []
    gate = threading.Barrier(2, timeout=4)
    cut = threading.Event()
    ordinary = case in (*questions, 'unrelated', 'quoted', 'decline')
    answer = '4.' if overlap else '2.' if case in questions else '42.'
    paired_case = not ordinary and case not in ('early', 'overrun')
    observations = []

    def checkpoint(*, full=False):
        with queue._connect() as conn:
            rows = conn.execute("""SELECT c.task_state_json FROM v2_task_checkpoints c
                JOIN v2_owner_telegram_ingress i ON i.message_id=c.task_id WHERE i.provider_message_id='2'""").fetchall()
            raw = json.loads(rows[0][0])
            return raw if full else raw['metadata']

    if case == 'overrun':
        from alphonse.agent_v2.core.intelligence.simple_loop import owner_read_processor as processor

        standard = processor.owner_task_budget

        def limited(now):
            budget = standard(now)
            if turn == 1:
                return budget
            limits = budget.limits
            return TaskBudget(
                BudgetLimits(
                    dict(limits.total, input_tokens=65536),
                    limits.final_reserve,
                    limits.elapsed_ms,
                    limits.final_reserve_ms,
                ),
                started_at_ms=now,
            )

        monkeypatch.setattr(processor, 'owner_task_budget', limited)

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def generate_json(self, r):
            role = r.metadata.get('owner_reasoning_review')
            paired = r.metadata.get('paired_review', False)
            calls.append((turn, role, paired))
            count = calls.count((2, None, False))
            usage = dict(input_tokens=100, output_tokens=20)
            if (
                turn == 2
                and paired_case
                and (paired or (not role and count == 1))
                and not (case == 'corrected' and cut.is_set())
            ):
                gate.wait()
                if paired:
                    if case == 'restart':
                        import sqlite3

                        with queue._connect() as conn, sqlite3.connect(tmp_path / 'snapshot.sqlite') as target:
                            conn.backup(target)
                    raw = checkpoint()
                    observed = TaskBudget.from_dict(raw['single_loop_checkpoint']['budget'])
                    observations.append((raw['paired_cancel_review'], observed))
                    if case == 'corrected':
                        fake.offer(correction)
                        while time.monotonic() < deadline:
                            with queue._connect() as conn:
                                if (
                                    conn.execute('SELECT COUNT(*) FROM v2_owner_telegram_ingress').fetchone()[0]
                                    == 3
                                ):
                                    break
                            time.sleep(0.02)
                        else:
                            raise AssertionError('No correction received')
                    if case == 'killed':
                        daemon.trigger_killswitch(actor_user_id=owner.user_id)
                        cut.set()
                    if case == 'late':
                        queue._owner_schedule_clock = lambda: due + timedelta(seconds=1)
                        _wait(queue, owner, time.monotonic() + 6, 1, 1)
                if case == 'killed':
                    assert cut.wait(6) and r.cancel_checker()
                    raise ValueError('inference_cancelled')
                if case == 'failure' and paired or case == 'plan_failure' and not paired:
                    raise ValueError('provider_timeout')
            if case == 'overrun' and turn == 2:
                usage['input_tokens'] = 50000
            if (case in ('missing', 'overlap_missing') or ordinary) and paired:
                usage = {}
            if role == 'schedule_recovery':
                v = dict(supported=True, claimed_changes=[], independent_request='', independent_reply='')
            elif role == 'reminder_declined':
                v = dict(
                    supported=False,
                    unrelated=True,
                    claims_change=False,
                    independent_request=cancel,
                    reply_evidence=answer,
                )
            elif role:
                if turn == 1:
                    v = dict(
                        supported=True, requested_cadence='once', wording_ok=True, minimum_delay_seconds=None
                    )
                    if 'receipt_completes_request' in r.output_schema['required']:
                        v['receipt_completes_request'] = True
                elif role == 'schedule_scope' and not paired and case == 'corrected':
                    request = json.loads(r.prompt.split('\n\n', 1)[1])
                    assert request['subsequent_messages'] == [correction]
                    cut.set()
                    v = dict(supported=True, still_current=False)
                elif paired:
                    v = dict(
                        supported=not overlap and case not in ('veto', 'decline'),
                        receipt_language='es' if case == 'spanish' else 'en',
                    )
                else:
                    v = dict(supported=True, receipt_completes_request=True)
            elif turn == 2 and (count > 1 or ordinary or overlap):
                v = dict(kind='answer', tool_id=None, text=answer, arguments=None)
                if 'reply_language' in r.output_schema['required']:
                    v['reply_language'] = 'en'
            else:
                if turn == 1:
                    args = dict(
                        request_quote=prompt,
                        run_at=(datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat(),
                        reminder={
                            'message': alert,
                            'confirmation': (
                                'Guardé el aviso para el {date} a las {time}.'
                                if case == 'spanish'
                                else 'Saved the reminder for {date} at {time}.'
                            ),
                        },
                    )
                else:
                    checks, _ = json.JSONDecoder().raw_decode(
                        re.search(r'"same_chat_checks"\s*:\s*(\[.*)', r.prompt).group(1)
                    )
                    args = dict(
                        request_quote=cancel,
                        operation='cancel',
                        scheduled_task_id=checks[0]['scheduled_task_id'],
                    )
                v = dict(
                    kind='tool',
                    tool_id='native.scheduled_task',
                    text=None,
                    arguments=args,
                    reply_language='es' if case == 'spanish' else 'en',
                )
            return InferenceResult(json_value=v, raw_response=json.dumps(v), usage=usage)

    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    with dojo.telegram_session(
        'offline', lambda x: None, prompt=prompt, zone='UTC', transport=Owner
    ) as session:
        queue, owner, _, daemon, fake = session
        deadline = time.monotonic() + 12
        turn = 1
        daemon.start()
        try:
            for turn, text in enumerate((prompt, cancel), 1):
                if turn == 2:
                    due = datetime.fromisoformat(records[0]['due_at'])
                    queue._owner_schedule_clock = lambda: due - timedelta(seconds=30 if case == 'early' else 10)
                fake.offer(text)
                if turn == 2 and case == 'overlap_missing':
                    while time.monotonic() < deadline and len(fake.sent) < 2:
                        time.sleep(0.02)
                    break
                if turn == 2 and case == 'killed':
                    assert cut.wait(6)
                    break
                if turn == 2 and case == 'corrected':
                    assert cut.wait(6)
                    _, records = _wait(queue, owner, deadline, 3, 0)
                    break
                if turn == 2 and case in ('failure', 'plan_failure', 'missing', 'overrun'):
                    while time.monotonic() < deadline:
                        try:
                            if case == 'overrun' and (
                                len(calls) >= 3 and not checkpoint().get('owner_read_pending_action')
                            ):
                                break
                            if observations and not checkpoint().get('paired_cancel_review'):
                                break
                        except IndexError:
                            pass
                        time.sleep(0.05)
                    break
                _, records = _wait(queue, owner, deadline, turn, 0)
        finally:
            daemon.stop()
        with queue._connect() as conn:
            _, records = _ledger(conn, owner.user_id)
        state = checkpoint()
        if case == 'overlap_missing':
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_cancel_pair import (
                discarded_review_blocked_locked,
            )

            raw = checkpoint(full=True)
            task = SimpleNamespace(message_id=raw['message_id'], user=owner.user_id, goal=cancel, metadata={})
            with queue._connect() as conn:
                assert discarded_review_blocked_locked(conn, raw, task)
                for field in ('message_id', 'user', 'goal'):
                    assert not discarded_review_blocked_locked(conn, dict(raw, **{field: 'different'}), task)
                for field in (
                    'owner_read_observations',
                    'owner_bash_dispatch_started',
                    'discarded_cancel_review',
                ):
                    changed = dict(raw, metadata=dict(raw['metadata'], **{field: 'invalid'}))
                    assert not discarded_review_blocked_locked(conn, changed, task)
                raw['metadata']['single_loop_checkpoint']['state']['status'] = 'running'
                assert not discarded_review_blocked_locked(conn, raw, task)
        if case == 'restart':
            # Start a fresh daemon over a copy captured with both calls outstanding.
            # The original process can finish without changing the frozen snapshot.
            db = tmp_path / 'snapshot.sqlite'
            queue = dojo.SQLiteMessageQueue(db, experimental_claim_fencing=True)
            store = dojo.SQLiteIntegrationStore(db)
            store.resolve_credentials = lambda *a, **kw: dict(bot_token='synthetic')
            runtime = dojo.build_runtime_host(
                user_store=dojo.V2UserStore(db),
                messages=queue,
                question_store=dojo.SQLiteQuestionStore(db),
                conversation_store=dojo.SQLiteConversationStore(db),
                outbox=dojo.SQLiteOutboundStore(db),
                integration_store=store,
                inference=router,
                experimental_owner_read=True,
                owner_selected_draft_sink=lambda *_: None,
            )
            second = dojo.V2Daemon(
                runtime, daemon_id='paired-restart', experimental_owner_only=True, owner_telegram_enabled=True
            )
            second._acquire_single_instance_lock = lambda: None
            second._release_single_instance_lock = lambda: None
            second.ipc.start = lambda: None
            second.ipc.stop = lambda: None
            fake.get_updates = lambda **kw: []
            count = len(calls)
            sent = len(fake.sent)
            frozen = checkpoint()
            assert 'paired_cancel_review' in frozen
            queue._owner_schedule_clock = lambda: due - timedelta(seconds=3)
            second.start()
            try:
                time.sleep(0.5)
                assert len(calls) == count
                assert len(fake.sent) == sent
                queue._owner_schedule_clock = lambda: due + timedelta(seconds=1)
                _, after = _wait(queue, owner, time.monotonic() + 5, 1, 1)
                assert after[0]['delivery'] == 'provider_accepted'
                assert [s['text'] for s in fake.sent[sent:]] == [alert]
                assert checkpoint()['paired_cancel_review'] == frozen['paired_cancel_review']
                assert len(calls) == count
            finally:
                second.stop()
            return
    if ordinary or case == 'overlap_known':
        assert fake.sent[1]['text'] == answer
        assert 'discarded_cancel_review' not in state
    if case == 'overlap_missing':
        assert 'discarded_cancel_review' in state
        assert len(calls) == 4
        assert len(fake.sent) == 2
        assert 'please resend' in fake.sent[1]['text']
        assert '4.' not in fake.sent[1]['text']
        budget = TaskBudget.from_dict(state['single_loop_checkpoint']['budget'])
        (rid,) = budget.usage()['unknown_usage']
        row = budget.to_dict()['reservations'][rid]
        assert row['actual'] == row['reserved']
        with pytest.raises(BudgetExhausted, match='unresolved'):
            budget.reserve('retry', kind='model', amounts=model(), now_ms=budget.last_observed_at_ms)
    assert [item['operation'] for item in fake.commits] == (
        ['create', 'cancel'] if case in ('cancel', 'spanish', 'early') else ['create']
    )
    if case in ('cancel', 'spanish', 'early'):
        assert len(calls) == 4 and records[0]['status'] == 'cancelled'
        assert ('Cancelé' if case == 'spanish' else 'cancelled') in fake.sent[1]['text']
    if case == 'late':
        assert records[0]['delivery'] == 'provider_accepted'
        assert [s['text'] for s in fake.sent].count(alert) == 1
    elif case not in ('cancel', 'early', 'spanish'):
        assert records[0]['status'] == 'active'
    if case == 'overrun':
        budget = TaskBudget.from_dict(state['single_loop_checkpoint']['budget'])
        assert (
            len(calls) == 3
            and budget.usage()['charged']['input_tokens'] == 50000
            and not budget.within_work_limits()
        )
        assert budget.within_total_limits()
    if paired_case:
        ((marker, pending),) = observations
        expected = {marker['reservation_id'], marker['parent_id']}
        assert set(pending.usage()['in_flight']) == expected
        if case == 'cancel':
            assert all(v is None for v in pending.limits.total.values())
        # Simulate recovery by rebuilding from the durable snapshot. A crash
        # cannot refund either attempt or authorize any further inference.
        with pytest.raises(BudgetExhausted, match='unresolved'):
            pending.reserve('third', kind='model', amounts=model(), now_ms=pending.last_observed_at_ms)
        budget = TaskBudget.from_dict(state['single_loop_checkpoint']['budget'])
        if case != 'killed':
            assert not budget.usage()['in_flight']
            assert all(budget.to_dict()['reservations'][key]['status'] == 'settled' for key in expected)
            if case in ('failure', 'plan_failure', 'missing'):
                assert len(budget.usage()['unknown_usage']) == 1
            if case == 'corrected':
                assert not any('I cancelled' in s['text'] for s in fake.sent)
    else:
        assert not observations
        assert all(not paired for _, _, paired in calls)


def model():
    return dict(actions=0, model_calls=1, input_tokens=100, output_tokens=50)


@pytest.mark.parametrize(
    'dimension', ['actions', 'model_calls', 'input_tokens', 'output_tokens', 'elapsed_ms', None]
)
def test_pair_limits(dimension):
    forecast = model()
    limits = dict.fromkeys(forecast)
    if dimension in limits:
        limits[dimension] = 3 * forecast[dimension]
    elapsed = 3000 if dimension == 'elapsed_ms' else None
    budget = TaskBudget(BudgetLimits(limits, forecast, elapsed, 0), started_at_ms=0)
    active = budget.reserve_planner_and_review('plan', forecast, 'review', forecast, now_ms=100)
    assert active == (dimension is None)
    assert budget.within_work_limits()
    assert len(budget.usage()['in_flight']) == (2 if active else 1)
    with pytest.raises(BudgetExhausted, match='unresolved'):
        budget.reserve('third', kind='model', amounts=forecast, now_ms=200)
    for key in budget.usage()['in_flight']:
        budget.settle(key, outcome='success', input_tokens=100, output_tokens=50)
    budget.reserve('finish', kind='model', amounts=forecast, now_ms=2300, lane='final')
    assert budget.within_total_limits()
