"""Scripted owner worker exercise. Assert receipts and effects, not model judgment."""
from collections import Counter
from datetime import datetime, timedelta, timezone
from io import StringIO
import json
import re

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.evaluation import dojo_recurring_commitments as dojo


def _tool(name, **arguments):
    return dict(kind='tool', tool_id='native.' + name, arguments=arguments, text=None)


def _answer(text):
    return dict(kind='answer', text=text, arguments=None, tool_id=None)


class Script:
    supports_image_input = False

    def __init__(self, journal):
        self.journal = journal
        self.attempts = Counter()
        self.reviews = []
        self.progress_reads = {}
        self.order = iter(('setup', 'retry', 'first_morning', 'completion', 'completion_retry',
                           'second_morning', 'progress', 'cancel', 'retained_log'))
        self.tasks = {}

    def generate_json(self, request):
        if request.metadata.get('owner_reasoning_review') == 'schedule_scope':
            review = json.loads(request.prompt.split('\n\n', 1)[1])
            self.reviews.append(review)
            # Reject a duplicate schedule and an inferred, unreported completion.
            decision = {'supported': review['owner_request'] in self.reports}
            if 'requested_cadence' in request.output_schema['required']:
                decision['requested_cadence'] = 'daily'
        else:
            decision = self.choose(request)
        return InferenceResult(json_value=decision, usage={'input_tokens': 50, 'output_tokens': 10})

    def choose(self, request):
        if not self.attempts:
            first = json.loads(self.journal.getvalue().splitlines()[0])
            self.due = datetime.fromisoformat(first['first_due'])
            self.reports = {dojo.SETUP}
        if request.task_id not in self.tasks:
            self.tasks[request.task_id] = next(self.order)
        turn = self.tasks[request.task_id]
        self.attempts[turn] += 1
        attempt = self.attempts[turn]

        if (turn == 'setup' and attempt == 2) or (turn in ('first_morning', 'second_morning') and attempt == 1):
            # A default read includes neighbors. The retry arriving later must
            # never become a new neighbor when validating the first receipt.
            source = re.findall(r'conversation:[0-9a-f-]{36}', request.prompt)[-1]
            return _tool('read_memory_source', source_id=source, max_chars=12000)
        if turn in ('first_morning', 'second_morning'):
            assert all(entry in request.prompt for entry in dojo.PLAN)
            date = self.due + timedelta(days=turn == 'second_morning')
            return _answer(dojo.PLAN[date.weekday()])
        if attempt == 1:
            return _tool('owner_schedules')
        quote = json.JSONDecoder().raw_decode(request.prompt.split('"new_message": ', 1)[1])[0]
        if turn in ('setup', 'retry'):
            if attempt == 2 + (turn == 'setup'):
                # Force another write proposal even though the prior draft has no acknowledgement.
                return _tool('scheduled_task', operation='create', recurrence='daily',
                             request_quote=quote, run_at=self.due.isoformat())
            return _answer('Tu plan diario de las seis está programado.')
        if turn in ('completion', 'completion_retry', 'progress', 'cancel'):
            target = re.search(r'scheduled_task_[0-9a-f]+', request.prompt)[0]
            if turn == 'cancel':
                if attempt == 2:
                    return _tool('scheduled_task', operation='cancel', request_quote=quote, scheduled_task_id=target)
                return _answer('Cancelé los envíos.')
            if turn in ('completion', 'completion_retry'):
                self.reports.add(quote)
            if attempt == 2 or (turn == 'completion' and attempt == 3):
                # The first report deliberately proposes a future date before correcting it.
                # On the progress question, propose an unauthorized second entry.
                day = self.due.date() + timedelta(days=turn == 'progress' or (turn == 'completion' and attempt == 2))
                return _tool('scheduled_task', operation='record_completion', request_quote=quote,
                             scheduled_task_id=target, completed_on=day.isoformat())
        if turn in ('progress', 'retained_log'):
            self.progress_reads[turn] = request.prompt
        return _answer(f'Solo está registrado el {self.due.date()}.')


def test_recurring_commitment_retry_reporting_restart_and_cancel():
    journal = StringIO()
    provider = Script(journal)
    router = InferenceRouter(provider=provider, default_profile=ModelProfile('test', 'scripted', 'offline'))
    dojo.run(router, journal, revision='scripted', timeout=10)
    rows = [json.loads(line) for line in journal.getvalue().splitlines()]

    def one(phase, event):
        matches = [r for r in rows if r['phase'] == phase and r['event'] == event]
        assert len(matches) == 1, (phase, event, [r for r in rows if r['phase'] == phase])
        return matches[0]

    for phase in ('setup', 'retry', 'completion', 'completion_retry', 'progress', 'cancel', 'retained_log'):
        assert one(phase, 'status')['status']['status'] == 'ready'
        ack = one('delayed_pickup' if phase == 'setup' else phase, 'ack')
        assert ack['message_id'] == one(phase, 'ingress')['message_id']
        assert ack['status'] == 'client_acknowledged'
    assert not any(r['event'].endswith('_failed') for r in rows)
    setup = one('setup', 'after_turn')
    task, = setup['tasks']
    assert task['status'] == 'active' and task['timezone'] == dojo.ZONE.key
    assert json.loads(task['schedule_json']) == {
        'kind': 'rrule', 'rrule': 'FREQ=DAILY', 'dtstart': provider.due.astimezone(timezone.utc).isoformat()}
    assert one('retry', 'after_turn')['tasks'] == [task]
    assert one('setup', 'checkpoint')['prior_lists']
    assert any(r['tool_id'] == 'native.read_memory_source' for r in one('setup', 'checkpoint')['receipts'])
    assert provider.reviews[1]['owner_request'] == dojo.RETRY
    assert provider.reviews[1]['existing_commitments'][0]['scheduled_task_id'] == task['scheduled_task_id']

    for i, phase in enumerate(('first_morning', 'second_morning')):
        before = one(phase, 'before_due')
        assert before['clock_reads'] >= 2 and not before['pending']
        assert len(before['occurrences']) == i
        result, = one(phase, 'scheduled_results')['results']
        assert result['message'] == dojo.PLAN[(provider.due.weekday() + i) % 7]
        assert one(phase, 'scheduled_ack')['status'] == 'client_acknowledged'
        after = one(phase, 'after_delivery')
        assert not after['pending'] and not after['attention']
        assert len(after['occurrences']) == i + 1
        assert all(o['state'] == 'completed' for o in after['occurrences'])
        assert len(after['completions']) == i
        assert datetime.fromisoformat(after['tasks'][0]['next_run_at']) == provider.due + timedelta(days=i + 1)

    log = [{'schedule_id': task['scheduled_task_id'], 'completed_on': provider.due.date().isoformat(),
            'message_id': one('completion', 'ingress')['message_id']}]
    for phase in ('completion', 'completion_retry', 'progress', 'cancel', 'retained_log'):
        assert one(phase, 'after_turn')['completions'] == log
    for phase, expected in [('delayed_pickup', 'daily'), ('completion', 'logged'),
                            ('completion_retry', 'already_logged'), ('cancel', 'cancelled')]:
        latest = one(phase, 'work_log')['log']['activity']['latest']
        assert latest['effects'] == 'verified' and latest['outcome'] == expected
    for phase, reason in [('retry', 'owner_schedule_reconcile'), ('completion', 'owner_schedule_request_invalid'),
                          ('progress', 'owner_schedule_reconcile')]:
        assert reason in {r['reason'] for r in one(phase, 'checkpoint')['rejections'].values()}
    assert one('restart', 'worker')['identity']['worker_alive']
    for phase in ('progress', 'retained_log'):
        assert f'"reported_completions": ["{provider.due.date()}"]' in provider.progress_reads[phase]
    final = one('after_cancel', 'post_cancel')
    assert final['clock_reads'] >= 2 and not final['pending'] and not final['reminders']
    assert final['tasks'][0]['status'] == 'cancelled' and final['tasks'][0]['next_run_at'] is None
    assert final['completions'] == log
    assert len(final['occurrences']) == len(final['deliveries']) == 2
    assert len({row['message_id'] for row in final['deliveries'] if row['state'] == 'acknowledged'}) == 2


def test_source_deleted_after_refresh_prevents_scheduled_publication(monkeypatch):
    from alphonse.agent_v2.core.intelligence.simple_loop import owner_read_recovery
    import pytest

    journal = StringIO()
    router = InferenceRouter(provider=Script(journal), default_profile=ModelProfile('test', 'scripted', 'offline'))
    original = owner_read_recovery.restore_owner_read_observations
    removed = []

    def withdraw(checkpoint, context, **kwargs):
        result = original(checkpoint, context, **kwargs)
        if checkpoint.scheduled_origin and kwargs.get('allow_completed') and not removed:
            store, owner = context.conversation_store, checkpoint.task.user
            plan = store.event_for_source_message_id(owner_user_id=owner, source_message_id='dojo-plan-1')
            removed.append(store.delete(event_id=plan.event_id, owner_user_id=owner))
        return result

    class EndProbe(Exception):
        pass

    morning = dojo._morning

    def probe(client, queue, due, clock, emit, timeout):
        morning(client, queue, due, clock, emit, timeout)
        assert removed == [True]
        snapshot = dojo._snapshot(queue)
        assert len(snapshot['occurrences']) == 1
        assert not snapshot['deliveries']
        with queue._connect() as conn:
            assert not conn.execute("SELECT 1 FROM v2_conversation_events WHERE source='scheduled'").fetchone()
        raise EndProbe

    monkeypatch.setattr(owner_read_recovery, 'restore_owner_read_observations', withdraw)
    monkeypatch.setattr(dojo, '_morning', probe)
    with pytest.raises(EndProbe):
        dojo.run(router, journal, revision='withdrawal', timeout=6)
