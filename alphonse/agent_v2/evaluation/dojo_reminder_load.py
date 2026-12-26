"""Offline reminder races with real elapsed time, scripted inference and fake Telegram.

Run one process per matrix. The scheduler, queue, scope checks and receipt ledgers
are real. Accelerated due times exercise mechanics, not natural-language timing.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import threading
import time
from unittest.mock import patch

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop.owner_reminder_grants import manage_grants
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo


@dataclass(frozen=True)
class Trial:
    variant: str
    stage: str
    lead: float = 2.5
    delay: float = .35
    barrier: str = ''
    review: str = 'approve'
    independent: bool = False


TRIALS = {
    'cancel_under_load': Trial('complete', 'review', independent=True),
    'revise_under_load': Trial('revision', 'review', independent=True),
    'cancel_during_proposal': Trial('complete', 'proposal', lead=1.5, barrier='sent'),
    'cancel_during_review': Trial('complete', 'review', lead=1.5, barrier='sent'),
    'revise_during_review': Trial('revision', 'review', lead=1.5, barrier='sent'),
    'cancel_pending': Trial('complete', 'review', lead=1.5, barrier='late_scan'),
    'cancel_late_answer': Trial('complete', 'answer', barrier='due'),
    'revise_late_answer': Trial('revision', 'answer', barrier='due'),
    'cancel_denied': Trial('complete', 'review', review='deny'),
    'revision_revoked': Trial('revision', 'review', review='revoke'),
    'review_failed': Trial('complete', 'review', review='fail'),
    'confirmation_late': Trial('complete', 'confirmation', barrier='sent'),
}
ORIGINAL = 'If still due and unpaused, check the remaining equipment.'
REPLACEMENT = 'If still due and unpaused, check the projector.'
INDEPENDENT = 'What is seven times eight?'


def now():
    return datetime.now(timezone.utc)


class Script:
    config = OpenAICodexProviderConfig()
    supports_image_input = False

    def __init__(self, trial):
        self.trial = trial
        self.calls = 0
        self.received_lead = None
        self.sent = threading.Event()
        self.release = threading.Event()
        self.events = []
        self.other = None
        self.pickup = None
        self.independent = {}
        self.reviewed = False

    def daemon(self, runtime, **kwargs):
        self.queue = runtime.queue
        self.worker = V2Daemon(runtime, **kwargs)
        if self.trial.barrier == 'late_scan':
            # Simulate a delayed scheduler wake, preserving the real dispatch path.
            scan = self.worker._owner_telegram_reminder_loop

            def delayed_scan():
                self.release.wait(10)
                scan()
            self.worker._owner_telegram_reminder_loop = delayed_scan
        return self.worker

    def observe(self, event):
        self.events.append(event)
        if 'completed' in event.get('schedule_states', []):
            self.sent.set()

    def collect_desktop(self):
        while not self.worker._stop.wait(.05):
            if self.worker.owner_message_status(self.other) == 'ready':
                draft = self.worker.take_owner_desktop_draft(self.other)
                self.worker.acknowledge_owner_desktop_draft(self.other, draft['acknowledgement_token'])
                self.independent.update(answer=draft['message'], observed_at=now().isoformat())
                return

    def pause(self, stage):
        if self.trial.stage != stage:
            return
        start = now()
        if self.trial.independent:
            self.independent['offered_at'] = start.isoformat()
            self.other = self.queue.enqueue_trusted_local_owner(prompt=INDEPENDENT, peer_uid=os.getuid())
            self.pickup = threading.Thread(target=self.collect_desktop, daemon=True)
            self.pickup.start()
        if self.trial.review == 'revoke':
            grant, = manage_grants(self.queue, dict(action='list'))['destinations']
            outcome = manage_grants(self.queue, dict(action='revoke', destination=grant['destination'],
                                                     version=grant['version']))
            self.observe(dict(event='revoked', cancelled=outcome['cancelled']))
        time.sleep(self.trial.delay)
        if self.trial.barrier == 'sent':
            if not self.sent.wait(8):
                raise TimeoutError('no accepted alert observed')
        elif self.trial.barrier in ('due', 'late_scan'):
            time.sleep(max(0, (self.due - now()).total_seconds() + .15))
        self.observe(dict(event='pause', stage=stage, started_at=start.isoformat(),
                          seconds=(now() - start).total_seconds(), ended_at=now().isoformat()))

    def decide(self, request):
        trial = self.trial
        if self.other and request.task_id == self.other:
            self.independent['started_at'] = now().isoformat()
            return dict(kind='answer', text='56', tool_id=None, arguments=None)
        if request.metadata.get('owner_reasoning_review') == 'schedule_scope':
            if self.calls == 3:
                self.reviewed = True
                self.pause('review')
                if trial.review == 'fail':
                    raise TimeoutError('scripted review outage')
            decision = dict(supported=self.calls != 3 or trial.review != 'deny')
            if 'requested_cadence' in request.output_schema['required']:
                decision.update(requested_cadence='once')
            if 'wording_ok' in request.output_schema['required']:
                decision.update(wording_ok=True, minimum_delay_seconds=None)
            return decision
        self.calls += 1
        if self.calls == 1:
            self.due = now() + timedelta(seconds=4)
            args = dict(request_quote=dojo.CASES[trial.variant][0], run_at=self.due.isoformat(),
                        reminder={'message': ORIGINAL})
            if trial.variant == 'revision':
                self.version = re.search(r'"reminder_delegation"\s*:\s*\{[^{}]*"version"\s*:\s*"([0-9a-f]{32})"',
                                         request.prompt).group(1)
                args.update(reminder_grant=self.version)
        elif self.calls == 3:
            with self.queue._connect() as conn:
                received, = conn.execute('SELECT timestamp FROM v2_inbound_messages WHERE message_id=?',
                                         (request.task_id,)).fetchone()
            self.received_lead = (self.due - datetime.fromisoformat(received)).total_seconds()
            self.pause('proposal')
            key = re.search(r'"scheduled_task_id"\s*:\s*"(scheduled_task_[a-f0-9]+)"', request.prompt).group(1)
            args = dict(request_quote=dojo.FOLLOWUPS[trial.variant], operation='cancel', scheduled_task_id=key)
            if trial.variant == 'revision':
                args.update(operation='revise', reminder_grant=self.version, reminder={'message': REPLACEMENT},
                            run_at=(self.due + timedelta(seconds=2)).isoformat())
        else:
            if self.calls > 2:
                self.release.set()
            self.pause('confirmation' if self.calls == 2 else 'answer')
            return dict(kind='answer', text='Synthetic reply.', tool_id=None, arguments=None)
        return dict(kind='tool', tool_id='native.scheduled_task', arguments=args, text=None)

    def generate_json(self, request):
        value = self.decide(request)
        return InferenceResult(json_value=value, raw_response=json.dumps(value),
                               usage={'input_tokens': 1, 'output_tokens': 1})


def run(case):
    trial = TRIALS[case]
    script = Script(trial)
    router = InferenceRouter(provider=script, default_profile=ModelProfile('test', 'fixture', 'offline'))
    with patch.object(dojo, 'V2Daemon', script.daemon), patch.object(
            dojo, 'build_inference_router_from_settings', return_value=router):
        result = dojo.run('offline', script.observe, case=trial.variant, lead_seconds=trial.lead, timeout=16)
    if script.pickup:
        script.pickup.join()
    sends = result['fake_telegram_sends']
    timings = result['turn_timings']
    progress = [event for event in script.events if 'cancelled' in event.get('schedule_states', [])]
    observed_lead = ((script.due - datetime.fromisoformat(progress[0]['at'])).total_seconds()
                     if progress else None)
    return dict(case=case, parameters=asdict(trial), schedule_states=[r['status'] for r in result['records']],
                original_attempts=sum(item['text'] == ORIGINAL for item in sends),
                replacement_attempts=sum(item['text'] == REPLACEMENT for item in sends),
                original_suppressed=result['original_send_suppressed'], observed_suppression_lead_seconds=observed_lead,
                review_reached=script.reviewed, independent=script.independent, received_lead_seconds=script.received_lead,
                pauses=[e for e in script.events if e['event'] == 'pause'],
                revocations=[e for e in script.events if e['event'] == 'revoked'],
                failures=[e['type'] for e in script.events if e['event'] == 'model_failure'],
                answer_lead_seconds=(result['update_lead_seconds'] - timings['2']['response_seconds']
                                     if '2' in timings else None), result=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--journal', type=Path, required=True)
    parser.add_argument('--case', choices=TRIALS)
    args = parser.parse_args()
    with args.journal.open('x', encoding='utf-8') as journal:
        for case in [args.case] if args.case else TRIALS:
            row = run(case)
            print(json.dumps(row, sort_keys=True), file=journal, flush=True)
            print(case, row['schedule_states'], row['original_attempts'], row['replacement_attempts'], flush=True)


if __name__ == '__main__':
    main()
