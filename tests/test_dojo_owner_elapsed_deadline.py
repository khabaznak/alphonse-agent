"""Cross the former owner-task cutoffs using a disposable daemon and two clocks."""

from datetime import datetime, timedelta, timezone
import json
import re
import time

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop import owner_claim_continuity, owner_read_processor
from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import TaskBudget
from alphonse.agent_v2.core.messages import sqlite_queue
from alphonse.agent_v2.core.tools.registry.native.web import WEB_FETCH_TOOL_ID, WEB_SEARCH_TOOL_ID
from test_dojo_study_progress import (
    BOARD_URL, DESK_RELEASE_URL, GUIDE_RULE, GUIDE_URL, LABEL, RELEASE_TEXT, REPLY,
    _answer, _capture, _study_proposal, _tool,
)


ADVANCING_GOAL = ('Check the fictional pantry catalog for the batch label and collection date of its '
                  'sealed kit. I found an old flyer with a transport date. Use the guide and partner '
                  'schedule to establish when I can actually collect it.')


@pytest.mark.parametrize('advancing', [True, False], ids=['advancing', 'stagnant'])
def test_owner_evidence_outlasts_the_former_elapsed_cutoffs(tmp_path, monkeypatch, advancing):
    origin = datetime.now(timezone.utc)
    clock = origin
    samples = []

    class ClaimClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock.replace(tzinfo=None) if tz is None else clock.astimezone(tz)

    monkeypatch.setattr(owner_claim_continuity, 'OWNER_WORKER_HEARTBEAT_SECONDS', .02)
    monkeypatch.setattr(sqlite_queue, '_now', lambda: clock)
    monkeypatch.setattr(owner_read_processor, 'datetime', ClaimClock)
    queue = None

    def now_ms():
        return int(clock.timestamp() * 1000)

    def configure_daemon(daemon, messages):
        nonlocal queue
        queue = messages
        daemon._owner_claim_clock = lambda: clock
        daemon.runtime.processor.owner_read_candidate.now_ms = now_ms

    class PlannerAndStudy:
        calls = 0

        def generate_json(self, request):
            if request.metadata.get('owner_failure_recovery') is True:
                raise RuntimeError('Fixture inference is unavailable for recovery copy.')
            self.calls += 1
            call = self.calls
            prompt = request.prompt
            refs = re.findall(r'^\[(owner-read:[a-f0-9]+)\] Observation:', prompt, flags=re.MULTILINE)
            if call == 1:
                action = _tool(WEB_SEARCH_TOOL_ID, {'query': 'fictional pantry batch label'})
            elif call == 2:
                assert LABEL in prompt and len(refs) == 1
                action = _study_proposal(refs, status='advancing', basis='evidence')
            elif call == 3:
                assert 'Planner owns scope and the next action' in prompt
                action = (_tool(WEB_FETCH_TOOL_ID, {'url': GUIDE_URL}) if advancing else
                          _tool(WEB_SEARCH_TOOL_ID, {'query': 'which batch is the fictional sealed kit'}))
            elif call == 4:
                assert 'This decision is Study' in prompt and len(refs) == 2
                if advancing:
                    assert GUIDE_RULE in prompt
                    action = _study_proposal(refs, status='advancing', basis='evidence')
                else:
                    assert 'latest observation repeats an unchanged outcome' in prompt
                    action = _study_proposal(refs, status='stagnant', basis='unchanged')
            elif call == 5:
                assert 'Previous Study assessment' in prompt and LABEL in prompt
                if advancing:
                    assert GUIDE_RULE in prompt
                    action = _tool(WEB_FETCH_TOOL_ID, {'url': BOARD_URL})
                else:
                    assert '"status": "stagnant"' in prompt and DESK_RELEASE_URL in prompt
                    action = _tool(WEB_FETCH_TOOL_ID, {'url': DESK_RELEASE_URL})
            elif call == 6:
                assert 'This decision is Study' in prompt and len(refs) == 3
                if advancing:
                    assert RELEASE_TEXT in prompt
                    action = _study_proposal(refs, status='advancing', basis='evidence',
                                             criterion_status='satisfied')
                else:
                    assert '"status": "pending"' in prompt
                    action = _study_proposal(refs, status='waiting', basis='condition')
            elif call == 7:
                if advancing:
                    assert '"status": "satisfied"' in prompt and RELEASE_TEXT in prompt
                    action = _answer(RELEASE_TEXT)
                else:
                    assert '"status": "waiting"' in prompt
                    action = _answer(REPLY)
            else:
                raise AssertionError(f'Unexpected inference request {call}')
            return InferenceResult(json_value=action, raw_response=json.dumps(action),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    provider = PlannerAndStudy()

    def advance_clock(client, request, before, _owner, _release, _ready):
        nonlocal clock
        if request.metadata.get('owner_failure_recovery') is True:
            return
        elapsed = {0: 159, 2: 161, 3: 166, 4: 181}.get(provider.calls)
        if elapsed is None:
            return
        clock = origin + timedelta(seconds=elapsed)
        # The first jump enters the half-lease renewal interval. Later
        # samples cross the original expiry with that same renewal in force.
        expected = origin + timedelta(seconds=159 + 180)
        until = time.monotonic() + 3
        while time.monotonic() < until:
            with queue._connect() as conn:
                row = conn.execute('SELECT claim_generation, lease_expires_at FROM v2_inbound_messages '
                                   'WHERE message_id=?', (request.task_id,)).fetchone()
            if datetime.fromisoformat(row['lease_expires_at']) == expected:
                break
            time.sleep(.01)
        assert datetime.fromisoformat(row['lease_expires_at']) == expected
        status = client.request('experimental_owner_status', message_id=request.task_id)
        assert status['status'] == 'pending'
        samples.append((elapsed, row['claim_generation']))

    router = InferenceRouter(provider=provider, default_profile=ModelProfile('fixture', 'fixture', 'offline'))
    result = _capture(router, tmp_path, monkeypatch, scenario='progress' if advancing else 'waiting',
                      prompt=ADVANCING_GOAL if advancing else None, control=advance_clock,
                      configure_daemon=configure_daemon)
    assert result['status']['status'] == 'ready', (result['status'], result['calls'],
                                                  result['state'], samples)
    assert [elapsed for elapsed, _ in samples] == [159, 161, 166, 181], result
    assert len({generation for _, generation in samples}) == 1
    expected_answer = RELEASE_TEXT if advancing else REPLY
    assert result['answer'] == expected_answer and result['history'] == [expected_answer]
    assert result['ack']['status'] == 'client_acknowledged'
    assert [source for source, _ in result['calls']] == (
        ['fictional pantry batch label', GUIDE_URL, BOARD_URL] if advancing else
        ['fictional pantry batch label', 'which batch is the fictional sealed kit', DESK_RELEASE_URL])
    assert result['async_jobs_started'] == (0 if advancing else 1)
    assert not result['async_job_ready']
    budget = TaskBudget.from_dict(result['budget'])
    assert budget.limits.elapsed_ms is None and budget.limits.final_reserve_ms == 0
    assert budget.elapsed_ms() == 181_000
    assert result['usage'] == {
        'charged': {'actions': 3, 'model_calls': 7, 'input_tokens': 700, 'output_tokens': 140},
        'in_flight': [], 'unknown_usage': [],
    }
