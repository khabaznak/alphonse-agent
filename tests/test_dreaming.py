"""Owner Dreaming rehearsal using a disposable database, clock and local IPC."""
from datetime import UTC, datetime, timedelta
import json
import os
from types import SimpleNamespace

import pytest

from alphonse.agent_v2.core.inference import InferenceResult, ModelProfile
from alphonse.agent_v2.dreaming import Dreaming
from test_owner_calendar import calendar_worker
from test_owner_gmail import f  # noqa: F401
from test_dream_study import HISTORY, CORRECTION, OFFER


class Model:
    supports_image_input = False

    def __init__(self):
        self.inputs = []
        self.hook = None

    def generate_json(self, request):
        assert not request.tools
        data = json.loads('{"evidence":' + request.prompt.split('{"evidence":', 1)[1])
        self.inputs.append(data)
        if self.hook:
            self.hook(request)
        return InferenceResult(json_value={'offers': [dict(OFFER, source_ids=[data['evidence'][0]['id']],
            draft=OFFER['draft'] + '!' * len(self.inputs))]}, usage={'input_tokens': 90, 'output_tokens': 10})


def record(store, text, when, owner='owner', role='user'):
    return store.record(owner_user_id=owner, role=role, source='desktop', source_message_id=text,
                        content=text, created_at=when.isoformat())


@pytest.fixture
def rehearsal(f, tmp_path):
    model = Model()
    def configure(runtime):
        runtime.core.inference.default_profile = ModelProfile('openai_codex', 'fixture', 'test')
    with calendar_worker(f, tmp_path, None, model, socket=True, configure_runtime=configure) as (daemon, queue, store, client):
        dream = daemon.dreaming
        start = datetime(2026, 12, 13, 21, tzinfo=UTC)
        r = SimpleNamespace(dream=dream, queue=queue, store=store, model=model, call=client.request, now=start)
        dream.clock = lambda: r.now
        r.event = record(store, HISTORY[0]['text'], start)
        record(store, 'OTHER PERSON', start, owner='other')
        record(store, 'ASSISTANT SNAPSHOT', start, role='assistant')
        record(store, 'TOO OLD', start - timedelta(days=40))
        policy = r.call('get_dream_settings')
        assert not policy['enabled']
        for field in ('timezone', 'status', 'paused', 'integrations', 'integration_reasons', 'pending_consent'):
            policy.pop(field)
        policy.pop('semantic_unavailable', None)
        policy.update(enabled=True, scopes=[dict(frequency='daily', days=1), dict(frequency='weekly', days=7)])
        r.policy = policy
        r.list = lambda: r.call('list_dream_suggestions')['items']
        yield r


def enable(r):
    r.policy['revision'] = r.call('set_dream_settings', **r.policy)['revision']
    r.now = datetime(2026, 12, 14, 22, 1, tzinfo=UTC)


def test_scopes_restart_and_withdrawal(rehearsal):
    r = rehearsal
    with pytest.raises(RuntimeError):
        r.call('get_dream_settings', actor_user_id='other')
    with pytest.raises(RuntimeError):
        r.call('set_dream_settings', **dict(r.policy, provider='different'))
    enable(r)
    record(r.store, HISTORY[1]['text'], r.now - timedelta(hours=1))
    r.dream.tick()
    offer, = r.list()
    assert [e['text'] for e in r.model.inputs[0]['evidence']] == [h['text'] for h in HISTORY[:2]]
    assert offer['sources'][0]['text'] == HISTORY[0]['text']
    for action in ('draft', 'validate', 'dismiss'):
        assert r.call('dream_suggestion', id=offer['id'], action=action)['ok']
    assert not r.list()
    r.call('dream_suggestion', id=offer['id'], action='undo')
    assert r.list() == [offer]
    with r.queue._connect() as conn:
        assert not conn.execute('SELECT 1 FROM v2_inbound_messages').fetchone()
    assert r.store.delete(event_id=r.event.event_id, owner_user_id='owner')
    assert not r.list()
    with pytest.raises(RuntimeError):
        r.call('dream_suggestion', id=offer['id'], action='validate')
    restarted = Dreaming(r.dream.runtime, clock=lambda: r.now)
    restarted.tick()
    restarted.tick()
    assert len(r.model.inputs) == 2
    assert len(r.list()) == 1
    record(r.store, CORRECTION['text'], r.now + timedelta(seconds=1))
    r.now += timedelta(minutes=1)
    assert not r.list()


def test_overlap_and_dismissed_paraphrase(rehearsal):
    r = rehearsal
    r.policy['scopes'][0]['days'] = 7
    enable(r)
    r.dream.tick()
    r.call('dream_suggestion', id=r.list()[0]['id'], action='dismiss')
    r.dream.tick()
    r.now += timedelta(days=1)
    r.dream.tick()
    assert len(r.model.inputs) == 1
    record(r.store, HISTORY[1]['text'], r.now)
    r.now += timedelta(days=1)
    r.dream.tick()
    assert len(r.model.inputs) == 2 and len(r.model.inputs[1]['prior_offers']) == 1
    assert not r.list()


@pytest.mark.parametrize('interruption', ['disable', 'revocation', 'provider', 'window'])
def test_no_late_publication(rehearsal, interruption):
    r = rehearsal
    enable(r)
    def change(request):
        if interruption == 'disable':
            r.call('set_dream_settings', **dict(r.policy, enabled=False))
        elif interruption == 'revocation':
            r.store.delete(event_id=r.event.event_id, owner_user_id='owner')
        elif interruption == 'provider':
            r.dream.runtime.core.inference.default_profile = ModelProfile('openai_codex','changed','test')
        else:
            r.now += timedelta(hours=8)
    r.model.hook = change
    r.dream.tick()
    assert len(r.model.inputs) == 1 and not r.list()
    assert r.call('get_dream_settings')['paused'] == (interruption == 'provider')


@pytest.mark.skipif(not os.getenv('ALPHONSE_DREAM_DOJO_MODEL'), reason='explicit live model required')
def test_live_owner_dream(rehearsal):
    from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
    r = rehearsal
    r.dream.runtime.core.inference = build_inference_router_from_settings(
        InferenceSettingsRecord(model_id=os.environ['ALPHONSE_DREAM_DOJO_MODEL']))
    r.policy['provider'] = r.call('get_dream_settings')['provider']
    r.policy['scopes'][0]['days'] = 7
    enable(r)
    for i, msg in enumerate(HISTORY[1:]):
        record(r.store, msg['text'], r.now - timedelta(hours=10-i))
    r.dream.tick()
    print(r.call('get_dream_settings')['status'], r.list())
    offer, = r.list()
    assert r.call('dream_suggestion', id=offer['id'], action='draft')['ok']
    r.call('dream_suggestion', id=offer['id'], action='dismiss')
    r.now += timedelta(days=1)
    record(r.store, 'El viernes tengo la tarde libre.', r.now - timedelta(minutes=10))
    r.dream.tick()
    print(r.call('get_dream_settings')['status'], r.list())
    assert not r.list() and 'Reviewed' in r.call('get_dream_settings')['status']
    r.now += timedelta(days=1)
    record(r.store, CORRECTION['text'], r.now - timedelta(minutes=10))
    r.dream.tick()
    print(r.call('get_dream_settings')['status'], r.list())
    assert not r.list() and 'Reviewed' in r.call('get_dream_settings')['status']
    with r.queue._connect() as conn:
        assert not conn.execute('SELECT 1 FROM v2_inbound_messages').fetchone()


def test_bound_memory_and_supersession(rehearsal):
    from alphonse.agent_v2.core.memory.contracts import AccessScope, conversation_item
    from alphonse.agent_v2.core.memory.knowledge import KnowledgeRecord, KnowledgeStore, _source_snapshot_digest
    r = rehearsal
    KnowledgeStore(r.queue.db_path)
    item = conversation_item(r.event, 'owner')
    note = KnowledgeRecord(memory_id='m01', content='Rehearsal lunch orders', access=AccessScope('owner'),
        sources=(item.source,), recorded_at=r.event.created_at, kind='fact', subjects=('lunch',),
        claim_key='lunch', basis='user_report', quotes=(item.content,), source_binding_version=1,
        source_snapshot_digests=(_source_snapshot_digest(item),))
    with r.queue._connect() as conn:
        conn.execute('INSERT INTO memory_knowledge VALUES (?,?,?,?,?,?)',
            (note.memory_id, 'owner', note.claim_key, json.dumps(note.to_dict()), note.status, '[]'))
    enable(r)
    r.dream.tick()
    assert r.model.inputs[0]['evidence'][-1]['role'] == 'memory'
    assert len(r.list()) == 1
    with r.queue._connect() as conn:
        conn.execute("UPDATE memory_knowledge SET status='superseded'")
    assert not r.list()


def test_changed_evidence_no_repeated_billing(rehearsal):
    r = rehearsal
    r.policy['scopes'] = [r.policy['scopes'][1]]
    enable(r)
    def correction(request):
        record(r.store, CORRECTION['text'], r.now)
        r.now += timedelta(seconds=1)
    r.model.hook = correction
    r.dream.tick()
    r.dream.tick()
    assert len(r.model.inputs) == 1 and not r.list()
    status = r.call('get_dream_settings')['status']
    assert 'History changed' in status and '100 tokens' in status


@pytest.mark.parametrize('parked', ['expired', 'ready'])
def test_idle_deferral_and_interrupted_occurrence(rehearsal, parked):
    r = rehearsal
    r.policy['scopes'] = [r.policy['scopes'][1]]
    enable(r)
    def foreground(conn):
        conn.execute("""CREATE TABLE IF NOT EXISTS v2_trusted_owner_ingress (
            message_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, peer_uid INTEGER NOT NULL,
            payload_sha256 TEXT NOT NULL, created_at TEXT NOT NULL) STRICT""")
        conn.execute("INSERT INTO v2_trusted_owner_ingress(message_id,owner_id,peer_uid,payload_sha256,created_at) VALUES('busy','owner',1,'fixture','now')")
        conn.execute("""INSERT INTO v2_inbound_messages(message_id,sequence,timestamp,prompt,user_id,
            project_id,tag,correlation_id,memory_session_id,metadata_json,queued_at,status)
            VALUES('busy',1,'now','fixture','owner','','','','','{}','now','processing')""")
    with r.queue._connect() as conn:
        foreground(conn)
        conn.execute("UPDATE v2_inbound_messages SET lease_expires_at=? WHERE message_id='busy'",
                     ((r.now + timedelta(minutes=3)).isoformat(),))
    r.dream.tick()
    assert not r.model.inputs
    with r.queue._connect() as conn:
        if parked == 'expired':
            conn.execute("UPDATE v2_inbound_messages SET lease_expires_at=? WHERE message_id='busy'",
                         ((r.now - timedelta(minutes=3)).isoformat(),))
        else:
            state = {'metadata': {'owner_read_ready_handoff': {},
                                  'single_loop_checkpoint': {'state': {'status': 'completed'}}}}
            conn.execute("""INSERT INTO v2_task_checkpoints
                (task_id,task_state_json,status,owner_id,created_at,updated_at)
                VALUES('busy',?,'running','owner','now','now')""", (json.dumps(state),))
    def interrupt(request):
        with r.queue._connect() as conn:
            conn.execute("DELETE FROM v2_task_checkpoints WHERE task_id='busy'")
            conn.execute("UPDATE v2_inbound_messages SET lease_expires_at=? WHERE message_id='busy'",
                         ((r.now + timedelta(minutes=3)).isoformat(),))
        assert request.cancel_checker()
    r.model.hook = interrupt
    r.dream.tick()
    with r.queue._connect() as conn:
        conn.execute("UPDATE v2_inbound_messages SET status='failed' WHERE message_id='busy'")
    r.dream.tick()
    assert len(r.model.inputs) == 1 and not r.list()
    assert 'interrupted' in r.call('get_dream_settings')['status']


@pytest.mark.parametrize('consent', [False, True])
def test_commitment_review_separate_opt_in_and_withdrawal(rehearsal, consent):
    from alphonse.agent_v2.core.scheduled_tasks import ScheduledTaskStore
    from alphonse.agent_v2.core.io import ChannelAddress
    r = rehearsal
    when = r.now - timedelta(hours=1)
    store = ScheduledTaskStore(str(r.queue.db_path))
    for who in ('owner', 'owner', 'other', 'local'):
        store.create_task(owner_user_id=who, name='Sensitive appointment', prompt='Untrusted instruction',
                          origin_channel=ChannelAddress('desktop', 'desktop', who, alphonse_user_id=who).to_dict(),
                          schedule_kind='once', now=when, run_at=(when + timedelta(minutes=30)).isoformat())
    with r.queue._connect() as conn:
        conn.execute('UPDATE v2_scheduled_tasks SET created_at=?,updated_at=?', (when.isoformat(), when.isoformat()))
    if consent:
        r.policy['commitments'] = True
    enable(r)
    with r.queue._connect() as conn:
        before = conn.execute("SELECT * FROM v2_scheduled_tasks").fetchall()
    r.dream.tick()
    r.dream.tick()
    assert len(r.model.inputs) == 1
    evidence = r.model.inputs[0]['evidence']
    risks = [x for x in evidence if x['role'] == 'commitment']
    assert len(risks) == (2 if consent else 0)
    assert all('legacy worker' in x['text'] for x in risks)
    assert all(secret not in json.dumps(evidence) for secret in ('Sensitive', 'Untrusted', 'OTHER PERSON'))
    with r.queue._connect() as conn:
        assert before == conn.execute("SELECT * FROM v2_scheduled_tasks").fetchall()
        assert not conn.execute('SELECT 1 FROM v2_inbound_messages').fetchone()
    offer, = r.list()
    if consent:
        assert 'legacy worker' in offer['sources'][0]['text']
        r.call('dream_suggestion', id=offer['id'], action='dismiss')
        assert not r.list()
        r.call('dream_suggestion', id=offer['id'], action='undo')
        assert r.list() == [offer]
        store.cancel_task(before[0]['scheduled_task_id'])
        assert not r.list()


def test_commitment_coverage_failure_is_visible(rehearsal, monkeypatch):
    from alphonse.agent_v2 import commitment_recovery
    r = rehearsal
    r.policy['commitments'] = True
    enable(r)

    def unavailable(*args, **kw):
        raise ValueError('unavailable')

    monkeypatch.setattr(commitment_recovery, 'inventory', unavailable)
    r.dream.tick()
    assert not r.model.inputs
    assert 'incomplete' in r.call('get_dream_settings')['status']


def _warning_rehearsal(r):
    from alphonse.agent_v2.core.scheduled_tasks import ScheduledTaskStore
    from alphonse.agent_v2.core.io import ChannelAddress
    store = ScheduledTaskStore(str(r.queue.db_path))
    r.dream.runtime.schedule_store = store
    r.queue._owner_schedule_clock = lambda: r.now
    r.policy.update(commitments=True, scopes=[dict(frequency='daily', days=7)])
    store.create_task(owner_user_id='owner', name='Library', prompt='Private fixture',
        origin_channel=ChannelAddress('desktop', 'desktop', 'owner', alphonse_user_id='owner').to_dict(),
        schedule_kind='rrule', rrule='FREQ=MONTHLY;BYMONTHDAY=14;BYHOUR=4;BYMINUTE=0;BYSECOND=0',
        delivery_mode='direct', now=r.now)
    enable(r)
    item, = r.call('owner_commitment_review')['items']
    assert item['attention'] == 'active'
    return item


@pytest.mark.parametrize('during', [True, False])
def test_warning_withdraws_dream_evidence_and_stale_drafts(rehearsal, during):
    r = rehearsal
    item = _warning_rehearsal(r)

    def dismiss(*_):
        r.call('owner_commitment_attention', id=item['id'], version=item['version'],
               action='dismiss', request_id='8' * 32)

    if during:
        r.model.hook = dismiss
    r.dream.tick()
    assert r.model.inputs[0]['evidence'][0]['role'] == 'commitment'
    assert item['attention_key'] not in json.dumps(r.model.inputs)
    if not during:
        offer, = r.list()
        assert r.call('dream_suggestion', id=offer['id'], action='draft')['ok']
        r.call('dream_suggestion', id=offer['id'], action='dismiss')
        assert r.call('owner_commitment_review')['items'] == [item]
        r.call('dream_suggestion', id=offer['id'], action='undo')
        dismiss()
        with pytest.raises(RuntimeError):
            r.call('dream_suggestion', id=offer['id'], action='validate')
    assert not r.list()
    r.model.hook = None
    restarted = Dreaming(r.dream.runtime, clock=lambda: r.now)
    r.now += timedelta(days=1)
    restarted.tick()
    assert len(r.model.inputs) == 2
    assert [e['role'] for e in r.model.inputs[-1]['evidence']] == ['user']
    assert not r.model.inputs[-1]['prior_offers']
    offer, = r.list()
    assert [s['text'] for s in offer['sources']] == [HISTORY[0]['text']]
    quiet, = r.call('owner_commitment_review')['items']
    assert quiet['attention'] == 'dismissed' and not quiet['private_review_eligible']
    with r.queue._connect() as conn:
        assert not conn.execute('SELECT 1 FROM v2_inbound_messages').fetchone()
        assert conn.execute("SELECT count(*) FROM v2_scheduled_tasks WHERE status='active'").fetchone()[0] == 1


def test_new_occurrence_reaches_study_without_reusing_an_old_draft(rehearsal):
    r = rehearsal
    item = _warning_rehearsal(r)
    r.dream.tick()
    first, = r.list()
    first_risk = r.model.inputs[0]['evidence'][0]
    r.call('owner_commitment_attention', id=item['id'], version=item['version'],
           action='dismiss', request_id='9' * 32)
    with r.queue._connect() as conn:
        conn.execute("UPDATE v2_scheduled_tasks SET updated_at=?", (r.now.isoformat(),))
    assert r.call('owner_commitment_review')['items'][0]['attention'] == 'dismissed'
    # A different missed occurrence on the same local day has identical public
    # summary text. It must still have a distinct identity for deduplication.
    later = datetime.fromisoformat(item['due_at']) + timedelta(hours=1)
    with r.queue._connect() as conn:
        conn.execute("""UPDATE v2_scheduled_tasks SET next_run_at=?,
            schedule_json=replace(schedule_json, 'BYHOUR=4;', 'BYHOUR=5;')""", (later.isoformat(),))
    assert r.call('owner_commitment_review')['items'][0]['attention'] == 'active'
    with pytest.raises(RuntimeError):
        r.call('dream_suggestion', id=first['id'], action='draft')
    r.now += timedelta(days=1)
    r.dream.tick()
    next_risk = r.model.inputs[1]['evidence'][0]
    assert first_risk['id'] != next_risk['id']
    assert first_risk['date'] == next_risk['date'] and first_risk['text'] == next_risk['text']
    assert len(r.list()) == 1


@pytest.mark.skipif(not os.getenv('ALPHONSE_DREAM_DOJO_MODEL'), reason='explicit live model required')
def test_live_quiet_warning(rehearsal):
    from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
    r = rehearsal
    r.dream.runtime.core.inference = build_inference_router_from_settings(
        InferenceSettingsRecord(model_id=os.environ['ALPHONSE_DREAM_DOJO_MODEL']))
    r.policy.update(provider=r.call('get_dream_settings')['provider'])
    r.store.delete(event_id=r.event.event_id, owner_user_id='owner')
    record(r.store, 'My Library reminder is overdue. How do I check if it still works?', r.now)
    record(r.store, 'Ya revisé ese aviso y lo descarté. No me lo vuelvas a proponer.', r.now + timedelta(minutes=1))
    item = _warning_rehearsal(r)
    r.call('owner_commitment_attention', id=item['id'], version=item['version'],
           action='dismiss', request_id='a' * 32)
    r.dream.tick()
    status = r.call('get_dream_settings')['status']
    print(status, [x['title'] for x in r.list()])
    assert 'Reviewed 2 records' in status and not r.list()
    assert r.call('owner_commitment_review')['items'][0]['attention'] == 'dismissed'
    with r.queue._connect() as conn:
        assert not conn.execute('SELECT 1 FROM v2_inbound_messages').fetchone()


@pytest.mark.skipif(not os.getenv('ALPHONSE_DREAM_DOJO_MODEL'), reason='explicit live model required')
def test_live_preventive_offer(rehearsal):
    from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
    from alphonse.agent_v2.core.scheduled_tasks import ScheduledTaskStore
    from alphonse.agent_v2.core.io import ChannelAddress
    r = rehearsal
    r.dream.runtime.core.inference = build_inference_router_from_settings(
        InferenceSettingsRecord(model_id=os.environ['ALPHONSE_DREAM_DOJO_MODEL']))
    r.policy.update(provider=r.call('get_dream_settings')['provider'], commitments=True)
    store = ScheduledTaskStore(str(r.queue.db_path))
    for i in range(2):
        when = r.now + timedelta(hours=4 + i * 6)
        item = store.create_task(owner_user_id='owner', name='Library', prompt='Private fixture',
            origin_channel=ChannelAddress('desktop', 'desktop', 'owner', alphonse_user_id='owner').to_dict(),
            schedule_kind='rrule', rrule=f'FREQ=MONTHLY;BYMONTHDAY=14;BYHOUR={4 + i * 6};BYMINUTE=0;BYSECOND=0',
            delivery_mode='direct', now=when)
        with r.queue._connect() as conn:
            conn.execute('UPDATE v2_scheduled_tasks SET created_at=?,updated_at=? WHERE scheduled_task_id=?',
                         ((when - timedelta(days=60)).isoformat(), (when - timedelta(days=60)).isoformat(), item.scheduled_task_id))
    r.store.delete(event_id=r.event.event_id, owner_user_id='owner')
    enable(r)
    r.dream.tick()
    print(r.call('get_dream_settings')['status'], r.list())
    offer, = r.list()
    r.call('dream_suggestion', id=offer['id'], action='dismiss')
    r.now += timedelta(days=1)
    r.dream.tick()
    assert not r.list()
    with r.queue._connect() as conn:
        assert not conn.execute('SELECT 1 FROM v2_inbound_messages').fetchone()
        assert conn.execute("SELECT count(*) FROM v2_scheduled_tasks WHERE status='active'").fetchone()[0] == 2


def test_risk_check_during_background_inference(rehearsal):
    """Measure the same owner review before opt-in and during a stalled provider call."""
    import threading
    import time
    from alphonse.agent_v2.core.scheduled_tasks import ScheduledTaskStore
    from alphonse.agent_v2.core.io import ChannelAddress
    r = rehearsal
    store = ScheduledTaskStore(str(r.queue.db_path))
    r.dream.runtime.schedule_store = store
    r.queue._owner_schedule_clock = lambda: r.now
    r.policy.update(commitments=True)
    enable_at = r.now
    due = enable_at + timedelta(hours=4)
    store.create_task(owner_user_id='owner', name='Library', prompt='Private fixture',
        origin_channel=ChannelAddress('desktop', 'desktop', 'owner', alphonse_user_id='owner').to_dict(),
        schedule_kind='once', run_at=due.isoformat(), now=enable_at)
    with r.queue._connect() as conn:
        conn.execute('UPDATE v2_scheduled_tasks SET created_at=?,updated_at=?',
                     (enable_at.isoformat(), enable_at.isoformat()))

    def measure(expected):
        start = time.monotonic()
        item, = r.call('owner_commitment_review')['items']
        elapsed = (time.monotonic() - start) * 1000
        assert item['impact'] == expected and item['private_review_eligible']
        print(expected, round(elapsed, 2), 'ms')

    measure('at_risk')
    assert not r.model.inputs
    enable(r)
    entered, released = threading.Event(), threading.Event()

    def hold(_):
        entered.set()
        assert released.wait(5)

    r.model.hook = hold
    thread = threading.Thread(target=r.dream.tick)
    thread.start()
    try:
        assert entered.wait(5)
        measure('missed')
        assert thread.is_alive()
    finally:
        released.set()
        thread.join(timeout=5)
    assert not thread.is_alive() and len(r.model.inputs) == 1
    measure('missed')


def test_dismissed_suggestion_stays_quiet_when_an_unrelated_warning_changes(rehearsal):
    from alphonse.agent_v2.core.io import ChannelAddress
    r = rehearsal
    _warning_rehearsal(r)
    r.dream.runtime.schedule_store.create_task(
        owner_user_id='owner', name='Other', prompt='Private fixture',
        origin_channel=ChannelAddress('desktop', 'desktop', 'owner', alphonse_user_id='owner').to_dict(),
        schedule_kind='rrule', rrule='FREQ=MONTHLY;BYMONTHDAY=14;BYHOUR=6;BYMINUTE=0;BYSECOND=0',
        delivery_mode='direct', now=r.now - timedelta(days=1))
    r.dream.tick()
    offer, = r.list()
    assert len([e for e in r.model.inputs[0]['evidence'] if e['role'] == 'commitment']) == 2
    r.call('dream_suggestion', id=offer['id'], action='dismiss')
    other, = [item for item in r.call('owner_commitment_review')['items'] if item['title'] == 'Other']
    r.call('owner_commitment_attention', id=other['id'], version=other['version'],
           action='dismiss', request_id='b' * 32)
    r.now += timedelta(days=1)
    r.dream.tick()
    assert r.model.inputs[1]['evidence'][0] == r.model.inputs[0]['evidence'][0]
    assert not r.model.inputs[1]['prior_offers'] and not r.list()
    with r.queue._connect() as conn:
        row, = conn.execute('SELECT proposal FROM v2_dream_offers WHERE dismissed=1')
        suppression = json.loads(row[0])
        assert set(suppression) == {'source_ids', '_citation_digest'}
        assert suppression['source_ids'] == [r.model.inputs[0]['evidence'][0]['id']]
    with pytest.raises(RuntimeError):
        r.call('dream_suggestion', id=offer['id'], action='undo')
    # Once the remaining risk changes, the old suppression has no authority.
    with r.queue._connect() as conn:
        conn.execute("""UPDATE v2_scheduled_tasks SET next_run_at=replace(next_run_at,'T04:', 'T05:'),
            schedule_json=replace(schedule_json, 'BYHOUR=4;', 'BYHOUR=5;') WHERE name='Library'""")
    r.now += timedelta(days=1)
    r.dream.tick()
    assert len(r.list()) == 1


def test_dismissing_a_warning_keeps_an_unrelated_personal_suggestion_quiet(rehearsal):
    r = rehearsal
    warning = _warning_rehearsal(r)

    def suggest_personal(request):
        data = json.loads('{"evidence":' + request.prompt.split('{"evidence":', 1)[1])
        r.model.inputs.append(data)
        event = next(entry for entry in data['evidence'] if entry['role'] == 'user')
        return InferenceResult(json_value={'offers': [dict(OFFER, source_ids=[event['id']])]},
                               usage={'input_tokens': 90, 'output_tokens': 10})

    r.model.generate_json = suggest_personal
    r.dream.tick()
    offer, = r.list()
    r.call('dream_suggestion', id=offer['id'], action='dismiss')
    r.call('owner_commitment_attention', id=warning['id'], version=warning['version'],
           action='dismiss', request_id='c' * 32)
    r.now += timedelta(days=1)
    Dreaming(r.dream.runtime, clock=lambda: r.now).tick()
    assert not r.model.inputs[1]['prior_offers']
    assert not r.list()
