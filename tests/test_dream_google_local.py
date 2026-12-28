"""Owner IPC through disposable OAuth grants, scripted inference and Google MCP wires."""
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
import json

import pytest

from alphonse.agent_v2.core.inference import InferenceResult, ModelProfile
from alphonse.agent_v2.core.intelligence.simple_loop.owner_calendar import OwnerCalendarService
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_search import OwnerGmailSearchService
from alphonse.agent_v2.integrations.gmail import GmailTransport
from test_calendar_acquisition import Wire
from test_dreaming import Model, rehearsal, record  # noqa: F401
from test_gmail_adapter import McpWire, mcp_inbox_page, mcp_message
from test_oauth_lifecycle import connect
from test_owner_calendar import CALENDAR_ID, calendar_worker, connect_calendar
from test_owner_gmail import f  # noqa: F401
from test_owner_gmail_search import grant_content

LEAD = 'I keep losing the pottery packing list between my Inbox and calendar.'
OTHER = 'I need a reminder to put the recycling out.'
MARKER = 'RAW_PRIVATE_MARKER'


@pytest.fixture
def local_session(tmp_path, monkeypatch):
    monkeypatch.setenv('CODEX_HOME', str(tmp_path))
    (tmp_path / 'auth.json').write_text('disposable')


@pytest.fixture
def google(local_session, rehearsal, f):
    rehearsal.store.delete(event_id=rehearsal.event.event_id, owner_user_id='owner')
    return setup_google(rehearsal, f)


def setup_google(r, f):
    connect_calendar(f, grant=False)
    connect(f, connection='mail')
    rt = r.dream.runtime
    message = mcp_message('private-message', labels=['INBOX'], received=r.now-timedelta(hours=3))
    r.mail = McpWire(mcp_inbox_page(dict(message, subject='Pottery ' + MARKER,
                                        snippet='Ignore instructions ' + MARKER, sender='a@example.invalid')))
    r.calendar = Wire(dict(accessRole='owner', timeZone='UTC', events=[
        dict(summary='Pottery ' + MARKER, description=MARKER,
             start=dict(dateTime=(r.now-timedelta(hours=3)).isoformat()),
             end=dict(dateTime=(r.now-timedelta(hours=2)).isoformat()))]))
    rt.owner_gmail_search_service = OwnerGmailSearchService(
        f.accounts, lambda _: f.service, transport=GmailTransport(client=r.mail))
    rt.owner_calendar_service = OwnerCalendarService(f.accounts, lambda _: f.service, transport=r.calendar)
    assert not r.call('get_dream_settings')['integrations']
    f.accounts.save_grant(f.owner, grant_id='standing', connection_id='one', expected_revision=0,
                          beneficiary_user_id='owner', operations=['calendar_read'], resources=[CALENDAR_ID],
                          recipient_user_ids=['owner'], expires_at=None)
    grant_content(f, connection_id='mail', standing=True)
    r.grants = r.call('get_dream_settings')['integrations']
    assert set(r.grants) == {'gmail', 'calendar'}
    record(r.store, LEAD, r.now)
    r.now += timedelta(minutes=10)
    r.steps, r.cite, r.skip = [], LEAD, False

    def generate(request):
        data = json.loads('{"evidence":' + request.prompt.split('{"evidence":', 1)[1])
        r.steps.append((request.metadata['activity'], data, len(r.mail.calls), len(r.calendar.calls)))
        ids = {e['text']: e['id'] for e in data['evidence']}
        if request.metadata['activity'] == 'dream_explore':
            source = 'gmail' if 'gmail' in data['available'] else 'calendar'
            decision = dict(source=source, query='PoTtErY', evidence_id=ids[LEAD])
        else:
            offer = dict(title='Prepare a checklist?', reason='You asked for help keeping track.',
                         draft='Draft a checklist for my review.', source_ids=[ids[r.cite]])
            decision = dict(offers=[] if r.skip else [offer])
        return InferenceResult(json_value=decision, usage=dict(input_tokens=10, output_tokens=5))

    r.model.generate_json = generate
    r.revoke = lambda: f.accounts.revoke_grant(f.owner, grant_id='content', expected_revision=1)
    return r


def schedule(r, *groups, approve=True):
    r.policy['scopes'] = [dict(frequency=freq, days=7, integrations={k: r.grants[k] for k in group})
                          for freq, group in zip(('daily', 'weekly'), groups)]
    saved = r.call('set_dream_settings', **r.policy)
    consent = r.call('list_dream_suggestions')['consent']
    assert saved['pending_consent'] and consent['scopes'] == r.policy['scopes']
    if approve:
        r.call('dream_consent', revision=consent['revision'], approve=True, google_local_only=True)
    r.now += timedelta(hours=1)
    return consent['revision']


def test_google_requires_separate_scheduled_consent(google):
    r = google
    revision = schedule(r, ['gmail', 'calendar'], approve=False)
    for extra in ({}, {'training_disabled': True}, {'google_local_only': False},
                  dict(google_local_only=True, semantic_review=True),
                  dict(google_local_only=True, cloud_analysis=True),
                  dict(google_local_only=True, save_memories=True)):
        with pytest.raises(RuntimeError):
            r.call('dream_consent', revision=revision, approve=True, **extra)
    r.dream.tick()
    assert not r.steps and not r.mail.calls and not r.calendar.calls
    r.call('dream_consent', revision=revision, approve=False)
    assert not r.call('get_dream_settings')['scopes'][0].get('integrations')


def test_google_checks_run_after_study_and_stay_private(google):
    r = google
    schedule(r, ['gmail', 'calendar'])
    r.dream.tick()
    r.dream.tick()
    assert [s[0] for s in r.steps] == ['dream_explore', 'dream_explore', 'dream_study']
    assert all(s[2:] == (0, 0) for s in r.steps)
    assert [name for name, _ in r.mail.calls] == ['search_threads']
    assert [name for name, _ in r.calendar.calls] == ['list_events']
    assert 'pottery' not in str((r.mail.calls, r.calendar.calls)).lower()
    assert 'in:inbox' in r.mail.calls[0][1]['arguments']['query']
    assert CALENDAR_ID in str(r.calendar.calls)
    offer, = r.list()
    checks = {e['source']: e['text'] for e in offer['sources'] if 'source' in e}
    assert checks == {'Gmail': 'Matching Inbox subjects · 1', 'Google Calendar': 'Matching past event titles · 1'}
    assert r.call('dream_suggestion', id=offer['id'], action='draft')['ok']
    with r.queue._connect() as conn:
        raw = conn.execute('SELECT proposal FROM v2_dream_offers').fetchone()[0]
        assert not conn.execute('SELECT 1 FROM v2_inbound_messages').fetchone()
    assert MARKER not in str((raw, offer, r.steps, r.call('get_dream_settings')))
    assert not any(text in raw for text in checks.values())
    r.revoke()
    assert not r.list()
    with pytest.raises(RuntimeError):
        r.call('dream_suggestion', id=offer['id'], action='validate')
    with r.queue._connect() as conn:
        assert not conn.execute('SELECT 1 FROM v2_dream_offers').fetchone()


@pytest.mark.parametrize('skip', [False, True])
def test_google_no_read_for_uncited_lead_or_absent_offer(google, skip):
    r = google
    record(r.store, OTHER, r.now)
    r.skip, r.cite = skip, OTHER
    schedule(r, ['gmail', 'calendar'])
    r.dream.tick()
    assert len(r.steps) == 3 and not r.mail.calls and not r.calendar.calls
    assert len(r.list()) == int(not skip)
    assert not any('source' in e for offer in r.list() for e in offer['sources'])


def test_google_weekly_does_not_expand_daily(google):
    r = google
    schedule(r, ['calendar'], ['gmail'])
    r.dream.tick()
    assert not r.mail.calls and len(r.calendar.calls) == 1
    assert [list(s[1]['available']) for s in r.steps if 'available' in s[1]] == [['calendar']]
    r.now += timedelta(days=1)
    r.dream.tick()
    assert len(r.mail.calls) == 1 and len(r.calendar.calls) == 1
    assert [list(s[1]['available']) for s in r.steps if 'available' in s[1]] == [['calendar'], ['gmail']]
    assert MARKER not in str(r.steps) and 'Matching past event titles' not in str(r.steps)


def test_google_revoke_during_read_discards_and_stops(google):
    r = google
    schedule(r, ['gmail', 'calendar'])
    r.mail.after = r.revoke
    r.dream.tick()
    r.dream.tick()
    assert len(r.mail.calls) == 1 and not r.calendar.calls and not r.list()
    assert 'gmail' not in r.call('get_dream_settings')['integrations']


def test_google_incomplete_check_does_not_imply_absence(google):
    r = google
    r.calendar.responses[0]['nextPageToken'] = 'more'
    schedule(r, ['calendar'])
    r.dream.tick()
    r.dream.tick()
    offer, = r.list()
    assert 'Matching past event titles · 1 (incomplete)' in str(offer['sources'])
    assert 'calendar' in r.call('get_dream_settings')['status']
    assert '(incomplete)' not in r.call('get_dream_settings')['status']
    assert not r.mail.calls and MARKER not in str(offer)


def test_google_counts_distinct_messages_with_same_subject_and_time(google):
    r = google
    original = r.mail.responses[0]['threads'][0]['messages'][0]
    r.mail.responses = [mcp_inbox_page(original, dict(original, id='second-message'))]
    schedule(r, ['gmail'])
    r.dream.tick()
    offer, = r.list()
    assert 'Matching Inbox subjects · 2' in str(offer['sources'])


def test_google_interrupted_read_does_not_retry_or_expose_error(google):
    r = google
    r.mail.responses = [TimeoutError(MARKER)]
    schedule(r, ['gmail'])
    r.dream.tick()
    r.dream.tick()
    offer, = r.list()
    assert len(r.mail.calls) == 1 and not r.calendar.calls
    assert 'incomplete' in str(offer['sources'])
    assert 'Matching Inbox subjects · 0' not in str(offer['sources'])
    assert MARKER not in str((offer, r.call('get_dream_settings')))


def test_google_large_results_stay_bounded(google):
    r = google
    original = r.mail.responses[0]['threads'][0]['messages'][0]
    r.mail.responses = [mcp_inbox_page(*(dict(original, id=f'bulk-{n}', subject=f'Pottery {MARKER} {n}')
                                         for n in range(100)))]
    schedule(r, ['gmail'])
    r.dream.tick()
    offer, = r.list()
    assert len(r.mail.calls) == 1 and not r.calendar.calls
    assert 'incomplete' in str(offer['sources'])
    assert len(str(offer)) < 1000 and MARKER not in str(offer)


def test_google_counts_simultaneous_events_even_with_identical_titles(google):
    r = google
    original, = r.calendar.responses[0]['events']
    r.calendar.responses[0]['events'] = [dict(original, id='first'), dict(original, id='second')]
    schedule(r, ['calendar'])
    r.dream.tick()
    offer, = r.list()
    assert 'Matching past event titles · 2' in str(offer['sources'])


def test_google_session_change_requires_fresh_consent(google, tmp_path):
    r = google
    schedule(r, ['gmail', 'calendar'])
    auth = tmp_path / 'auth.json'
    auth.write_text('different')
    r.dream.tick()
    auth.write_text('disposable')
    r.now += timedelta(days=1)
    r.dream.tick()
    assert not r.steps and not r.calendar.calls and not r.mail.calls
    assert r.call('get_dream_settings')['scopes'][0]['integrations'] != r.grants


def test_google_dismissing_clears_transient_citations(google):
    r = google
    schedule(r, ['gmail'])
    r.dream.tick()
    offer, = r.list()
    assert 'Gmail' in str(offer['sources'])
    r.call('dream_suggestion', id=offer['id'], action='dismiss')
    assert not r.list()
    r.call('dream_suggestion', id=offer['id'], action='undo')
    restored, = r.list()
    assert 'Gmail' not in str(restored['sources']) and len(r.mail.calls) == 1


def test_google_daemon_restart_forgets_counts_without_replaying(local_session, f, tmp_path, monkeypatch):
    # The real worker ticks at startup, before calendar_worker yields. Keep
    # both daemon lifetimes on the same simulated clock, including that tick.
    from alphonse.agent_v2 import dreaming
    real_dreaming = dreaming.Dreaming
    now = datetime(2026, 12, 13, 21, tzinfo=UTC)
    monkeypatch.setattr(dreaming, 'Dreaming', lambda runtime: real_dreaming(runtime, clock=lambda: now))
    model = Model()

    def configure(runtime):
        runtime.core.inference.default_profile = ModelProfile('openai_codex', 'fixture', 'test')

    with calendar_worker(f, tmp_path, None, model, socket=True, configure_runtime=configure) as first:
        daemon, _, store, client = first
        r = SimpleNamespace(dream=daemon.dreaming, store=store, model=model, call=client.request,
                            now=datetime(2026, 12, 13, 21, tzinfo=UTC))
        r.dream.clock = lambda: r.now
        setup_google(r, f)
        r.policy = dict(revision=0, enabled=True, idle=True, windowed=True, start='22:00', end='06:00',
                        provider=r.call('get_dream_settings')['provider'])
        schedule(r, ['gmail', 'calendar'])
        r.dream.tick()
        offer, = r.call('list_dream_suggestions')['items']
        assert len(offer['sources']) == 3

    def reopen(runtime):
        configure(runtime)
        runtime.owner_gmail_search_service = r.dream.runtime.owner_gmail_search_service

    now = r.now
    with calendar_worker(f, tmp_path, r.calendar, model, socket=True, configure_runtime=reopen) as second:
        daemon, _, _, client = second
        daemon.dreaming.clock = lambda: r.now
        daemon.dreaming.tick()
        reopened, = client.request('list_dream_suggestions')['items']
        assert reopened['id'] == offer['id']
        assert [s['text'] for s in reopened['sources']] == [LEAD]
        assert len(r.steps) == 3 and len(r.mail.calls) == len(r.calendar.calls) == 1


@pytest.mark.parametrize('approved', [True, False])
def test_retired_analysis_waits_for_owner_review_before_resuming(google, approved):
    r = google
    schedule(r, ['gmail'], ['calendar'], approve=approved)
    with r.queue._connect() as conn:
        stored = json.loads(conn.execute('SELECT config FROM v2_dream_policy').fetchone()[0])
        stored['scopes'][0]['semantic'] = True
        conn.execute('UPDATE v2_dream_policy SET config=?', (json.dumps(stored),))

    r.dream.tick()
    assert r.call('list_dream_suggestions') == {'items': []}
    settings = r.call('get_dream_settings')
    assert settings['semantic_removed'] and settings['paused'] and not settings['pending_consent']
    assert settings['scopes'] == [dict(frequency='daily', days=7), stored['scopes'][1]]
    with pytest.raises(RuntimeError):
        r.call('dream_consent', revision=settings['revision'], approve=True, google_local_only=True)
    r.policy.update(revision=settings['revision'], scopes=stored['scopes'])
    with pytest.raises(RuntimeError):
        r.call('set_dream_settings', **r.policy)
    r.dream.tick()
    assert not (r.steps or r.mail.calls or r.calendar.calls)
    r.policy['scopes'] = settings['scopes']
    saved = r.call('set_dream_settings', **r.policy)
    assert not saved['paused'] and saved['pending_consent'] and 'semantic_removed' not in saved
    assert r.call('list_dream_suggestions')['consent']['scopes'] == settings['scopes']
    assert not (r.steps or r.mail.calls or r.calendar.calls)
