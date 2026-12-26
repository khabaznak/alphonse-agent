from unittest.mock import patch

from alphonse.agent_v2.evaluation.dojo_turn_timing import TurnTiming


def test_router_time_excludes_waits_between_turns_and_counts_concurrent_work_once():
    with patch('alphonse.agent_v2.evaluation.dojo_turn_timing.time.monotonic',
               side_effect=[100, 103, 166, 169, 171]):
        timing = TurnTiming()
        timing.record(1, None)
        decision = timing.record(62, 'schedule_scope')
        timing.record(65, None)
        timing.record(70, None)
    assert decision == dict(router_start_s=62, router_end_s=66, router_seconds=4, review='schedule_scope')
    assert timing.response(0, 4)['outside_router_seconds'] == 2
    assert timing.response(60, 70) == dict(response_seconds=10, router_seconds=7,
                                          scope_review_seconds=4, outside_router_seconds=3)


def test_failed_inference_keeps_its_time_and_omits_exception_contents(monkeypatch):
    from alphonse.agent_v2.core.inference.models import ModelProfile
    from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
    from alphonse.agent_v2.core.inference.router import InferenceRouter
    from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo

    class Offline:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def generate_json(self, request):
            raise TimeoutError('private provider details')

    router = InferenceRouter(provider=Offline(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    events = []
    result = dojo.run('offline', events.append, case='declined', timeout=10)
    failures = [entry for entry in events if entry['event'] == 'model_failure']
    assert failures
    for entry in failures:
        assert isinstance(entry['inference_timing'], dict)
        assert entry['router_seconds'] == entry['router_end_s'] - entry['router_start_s'] > 0
        assert 'private provider details' not in str(entry)
    assert result['schedule_count'] == 0
    assert not result['commit_observations']


def test_save_timing_only_observes_first_receipt(monkeypatch):
    from alphonse.agent_v2.evaluation import dojo_reminder_load as load

    provider = load.Script(load.Trial('complete', 'review'))
    router = load.InferenceRouter(provider=provider, default_profile=load.ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(load.dojo, 'build_inference_router_from_settings', lambda _: router)
    events = []
    result = load.dojo.run('offline', events.append, case='complete', timeout=10, save_only=True)
    assert result['save_only'] and not result['timed_out']
    assert result['schedule_status'] == 'active' and not result['delivered_saved_text_once']
    assert not any(r['event'] == 'early_update' for r in events)
    commit, = result['commit_observations']
    assert commit['operation'] == 'create'
    delta = commit['elapsed'] - result['offer_offsets']['1']
    assert 0 < delta <= result['turn_timings']['1']['response_seconds']
