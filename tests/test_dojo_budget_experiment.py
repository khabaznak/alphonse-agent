import json
import sys

import pytest

from alphonse.agent_v2.core.intelligence.simple_loop.owner_read_processor import OwnerReadConversationProcessor
from alphonse.agent_v2.evaluation import dojo_budget_experiment
from alphonse.agent_v2.evaluation.dojo_budget_experiment import experiment_limits, provider_event_counts


def test_experiment_changes_only_declared_dimensions_and_rejects_new_baseline():
    base = {'actions': 5, 'model_calls': 8, 'input_tokens': 524288, 'output_tokens': 131072}
    final = {'actions': 0, 'model_calls': 1, 'input_tokens': 65536, 'output_tokens': 16384}
    limits = experiment_limits(base, final, 120000, 5000, actions=8, model_calls=10)
    assert limits.total == {**base, 'actions': 8, 'model_calls': 10}
    assert limits.final_reserve == final
    assert limits.elapsed_ms == 120000
    with pytest.raises(ValueError):
        experiment_limits({**base, 'actions': 6}, final, 120000, 5000, actions=8, model_calls=10)
    with pytest.raises(ValueError):
        experiment_limits(base, final, 120000, 5000, actions=13, model_calls=10)


def test_cli_applies_exact_synthetic_budget_only_within_experiment(tmp_path, monkeypatch, capsys):
    journal = tmp_path / 'budget.jsonl'
    processor = OwnerReadConversationProcessor.__new__(OwnerReadConversationProcessor)
    processor.now_ms = lambda: 1000
    default_limits = processor._new_task_budget().limits

    def exercise(**kwargs):
        assert kwargs['timeout_seconds'] == 180
        budget = processor._new_task_budget()
        assert budget.started_at_ms == 1000
        return {'observed_limits': budget.limits.to_dict(), 'limitations': []}

    monkeypatch.setattr(dojo_budget_experiment, 'run', exercise)
    monkeypatch.setattr(sys, 'argv', [
        'dojo_budget_experiment', str(journal), '--image-id', 'fixture', '--docker-socket',
        'fixture', '--model', 'fixture', '--actions', '12', '--model-calls', '14',
    ])
    dojo_budget_experiment.main()

    report = json.loads(capsys.readouterr().out)
    assert report['observed_limits'] == report['experiment_budget']
    assert report['experiment_budget']['elapsed_ms'] == 165000
    assert report['experiment_budget']['final_reserve_ms'] == 5000
    assert report['experiment_budget']['total']['actions'] == 12
    assert report['experiment_budget']['total']['model_calls'] == 14
    assert processor._new_task_budget().limits == default_limits
    assert default_limits.elapsed_ms is None


def test_provider_event_counts_never_retains_text_or_unknown_item_type():
    raw = ('{"type":"item.completed","item":{"type":"agent_message","text":"private"}}\n'
           '{"type":"item.completed","item":{"type":"private type","text":"private"}}\n')
    result = provider_event_counts(raw)
    assert result == {'agent_message': 1, 'other': 1}
    assert 'private' not in str(result)
    assert provider_event_counts('{broken') == {'unavailable': 1}


def test_experiment_supports_new_owner_baseline_without_loosening_bounds():
    base = {'actions': 10, 'model_calls': 12, 'input_tokens': 786432, 'output_tokens': 196608}
    final = {'actions': 0, 'model_calls': 1, 'input_tokens': 65536, 'output_tokens': 16384}
    limits = experiment_limits(base, final, 165000, 5000, actions=12, model_calls=14)
    assert limits.total == {**base, 'actions': 12, 'model_calls': 14}
    assert limits.elapsed_ms == 165000
    with pytest.raises(ValueError):
        experiment_limits(base, final, 165000, 5000, actions=17, model_calls=14)
