"""Isolate #425 selection experiments from production owner dispatch."""
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from alphonse.agent_v2.core.core import ToolExecutionContext
from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.messages import InMemoryMessageQueue
from alphonse.agent_v2.skills import SkillStore


PATH = Path(__file__).resolve().parents[1] / 'docs/agent-loop/evidence/skills-419-selection/optional.py'
SPEC = spec_from_file_location('dojo_selection', PATH)
pilot = module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)
ARGS = {'skill_id': 'skill:home-care'}
UNAVAILABLE = {'schema_version': 1, 'status': 'unavailable'}


@pytest.fixture
def context(tmp_path):
    store = SkillStore(tmp_path / 'household')
    resources = SimpleNamespace(access_records=lambda: [], can_use=lambda record, actor: False)
    task = TaskState(task_id='task', user='owner', goal='Prepare a repair brief for my leaking washer.')
    return ToolExecutionContext(task=task, messages=InMemoryMessageQueue(), skill_store=store,
                                artifact_resources=resources, cancellation_checker=lambda: False)


def test_opt_in_only_with_read_only_observation(context):
    with pilot.experiment():
        loaded = pilot.named.read_reviewed_skill(ARGS, context=context)
        assert loaded['instructions'] == context.skill_store.get(ARGS['skill_id']).instructions
        assert loaded['execution_available'] is False
        assert loaded['selection_reason'] == 'optional_builtin'
        assert pilot.named.validate_owner_named_skill('owner', ARGS, loaded, context=context)
        assert not pilot.named.validate_owner_named_skill('another', ARGS, loaded, context=context)
        with pytest.raises(PermissionError):
            pilot.named.execute_owner_named_skill(ARGS, context=context)
    with pytest.raises(PermissionError):
        pilot.named.read_reviewed_skill(ARGS, context=context)


@pytest.mark.parametrize('damage', ['override', 'invalid', 'denied', 'private', 'cancelled', 'revision'])
def test_recovery_rechecks_authority_and_actual_revision(context, monkeypatch, tmp_path, damage):
    store = context.skill_store
    bundle = tmp_path / 'bundle'
    shutil.copytree(pilot.ROOT / 'home-care', bundle / 'home-care')
    monkeypatch.setattr(pilot, 'ROOT', bundle)
    monkeypatch.setattr(store, '_bundled_skills_dir', lambda: bundle)
    with pilot.experiment():
        loaded = pilot.named.read_reviewed_skill(ARGS, context=context)
        assert loaded['status'] == 'activated'
        if damage in ('override', 'invalid'):
            local = store.skills_dir / 'home-care'
            local.mkdir()
            body = '---\nname: home-care\ndescription: Local override\n---\nLocal.' if damage == 'override' else 'invalid'
            (local / 'SKILL.md').write_text(body)
        elif damage == 'denied':
            monkeypatch.setattr(store, 'can_use', lambda *args: False)
        elif damage == 'private':
            context.artifact_resources.access_records = lambda: [
                SimpleNamespace(skill_id=ARGS['skill_id'], storage_kind='skill')]
        elif damage == 'cancelled':
            context = replace(context, cancellation_checker=lambda: True)
        elif damage == 'revision':
            (bundle / 'home-care' / 'changed.txt').write_text('Changed')
        assert not pilot.named.validate_owner_named_skill('owner', ARGS, loaded, context=context)
        if damage == 'cancelled':
            with pytest.raises(PermissionError):
                pilot.recovery.read_reviewed_skill(ARGS, context=context)
        elif damage == 'revision':
            assert pilot.recovery.read_reviewed_skill(ARGS, context=context)['revision'] != loaded['revision']
        else:
            assert pilot.recovery.read_reviewed_skill(ARGS, context=context) == UNAVAILABLE
        if damage == 'override':
            context.task.goal = 'Use home-care to help.'
            explicit = pilot.named.read_reviewed_skill(ARGS, context=context)
            assert explicit['instructions'] == 'Local.'
            assert explicit['selection_reason'] == 'explicit_user_request'


def test_reject_third_party_and_optional_companion_on_explicit_turn(context):
    context.skill_store.create_skill('custom', 'Household', 'Private guidance.')
    with pytest.raises(PermissionError):
        pilot.optional_read({'skill_id': 'skill:custom'}, context=context)
    context.task.goal = 'Use skill:missing.'
    assert pilot.optional_read(ARGS, context=context) == UNAVAILABLE
    assert pilot.optional_read({'skill_id': 'skill:missing'}, context=context) == UNAVAILABLE


def test_preserve_literal_owner_input_and_apply_unchanged_review_to_exact_names(monkeypatch):
    text = 'Automatic skill selection and script execution are unavailable; '
    request = pilot.planning_request(projection=text, catalog=[{'tool_id': pilot.named.OWNER_NAMED_SKILL_TOOL_ID}],
                                     output_schema={}, cancellation_checker=lambda: False)
    assert request.prompt.endswith(text)
    assert request.prompt.count(pilot.POLICY) == 1
    attempts = []
    monkeypatch.setattr(pilot, 'REVIEW', lambda _, **kwargs: attempts.append(kwargs))
    for goal in ('Please use home-care.', 'Use Home Care.'):
        pilot.intent(None, purpose='named_skill', instructions='explicit',
                     evidence={'owner_request': goal, 'owner_corrections': ['Do not use any skills.'], **ARGS})
    assert [a['instructions'] for a in attempts] == ['explicit', pilot.CHECK]
    assert attempts[1]['evidence']['owner_corrections'] == ['Do not use any skills.']
