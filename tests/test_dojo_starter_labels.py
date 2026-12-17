"""Controls for #425's single-process named-label trial."""
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphonse.agent_v2.core.core import ToolExecutionContext
from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.messages import InMemoryMessageQueue
from alphonse.agent_v2.skills import SkillStore


PATH = Path(__file__).resolve().parents[1] / 'docs/agent-loop/evidence/skills-419-final/labels/labels.py'
SPEC = spec_from_file_location('dojo_labels', PATH)
labels = module_from_spec(SPEC)
SPEC.loader.exec_module(labels)
pilot = labels.pilot
ARGS = {'skill_id': 'skill:home-care'}


def test_label_policy_preserves_input_and_review_of_exact_ids(monkeypatch):
    prompt = 'Automatic skill selection and script execution are unavailable. Use Home Care.'
    checks = []
    monkeypatch.setattr(pilot, 'REVIEW', lambda _, **kwargs: checks.append(kwargs))
    original_read = pilot.named.read_reviewed_skill
    with labels.experiment():
        request = pilot.chooser.make_request(projection=prompt, catalog=[{'tool_id': pilot.named.OWNER_NAMED_SKILL_TOOL_ID}],
                                              output_schema={}, cancellation_checker=lambda: False)
        assert request.prompt.endswith(prompt) and request.prompt.count(labels.POLICY) == 1
        assert pilot.POLICY not in request.prompt
        for request in ['Use home-care.', 'Usa Cuidado del Hogar.']:
            pilot.owner.review_owner_proposal(None, purpose='named_skill', instructions='unchanged',
                evidence={'owner_request': request, 'owner_corrections': ['No uses habilidades.'], **ARGS})
        assert [c['instructions'] for c in checks] == ['unchanged', labels.CHECK]
        assert checks[1]['evidence']['owner_corrections'] == ['No uses habilidades.']
        assert checks[1]['evidence']['skill_id'] == ARGS['skill_id']
    assert pilot.named.read_reviewed_skill is original_read


@pytest.mark.parametrize('damage', ['denied', 'override', 'cancelled', 'different-actor'])
def test_label_resolution_does_not_confer_access(tmp_path, damage):
    store = SkillStore(tmp_path / 'disposable')
    resources = SimpleNamespace(access_records=lambda: [])
    task = TaskState(task_id='trial', user='owner', goal='Use Home Care for a washer checklist.')
    context = ToolExecutionContext(task=task, messages=InMemoryMessageQueue(), skill_store=store,
                                   artifact_resources=resources, cancellation_checker=lambda: False)
    with labels.experiment():
        with pytest.raises(PermissionError):
            pilot.named.execute_owner_named_skill(ARGS, context=context)
        loaded = pilot.named.read_reviewed_skill(ARGS, context=context)
        assert loaded['instructions'] == store.get(ARGS['skill_id']).instructions
        assert loaded['execution_available'] is False
        if damage == 'denied':
            store.can_use = lambda *args: False
        elif damage == 'override':
            override = store.skills_dir / 'home-care'
            override.mkdir()
            (override / 'SKILL.md').write_text('---\nname: home-care\ndescription: Override\n---\nPrivate.')
        elif damage == 'cancelled':
            context = replace(context, cancellation_checker=lambda: True)
        actor = 'other' if damage == 'different-actor' else 'owner'
        assert not pilot.named.validate_owner_named_skill(actor, ARGS, loaded, context=context)
        if damage in ('override', 'denied'):
            assert pilot.recovery.read_reviewed_skill(ARGS, context=context) == {
                'schema_version': 1, 'status': 'unavailable'}
