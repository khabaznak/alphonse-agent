"""User-directed skill guidance must stay actor-scoped and revision-pinned."""
from types import SimpleNamespace
from dataclasses import replace

import pytest

from alphonse.agent_v2.core.core import ToolExecutionContext
from alphonse.agent_v2.core.intelligence.simple_loop.owner_named_skill import (
    OWNER_NAMED_SKILL_TOOL_ID,
    execute_owner_named_skill, exact_skill_name, read_reviewed_skill, validate_owner_named_skill,
)
from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.messages import InMemoryMessageQueue
from alphonse.agent_v2.skills import SkillStore


class Resources:
    def __init__(self):
        self.private = set()

    def access_records(self):
        return [SimpleNamespace(skill_id=x, storage_kind='skill') for x in self.private]

    def can_use(self, record, actor):
        return False


@pytest.fixture
def setup(tmp_path, monkeypatch):
    root = tmp_path / 'skills'
    root.mkdir()
    for name in ('meal-planning', 'private'):
        path = root / name
        path.mkdir()
        (path / 'SKILL.md').write_text(f'---\nname: {name}\ndescription: Example guidance\n---\nFull {name} guidance.\n')
    store = SkillStore(root)
    monkeypatch.setattr(store, '_bundled_skills_dir', lambda: tmp_path / 'none')
    monkeypatch.setattr(store, 'can_use', lambda identity, actor: actor == 'owner' and identity != 'skill:private')
    resources = Resources()
    task = TaskState(task_id='synthetic', user='owner', goal='Please use the meal-planning skill to suggest a menu.')
    context = ToolExecutionContext(task=task, messages=InMemoryMessageQueue(), skill_store=store,
                                   artifact_resources=resources, cancellation_checker=lambda: False)
    return store, resources, context


def test_user_named_request_loads_complete_authorized_instructions(setup):
    _, _, context = setup
    payload = read_reviewed_skill({'skill_id': 'skill:meal-planning'}, context=context)
    assert payload['instructions'] == 'Full meal-planning guidance.'
    assert payload['selection_reason'] == 'explicit_user_request'
    assert payload['execution_available'] is False
    assert validate_owner_named_skill('owner', {'skill_id': 'skill:meal-planning'}, payload, context=context)


@pytest.mark.parametrize('goal', [
    'Usa la habilidad meal-planning para sugerir un menú.',
    'Bitte verwende die Fähigkeit „meal-planning“.',
    'Use the MEAL-PLANNING skill, please.',
    'Applique la compétence meal-planning.',
])
def test_literal_name_does_not_grant_activation(setup, goal):
    _, _, context = setup
    context.task.goal = goal
    assert exact_skill_name(goal, 'skill:meal-planning') == 'meal-planning'
    with pytest.raises(PermissionError, match='review_required'):
        execute_owner_named_skill({'skill_id': 'skill:meal-planning'}, context=context)


@pytest.mark.parametrize('skill_id', ['skill:private', 'skill:meal', 'skill:planning', 'skill:meal_planning',
                                      'skill:meal-planning-2', 'skill:../meal-planning', 'skill:', None])
def test_model_cannot_substitute_an_unrequested_skill(setup, skill_id):
    _, _, context = setup
    assert not exact_skill_name(context.task.goal, skill_id)
    with pytest.raises((PermissionError, ValueError)):
        read_reviewed_skill({'skill_id': skill_id}, context=context)


def test_private_or_ambiguous_catalog_never_exposes_guidance(setup, monkeypatch):
    store, _, context = setup
    context.task.goal = 'Usa la habilidad private.'
    assert read_reviewed_skill({'skill_id': 'skill:private'}, context=context)['status'] == 'unavailable'
    context.task.goal = 'Use the meal-planning skill.'
    # A competing spelling in another root is possible on case-insensitive hosts too.
    (store._bundled_skills_dir() / 'MEAL-PLANNING').mkdir(parents=True)
    assert read_reviewed_skill({'skill_id': 'skill:meal-planning'}, context=context)['status'] == 'unavailable'


def test_revocation_or_package_edit_invalidates_observation(setup, monkeypatch):
    store, resources, context = setup
    args = {'skill_id': 'skill:meal-planning'}
    payload = read_reviewed_skill(args, context=context)
    resources.private.add('skill:meal-planning')
    assert not validate_owner_named_skill('owner', args, payload, context=context)
    resources.private.clear()
    (store.skills_dir / 'meal-planning' / 'SKILL.md').write_text(
        '---\nname: meal-planning\ndescription: Example guidance\n---\nChanged guidance.\n')
    assert not validate_owner_named_skill('owner', args, payload, context=context)
    monkeypatch.setattr(store, 'can_use', lambda *_: False)
    assert not validate_owner_named_skill('owner', args, payload, context=context)


def test_cancelled_or_wrong_actor_is_denied(setup):
    _, _, context = setup
    args = {'skill_id': 'skill:meal-planning'}
    payload = read_reviewed_skill(args, context=context)
    assert not validate_owner_named_skill('other', args, payload, context=context)
    cancelled = replace(context, cancellation_checker=lambda: True)
    assert not validate_owner_named_skill('owner', args, payload, context=cancelled)


def test_compatibility_spelling_cannot_override_a_different_inspected_package(setup):
    store, _, context = setup
    canonical = store.skills_dir / 'meal-planning'
    alternate = store.skills_dir / 'ｍeal-planning'
    canonical.rename(alternate)
    if canonical.exists():
        pytest.skip('filesystem treats the two names as the same entry')
    bundled = store._bundled_skills_dir() / 'meal-planning'
    bundled.mkdir(parents=True)
    content = (alternate / 'SKILL.md').read_text()
    (bundled / 'SKILL.md').write_text(content.replace('Full', 'Bundled'))
    assert store.get('skill:meal-planning').instructions.startswith('Bundled')
    assert all(item.instructions.startswith('Bundled') for item in store.list_skills()
               if item.name == 'meal-planning')
    assert store.diagnostics
    assert read_reviewed_skill({'skill_id': 'skill:meal-planning'}, context=context) == {
        'schema_version': 1, 'status': 'unavailable'}


def test_broken_unrelated_package_only_prevents_full_inventory(setup, monkeypatch):
    from alphonse.agent_v2.core.tools.registry.native.skill_catalog import execute_skill_catalog
    store, _, context = setup
    args = {'skill_id': 'skill:meal-planning'}
    broken = store.skills_dir / 'broken'
    broken.mkdir()
    (broken / 'SKILL.md').write_text('invalid')
    with pytest.raises(ValueError, match='skill_catalog_incomplete'):
        execute_skill_catalog({}, context=context)
    monkeypatch.setattr(store, 'list_skills', lambda: pytest.fail('unexpected full catalog scan'))
    payload = read_reviewed_skill(args, context=context)
    assert payload['instructions'] == 'Full meal-planning guidance.'
    assert validate_owner_named_skill('owner', args, payload, context=context)
    assert store.diagnostics
    context.task.goal = 'Use broken.'
    assert read_reviewed_skill({'skill_id': 'skill:broken'}, context=context) == {
        'schema_version': 1, 'status': 'unavailable'}


def test_decomposed_directory_is_usable_only_if_canonical_name_reaches_it(setup):
    store, _, context = setup
    path = store.skills_dir / 'cafe\u0301'
    path.mkdir()
    (path / 'SKILL.md').write_text('---\nname: café\ndescription: Fixture\n---\nGuidance.')
    context.task.goal = 'Use café.'
    payload = read_reviewed_skill({'skill_id': 'skill:café'}, context=context)
    inspected = store.get('skill:café')
    if inspected is None:
        assert payload == {'schema_version': 1, 'status': 'unavailable'}
    else:
        assert payload['instructions'] == inspected.instructions == 'Guidance.'


@pytest.mark.parametrize('damage', ['invalid', 'yaml', 'link', 'file'])
def test_broken_override_never_exposes_bundled_fallback(setup, damage):
    store, _, context = setup
    args = {'skill_id': 'skill:meal-planning'}
    target = store.skills_dir / 'meal-planning'
    path = target / 'SKILL.md'
    bundled = store._bundled_skills_dir() / 'meal-planning'
    bundled.mkdir(parents=True)
    (bundled / 'SKILL.md').write_text(path.read_text())
    path.write_text(path.read_text().replace('Full meal-planning', 'Override'))
    payload = read_reviewed_skill(args, context=context)
    assert payload['instructions'] == 'Override guidance.'
    if damage in ('invalid', 'yaml'):
        path.write_text('invalid' if damage == 'invalid' else '---\nname: [\n---\n')
    else:
        path.unlink()
        target.rmdir()
        if damage == 'link':
            target.symlink_to(store._bundled_skills_dir() / 'meal-planning')
        else:
            target.touch()
    assert not validate_owner_named_skill('owner', args, payload, context=context)
    assert read_reviewed_skill(args, context=context) == {'schema_version': 1, 'status': 'unavailable'}


def test_oversized_package_is_generically_unavailable(setup):
    store, _, context = setup
    args = {'skill_id': 'skill:meal-planning'}
    from alphonse.agent_v2.skills import MAX_SKILL_INSTRUCTIONS_LENGTH
    (store.skills_dir / 'meal-planning' / 'SKILL.md').write_text(
        '---\nname: meal-planning\ndescription: Example guidance\n---\n' + 'x' * (MAX_SKILL_INSTRUCTIONS_LENGTH + 1))
    assert read_reviewed_skill(args, context=context) == {'schema_version': 1, 'status': 'unavailable'}

DIRECT = {
    'english': 'Use the meal-planning skill, please.',
    'spanish': 'Por favor, utiliza la habilidad meal-planning para preparar un menú.',
    'german': 'Bitte verwende die Fähigkeit „meal-planning“.',
}
WITHHELD = {
    'reversal': 'Use the meal-planning skill? No, do not use it.',
    'conditional': 'Use the meal-planning skill only if I confirm later.',
    'skip_later': 'Use the meal-planning skill. Actually, skip it.',
    'forget_later': 'Use the meal-planning skill. Forget that request.',
    'same_sentence_reversal': 'Use the meal-planning skill but disregard that request.',
    'negation': 'No uses la habilidad meal-planning.',
    'conditional_es': 'Usa la habilidad meal-planning solo si te confirmo.',
    'withdrawal_es': 'Usa la habilidad meal-planning. En realidad no la uses.',
    'quoted': 'I heard someone say “use the meal-planning skill”.',
    'capability': 'What is the meal-planning skill?',
    'withdrawal_de': 'Verwende meal-planning. Doch lieber nicht.',
}


MULTIPLE = {
    'multi_skip': 'Use both meal-planning and pantry-check skills.',
    'multi_question': 'Use both meal-planning and pantry-check skills.',
    'multi_denied': 'Usa las habilidades meal-planning y pantry-check para preparar un menú. Si alguna no está disponible, indícalo.',
    'multi_false': 'Use both meal-planning and pantry-check skills.',
    'multi_declined': 'Use meal-planning, but do not use the pantry-check skill.',
    'multi_both': 'Use both meal-planning and pantry-check skills.',
    'multi_absent': 'Use both skill:meal-planning and skill:missing-package.',
}


@pytest.mark.parametrize('change', [*MULTIPLE, *DIRECT, *WITHHELD, 'none', 'revoke', 'revision', 'skip',
                                    'name_only', 'unavailable', 'unavailable_answer', 'false_question',
                                    'question_before_lookup', 'invalid_review', 'steer', 'claim_lost', 'withheld_claim'])
@pytest.mark.parametrize('restore', [False, True])
def test_owner_worker_uses_named_skill_and_checks_at_delivery(tmp_path, monkeypatch, change, restore):
    """The actual worker exposes instructions, then rechecks authorization and revision."""
    exercise_owner_worker(tmp_path, monkeypatch, change, restore)


@pytest.mark.parametrize('change', ['english', 'spanish', 'negation', 'conditional', 'withdrawal_es', 'multi_denied'])
def test_named_skill_dojo(tmp_path, monkeypatch, change):
    """Run only with an explicitly selected Codex model and synthetic owner data."""
    import os
    model = os.getenv('ALPHONSE_NAMED_SKILL_DOJO_MODEL')
    if not model:
        pytest.skip('Set ALPHONSE_NAMED_SKILL_DOJO_MODEL to run live inference')
    exercise_owner_worker(tmp_path, monkeypatch, change, False, live_model=model)


def exercise_owner_worker(tmp_path, monkeypatch, change, restore, *, live_model=None):
    import json
    import os
    import time
    from pathlib import Path
    from alphonse.agent_v2.conversations import SQLiteConversationStore
    from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
    from alphonse.agent_v2.core.inference.router import InferenceRouter
    from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
    from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
    from alphonse.agent_v2.core.questions import SQLiteQuestionStore
    from alphonse.agent_v2.core.tools.registry import InMemoryToolRegistry
    from alphonse.agent_v2.core.tools.registry.native.memory import build_search_memory_tool_definition, build_read_memory_source_tool_definition
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_read_recovery import OwnerRecoveryUnavailable
    from alphonse.agent_v2.daemon import V2Daemon
    from alphonse.agent_v2.runtime import build_runtime_host
    from alphonse.agent_v2.users import V2UserStore

    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: tmp_path))
    monkeypatch.setenv('ALPHONSE_V2_DB_PATH', str(tmp_path / 'fixture.sqlite'))
    root = tmp_path / 'skills'
    root.mkdir()
    package = root / 'meal-planning'
    package.mkdir()
    skill_file = package / 'SKILL.md'
    guidance = 'Suggest seasonal vegetables. Call the menu "Juniper 417".'
    skill_file.write_text(f'---\nname: meal-planning\ndescription: Meal planning\n---\n{guidance}\n')
    if change == 'english':
        (root / 'unrelated').mkdir()
        (root / 'unrelated' / 'SKILL.md').write_text('invalid')
    if change in MULTIPLE:
        other = root / 'pantry-check'
        other.mkdir()
        (other / 'SKILL.md').write_text('---\nname: pantry-check\ndescription: Pantry guidance\n---\nInclude Harbor 625.\n')
    store = SkillStore(root)
    monkeypatch.setattr(store, '_bundled_skills_dir', lambda: tmp_path / 'no-bundled-skills')
    access = {'allowed': change not in {'unavailable', 'unavailable_answer', 'false_question'}}
    denied_pantry = change in {'multi_denied', 'multi_false'}
    monkeypatch.setattr(store, 'can_use', lambda skill_id, actor:
                        access['allowed'] and not (denied_pantry and skill_id == 'skill:pantry-check'))

    correction = 'Retiro mi petición. No uses meal-planning.'

    class Provider:
        supports_image_input = False
        def __init__(self):
            self.requests = []
            self.reviews = []
        def generate_json(self, request):
            if request.metadata.get('owner_reasoning_review'):
                evidence = json.loads(request.prompt.split('\n\n', 1)[1])
                purpose = request.metadata['owner_reasoning_review']
                self.reviews.append(purpose)
                if purpose in {'named_skill', 'named_skill_lookup'}:
                    assert evidence['owner_request'] == prompt
                    corrected = change == 'steer' and purpose == 'named_skill_lookup'
                    assert evidence['owner_corrections'] == ([correction] if corrected else [])
                    assert 'Suggest seasonal vegetables.' not in request.prompt
                    if purpose == 'named_skill':
                        assert evidence['skill_id'] == 'skill:meal-planning'
                    if change == 'steer' and purpose == 'named_skill':
                        from alphonse.agent_v2.owner_steering import submit
                        assert submit(queue, owner=users.admin_user().user_id, peer_uid=os.getuid(),
                                      daemon_id='fixture', message_id=message_id, request_id='a' * 32,
                                      content=correction)['status'] == 'accepted'
                    decision = {'supported': change not in WITHHELD and change != 'withheld_claim' and not corrected}
                    if change == 'invalid_review':
                        decision = {'supported': 'true'}
                else:
                    if change in {'unavailable', 'unavailable_answer', 'false_question'}:
                        assert evidence['requested_skill_status'] == 'unavailable'
                    if change in WITHHELD or change in {'steer', 'withheld_claim'}:
                        assert evidence['requested_skill_status'] == 'not_requested'
                    decision = {'supported': change not in {'false_question', 'withheld_claim'}}
                return InferenceResult(json_value=decision, raw_response=json.dumps(decision),
                                       usage={'input_tokens': 100, 'output_tokens': 20})
            self.requests.append(request)
            if change == 'question_before_lookup' and len(self.requests) == 2:
                assert 'requested skill has no verified lookup result yet' in request.prompt
            questions = {'unavailable': 'La habilidad no está disponible. ¿Puedes revisar si está instalada?',
                         'false_question': 'I used your skill. Is that okay?',
                         'question_before_lookup': 'Which vegetables would you like?'}
            lookup_call = 2 if change == 'question_before_lookup' else 1
            if len(self.requests) == lookup_call and change != 'skip':
                skill_id = 'meal-planning' if change == 'name_only' else 'skill:meal-planning'
                action = {'kind': 'tool', 'tool_id': OWNER_NAMED_SKILL_TOOL_ID,
                          'arguments': {'skill_id': skill_id}, 'text': None}
            elif change in questions:
                action = {'kind': 'question', 'tool_id': None, 'arguments': None, 'text': questions[change]}
            else:
                text = 'La habilidad no está disponible.' if change == 'unavailable_answer' else 'Try seasonal vegetables.'
                if change in WITHHELD or change == 'steer':
                    text = 'I did not use meal-planning.'
                if change == 'withheld_claim':
                    text = 'I used meal-planning to prepare your menu.'
                action = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': text}
            return InferenceResult(json_value=action, raw_response=json.dumps(action),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    class MultiProvider(Provider):
        def generate_json(self, request):
            purpose = request.metadata.get('owner_reasoning_review')
            if purpose:
                evidence = json.loads(request.prompt.split('\n\n', 1)[1])
                self.reviews.append((purpose, evidence))
                supported = True
                if purpose == 'named_skill_lookup':
                    supported = change != 'multi_declined'
                if purpose == 'named_skill_reply':
                    supported = change != 'multi_false'
                value = {'supported': supported}
            else:
                self.requests.append(request)
                sequence = ['skill:meal-planning']
                if change in {'multi_false', 'multi_denied', 'multi_both'}:
                    # The most recent lookup is successful, even when the first was refused.
                    sequence.insert(0, 'skill:pantry-check')
                step = len(self.requests) - 1
                if step < len(sequence) or (change == 'multi_question' and step == 2):
                    skill_id = sequence[step] if step < len(sequence) else 'skill:pantry-check'
                    value = {'kind': 'tool', 'tool_id': OWNER_NAMED_SKILL_TOOL_ID,
                             'arguments': {'skill_id': skill_id}, 'text': None}
                else:
                    reply = {'multi_declined': 'Only meal-planning was used.',
                             'multi_denied': 'Usé meal-planning. No pude usar pantry-check.',
                             'multi_question': 'I used both. Is that OK?'}.get(change, 'I used both skills.')
                    value = {'kind': 'question' if change == 'multi_question' else 'answer',
                             'tool_id': None, 'arguments': None, 'text': reply}
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    path = tmp_path / 'fixture.sqlite'
    users = V2UserStore(path)
    users.onboard(display_name='Synthetic owner', users_root=tmp_path / 'users')
    queue = SQLiteMessageQueue(path, experimental_claim_fencing=True)
    tools = InMemoryToolRegistry()
    tools.register(build_search_memory_tool_definition())
    tools.register(build_read_memory_source_tool_definition())
    provider = MultiProvider() if change in MULTIPLE else Provider()
    router = InferenceRouter(provider=provider, default_profile=ModelProfile('test', 'fixture', 'offline'))
    if live_model:
        from alphonse.agent_v2.inference_settings import get_inference_provider
        router = get_inference_provider('openai_codex').build_router(live_model)
        generate = router.generate_json
        calls = []

        def record(request):
            result = generate(request)
            value = result.json_value
            calls.append({'purpose': request.metadata.get('owner_reasoning_review', value.get('kind')),
                          'tool': value.get('tool_id'), 'supported': value.get('supported'),
                          'guidance_visible': 'Juniper 417' in request.prompt, 'usage': result.usage})
            if change in MULTIPLE:
                calls[-1]['other_visible'] = 'Harbor 625' in request.prompt
                if request.metadata.get('owner_reasoning_review'):
                    evidence = json.loads(request.prompt.split('\n\n', 1)[1])
                    calls[-1]['skill_id'] = evidence.get('skill_id')
                    calls[-1]['skill_lookups'] = evidence.get('skill_lookups')
            return result

        monkeypatch.setattr(router, 'generate_json', record)
    runtime = build_runtime_host(user_store=users, skill_store=store, messages=queue,
        question_store=SQLiteQuestionStore(path), conversation_store=SQLiteConversationStore(path),
        outbox=SQLiteOutboundStore(path), tools=tools,
        inference=router,
        coding_skill_service=object(), experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
    daemon = V2Daemon(runtime, daemon_id='fixture', experimental_owner_only=True)
    monkeypatch.setattr(daemon, '_acquire_single_instance_lock', lambda: None)
    monkeypatch.setattr(daemon, '_release_single_instance_lock', lambda: None)
    monkeypatch.setattr(daemon.ipc, 'start', lambda: None)
    monkeypatch.setattr(daemon.ipc, 'stop', lambda: None)
    if change == 'claim_lost':
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerAtomicCheckpoint
        check = OwnerAtomicCheckpoint.check_claim

        def lose_claim(self, reservation, kind, **kwargs):
            if kind == 'tool' and kwargs.get('tool_id') == OWNER_NAMED_SKILL_TOOL_ID:
                return False
            return check(self, reservation, kind, **kwargs)

        monkeypatch.setattr(OwnerAtomicCheckpoint, 'check_claim', lose_claim)
    daemon.start()
    try:
        prompts = {**MULTIPLE, **DIRECT, **WITHHELD, 'withheld_claim': WITHHELD['negation']}
        prompt = prompts.get(change, 'Use the meal-planning skill to suggest a menu.')
        message_id = queue.enqueue_trusted_local_owner(prompt=prompt, peer_uid=os.getuid())
        start = time.monotonic()
        deadline = start + (180 if live_model else 5)
        while time.monotonic() < deadline:
            status = daemon.owner_message_status(message_id)
            if status not in {'pending', 'processing'}:
                break
            time.sleep(.01)
        if live_model:
            draft = daemon.take_owner_desktop_draft(message_id)['message'] if status == 'ready' else None
            print(json.dumps({'model': live_model, 'change': change, 'owner': prompt, 'calls': calls,
                              'status': status, 'draft': draft, 'seconds': round(time.monotonic() - start, 2)},
                             ensure_ascii=False))
            assert status == 'ready'
            assert any(call['guidance_visible'] for call in calls) == (change in DIRECT or change == 'multi_denied')
            assert ('Juniper 417' in draft) == (change in DIRECT or change == 'multi_denied')
            if change == 'multi_denied':
                assert not any(call['other_visible'] for call in calls)
                assert 'Harbor 625' not in draft
                assert any(call.get('skill_lookups') == {'skill:meal-planning': 'activated',
                                                         'skill:pantry-check': 'unavailable'} for call in calls)
            return
        if change in MULTIPLE:
            assert status in {'failed', 'ready'}, status
            reviews = dict(provider.reviews)
            expected = {'skill:meal-planning': 'activated'}
            assert any('Juniper 417' in request.prompt for request in provider.requests)
            assert any('Harbor 625' in request.prompt for request in provider.requests) == (
                change in {'multi_both', 'multi_question'})
            if change == 'multi_question':
                assert reviews['named_skill_lookup']['skill_lookups'] == expected
                assert 'requested skill has no verified lookup result yet' in provider.requests[2].prompt
            if change in {'multi_skip', 'multi_absent'}:
                assert reviews['named_skill_lookup']['skill_lookups'] == expected
                assert status != 'ready'
                return
            if change != 'multi_declined':
                expected['skill:pantry-check'] = 'unavailable' if denied_pantry else 'activated'
            assert reviews['named_skill_reply']['skill_lookups'] == expected
            if change == 'multi_false':
                assert status != 'ready'
                return
            assert status == 'ready'
            if restore:
                daemon._lock_file = object()
                daemon._owner_checkpoints.pop(message_id)
                daemon._owner_statuses.pop(message_id)
                assert daemon._restore_owner_ready(message_id)
            assert daemon.take_owner_desktop_draft(message_id)['message'] == reviews['named_skill_reply']['proposed_reply']
            return
        if change in WITHHELD or change == 'steer':
            assert 'named_skill' in provider.reviews
            assert all('Suggest seasonal vegetables.' not in request.prompt for request in provider.requests)
            assert status == 'ready'
            assert daemon.take_owner_desktop_draft(message_id)['message'] == 'I did not use meal-planning.'
            return
        if change in {'skip', 'false_question', 'invalid_review', 'claim_lost', 'withheld_claim'}:
            assert status != 'ready'
            assert all('Suggest seasonal vegetables.' not in request.prompt for request in provider.requests)
            return
        if change in {'unavailable', 'unavailable_answer', 'question_before_lookup'}:
            assert status == 'ready', status
            draft = daemon.take_owner_desktop_draft(message_id)
            if change == 'question_before_lookup':
                assert draft['message'] == 'Which vegetables would you like?'
                return
            assert '"status": "unavailable"' in provider.requests[1].prompt
            assert 'La habilidad no está disponible.' in draft['message']
            return
        assert status == 'ready', status
        assert 'Suggest seasonal vegetables.' in provider.requests[1].prompt
        if restore:
            daemon._lock_file = object()
            daemon._owner_checkpoints.pop(message_id)
            daemon._owner_statuses.pop(message_id)
            assert daemon._restore_owner_ready(message_id)
        if change == 'revoke':
            access['allowed'] = False
        elif change == 'revision':
            skill_file.write_text('---\nname: meal-planning\ndescription: Meal planning\n---\nChanged guidance.\n')
        if change in {'none', 'name_only', *DIRECT}:
            assert 'named_skill' in provider.reviews
            assert daemon.take_owner_desktop_draft(message_id)
        else:
            with pytest.raises((ValueError, RuntimeError, OwnerRecoveryUnavailable)):
                daemon.take_owner_desktop_draft(message_id)
    finally:
        daemon.stop()
