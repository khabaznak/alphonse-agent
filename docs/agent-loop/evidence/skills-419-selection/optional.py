"""Dojo-only intervention for #425. Run in one disposable process per case.

The model can propose a bundled ID to the existing read-only skill tool.
Explicit names retain the ordinary path including access to a valid override.
The intervention exists only inside the synthetic owner worker's process.
"""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from alphonse.agent_v2.core.intelligence.simple_loop import (
    owner_named_skill as named, owner_read_processor as owner,
    owner_read_recovery as recovery, router_candidate_chooser as chooser,
)
from alphonse.agent_v2.skill_resources import authorized, package_revision, private_legacy_package
from alphonse.agent_v2.skills import MAX_SKILL_INSTRUCTIONS_LENGTH, SkillStore

# Only the public IDs of reviewed packages enter the prompt. Never advertise
# household overrides, installed names or their presence as optional candidates.
BUNDLED = ('family-calendar', 'family-coordination', 'home-care', 'household-administration',
           'meals-groceries', 'project-management', 'skill-authoring')
ROOT = Path(SkillStore._bundled_skills_dir()).resolve()
DIRECT = named.read_reviewed_skill
REVIEW = owner.review_owner_proposal
BUILD = chooser.make_request
POLICY = (
    'When the owner gives no exact package name, you may also call native.owner_named_skill '
    'with one skill_id at a time for relevant built-in guidance when it could materially improve '
    'a plan, check a dependency, reconcile competing details or apply a requested friendly label. '
    'Combine complementary skills when useful. Answer straightforward requests directly. '
    'Respect refusals and corrections. Never claim activation without evidence. '
    'Available public IDs to consider: ' + ', '.join('skill:' + name for name in BUNDLED) + '. '
)
CHECK = (
    'Would consulting this specific built-in guidance materially help the current owner request? '
    'A friendly label or a relevant task can justify it. Respect the original language and latest corrections. '
    'Reject refusal, withdrawal, ambiguity, mere mentions, quotations and conditions not satisfied. '
    'Judge only reading public guidance. This gives no authority for tools, resources or effects.'
)


def planning_request(**kwargs):
    catalog = kwargs['catalog']
    if kwargs.get('study_only') or not any(t['tool_id'] == named.OWNER_NAMED_SKILL_TOOL_ID for t in catalog):
        return BUILD(**kwargs)
    kwargs['catalog'] = [
        {**item, 'description': 'Read one exact owner-requested skill or one useful built-in by ID. Guidance only.'}
        if item['tool_id'] == named.OWNER_NAMED_SKILL_TOOL_ID else item for item in catalog]
    request = BUILD(**kwargs)
    # Replace only the pilot's conflicting system instruction, leaving owner
    # input and observations byte-for-byte identical, even inside quotations.
    prefix = request.prompt.removesuffix(kwargs['projection'])
    old = 'Automatic skill selection and script execution are unavailable; '
    if prefix.count(old) != 1 or not request.prompt.endswith(kwargs['projection']):
        raise ValueError('dojo_policy_changed')
    return replace(request, prompt=prefix.replace(old, POLICY) + kwargs['projection'])


def proposal_name(goal, skill_id):
    explicit = named.exact_skill_name(goal, skill_id)
    if explicit or not isinstance(skill_id, str):
        return explicit
    name = skill_id.removeprefix('skill:')
    return name if name in BUNDLED else ''


def intent(atomic, **kwargs):
    evidence = kwargs['evidence']
    if (kwargs['purpose'] == 'named_skill'
            and not named.exact_skill_name(evidence['owner_request'], evidence['skill_id'])):
        kwargs['instructions'] = CHECK
    return REVIEW(atomic, **kwargs)


def optional_read(arguments, *, context):
    selected = arguments.get('skill_id') if isinstance(arguments, dict) else None
    task = context.task
    if named.exact_skill_name(task.goal, selected):
        return DIRECT(arguments, context=context)
    actor, store, resources = task.user, context.skill_store, context.artifact_resources
    check = context.cancellation_checker
    name = proposal_name(task.goal, selected)
    if (not name or arguments != {'skill_id': 'skill:' + name} or not actor or task.status == 'cancelled'
            or not callable(check) or check() is not False or store is None
            or not callable(getattr(resources, 'access_records', None))):
        raise PermissionError('unavailable')
    unavailable = {'schema_version': 1, 'status': 'unavailable'}
    if (named.possible_skill_lookup(task.goal, store, {}) or not authorized(store, selected, actor)
            or store._bundled_skills_dir().resolve() != ROOT):
        return unavailable
    try:
        skill = store.resolve_named(selected)
        if (not skill or skill.skill_id != selected or Path(skill.directory) != ROOT / name
                or private_legacy_package(skill, actor, resources) or not skill.instructions.strip()
                or len(skill.instructions) > MAX_SKILL_INSTRUCTIONS_LENGTH):
            return unavailable
        revision = package_revision(skill)
        current = store.resolve_named(selected)
        if (current != skill or package_revision(current) != revision
                or not authorized(store, selected, actor) or private_legacy_package(current, actor, resources)
                or check() is not False):
            raise PermissionError('changed')
    except ValueError:
        return unavailable
    return {'schema_version': 1, 'status': 'activated', 'skill_id': selected, 'name': name,
            'revision': revision, 'instructions': skill.instructions,
            'selection_reason': 'optional_builtin', 'execution_available': False}


@contextmanager
def experiment():
    # Keep dispatch, policy reservations, observation validation, delivery
    # checks and recovery intact. Generic tool calls still cannot load skills.
    with patch.object(chooser, 'make_request', planning_request), \
         patch.object(owner, 'exact_skill_name', proposal_name), \
         patch.object(owner, 'review_owner_proposal', intent), \
         patch.object(named, 'read_reviewed_skill', optional_read), \
         patch.object(recovery, 'read_reviewed_skill', optional_read):
        yield
