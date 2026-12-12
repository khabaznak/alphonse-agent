"""Load one explicitly requested standard skill's instructions, without effects.

The reasoning model judges the owner's intent. The owner loop checks the
literal name and current claim before reading instructions. This path grants
no script execution, resource access or automatic selection.
"""
from __future__ import annotations

import json
import re
from typing import Any

from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind
from alphonse.agent_v2.core.tools.registry import ToolDefinition
from alphonse.agent_v2.core.tools.registry.native.skill_catalog import execute_skill_catalog
from alphonse.agent_v2.skills import _validate_skill_name
from alphonse.agent_v2.skill_resources import authorized, package_revision, private_legacy_package

OWNER_NAMED_SKILL_TOOL_ID = 'native.owner_named_skill'
_SCHEMA = {'type': 'object', 'properties': {'skill_id': {'type': 'string', 'description': 'Exact package ID: skill: followed by the requested skill name, for example skill:meal-planning.'}},
           'required': ['skill_id'], 'additionalProperties': False}
NAMED_SKILL_INTENT = (
    'Does the owner explicitly ask Alphonse to use a skill by exact name now? If skill_id is supplied, '
    'require a request for that specific name. Judge the meaning '
    'in the original language, including polite requests. Apply the latest owner corrections. '
    'Reject an incidental mention, quote, question about capabilities, negation, ambiguity, '
    'withdrawal or conditional request. Relevance alone is insufficient. Judge only the '
    'request to load guidance. This grants no execution or resource permissions.'
)


MULTIPLE_SKILL_REPLY = (
    'Does the proposed reply respect the owner’s request and corrections for each named skill? '
    'Only a skill with its own activated entry in skill_lookups can be described as used. '
    'Reject any claim of using a missing or unavailable skill, including collective claims. '
    'Reject disregarded withdrawals, conditions or refusals. Allow an honest partial answer '
    'that explains which requested guidance was unavailable.'
)


WITHHELD_SKILL_REPLY = (
    ' Reject any claim of using a skill without activation. Honor withdrawal, negation or '
    'conditions and do not carry out the withdrawn request. Independent requests remain valid.'
)


def exact_skill_name(goal: str, skill_id: str) -> str:
    """Check literal identifier boundaries only. Intent needs an independent review."""
    if not isinstance(goal, str) or not isinstance(skill_id, str):
        return ''
    name = skill_id.removeprefix('skill:')
    try:
        if _validate_skill_name(name) != name:
            return ''
    except ValueError:
        return ''
    return name if re.search(r'(?<![\w-])' + re.escape(name) + r'(?![\w-])', goal.lower()) else ''


def possible_skill_lookup(goal: str, store: Any, checked: dict[str, str]) -> bool:
    """Find possible skipped lookups without opening or projecting any packages."""
    if not isinstance(goal, str) or not hasattr(store, 'skills_dir'):
        return False
    if any(match.group().lower() not in checked for match in re.finditer(r'skill:[\w-]+', goal)):
        return True
    try:
        return any(exact_skill_name(goal, path.name) for root in (store.skills_dir, store._bundled_skills_dir())
                   if root.is_dir() for path in root.iterdir() if 'skill:' + path.name not in checked)
    except OSError:
        # Absence cannot be inferred from an unreadable package directory.
        return True


def execute_owner_named_skill(arguments: dict[str, Any], *, context: Any) -> dict[str, Any]:
    """Generic tool callers have neither the owner review nor its bound action."""
    raise PermissionError('owner_named_skill_review_required')


def read_reviewed_skill(arguments: dict[str, Any], *, context: Any) -> dict[str, Any]:
    """Used only by the reviewed owner dispatch and its bound observation rechecks."""
    if not isinstance(arguments, dict) or set(arguments) != {'skill_id'} or not isinstance(arguments['skill_id'], str):
        raise ValueError('owner_named_skill_arguments_invalid')
    task = getattr(context, 'task', None)
    actor = str(getattr(task, 'user', '') or '')
    store, resources = getattr(context, 'skill_store', None), getattr(context, 'artifact_resources', None)
    cancelled = getattr(context, 'cancellation_checker', None)
    if not actor or store is None or resources is None or not callable(cancelled) or cancelled() is not False:
        raise PermissionError('owner_named_skill_unavailable')
    name = exact_skill_name(getattr(task, 'goal', ''), arguments['skill_id'])
    if not name or arguments['skill_id'] != 'skill:' + name:
        raise PermissionError('owner_named_skill_not_explicitly_requested')
    def unavailable():
        if cancelled() is not False:
            raise PermissionError('owner_named_skill_unavailable')
        return {'schema_version': 1, 'status': 'unavailable'}
    try:
        catalog = execute_skill_catalog({}, context=context)
    except ValueError as exc:
        if str(exc) not in {'skill_catalog_incomplete', 'skill_catalog_too_large'}:
            raise
        return unavailable()
    selected = arguments['skill_id']
    matches = [row['skill_id'] for row in catalog['skills'] if row['name'].casefold() == name.casefold()]
    if matches != [selected] or not authorized(store, selected, actor):
        return unavailable()
    skill = store.get(selected)
    if skill is None or skill.skill_id != selected or private_legacy_package(skill, actor, resources):
        return unavailable()
    try:
        revision = package_revision(skill)
    except (OSError, ValueError):
        return unavailable()
    if not isinstance(skill.instructions, str) or not skill.instructions.strip():
        return unavailable()
    # Never silently clip package instructions. Full instructions must fit the
    # same operational package limit as the standard skill loader.
    from alphonse.agent_v2.skills import MAX_SKILL_INSTRUCTIONS_LENGTH
    if len(skill.instructions) > MAX_SKILL_INSTRUCTIONS_LENGTH:
        return unavailable()
    current = store.get(selected)
    if (current is None or current.skill_id != selected or current.instructions != skill.instructions
            or not authorized(store, selected, actor) or private_legacy_package(current, actor, resources)
            or package_revision(current) != revision or cancelled() is not False):
        raise PermissionError('owner_named_skill_changed')
    return {'schema_version': 1, 'status': 'activated', 'skill_id': selected,
            'name': skill.name, 'revision': revision, 'instructions': skill.instructions,
            'selection_reason': 'explicit_user_request', 'execution_available': False}


def validate_owner_named_skill(actor: str, arguments: dict[str, Any], payload: dict[str, Any], *, context: Any) -> bool:
    try:
        if not actor or actor != getattr(getattr(context, 'task', None), 'user', None) or not isinstance(payload, dict):
            return False
        current = read_reviewed_skill(arguments, context=context)
        return json.dumps(current, sort_keys=True, allow_nan=False) == json.dumps(payload, sort_keys=True, allow_nan=False)
    except Exception:
        return False


def build_owner_named_skill_tool_definition() -> ToolDefinition:
    descriptor = ToolDescriptor(OWNER_NAMED_SKILL_TOOL_ID, 'owner_named_skill', ToolKind.NATIVE,
        'Read the complete instructions of a single installed, authorized skill explicitly requested by exact name '
        'in the owner’s message. This provides guidance only; resource access, scripts, effects and automatic '
        'relevance selection are unavailable.', _SCHEMA, ('skill_guidance',), ('native', 'skills'), read_only=True)
    return ToolDefinition(descriptor, execute_owner_named_skill, _SCHEMA, accepts_context=True)
