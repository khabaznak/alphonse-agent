"""Dojo-only treatment. Keep the prior bundled-only read guard and intent review."""
from contextlib import contextmanager
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch


spec = spec_from_file_location('bundled_guard',
                               Path(__file__).resolve().parents[2] / 'skills-419-selection/optional.py')
pilot = module_from_spec(spec)
spec.loader.exec_module(pilot)
POLICY = (
    'Only on an explicit request to use a skill by name, resolve a clear display name or translation '
    'to its built-in ID. Use one call per requested skill. Never infer requests from topic alone. '
    'Preserve exact identifiers. Public IDs: ' + ', '.join('skill:' + name for name in pilot.BUNDLED) + '. '
)
CHECK = (
    'Did the owner explicitly ask to use this specific skill now by a clear display name or translation '
    'of the supplied ID? Require an unambiguous name in the original language. Respect corrections. '
    'Reject topic relevance alone, different IDs, quotes, mentions, capability questions, conditions, '
    'negation, ambiguity and withdrawal. This authorizes reading guidance only.'
)


def planning(**kwargs):
    tool = pilot.named.OWNER_NAMED_SKILL_TOOL_ID
    if kwargs.get('study_only') or not any(t['tool_id'] == tool for t in kwargs['catalog']):
        return pilot.BUILD(**kwargs)
    kwargs['catalog'] = [
        {**item, 'description': 'Read one explicitly named skill by ID. Resolve clear built-in labels. Guidance only.'}
        if item['tool_id'] == tool else item for item in kwargs['catalog']]
    request = pilot.BUILD(**kwargs)
    prefix = request.prompt.removesuffix(kwargs['projection'])
    anchor = 'Automatic skill selection and script execution are unavailable'
    if not request.prompt.endswith(kwargs['projection']) or prefix.count(anchor) != 1:
        raise ValueError('dojo_policy_changed')
    return replace(request, prompt=prefix.replace(anchor, POLICY + anchor) + kwargs['projection'])


@contextmanager
def experiment():
    # No extra model call on the direct route. Label requests still pass the
    # independent per-ID review, authorized read and delivery revalidation.
    with patch.object(pilot, 'CHECK', CHECK), patch.object(pilot, 'planning_request', planning), pilot.experiment():
        yield
