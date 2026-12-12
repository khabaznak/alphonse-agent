"""One-decision calendar comparison. Explicit opt-in, synthetic requests, no dispatch."""
import argparse
from datetime import datetime, timezone
import json
from time import monotonic

from jsonschema import Draft202012Validator

from alphonse.agent_v2.core.intelligence.simple_loop.candidate_decision_policy import (
    action_schema, make_request, normalize_action,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_calendar import (
    build_owner_calendar_tool_definition, calendar_window,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_clock import build_owner_clock_tool_definition
from alphonse.agent_v2.inference_settings import get_inference_provider

MODELS = ('gpt-6.3-astra', 'gpt-6.2-sol')
CASES = (
    ('33d', 'Show my agenda from January 1 through February 2, 2027 inclusive, in UTC.', 33),
    ('59d', 'Muéstrame mi agenda de enero y febrero completos de 2027, en UTC.', 59),
    ('32d', 'Show my agenda from January 1 through February 1, 2027 inclusive, in UTC.', 32),
)
HINT = (' Absolute windows must use whole seconds and span at most 32 days. '
        'For longer periods start with the first 32 days and keep the remainder unverified.')


def run(model, goal, days, hint):
    agenda = build_owner_calendar_tool_definition().descriptor_with_schema()
    clock = build_owner_clock_tool_definition().descriptor_with_schema()
    catalog = [dict(tool_id=d.tool_id, description=d.description + (hint if d is agenda else ''),
                    argument_schema=d.argument_schema) for d in (agenda, clock)]
    request = make_request(projection='[goal] Goal:\n' + goal, catalog=catalog, cancellation_checker=None,
                           output_schema=action_schema(include_activity_intent=True, include_reply_language=True))
    router = get_inference_provider('openai_codex').build_router(model)
    start = monotonic()
    result = router.generate_json(request)
    record = dict(seconds=round(monotonic() - start, 2), usage=result.usage, decision=result.json_value)
    value = dict(result.json_value)
    value.pop('reply_language', None)
    choice = normalize_action(value, frozenset(d.tool_id for d in (agenda, clock)))
    if choice.get('tool_id') != agenda.tool_id:
        return dict(record, outcome='other_decision')
    args = choice['arguments']
    if not Draft202012Validator(agenda.argument_schema).is_valid(args):
        return dict(record, outcome='schema_rejected')
    try:
        lower, upper = calendar_window(args)
    except ValueError as exc:
        return dict(record, outcome=str(exc))
    expected = datetime(2027, 1, 1, tzinfo=timezone.utc)
    exact = lower == expected and (upper - lower).total_seconds() == min(days, 32) * 86400
    return dict(record, outcome='expected_window' if exact else 'other_valid_window')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true', required=True)
    parser.parse_args()
    for i, (case, goal, days) in enumerate(CASES):
        for j, model in enumerate(MODELS):
            for hint in (('', HINT) if (i + j) % 2 == 0 else (HINT, '')):
                row = dict(model=model, case=case, goal=goal, hint=hint)
                try:
                    row.update(run(model, goal, days, hint))
                except Exception as exc:
                    row.update(outcome='error', error=type(exc).__name__)
                print(json.dumps(row, ensure_ascii=False), flush=True)
