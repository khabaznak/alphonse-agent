"""Rebuild the offline source inventory from the repository root with PYTHONPATH=."""
import ast
import importlib
import inspect
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from jsonschema import Draft202012Validator

from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProvider, _json_envelope
from alphonse.agent_v2.core.intelligence.simple_loop import (
    owner_calendar, owner_deferred_work, owner_gmail, owner_monitor, owner_named_skill,
    owner_outlook, owner_schedule_create, owner_status_followup, study,
)
from alphonse.agent_v2.core.intelligence.simple_loop.candidate_decision_policy import action_schema, make_request
from alphonse.agent_v2.core.intelligence.simple_loop.prerequisite import ActionRejected
from alphonse.agent_v2.web_tools_settings import WebToolsSettings


def counterexamples():
    """Compare static schema acceptance with pure production validators. No effects."""
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    goal = 'Check the pantry tomorrow at noon.'
    results = {}

    def compare(name, schema, args, validate):
        accepted = Draft202012Validator(schema).is_valid(args)
        try:
            validate(args)
            outcome = 'accepted'
        except (ValueError, ActionRejected) as exc:
            outcome = exc.code if isinstance(exc, ActionRejected) else str(exc)
        results[name] = dict(arguments=args, schema_accepts=accepted, host=outcome)

    for name, end in [('32 days', '2027-02-02T00:00:00Z'), ('33 days', '2027-02-03T00:00:00Z'),
                      ('fractional seconds', '2027-01-02T00:00:00.123Z')]:
        compare(name, owner_calendar.build_owner_calendar_tool_definition().argument_schema,
                dict(time_min='2027-01-01T00:00:00Z', time_max=end), owner_calendar.calendar_window)

    for age in (120, 121):
        compare(f'clock age {age}s', owner_schedule_create.SCHEMA,
                dict(request_quote=goal, run_at='2026-12-13T12:00:00Z'),
                lambda args: owner_schedule_create.validate_schedule_request(
                    SimpleNamespace(goal=goal), args, 'UTC', observed_at=(now - timedelta(seconds=age)).isoformat(),
                    now=now))
    compare('missing run_at', owner_schedule_create.SCHEMA, dict(request_quote=goal),
            lambda args: owner_schedule_create.validate_schedule_request(
                SimpleNamespace(goal=goal), args, 'UTC', observed_at=now.isoformat(), now=now))
    compare('monitor start', owner_monitor.build_monitor_tool_definition().argument_schema,
            dict(operation='start'),
            lambda args: owner_monitor.normalize_monitor_action(args, goal=goal, bound_id=None, now=now))
    for source, factory in [('gmail_inbox', owner_gmail.build_owner_gmail_tool_definition),
                            ('outlook_inbox', owner_outlook.build_owner_outlook_tool_definition)]:
        compare(source, factory().argument_schema, dict(independent_checks=[source]),
                lambda args: owner_status_followup.independent_checks(args, source=source))
    return results


ROOT = Path('alphonse/agent_v2')
SIMPLE = ROOT / 'core/intelligence/simple_loop'
NATIVE = ROOT / 'core/tools/registry/native'


def definitions():
    # Only construct descriptors. Never invoke registered tools.
    for folder in (NATIVE, SIMPLE):
        for file in sorted(folder.glob('*.py')):
            if file.stem == '__init__' or 'ToolDescriptor(' not in file.read_text():
                continue
            module = importlib.import_module('.'.join(file.with_suffix('').parts))
            for name, fn in inspect.getmembers(module, inspect.isfunction):
                if fn.__module__ != module.__name__ or not name.startswith('build_'):
                    continue
                args = [None for p in inspect.signature(fn).parameters.values() if p.default is p.empty]
                if file.stem == 'web':
                    args = [WebToolsSettings(enabled=True, searxng_base_url='https://example.test')]
                result = fn(*args)
                for item in result if isinstance(result, tuple) else (result,):
                    yield file, item.descriptor_with_schema(), item.enabled
    yield SIMPLE / 'study.py', study.REVISE_CHECKS_DESCRIPTOR, True
    yield SIMPLE / 'owner_deferred_work.py', owner_deferred_work.DEFER_DESCRIPTOR, True


def wire_sizes(private):
    req = make_request(projection='', catalog=[], cancellation_checker=None, output_schema=action_schema(),
                       private_mail_summary=private)
    provider = OpenAICodexProvider()
    captured = []

    def capture(prompt, request):
        captured.append(len(prompt.encode()))
        return '{}', {}

    provider._run_codex_with_usage = capture
    provider.generate_json(req)
    return dict(prompt=len(req.prompt.encode()), preflight=len(_json_envelope(req).encode()), wire=captured[0])


def inventory():
    registry = json.loads((ROOT / 'config/jev_tool_registry.json').read_text())['questions']
    tools = {}
    for file, tool, enabled in definitions():
        schema = tool.argument_schema
        Draft202012Validator.check_schema(schema)
        assert tool.tool_id not in tools and tool.description.strip()
        fields = schema.get('properties', {})
        tools[tool.tool_id] = dict(
            module=file.stem, enabled_at_construction=enabled, read_only=tool.read_only,
            description=tool.description, required=schema.get('required', []),
            fields=list(fields), no_field_description=[k for k, v in fields.items() if not v.get('description')],
            closed=schema.get('additionalProperties') is False, jev_entry=tool.tool_id in registry,
            descriptor_bytes=len(json.dumps(dict(tool_id=tool.tool_id, description=tool.description,
                                                argument_schema=schema), ensure_ascii=False).encode()))
    sites = []
    for file in sorted(ROOT.rglob('*.py')):
        if 'evaluation' in file.parts:
            continue
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.Call) and ast.unparse(node.func).split('.')[-1] == 'InferenceRequest':
                sites.append(f'{file.relative_to(ROOT)}:{node.lineno}')
    for schema in (owner_schedule_create.SCHEMA, owner_schedule_create.TELEGRAM_REMINDER_SCHEMA,
                   study.study_action_schema(), action_schema()):
        Draft202012Validator.check_schema(schema)
    return dict(counterexamples=counterexamples(), inference_request_sites=sorted(sites), tools=dict(sorted(tools.items())),
                inline_dojo_tool='native.owner_disposable_handoff',
                jev_judgments={k: 1 + len(v.get('additional_judgments', [])) for k, v in registry.items()},
                skill_files=[str(p.relative_to(ROOT)) for p in sorted((ROOT/'builtin_skills').rglob('*.md'))],
                named_skill_parser={s: owner_named_skill.explicit_requested_name(s) for s in (
                    'Use the home-care skill.', 'Usa la skill home-care.', 'Use the home-care skill, please.')},
                empty_catalog_bytes=wire_sizes(False), private_gmail_bytes=wire_sizes(True))


if __name__ == '__main__':
    print(json.dumps(inventory(), indent=2, ensure_ascii=False))
