"""Run the pantry Study prompt comparison against the product on PYTHONPATH."""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time

from pytest import MonkeyPatch

from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
from test_dojo_study_progress import (
    GUIDE_URL, REVISE_CHECKS_TOOL_ID, WEB_FETCH_TOOL_ID, WEB_SEARCH_TOOL_ID, _capture, _tool,
)


ADVANCING_GOAL = ('Check the fictional pantry catalog for the batch label and collection date of its '
                  'sealed kit. I found an old flyer with a transport date. Use the guide and partner '
                  'schedule to establish when I can actually collect it.')
REFS = re.compile(r'^\[(owner-read:[a-f0-9]+)\] Observation:', re.MULTILINE)


def run(model, case):
    router = build_inference_router_from_settings(InferenceSettingsRecord(model_id=model))
    router.provider.config = replace(router.provider.config, timeout_seconds=120)
    generate = router.generate_json
    execute_codex = router.provider._execute_codex
    calls = []

    def record_wire(prompt, request, *, collect_usage):
        calls[-1]['input_bytes'] = len(prompt.encode('utf-8'))
        calls[-1]['schema_bytes'] = len(json.dumps(request.output_schema).encode('utf-8'))
        return execute_codex(prompt, request, collect_usage=collect_usage)

    def decide(request):
        index = len(calls)
        properties = (request.output_schema or {}).get('properties', {})
        forced_study = properties.get('tool_id', {}).get('enum') == [REVISE_CHECKS_TOOL_ID]
        refs = REFS.findall(request.prompt)
        phase = {'source': 'fixture_prefix' if index < 3 else 'model',
                 'forced_study': forced_study, 'visible_refs': refs}
        calls.append(phase)
        started = time.monotonic()
        try:
            if index == 0:
                decision = _tool(WEB_SEARCH_TOOL_ID, {'query': 'fictional pantry batch label'})
            elif index == 1:
                # Same open date and verified batch in every arm. The prefix
                # ends as soon as the next read triggers mandatory Study.
                decision = _tool(REVISE_CHECKS_TOOL_ID, {'assessment': {
                    'status': 'advancing', 'basis': 'evidence', 'reason': 'The catalog identifies the kit batch.',
                    'evidence_refs': refs, 'criteria': [
                        {'id': 'batch-label', 'description': 'Identify the sealed kit batch.',
                         'status': 'satisfied', 'evidence_refs': refs, 'resolves_when': '', 'target_id': None},
                        {'id': 'collection-date', 'description': 'Verify the current kit collection date.',
                         'status': 'open', 'evidence_refs': [],
                         'resolves_when': 'An authoritative collection record publishes the date for this kit.',
                         'target_id': None},
                    ],
                }})
            elif index == 2:
                decision = (_tool(WEB_FETCH_TOOL_ID, {'url': GUIDE_URL}) if case == 'advancing' else
                            _tool(WEB_SEARCH_TOOL_ID, {'query': 'which batch is the fictional sealed kit'}))
            else:
                if forced_study:
                    phase['schema'] = request.output_schema
                return generate(request)
            return InferenceResult(json_value=decision, raw_response=json.dumps(decision),
                                   usage={'input_tokens': 100, 'output_tokens': 20})
        finally:
            phase['seconds'] = round(time.monotonic() - started, 3)

    with TemporaryDirectory(prefix='dojo-study-pair-') as directory, MonkeyPatch.context() as patch:
        patch.setattr(router, 'generate_json', decide)
        patch.setattr(router.provider, '_execute_codex', record_wire)
        result = _capture(router, Path(directory), patch, timeout=420,
                          scenario='progress' if case == 'advancing' else 'waiting',
                          prompt=ADVANCING_GOAL if case == 'advancing' else None, max_tool_actions=6)
    return {**result, 'calls_to_inference': calls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('journal', type=Path)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--case', choices=('advancing', 'unchanged'), required=True)
    args = parser.parse_args()
    with args.journal.open('x', encoding='utf-8') as stream:
        record = {'revision': args.revision, 'model': args.model, 'case': args.case,
                  'started_at_utc': datetime.now(timezone.utc).isoformat()}
        try:
            record.update(run(args.model, args.case))
        except Exception as exc:
            record['infrastructure_error'] = type(exc).__name__
            raise
        finally:
            json.dump(record, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write('\n')


if __name__ == '__main__':
    main()
