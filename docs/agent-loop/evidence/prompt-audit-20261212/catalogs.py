"""Run scripted tests and measure chooser inputs. No prompt or argument values are saved."""
from collections import Counter
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest
from jsonschema import Draft202012Validator

from alphonse.agent_v2.core.inference.openai_codex import _json_envelope
from alphonse.agent_v2.core.intelligence.simple_loop import router_candidate_chooser as chooser

original = chooser.make_request
sizes = []
schemas = {}
catalogs = Counter()
empty = Counter()


def measure(**kwargs):
    request = original(**kwargs)
    if kwargs['study_only']:
        return request
    catalog = kwargs['catalog']
    names = tuple(sorted(t['tool_id'] for t in catalog))
    catalogs[names] += 1
    if not names:
        empty['all'] += 1
        if 'Use owner_revise_progress_checks' in request.prompt:
            empty['mentions_study_action'] += 1
    for item in catalog:
        schema = item['argument_schema']
        key = json.dumps(schema, sort_keys=True)
        schemas.setdefault(item['tool_id'], {})[key] = schema
    sizes.append((len(names), len(json.dumps(catalog, ensure_ascii=False).encode()),
                  len(_json_envelope(request).encode())))
    return request


if __name__ == '__main__':
    with patch.object(chooser, 'make_request', measure):
        status = pytest.main(sys.argv[1:])
    for variants in schemas.values():
        for schema in variants.values():
            Draft202012Validator.check_schema(schema)
    report = dict(planner_requests=len(sizes), distinct_id_sets=len(catalogs), empty_catalog=dict(empty),
                  schema_variants={k: len(v) for k, v in sorted(schemas.items())},
                  maxima=dict(zip(['tool_count', 'catalog_bytes', 'preflight_bytes'], map(max, zip(*sizes)))))
    Path(__file__).with_name('catalogs.json').write_text(json.dumps(report, indent=2) + '\n')
    sys.exit(status)
