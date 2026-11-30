"""Compact entity evidence from Home Assistant's MCP live-context response."""
from __future__ import annotations

import json
import unicodedata

import yaml

_EVIDENCE_BYTES = 20_000
_FIELDS = ('names', 'entity_id', 'domain', 'areas', 'state')


class _SnapshotLoader(yaml.BaseLoader):
    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            raise yaml.YAMLError('aliases are unsupported in an entity snapshot')
        return super().compose_node(parent, index)


def is_live_context(tool_name):
    return tool_name.rsplit('__', 1)[-1] == 'GetLiveContext'


def _decode(result):
    if isinstance(result.get('structuredContent'), dict):
        document = result['structuredContent']
    else:
        text = result.get('content', [])
        if len(text) != 1:
            return None
        try:
            document = json.loads(text[0])
        except (ValueError, RecursionError):
            return None
    if not isinstance(document, dict):
        return None
    if document.get('success') is False:
        return {'status': 'entity_lookup', 'coverage': 'unavailable', 'entities': []}
    data = document.get('result', document.get('entities'))
    if isinstance(data, str):
        heading, _, body = data.partition('\n')
        if not heading.startswith('Live Context:'):
            return None
        try:
            data = yaml.load(body, Loader=_SnapshotLoader)
        except (yaml.YAMLError, RecursionError):
            return None
    return data if isinstance(data, list) else None


def _field(value):
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        value = ', '.join(value[:20])
    if isinstance(value, str):
        return ' '.join(value.split())[:400]
    if type(value) in (int, float, bool):
        return str(value)
    return ''


def _search_key(text):
    fold = unicodedata.normalize('NFKD', text.casefold())
    return ''.join(char for char in fold if char.isalnum())


def _byte_size(value):
    return len(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode())


def valid_entity_evidence(observation):
    if (not isinstance(observation, dict) or observation.keys() != {'status', 'coverage', 'entities'}
            or observation['status'] != 'entity_lookup' or observation['coverage'] not in ('complete', 'partial', 'unavailable')
            or not isinstance(observation['entities'], list)):
        return False
    entities = observation['entities']
    return ((observation['coverage'] != 'unavailable' or not entities)
            and all(isinstance(row, dict) and (row.get('names') or row.get('entity_id'))
                    and all(key in _FIELDS and isinstance(value, str) and 0 < len(value) <= 400
                            for key, value in row.items()) for row in entities)
            and _byte_size(entities) <= _EVIDENCE_BYTES)


def entity_evidence(result, *, query=''):
    """Search the whole snapshot before applying a bound to model-visible evidence."""
    source = _decode(result)
    if isinstance(source, dict) or source is None:
        return source
    entities = []
    coverage = 'complete'
    for item in source:
        if not isinstance(item, dict):
            coverage = 'partial'
            continue
        row = {key: value for key in _FIELDS if (value := _field(item.get(key)))}
        if not row.get('names') and not row.get('entity_id'):
            coverage = 'partial'
            continue
        entities.append(row)
    # If the inventory fits, retain it so the model can resolve synonyms and
    # names expressed in a different language. On larger inventories prioritize
    # a requested identifier, name, or area across the entire snapshot.
    if _byte_size(entities) > _EVIDENCE_BYTES:
        key = _search_key(query)
        if key:
            entities.sort(key=lambda row: not any(key in _search_key(row.get(field, ''))
                                                   for field in ('names', 'entity_id', 'areas')))
        selected = []
        size = 2
        for row in entities:
            size += _byte_size(row) + 1
            if size > _EVIDENCE_BYTES:
                break
            selected.append(row)
        entities, coverage = selected, 'partial'
    return {'status': 'entity_lookup', 'coverage': coverage, 'entities': entities}
