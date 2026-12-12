"""Compact entity evidence from Home Assistant's MCP live-context response."""
from __future__ import annotations

import json
import unicodedata

import yaml

_EVIDENCE_BYTES = 20_000
ASSIST_SNAPSHOT_URI = 'homeassistant://assist/context-snapshot'
ASSIST_SNAPSHOT_MIME = 'text/plain'
_FIELDS = ('names', 'entity_id', 'domain', 'areas', 'state', 'unit_of_measurement', 'device_class')
_SENSOR_DOMAINS = ('sensor', 'binary_sensor')
_POWER_INTENTS = {'HassTurnOn': 'on', 'HassTurnOff': 'off'}
INTENT_ERROR_CODES = frozenset({'no_valid_targets', 'failed_to_handle', 'no_intent_match', 'unknown'})


class _SnapshotLoader(yaml.BaseLoader):
    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            raise yaml.YAMLError('aliases are unsupported in an entity snapshot')
        return super().compose_node(parent, index)


def is_live_context(tool_name):
    return tool_name.rsplit('__', 1)[-1] == 'GetLiveContext'


def expected_power_state(tool_name):
    return _POWER_INTENTS.get(tool_name.rsplit('__', 1)[-1])


def _response_document(result):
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
    return document if isinstance(document, dict) else None


def control_error(result):
    """Extract only documented Home Assistant error codes, never remote error text."""
    document = _response_document(result) or {}
    error = document.get('error')
    if isinstance(error, dict):
        code = error.get('code')
    else:
        code = document.get('code', document.get('error_code'))
    provider_code = code if isinstance(code, str) and code in INTENT_ERROR_CODES else None
    rejected = document.get('success') is False or (
        provider_code is not None and (isinstance(error, dict) or document.get('response_type') == 'error')
    )
    return rejected, provider_code


def _decode(result):
    document = _response_document(result)
    if document is None:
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


def valid_entity_evidence(observation, *, sensors_only=False):
    if (not isinstance(observation, dict) or observation.keys() != {'status', 'coverage', 'entities'}
            or observation['status'] != 'entity_lookup' or observation['coverage'] not in ('complete', 'partial', 'unavailable')
            or not isinstance(observation['entities'], list)):
        return False
    entities = observation['entities']
    return ((observation['coverage'] != 'unavailable' or not entities)
            and all(isinstance(row, dict) and (row.get('names') or row.get('entity_id'))
                    and (not sensors_only or row.get('domain') in _SENSOR_DOMAINS)
                    and all(key in _FIELDS and isinstance(value, str) and 0 < len(value) <= 400
                            for key, value in row.items()) for row in entities)
            and _byte_size(entities) <= _EVIDENCE_BYTES)


def entity_evidence(result, *, query='', sensors_only=False):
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
        if sensors_only and item.get('domain') not in _SENSOR_DOMAINS:
            continue
        row = {key: value for key in _FIELDS if (value := _field(item.get(key)))}
        attributes = item.get('attributes')
        if item.get('domain') in _SENSOR_DOMAINS and isinstance(attributes, dict):
            for key in ('unit_of_measurement', 'device_class'):
                if value := _field(attributes.get(key)):
                    row[key] = value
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


def _normalized_name(value):
    return ' '.join(value.casefold().split())


def _exact_name(value, name):
    if isinstance(value, str):
        if _normalized_name(value) == name:
            return True
        value = value.split(', ')
    return isinstance(value, list) and any(
        isinstance(alias, str) and _normalized_name(alias) == name for alias in value
    )


def power_target(arguments):
    """Only identify a single named target with scope visible in the snapshot."""
    name = arguments.get('name')
    area = arguments.get('area', '')
    domains = arguments.get('domain', [])
    if isinstance(domains, str):
        domains = [domains]
    if (set(arguments) - {'name', 'area', 'domain'}
            or not isinstance(name, str) or not name.strip()
            or not isinstance(area, str) or not isinstance(domains, list)
            or any(not isinstance(domain, str) or not domain.strip() for domain in domains)):
        return None
    return _normalized_name(name), _normalized_name(area), {_normalized_name(domain) for domain in domains}


def exact_power_lookup(observation, name):
    """A partial or ambiguous snapshot cannot establish a target for control."""
    if not valid_entity_evidence(observation) or observation['coverage'] != 'complete':
        return None
    name = _normalized_name(name)
    matches = []
    for row in observation['entities']:
        aliases = [row.get('entity_id', ''), row.get('names', '')] + row.get('names', '').split(', ')
        match = next((alias for alias in aliases if _normalized_name(alias) == name), None)
        if match is not None:
            matches.append((match, row))
    if len(matches) == 1:
        match, row = matches[0]
        if row.get('domain') and row.get('state') in ('on', 'off'):
            return match
    return None


def observe_power_state(result, target, *, query=''):
    """Match against the full snapshot. Persist only the named target's power state."""
    rows = _decode(result)
    if not isinstance(rows, list):
        return {'status': 'snapshot_unavailable'}
    name, area, domains = target
    matches = []
    for row in rows:
        if not isinstance(row, dict) or not (row.get('names') or row.get('entity_id')):
            return {'status': 'snapshot_unavailable'}
        if not (_exact_name(row.get('names'), name) or _exact_name(row.get('entity_id'), name)):
            continue
        domain = row.get('domain')
        if domains:
            if not isinstance(domain, str) or not domain.strip():
                return {'status': 'snapshot_unavailable'}
            if _normalized_name(domain) not in domains:
                continue
        if area and not _exact_name(row.get('areas'), area):
            continue
        matches.append(row)
    if not matches:
        return {'status': 'not_found'}
    if len(matches) != 1:
        return {'status': 'ambiguous'}
    matched = matches[0]
    if query and not any(_exact_name(matched.get(field), _normalized_name(query)) for field in ('names', 'entity_id')):
        return {'status': 'not_found'}
    state = matched.get('state')
    if state not in ('on', 'off'):
        return {'status': 'state_unavailable'}
    return {'status': 'observed', 'state': state}
