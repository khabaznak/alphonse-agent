"""Study's claim-local assessment and evidence-bound Planner handoff."""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import re

from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind
from .prerequisite import RECOVERY_REFUSALS, STUDY_READ_REFUSALS

REVISE_CHECKS_TOOL_ID = 'native.owner_revise_progress_checks'
ASSESSMENTS = ('advancing', 'waiting', 'stagnant', 'unknown')
BASES = ('evidence', 'condition', 'criterion', 'unchanged', 'unknown')
TARGET_DISPOSITIONS = ('unattempted', 'pending', 'blocked', 'verified', 'unknown')

STUDY_INSTRUCTIONS = (
    '\nStudy the observations against each requested outcome and its acceptance evidence. '
    'After a failure, preserve verified progress and assess what the failure establishes. '
    'Weigh how much the remaining gap matters to the owner’s goal, what could make a retry '
    'succeed, and which other authorized approaches could resolve it. '
    'Use owner_revise_progress_checks to record an assessment when evidence or a condition changed, '
    'an ambiguous criterion can be made testable, or a repeated outcome leaves the work at the same point. '
    'Reuse each criterion ID when updating the same criterion. Cite exact observation source IDs for '
    'your conclusions. Keep criteria open when the observations do not establish them, and name the '
    'evidence or changed condition that would resolve each gap. A new reference, a restated criterion, '
    'and an operation still pending do not establish progress. Explain a refinement by the material '
    'difference in the evidence it now requires. A pending outcome requires an observed pending operation. '
    'Keep coverage open when the projection is incomplete. Use only a supplied target_id for an '
    'associated criterion and use null otherwise. Planner chooses what to do next.'
)

PLANNER_INSTRUCTIONS = (
    '\nPlanner owns scope and the next action. Use an authoritative authorized source when the goal '
    'depends on the scope of a whole set. Use working checks and recorded observations to choose '
    'independent work, a different route, a recheck after a meaningful change, or an authorized deferral. '
    'Reconcile uncertain effects before repeating an action. If the remaining work cannot proceed, '
    'report verified findings and open gaps, and ask only for input that can unblock a current outcome.'
)

STUDY_HANDOFF = (
    '\nBefore another lookup, identify the material gap it could resolve. Choose a distinct source, '
    'a useful unread range, or a recheck justified by an observed change. Rephrasing a '
    'query that reached the same sources does not open a new route. Keep an already pending target out '
    'of new dispatch until its condition changes. If no available lookup could resolve a material gap, give '
    'the verified findings and what remains open on this turn, or use an available owner-authorized wait. '
    'An honest partial report completes this step. You do not need to try every tool or fill the allowance.'
)

STUDY_ONLY_INSTRUCTIONS = (
    f'\nThis decision is Study. Return kind="tool", tool_id="{REVISE_CHECKS_TOOL_ID}", '
    'arguments containing the assessment, and text=null. For a pending operation, use status '
    'waiting and basis condition, cite the exact '
    'pending observation ID and name what result would resolve the gap. For unchanged outcomes, '
    'use stagnant and unchanged when you can establish there was no advance. For advancing, use '
    'evidence, condition or criterion and explain the observed basis. Use the exact field names '
    'from the tool schema. Leave the next action and communication to Planner.'
)

_TEXT = {'type': 'string'}
_REFS = {'type': 'array', 'items': _TEXT}
_CRITERION = {
    'id': _TEXT, 'description': _TEXT, 'status': {'type': 'string', 'enum': ['open', 'satisfied']},
    'evidence_refs': _REFS, 'resolves_when': {'type': 'string'},
    'target_id': {'type': ['string', 'null']},
}
_ASSESSMENT = {
    'status': {'type': 'string', 'enum': list(ASSESSMENTS)},
    'basis': {'type': 'string', 'enum': list(BASES)}, 'reason': _TEXT,
    'evidence_refs': _REFS,
    'criteria': {'type': 'array', 'items': {'type': 'object', 'properties': _CRITERION,
                                         'required': list(_CRITERION), 'additionalProperties': False}},
}
REVISE_CHECKS_DESCRIPTOR = ToolDescriptor(
    REVISE_CHECKS_TOOL_ID, 'owner_revise_progress_checks', ToolKind.NATIVE,
    description='Record Study’s assessment, supporting observations, and criteria. This internal decision '
                'does not execute a tool, send a message, or change the owner’s request or permissions.',
    argument_schema={'type': 'object', 'additionalProperties': False, 'required': ['assessment'],
                     'properties': {'assessment': {'type': 'object', 'properties': _ASSESSMENT,
                                                   'required': list(_ASSESSMENT), 'additionalProperties': False}}},
    read_only=True,
)


def study_action_schema(evidence_refs=(), target_ids=()):
    arguments = deepcopy(REVISE_CHECKS_DESCRIPTOR.argument_schema)
    assessment = arguments['properties']['assessment']['properties']
    criterion = assessment['criteria']['items']['properties']
    if evidence_refs:
        # Constrained transports preserve the complete opaque IDs. Local
        # citation validation still checks scope before writing an assessment.
        for fields in (assessment, criterion):
            fields['evidence_refs'] = {'type': 'array', 'items': {'type': 'string', 'enum': list(evidence_refs)}}
    criterion['target_id']['enum'] = [*target_ids, None]
    properties = {'kind': {'type': 'string', 'enum': ['tool']},
                  'tool_id': {'type': 'string', 'enum': [REVISE_CHECKS_TOOL_ID]},
                  'arguments': arguments, 'text': {'type': 'null'}}
    return {'type': 'object', 'properties': properties, 'required': list(properties),
            'additionalProperties': False}


@dataclass(frozen=True)
class StudyTarget:
    id: str
    label: str
    disposition: str

    def __post_init__(self):
        if (not valid_working_checks([self.id]) or not valid_working_checks([self.label])
                or self.disposition not in TARGET_DISPOSITIONS):
            raise ValueError('candidate_study_target_invalid')


def valid_working_checks(checks) -> bool:
    return (isinstance(checks, list)
            and all(isinstance(check, str) and check and check == check.strip() for check in checks)
            and len(checks) == len(set(checks)))


def valid_assessment(value: object) -> bool:
    if (not isinstance(value, dict) or set(value) != set(_ASSESSMENT)
            or value['status'] not in ASSESSMENTS or value['basis'] not in BASES
            or not valid_working_checks([value['reason']]) or not valid_working_checks(value['evidence_refs'])
            or not isinstance(value['criteria'], list)):
        return False
    ids = []
    for criterion in value['criteria']:
        if (not isinstance(criterion, dict) or set(criterion) - {'target_id'} != set(_CRITERION) - {'target_id'}
                or (criterion.get('target_id') is not None and not valid_working_checks([criterion['target_id']]))
                or not valid_working_checks([criterion['id']])
                or not valid_working_checks([criterion['description']])
                or not valid_working_checks(criterion['evidence_refs'])
                or criterion['status'] not in ('open', 'satisfied')
                or not isinstance(criterion['resolves_when'], str)
                or criterion['resolves_when'] != criterion['resolves_when'].strip()
                or (criterion['status'] == 'open' and not criterion['resolves_when'])
                or (criterion['status'] == 'satisfied' and not criterion['evidence_refs'])):
            return False
        ids.append(criterion['id'])
    return len(ids) == len(set(ids))


def proposed_study_update(decision: dict) -> tuple[list[str] | None, dict | None]:
    args = decision.get('arguments')
    if (decision.get('kind') != 'tool' or decision.get('tool_id') != REVISE_CHECKS_TOOL_ID
            or not isinstance(args, dict)):
        raise ValueError('candidate_study_invalid')
    if set(args) == {'checks'} and valid_working_checks(args['checks']):
        return list(args['checks']), None
    if set(args) == {'assessment'} and valid_assessment(args['assessment']):
        return None, deepcopy(args['assessment'])
    raise ValueError('candidate_study_invalid')


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()


def _grounded_refs(assessment):
    return set(assessment['evidence_refs']).union(*(criterion['evidence_refs'] for criterion in assessment['criteria']))


def _valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def valid_study_checkpoint(study, evidence_refs) -> bool:
    if study == {}:
        return True
    if (not isinstance(study, dict)
            or set(study) - {'scope_key'} != {
                'input_key', 'condition_key', 'assessment', 'source_digests', 'invalid_output'}
            or ('scope_key' in study and not _valid_digest(study['scope_key']))
            or not _valid_digest(study['input_key']) or not _valid_digest(study['condition_key'])
            or type(study['invalid_output']) is not bool):
        return False
    assessment, grounds = study['assessment'], study['source_digests']
    if assessment is not None and not valid_assessment(assessment):
        return False
    expected = _grounded_refs(assessment) if assessment is not None else set()
    return (isinstance(grounds, dict) and set(grounds) == expected and expected <= set(evidence_refs)
            and all(_valid_digest(digest) for digest in grounds.values()))


def study_criteria(state, visible_evidence_refs) -> tuple[dict, ...]:
    """Return Study's interpretation only while its evidence remains visible.

    Callers supply refs revalidated for the current recipient. A ref converted
    into a withheld outcome does not establish visibility of its old content.
    These criteria do not establish publication authority or external effects.
    """
    saved = state.study_assessment
    if not saved.get('assessment') or not set(saved['source_digests']) <= set(visible_evidence_refs):
        return ()
    return tuple(deepcopy(saved['assessment']['criteria']))


@dataclass(frozen=True)
class StudyInputs:
    key: str
    source_digests: dict[str, str]
    fresh_refs: frozenset[str]
    pending_refs: frozenset[str]
    repeated_result: bool
    condition_key: str
    scope_key: str
    targets: tuple[StudyTarget, ...]
    recovery_scope: str = ''

    @classmethod
    def from_projection(cls, state, projection, *, resumed_work, pending_observation, observation_identity,
                        project_targets=None):
        # The range starts with the projection's source-ID heading. Remove it
        # before hashing so rerecording the same result cannot create a fact.
        digests = {}
        goal = None
        evidence_refs = set(state.evidence_sources)
        for record in projection.manifest['records']:
            if record['status'] != 'included':
                continue
            ref, bounds = record['source_id'], record['input_range']
            content = projection.text[bounds['start_char']:bounds['end_char']].partition('\n')[2]
            if ref == state.goal_source:
                goal = _digest(content)
            elif ref in evidence_refs and not record['truncated']:
                digests[ref] = _digest(content)
        # A host can identify the same verified facts reached by different
        # requests. Preserve the exact projection digests for citation checks.
        facts = {ref: observation_identity(ref) or digest for ref, digest in digests.items()}
        novel, seen = set(), set()
        for ref, fact in facts.items():
            if fact not in seen:
                novel.add(ref)
                seen.add(fact)
        latest = state.evidence_sources[-1] if state.evidence_sources else None
        pending = frozenset(ref for ref in digests if pending_observation(ref))
        refusals = sorted({(item['tool'], item['reason']) for item in state.action_rejections.values()
                           if item['reason'] not in STUDY_READ_REFUSALS | RECOVERY_REFUSALS})
        targets = project_targets(tuple(digests)) if project_targets is not None else ()
        if (not isinstance(targets, tuple) or not all(isinstance(target, StudyTarget) for target in targets)
                or len({target.id for target in targets}) != len(targets)):
            raise ValueError('candidate_study_targets_invalid')
        repeated = latest in digests and latest not in novel
        target_conditions = sorted((target.id, target.disposition) for target in targets)
        scope_key = _digest([goal, resumed_work, target_conditions])
        condition_key = _digest([goal, refusals, resumed_work] + ([target_conditions] if targets else []))
        key = _digest([condition_key, sorted(seen),
                       sorted({facts[ref] for ref in pending}), repeated, projection.manifest['coverage']])
        # Formatting retries and refused wording cannot make new evidence.
        # A new citation for the same fact leaves the recovery scope intact.
        recovery_scope = _digest([scope_key, sorted(seen), sorted({facts[ref] for ref in pending})])
        return cls(key, digests, frozenset(novel), pending, repeated, condition_key, scope_key, targets, recovery_scope)

    def prior_assessment(self, state):
        saved = state.study_assessment
        if not saved.get('assessment'):
            return None
        if any(self.source_digests.get(ref) != digest for ref, digest in saved['source_digests'].items()):
            return None
        return saved['assessment']

    def same_scope(self, state):
        saved = state.study_assessment
        if 'scope_key' in saved:
            return self.scope_key == saved['scope_key']
        return self.condition_key == saved.get('condition_key')

    def record(self, assessment, state):
        grounds = _grounded_refs(assessment) if assessment is not None else set()
        if not grounds <= self.source_digests.keys():
            raise ValueError('candidate_study_evidence_unavailable')
        if assessment is not None:
            target_ids = {target.id for target in self.targets}
            if any(item.get('target_id') is not None and item['target_id'] not in target_ids
                   for item in assessment['criteria']):
                raise ValueError('candidate_study_target_unavailable')
            status, basis = assessment['status'], assessment['basis']
            cited = set(assessment['evidence_refs'])
            if status == 'waiting' and (basis != 'condition' or not cited & self.pending_refs):
                raise ValueError('candidate_study_pending_unobserved')
            if status == 'advancing':
                prior = self.prior_assessment(state)
                previous_digests = set(state.study_assessment.get('source_digests', {}).values())
                old_criteria = {item['id']: item for item in prior['criteria']} if prior else {}
                refined = any(item['id'] in old_criteria
                              and item['resolves_when'] != old_criteria[item['id']]['resolves_when']
                              for item in assessment['criteria'])
                changed = any(self.source_digests[ref] not in previous_digests for ref in cited & self.fresh_refs)
                previous_condition = state.study_assessment.get('condition_key')
                condition_changed = previous_condition is not None and self.condition_key != previous_condition
                changed_evidence = changed and not self.repeated_result
                if (basis == 'evidence' and not changed_evidence
                        or basis == 'condition' and not condition_changed
                        or basis == 'criterion' and not (refined and (changed_evidence or condition_changed))
                        or basis in ('unchanged', 'unknown')):
                    raise ValueError('candidate_study_progress_unbound')
        return {'input_key': self.key, 'condition_key': self.condition_key, 'scope_key': self.scope_key,
                'assessment': assessment, 'invalid_output': False,
                'source_digests': {ref: self.source_digests[ref] for ref in sorted(grounds)}}

    def record_invalid(self, state):
        # A malformed interpretation is an inference failure. Preserve the last
        # grounded assessment and offer Planner the original settled evidence.
        saved = state.study_assessment
        record = {'input_key': self.key, 'condition_key': self.condition_key, 'invalid_output': True,
                  'assessment': saved.get('assessment'), 'source_digests': saved.get('source_digests', {})}
        if saved.get('assessment') is not None:
            if 'scope_key' in saved:
                record['scope_key'] = saved['scope_key']
        else:
            record['scope_key'] = self.scope_key
        return record
