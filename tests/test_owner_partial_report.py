"""Content-free recovery from a blocked Desktop task, including historical reports."""
import json
import sqlite3

import pytest

from alphonse.agent_v2.core.intelligence.simple_loop import owner_mcp
from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import _decision_digest, observation_digest
from alphonse.agent_v2.core.intelligence.simple_loop.owner_partial_report import checkpoint_partial_report
from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_candidate import CandidateState
from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import BudgetLimits, TaskBudget


@pytest.fixture
def report_source():
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE v2_mcp_servers (owner, server_id, revision, name, status, enabled_json, tools_json)""")
    conn.execute("""INSERT INTO v2_mcp_servers VALUES (
        'owner', 'private-server', 1, 'Home Assistant', 'connected', '["GetLiveContext"]', ?)""",
        (json.dumps([{'name': 'GetLiveContext', 'read_only': False, 'input_schema': {'type': 'object'}}]),))
    zero = dict(actions=0, model_calls=0, input_tokens=0, output_tokens=0)
    budget = TaskBudget(BudgetLimits(dict.fromkeys(zero), zero, None, 0), started_at_ms=0)
    budget.reserve('opening', kind='model', amounts=dict(zero, model_calls=1, input_tokens=10, output_tokens=10), now_ms=1)
    budget.settle('opening', outcome='success', input_tokens=5, output_tokens=5)
    lookup = {'actor': 'owner', 'tool_id': owner_mcp.WRITE_TOOL, 'tool_outcome': owner_mcp.RECONCILIATION_DENIAL,
              'observation_sha256': observation_digest(owner_mcp.RECONCILIATION_DENIAL),
              'arguments': {'server_id': 'private-server', 'revision': 1, 'arguments': {},
                            'query': 'private-target', 'tool_name': 'GetLiveContext'}}
    observations = {'lookup': lookup}
    history = []
    for i, code in enumerate([0, 1, 0, -1, -1]):
        args = {'command': 'private-command'}
        result = {'exit_code': code, 'timed_out': i == 3, 'cancelled': i == 4, 'effect_status': 'unverified',
                  'stdout': 'private-output', 'stderr': 'private-error'}
        digest = observation_digest(result)
        ref = f'process-{i}'
        budget.reserve(ref, kind='tool', amounts=dict(zero, actions=1), now_ms=i + 2)
        budget.settle(ref, outcome='success')
        observations[ref] = {'actor': 'owner', 'tool_id': 'native.bash', 'arguments': args,
                             'observation_sha256': digest, 'host_bash_observation': result}
        history.append({'reservation_id': ref, 'arguments_sha256': _decision_digest(args),
                        'observation_sha256': digest, 'effect_status': 'unverified', 'claim_digest': 'a' * 64})
    state = CandidateState('task', 'owner', 'goal', list(observations), status='blocked',
                           blocker='candidate_answer_unsupported')
    goal = 'Localiza el equipo de prueba.'
    metadata = {
        'single_loop_checkpoint': {'state': state.snapshot(), 'budget': budget.to_dict()},
        'owner_read_observations': observations,
        'owner_host_bash_history': history,
        'owner_reply_language': {'goal_sha256': _decision_digest(goal), 'tag': 'es-mx', 'reservation_id': 'opening'},
        'owner_partial_report': {'schema_version': 1, 'withheld': False,
                                 'evidence': {'lookup': {'digest': observation_digest(lookup)}}},
    }
    yield conn, {'metadata': metadata, 'goal': goal, 'task_id': 'task', 'user': 'owner'}
    conn.close()


def test_published_report_uses_verified_language_and_process_facts_without_raw_content(report_source):
    conn, raw = report_source
    report = checkpoint_partial_report(conn, raw)
    assert report['language'] == 'es' and report['interruption'] == 'answer_unverified'
    assert report['rows'] == [
        {'source': 'mcp', 'status': 'denied', 'reason': 'effect_reconciliation_required', 'lookup': 'home_assistant'},
        {'source': 'local', 'status': 'unconfirmed', 'count': 5, 'nonzero': 1, 'timed_out': 1, 'interrupted': 1},
    ]
    assert 'private-' not in json.dumps(report)
    assert report['open_checks'] == 1 and report['next_action'] is None
    raw['goal'] = 'Changed after the opening decision'
    assert 'language' not in checkpoint_partial_report(conn, raw)


@pytest.mark.parametrize('change', ["owner='other'", 'revision=2', "status='paused'", "name='Other'", "enabled_json='[]'"])
def test_unavailable_or_changed_lookup_retains_generic_local_denial(report_source, change):
    conn, raw = report_source
    conn.execute('UPDATE v2_mcp_servers SET ' + change)
    assert checkpoint_partial_report(conn, raw)['rows'][0] == {
        'source': 'mcp', 'status': 'denied', 'reason': 'effect_reconciliation_required'}


@pytest.mark.parametrize('change', ['actor', 'history', 'output', 'duplicate', 'arguments'])
def test_unverified_local_receipts_cannot_contribute_process_counts(report_source, change):
    conn, raw = report_source
    metadata = raw['metadata']
    binding = metadata['owner_read_observations']['process-0']
    if change == 'actor':
        binding['actor'] = 'other'
    elif change == 'history':
        metadata['owner_host_bash_history'].pop()
    elif change == 'duplicate':
        metadata['owner_host_bash_history'][0]['reservation_id'] = 'process-1'
    elif change == 'arguments':
        binding['arguments']['command'] = 'changed'
    else:
        binding['host_bash_observation']['exit_code'] = 9
    rows = checkpoint_partial_report(conn, raw)['rows']
    assert len(rows) == 1 and rows[0]['lookup'] == 'home_assistant'
