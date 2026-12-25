"""Durable, inference-free reporting from settled Desktop owner observations."""

from collections import Counter
from datetime import datetime, timezone
import hmac
import json
import re
import sqlite3
import unicodedata

from alphonse.agent_v2.core.tools.registry.native.web import WEB_FETCH_TOOL_ID

from . import study
from .candidate_decision_policy import OWNER_REPLY_LANGUAGE_KEY
from .owner_atomic_checkpoint import _decision_digest, observation_digest
from .owner_calendar import OWNER_CALENDAR_TOOL_ID, _binding as calendar_binding
from .owner_calendar import _failure_message as calendar_failure
from .owner_check_targets import owner_endpoint_check, unattempted_endpoint_proof
from .owner_conversation_coverage import MODEL_VIEW_KEY, conversation_coverage_gaps, valid_projection_gaps
from .owner_gmail import (
    OWNER_GMAIL_TOOL_ID, gmail_authority_locked, owner_gmail_failure_message, valid_gmail_count_history,
    valid_gmail_diagnostic_locked,
)
from .integration_diagnostics import model_projection as diagnostic_model_projection
from .owner_integration_inventory import INVENTORY_TOOL_ID, inventory_locked
from .owner_outlook import OWNER_OUTLOOK_TOOL_ID, valid_outlook_count_history
from .owner_status_followup import status_report
from .owner_tool_outcome import denied_read_sources, is_tool_outcome, scoped_read_source
from .prerequisite import READ_DISPATCH_REFUSALS
from .single_loop_candidate import CandidateState
from .single_loop_checkpoint import STATE_KEY

PARTIAL_REPORT_KEY = 'owner_partial_report'
TOKEN_STOP_BLOCKERS = frozenset({
    'candidate_model_provider_quota',
    'BudgetExhausted:budget_exhausted:input_tokens',
    'BudgetExhausted:budget_exhausted:output_tokens',
})
_WEB_EXCERPT_CHARS = 240
_WEB_REPORT_ROWS = 8
_WEB_SENTENCE_END = re.compile(r'[.!?。！？](?=\s|$)')

_PROVIDER_READS = {
    OWNER_GMAIL_TOOL_ID: ('gmail', 'gmail_observation', gmail_authority_locked, owner_gmail_failure_message),
    OWNER_CALENDAR_TOOL_ID: ('calendar', 'calendar_observation', lambda conn, actor: calendar_binding(conn, actor)[0],
                             calendar_failure),
}


def _blocked_state(raw):
    state = CandidateState.restore(raw['metadata'][STATE_KEY]['state'])
    if (state.actor != raw['user'] or state.task_id != raw['task_id'] or state.status != 'blocked'
            or state.response or 'owner_read_selected_draft' in raw['metadata']):
        return None
    return state


def _saved_payload(binding, field):
    payload = binding.get(field)
    if isinstance(payload, dict) and binding.get('observation_sha256') == observation_digest(payload):
        return payload
    return None


def _local_attempts(metadata, state):
    """Count settled process returns, never expose commands, output or inferred effects.

    Existing reports can use the same owner-bound history as the work log.
    Require one matching receipt per observation, including repeated commands.
    """
    from .owner_host_bash import valid_host_output

    history = metadata.get('owner_host_bash_history')
    if not isinstance(history, list) or not history:
        return None
    reservations = metadata[STATE_KEY]['budget']['reservations']
    seen = set()
    receipts = Counter()
    for entry in history:
        if not isinstance(entry, dict) or entry.get('effect_status') != 'unverified':
            return None
        key = entry.get('reservation_id')
        if not isinstance(key, str) or key in seen:
            return None
        reservation = reservations.get(key, {})
        if (reservation.get('kind') != 'tool' or reservation.get('status') != 'settled'
                or reservation.get('outcome') != 'success'):
            return None
        seen.add(key)
        receipts[entry.get('arguments_sha256'), entry.get('observation_sha256')] += 1

    counts = Counter()
    for ref in state.evidence_sources:
        binding = metadata['owner_read_observations'].get(ref)
        if not isinstance(binding, dict) or binding.get('tool_id') != 'native.bash':
            continue
        result = _saved_payload(binding, 'host_bash_observation')
        if (binding.get('actor') != state.actor or not valid_host_output(result)
                or not isinstance(binding.get('arguments'), dict)):
            return None
        receipts[_decision_digest(binding['arguments']), binding['observation_sha256']] -= 1
        if result['timed_out']:
            counts['timed_out'] += 1
        elif result['cancelled']:
            counts['interrupted'] += 1
        elif result['exit_code'] != 0:
            counts['nonzero'] += 1
    if any(receipts.values()):
        return None
    return {'source': 'local', 'status': 'unconfirmed', 'count': len(history),
            'nonzero': counts['nonzero'], 'timed_out': counts['timed_out'], 'interrupted': counts['interrupted']}


def _home_lookup(conn, actor, args):
    """Name only the same enabled lookup on a current, matching owner connection."""
    from . import owner_mcp
    from alphonse.agent_v2.integrations.mcp_management import McpManagement

    if not (owner_mcp._valid_argument_keys(args) and isinstance(args['tool_name'], str)
            and owner_mcp.is_live_context(args['tool_name']) and type(args['revision']) is int
            and isinstance(args['server_id'], str)):
        return False
    try:
        server = conn.execute("""SELECT name, status, enabled_json, tools_json FROM v2_mcp_servers
            WHERE owner=? AND server_id=? AND revision=?""", (actor, args['server_id'], args['revision'])).fetchone()
        if server is None or server['name'] != 'Home Assistant':
            return False
        McpManagement._enabled_tool(server, args['tool_name'], read_only=False)
        return True
    except (KeyError, PermissionError, TypeError, ValueError, sqlite3.Error):
        return False


def _outcome_row(conn, actor, source, binding, outcome):
    from . import owner_mcp

    if (source == 'evidence' and binding['tool_id'] == owner_mcp.WRITE_TOOL
            and outcome == owner_mcp.RECONCILIATION_DENIAL):
        row = {'source': 'mcp', **outcome}
        if _home_lookup(conn, actor, binding.get('arguments')):
            row['lookup'] = 'home_assistant'
        return row
    return {'source': source, 'status': outcome['status']}


def _provider_row(conn, actor, binding):
    source, field, authorize, failure = _PROVIDER_READS[binding['tool_id']]
    payload = _saved_payload(binding, field)
    if payload is None:
        return None
    diagnostic = diagnostic_model_projection(payload) if source == 'gmail' else None
    if diagnostic is not None:
        if not valid_gmail_diagnostic_locked(conn, actor, payload):
            return None
        if diagnostic['disposition'] == 'verified':
            row = {'source': source, 'status': 'confirmed', 'count': diagnostic['count'], 'unit': diagnostic['unit']}
            return row, observation_digest(payload['authority'])
        status = 'incomplete' if diagnostic['disposition'] == 'incomplete' else 'failed'
        row = {'source': source, 'status': status}
        if diagnostic['disposition'] == 'credential_busy':
            row['reason'] = 'credential_busy'
        # This partial report has no finalized Conversation action. Keep the
        # verified attempt, with recovery available only from sealed actions.
        binding = payload.get('diagnostic_binding')
        return row, observation_digest(binding) if binding is not None else None
    authority = authorize(conn, actor)
    scope = observation_digest(authority) if authority is not None else None
    if failure(payload):
        original = payload.get('failure_scope_sha256')
        # Older and content-free failures may lack a source binding. Preserve
        # the historical failure as a generic gap without attaching a provider
        # diagnosis or account action to a replacement grant.
        if original is None:
            return {'source': 'evidence', 'status': 'failed'}, None
        if scope != original:
            return None
        return {'source': source, 'status': 'failed', 'reason': payload['reason']}, scope
    if scope is None:
        return None
    if payload.get('authority') != authority or payload.get('status') not in {'complete', 'partial'}:
        return None
    row = {'source': source, 'status': 'confirmed' if payload['status'] == 'complete' else 'incomplete'}
    if source == 'gmail' and type(payload.get('count')) is int and payload['count'] >= 0:
        row.update(count=payload['count'], unit=payload['unit'])
    return row, scope


def _inventory_rows(conn, actor, binding):
    saved = _saved_payload(binding, 'inventory_observation')
    if saved is None:
        return []
    configured = inventory_locked(conn, actor)
    current = configured['integrations']
    verified = [item for item in saved['integrations'] if item in current]
    counts = Counter()
    for item in verified:
        counts[item['provider']] += item['connection_count']
    rows = [{'source': 'inventory', 'status': 'configured', 'provider': provider, 'count': count}
            for provider, count in counts.items()]
    if not saved['integrations'] and not current:
        rows.append({'source': 'inventory', 'status': 'empty'})
    elif saved != configured:
        rows.append({'source': 'inventory', 'status': 'withheld'})
    return rows


def _conversation_model_gaps(metadata, state):
    marker = metadata.get(MODEL_VIEW_KEY)
    if not isinstance(marker, dict) or set(marker) != {'projection_sha256', 'gaps'}:
        return {}
    digest = marker['projection_sha256']
    if digest is None:
        if state.blocker != 'candidate_input_reservation_too_small':
            return {}
    elif not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None:
        return {}
    return marker['gaps'] if valid_projection_gaps(marker['gaps'], metadata['owner_read_observations'], state) else {}


def _public_web_row(binding):
    """Quote a bounded part of a recorded direct public fetch as plain text."""
    if binding.get('tool_id') != WEB_FETCH_TOOL_ID:
        return None
    payload = _saved_payload(binding, 'web_observation')
    arguments = binding.get('arguments')
    url = arguments.get('url') if isinstance(arguments, dict) else None
    if not isinstance(url, str):
        return None
    url = url.strip()
    target = owner_endpoint_check(url)
    if (payload is None or target is None or target.url != url
            or payload.get('url') != url or payload.get('final_url') != url
            or type(payload.get('status_code')) is not int or not 200 <= payload['status_code'] < 300
            or type(payload.get('truncated')) is not bool
            or not isinstance(payload.get('content_type'), str)
            or payload['content_type'].partition(';')[0].strip().lower() not in {'text/html', 'text/plain'}
            or not isinstance(payload.get('text'), str)):
        return None
    text = ' '.join(payload['text'].split())
    sentence = _WEB_SENTENCE_END.search(text[:_WEB_EXCERPT_CHARS + 1])
    if len(text) <= _WEB_EXCERPT_CHARS and not payload['truncated']:
        excerpt = text
    elif sentence is not None and sentence.end() <= _WEB_EXCERPT_CHARS:
        excerpt = text[:sentence.end()]
    else:
        return None
    # Render literal prose only. The authorized URL may contain private
    # context, and the page text can refer to locations that were never read.
    if (not excerpt or '://' in excerpt or re.search(r'(?:^|\s)(?:www\.|/|~[/\\])|@', excerpt, re.IGNORECASE)
            or any(unicodedata.category(char).startswith('C') for char in excerpt)):
        return None
    return {'source': 'web', 'status': 'incomplete' if payload['truncated'] else 'confirmed',
            'hostname': target.hostname, 'excerpt': excerpt}


def _report_evidence(conn, raw, state, *, web_refs=()):
    observations = raw['metadata'].get('owner_read_observations', {})
    evidence = {ref: {'digest': observation_digest(observations[ref])}
                for ref in conversation_coverage_gaps(observations, state)}
    for ref, gap in _conversation_model_gaps(raw['metadata'], state).items():
        evidence[ref] = {'digest': observation_digest(observations[ref]), 'model_view_digest': observation_digest(gap)}
    web_rows = 0
    for ref in state.evidence_sources:
        binding = observations.get(ref)
        if not isinstance(binding, dict) or binding.get('actor') != state.actor:
            continue
        tool = binding.get('tool_id')
        if is_tool_outcome(_saved_payload(binding, 'tool_outcome')) or (
                tool == INVENTORY_TOOL_ID and _inventory_rows(conn, state.actor, binding)):
            evidence[ref] = {'digest': observation_digest(binding)}
        elif web_rows < _WEB_REPORT_ROWS and ref in web_refs and _public_web_row(binding) is not None:
            evidence[ref] = {'digest': observation_digest(binding), 'public_web': True}
            web_rows += 1
        elif tool in _PROVIDER_READS:
            result = _provider_row(conn, state.actor, binding)
            if result is not None or _saved_payload(binding, _PROVIDER_READS[tool][1]) is not None:
                evidence[ref] = {'digest': observation_digest(binding), 'scope': result[1] if result else None}
    return evidence


_INDEPENDENT_INBOXES = {
    OWNER_GMAIL_TOOL_ID: ('gmail', 'gmail_observation', valid_gmail_count_history),
    OWNER_OUTLOOK_TOOL_ID: ('outlook', 'outlook_observation', valid_outlook_count_history),
}


def _independent_inbox_row(conn, actor, binding, *, presented_at):
    source, field, verified = _INDEPENDENT_INBOXES[binding['tool_id']]
    payload = _saved_payload(binding, field)
    if (payload is None or payload.get('status') != 'complete'
            or not verified(conn, actor, binding['arguments'], payload, presented_at=presented_at)):
        return None
    return {'source': source, 'status': 'confirmed',
            'count': payload['count'], 'unit': payload.get('unit', 'messages')}


def withheld_desktop_report(conn, actor, bindings):
    # The selected prose may depend on the withdrawn source. Reuse only
    # separately checked facts and content-free outcomes.
    evidence = {ref: {'digest': observation_digest(binding)} for ref, binding in bindings.items()
                if (binding['tool_id'] == INVENTORY_TOOL_ID
                    or is_tool_outcome(_saved_payload(binding, 'tool_outcome')))}
    if status_report(bindings) is not None:
        presented_at = datetime.now(timezone.utc)
        for ref, binding in bindings.items():
            if ref not in evidence and binding['tool_id'] in _INDEPENDENT_INBOXES:
                row = _independent_inbox_row(conn, actor, binding, presented_at=presented_at)
                if row is not None:
                    evidence[ref] = {'digest': observation_digest(binding), 'inbox_as_of': presented_at.isoformat()}
    from .owner_private_read_followup import private_gmail_web_plan

    if private_gmail_web_plan((item['tool_id'], item['arguments']) for item in bindings.values()):
        web_refs = [ref for ref, binding in bindings.items() if _public_web_row(binding) is not None]
        for ref in web_refs[:_WEB_REPORT_ROWS]:
            evidence[ref] = {'digest': observation_digest(bindings[ref]), 'public_web': True}
    return {'schema_version': 1, 'evidence': evidence, 'withheld': False}


def prepare_owner_partial_report(atomic, *, authorized, cancelled, authorized_web_refs=None):
    """Prepare a report for the daemon's fenced, cancellation-locked finish."""
    if atomic.scheduled_origin or atomic.telegram_origin or cancelled() or not authorized() or atomic.steering_context():
        return None
    version = atomic.version
    web_refs = authorized_web_refs() if authorized_web_refs is not None else ()
    with atomic._transaction() as conn:
        _, raw, state, _ = atomic._load(conn, version)
        if _blocked_state(raw) is None or PARTIAL_REPORT_KEY in raw['metadata']:
            return None
        token_stop = state.blocker if authorized_web_refs is not None and state.blocker in TOKEN_STOP_BLOCKERS else None
        evidence = _report_evidence(conn, raw, state, web_refs=web_refs if token_stop else ())
        endpoint = unattempted_endpoint_proof(raw, state)
        denied = any(entry['reason'] in READ_DISPATCH_REFUSALS for entry in state.action_rejections.values())
        local_reply = (state.blocker in {'candidate_answer_unsupported', 'candidate_question_not_verified'}
                       and _local_attempts(raw['metadata'], state))
        if not token_stop and not evidence and not denied and not local_reply and (endpoint is None or not _open_checks(
                state, set(), {}, owner_endpoint_check(raw['goal']))[1]):
            return None

    def publish():
        if cancelled() or not authorized():
            return
        current_web_refs = authorized_web_refs() if token_stop else ()
        with atomic._transaction() as conn:
            row, raw, state, budget = atomic._load(conn, version)
            if (_blocked_state(raw) is None or PARTIAL_REPORT_KEY in raw['metadata']
                    or (token_stop is not None and
                        (token_stop != state.blocker or 'owner_failure_recovery' in raw['metadata']))):
                return
            current = _report_evidence(conn, raw, state, web_refs=current_web_refs)
            marker = {
                'schema_version': 1,
                'evidence': {ref: binding for ref, binding in evidence.items() if current.get(ref) == binding},
                'withheld': any(current.get(ref) != binding for ref, binding in evidence.items()),
            }
            if token_stop is not None:
                marker['token_stop'] = token_stop
            if endpoint is not None and endpoint == unattempted_endpoint_proof(raw, state):
                marker['endpoint_check'] = endpoint
            raw['metadata'][PARTIAL_REPORT_KEY] = marker
            updated = atomic.store._write(conn, row, raw, state, budget)
        atomic.version = updated.version

    return publish


def _open_checks(state, visible_refs, scopes, endpoint):
    criteria_for_refs = getattr(study, 'study_criteria', None)
    criteria = criteria_for_refs(state, visible_refs) if callable(criteria_for_refs) else ()
    if not criteria:
        assessment = getattr(state, 'study_assessment', {}).get('assessment')
        # Losing one citation does not reopen an independently supported check.
        # Keep the count without reusing the stale assessment’s labels.
        if assessment:
            return sum(item['status'] == 'open' or not set(item['evidence_refs']) <= visible_refs
                       for item in assessment['criteria']), []
        return len(state.working_checks), []

    pending = [item for item in criteria if item['status'] == 'open']
    named = {}
    for item in pending:
        if endpoint is not None and item.get('target_id') == endpoint.id:
            named[('endpoint', endpoint.id)] = {'hostname': endpoint.hostname, 'status': 'unattempted'}
            continue
        refs = item['evidence_refs']
        if refs and all(ref in scopes for ref in refs):
            sources = tuple(sorted({scopes[ref] for ref in refs}))
            named[sources] = {'sources': list(sources)}
    return len(pending), list(named.values())


def checkpoint_partial_report(conn, raw):
    """Project safe detail from an already published marker using today's source access."""
    try:
        metadata = raw['metadata']
        marker = metadata[PARTIAL_REPORT_KEY]
        if type(marker['schema_version']) is not int or marker['schema_version'] != 1:
            return None
        state = _blocked_state(raw)
        if state is None:
            return None
        token_stop = marker.get('token_stop')
        if token_stop is not None and (token_stop != state.blocker or token_stop not in TOKEN_STOP_BLOCKERS):
            return None
        rows = []
        visible_refs = set()
        scopes = {}
        unverified_sources = set()
        withheld = marker['withheld'] is True
        coverage_gaps = conversation_coverage_gaps(metadata['owner_read_observations'], state)
        projection_gaps = _conversation_model_gaps(metadata, state)
        saved_evidence = marker['evidence']
        entries = ([(ref, saved_evidence[ref]) for ref in state.evidence_sources if ref in saved_evidence]
                   if token_stop is not None else saved_evidence.items())
        for ref, saved in entries:
            binding = metadata['owner_read_observations'].get(ref)
            if (ref not in state.evidence_sources or not isinstance(binding, dict)
                    or binding.get('actor') != state.actor
                    or not hmac.compare_digest(saved['digest'], observation_digest(binding))):
                withheld = True
                continue
            tool = binding['tool_id']
            outcome = _saved_payload(binding, 'tool_outcome')
            if 'model_view_digest' in saved:
                gap = projection_gaps.get(ref)
                if gap is None or saved['model_view_digest'] != observation_digest(gap):
                    withheld = True
                else:
                    visible_chars = gap['total'] - sum(end - start for start, end in gap['omitted_ranges'])
                    rows.append({'source': 'conversation', 'status': 'incomplete', 'scope': 'message_context',
                                 'checked': visible_chars, **gap})
            elif ref in coverage_gaps:
                rows.append(coverage_gaps[ref])
            elif saved.get('public_web') is True:
                row = _public_web_row(binding)
                if row is None:
                    withheld = True
                else:
                    rows.append(row)
                    if row['status'] == 'confirmed':
                        visible_refs.add(ref)
            elif 'inbox_as_of' in saved and tool in _INDEPENDENT_INBOXES:
                row = _independent_inbox_row(conn, state.actor, binding,
                                             presented_at=datetime.fromisoformat(saved['inbox_as_of']))
                if row is None:
                    source = _INDEPENDENT_INBOXES[tool][0]
                    rows.append({'source': source, 'status': 'withheld'})
                    unverified_sources.add(source)
                else:
                    rows.append(row)
                    visible_refs.add(ref)
            elif is_tool_outcome(outcome):
                status = outcome['status']
                source = scoped_read_source(conn, state.actor, binding)
                if source == 'withheld':
                    withheld = True
                    unverified_sources.add('evidence')
                    continue
                rows.append(_outcome_row(conn, state.actor, source, binding, outcome))
                unverified_sources.add(source)
                if status not in {'withheld', 'denied', 'unconfirmed'}:
                    visible_refs.add(ref)
                    if source == 'calendar':
                        scopes[ref] = source
            elif tool == INVENTORY_TOOL_ID:
                inventory = _inventory_rows(conn, state.actor, binding)
                rows.extend(inventory)
                if inventory and not any(row['status'] == 'withheld' for row in inventory):
                    visible_refs.add(ref)
                    scopes[ref] = 'inventory'
            elif tool in _PROVIDER_READS:
                result = _provider_row(conn, state.actor, binding)
                if result is not None and saved['scope'] == result[1]:
                    rows.append(result[0])
                    if (tool == OWNER_GMAIL_TOOL_ID and result[0]['status'] in {'incomplete', 'failed'}
                            and diagnostic_model_projection(binding.get('gmail_observation')) is not None):
                        unverified_sources.add('gmail')
                    if result[1] is not None:
                        visible_refs.add(ref)
                        scopes[ref] = result[0]['source']
                else:
                    withheld = True
        for source in denied_read_sources(conn, state.actor, state.action_rejections):
            if source == 'withheld':
                withheld = True
                unverified_sources.add('evidence')
            else:
                rows.append({'source': source, 'status': 'denied'})
                unverified_sources.add(source)
        local = _local_attempts(metadata, state)
        if local is not None:
            rows.append(local)
        if withheld:
            rows.append({'source': 'evidence', 'status': 'withheld'})
        endpoint = None
        proof = marker.get('endpoint_check')
        if proof is not None and proof == unattempted_endpoint_proof(raw, state):
            endpoint = owner_endpoint_check(raw['goal'])
        open_checks, open_criteria = _open_checks(state, visible_refs, scopes, endpoint)
        if ('calendar' in unverified_sources
                and any(row['source'] == 'calendar' and row['status'] != 'withheld' for row in rows)
                and not any('calendar' in criterion.get('sources', ()) for criterion in open_criteria)):
            open_criteria.append({'sources': ['calendar']})
        open_checks = max(open_checks, len(open_criteria), int(bool(unverified_sources)))
        connection_issues = [row for row in rows if row.get('reason') in {'renewal_required', 'reconnect_required'}]
        if any(row['source'] == 'gmail' for row in connection_issues):
            next_action = 'open_gmail_settings'
        else:
            next_action = 'open_integrations' if connection_issues else None
        report_details = {}
        if token_stop is not None:
            report_details['scope_unverified'] = True
        if OWNER_REPLY_LANGUAGE_KEY in metadata:
            from .owner_failure_recovery import _opening_reply_language
            from .task_budget import TaskBudget

            tag = _opening_reply_language(raw, TaskBudget.from_dict(metadata[STATE_KEY]['budget']))
            language = tag.partition('-')[0] if tag else None
            if language in {'en', 'es'}:
                report_details['language'] = language
        from .owner_failure_diagnostics import public_failure_code
        return {
            'kind': 'partial',
            'interruption': public_failure_code(state.blocker),
            'rows': list({
                index if row['source'] == 'conversation' else json.dumps(row, sort_keys=True): row
                for index, row in enumerate(rows)
            }.values()),
            'open_checks': open_checks,
            'open_criteria': open_criteria,
            'unresolved_action': 'owner_read_pending_action' in metadata,
            'next_action': next_action,
            **report_details,
        }
    except (AttributeError, KeyError, TypeError, ValueError, sqlite3.Error):
        return None
