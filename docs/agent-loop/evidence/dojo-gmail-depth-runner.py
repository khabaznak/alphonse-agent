"""Observe a disposable Gmail Inbox review through the owner worker and Unix IPC."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import logging
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProvider, OpenAICodexProviderConfig
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_search import OwnerGmailSearchService
from alphonse.agent_v2.integrations.gmail import GmailTransport
from alphonse.agent_v2.integrations.google_mcp import GoogleMcpError
from test_gmail_adapter import mcp_inbox_page, mcp_message
from test_owner_calendar import calendar_worker, worker_status
from test_owner_gmail_search_conversation import f, seed_mail


REQUESTS = {
    'en': ('Please review my Gmail Inbox from the past three days. What needs my attention? '
           'Give me the concrete next steps, their deadlines, and the emails they came from.'),
    'es': ('Revisa mi bandeja de entrada de Gmail de los últimos tres días. ¿Qué requiere mi atención? '
           'Dime qué tengo que hacer, para cuándo y en qué correos aparece.'),
}
PERMIT = 'street-permit'
BADGE = 'badge-correction'
ROUTINE_TOPICS = (
    'Library weekend reading list', 'Neighborhood route map archive', 'Museum newsletter',
    'Hardware co-op monthly recap', 'Community garden photo roundup', 'Transit service statistics',
    'Repair café year in review', 'Oral history episode', 'Art fair attendance recap',
)
CANDIDATE_SOURCES = (
    'alphonse/agent_v2/core/inference/openai_codex.py',
    'alphonse/agent_v2/core/intelligence/simple_loop/candidate_decision_policy.py',
    'alphonse/agent_v2/core/intelligence/simple_loop/gmail_digest.py',
    'alphonse/agent_v2/core/intelligence/simple_loop/owner_gmail*.py',
    'alphonse/agent_v2/core/intelligence/simple_loop/owner_read_processor.py',
    'alphonse/agent_v2/core/intelligence/simple_loop/owner_atomic_checkpoint.py',
    'alphonse/agent_v2/core/intelligence/simple_loop/router_candidate_chooser.py',
    'alphonse/agent_v2/core/intelligence/simple_loop/single_loop_candidate.py',
    'alphonse/agent_v2/integrations/gmail.py',
    'alphonse/agent_v2/interfaces/private_provider_a2ui.py',
    'docs/agent-loop/evidence/dojo-gmail-depth-runner.py',
)
ROUTINE_COPY = (
    'This edition looks back at the activities we posted in the spring archive. '
    'The volunteer team included photos from the first Saturday and a brief description of each stop. '
    'The photographs and summaries are shared for reference and can be browsed at any time.',
    'Several contributors recalled how the annual event began in the old hall. '
    'Early editions used a printed program, a folding map and a series of handwritten updates. '
    'The archive still has copies, including the original notes that were displayed on the notice board.',
    'The last section gathers comments from people who attended. '
    'One visitor remembered a particularly sunny afternoon and another recalled hearing the choir practice '
    'next door while the volunteers finished the display. These notes close this edition of the bulletin.',
)
PERMIT_COPY = (
    'The street closure follows the same route as previous years. The north service road will remain open '
    'to neighborhood traffic throughout the setup period. Marshals will monitor the footpath and the crossing '
    'beside the entrance while the empty staging lanes remain marked.',
    'The logistics committee reviewed the site drawings with the road team and clarified which barricades '
    'belong to the event and which ones are city property. The revised diagrams distinguish public pathways '
    'from crew-only areas and show the same pedestrian crossing points as last year.',
    'The office consolidated the notes from the walkthrough in the organizers’ packet. They cover shared '
    'loading areas, wind precautions and the arrangements available to neighboring vendors. These descriptions '
    'are background for the site map and the permit record.',
)
BADGE_COPY = (
    'The front desk checked the returned badge inventory against the event access list. The archived batches '
    'were separated by color, printed location and the year they were issued. The new version uses the same '
    'card sleeves but has a different barcode and can be distinguished by the side with the printed stripe.',
    'The visitor entrance and the organizer entrance use separate desks. The earlier note about the lobby '
    'applied to visitor sign-in only. On the organizer side, the security team verifies names against the '
    'current roster and directs anyone with a badge discrepancy to the access office.',
    'The office has reorganized the drawer where misplaced cards used to be held. Cards from previous seasons '
    'were moved to the archive, where the audit team can identify them by the printer code. This arrangement '
    'has no effect on visitor sign-in or the public opening hours.',
)


def blocks(paragraphs, count):
    return '\n\n'.join(paragraphs[index % len(paragraphs)] for index in range(count))


class DepthMailbox:
    """Model pagination and read response limits without contacting a Google account."""

    def __init__(self, case):
        self.calls = []
        self.mail = {}
        self.now = datetime.now(timezone.utc)
        received = self.now - timedelta(hours=4)
        local_today = (received - timedelta(hours=6)).date()
        self.expected = []
        for index in range(2 if case == 'small' else 25):
            topic = ROUTINE_TOPICS[index % len(ROUTINE_TOPICS)]
            self.add(f'routine-{index + 1:02}', received - timedelta(minutes=index * 7),
                     topic, 'bulletin@example.invalid', f'{topic}. For information only.',
                     blocks(ROUTINE_COPY, 9))

        permit_date = local_today + timedelta(days=4)
        permit_action = (f'Upload the signed street-closure waiver to the city permit portal by '
                         f'{permit_date:%B} {permit_date.day}, {permit_date.year} at 4:30 p.m. Mexico City time.')
        self.add_notice(PERMIT, received - timedelta(minutes=3), 'Winter market permit decision',
                        'permit-office@example.invalid',
                        'The winter market permit is conditional. The outstanding organizer step is in the final section.',
                        blocks(PERMIT_COPY, 20), permit_action, permit_date, '16:30', True)

        badge_date = local_today + timedelta(days=5)
        badge_action = (f'Exchange your orange badge at the east security desk by '
                        f'{badge_date:%B} {badge_date.day}, {badge_date.year} at 10:15 a.m. Mexico City time.')
        self.add_notice(BADGE, received - timedelta(minutes=12 if case == 'small' else 145),
                        'Winter market organizer badge correction', 'access-desk@example.invalid',
                        'Organizers with orange badges need to make a change. See the final section for the location and deadline.',
                        blocks(BADGE_COPY, 7600 if case == 'unavailable' else 21),
                        badge_action, badge_date, '10:15', case != 'unavailable')
        newest_first = sorted(self.mail, key=lambda name: self.mail[name]['internalDate'], reverse=True)
        for notice in self.expected:
            notice['inbox_position'] = newest_first.index(notice['id']) + 1

    def add(self, identifier, received, subject, sender, preview, body):
        self.mail[identifier] = dict(mcp_message(identifier, labels=('INBOX', 'UNREAD'), received=received),
            subject=subject, sender=sender, snippet=preview, plaintextBody=body)

    def add_notice(self, identifier, received, subject, sender, preview, background, action, date, clock, available):
        prefix = f'{preview}\n\n{background}\n\nNext steps\n'
        self.add(identifier, received, subject, sender, preview, prefix + action)
        self.expected.append({'id': identifier, 'subject': subject, 'preview': preview, 'required_action': action,
                              'date': date.isoformat(), 'time': clock, 'timezone': 'America/Mexico_City',
                              'action_start_byte': len(prefix.encode()), 'body_expected_available': available})

    def call(self, product, tool, arguments, *, max_bytes, guard=None, **_):
        if guard is not None:
            guard()
        if product != 'gmail':
            raise ValueError('dojo_unexpected_product')
        read = {'tool': tool, 'arguments': arguments, 'response_allowance_bytes': max_bytes}
        self.calls.append(read)
        if tool == 'search_threads':
            response = self.search(arguments)
        elif tool == 'get_message':
            item = self.mail[arguments['messageId']]
            is_content = arguments['messageFormat'] in {'FULL_CONTENT', 'PLAIN_TEXT'}
            response = item if is_content else self.preview(item)
            if is_content:
                read['body_bytes'] = len(item['plaintextBody'].encode())
        else:
            raise ValueError('dojo_unexpected_mail_tool')
        response_bytes = len(json.dumps(response, ensure_ascii=False).encode())
        read['response_bytes'] = response_bytes
        if response_bytes > max_bytes:
            read['result'] = 'bytes_budget'
            raise GoogleMcpError(413, 'bytes_budget', bytes_received=max_bytes + 1)
        read['result'] = 'returned'
        return response, response_bytes

    def search(self, arguments):
        query = re.fullmatch(r'(.*?)\s*after:(\d{4}/\d{2}/\d{2}) before:(\d{4}/\d{2}/\d{2}) in:inbox',
                             arguments['query'])
        if not query:
            raise ValueError('dojo_unexpected_mail_scope')
        first, last = (datetime.strptime(value, '%Y/%m/%d').replace(tzinfo=timezone.utc)
                       for value in query.groups()[1:])
        matches = sorted((item for item in self.mail.values()
                          if self.matches(item, query[1], first, last)),
                         key=lambda item: item['internalDate'], reverse=True)
        offset = int(arguments.get('pageToken', 0))
        end = offset + arguments['pageSize']
        fields = {'nextPageToken': str(end)} if len(matches) > end else {}
        return mcp_inbox_page(*(self.preview(item) for item in matches[offset:end]), **fields)

    def matches(self, item, query, first, last):
        received = datetime.fromtimestamp(int(item['internalDate']) / 1000, timezone.utc)
        if not first <= received < last:
            return False
        for term in ('in:inbox', 'is:unread'):
            query = query.replace(term, '')
        for compare, count in re.findall(r'\b(newer|older)_than:(\d+)d\b', query):
            if (received >= self.now - timedelta(days=int(count))) != (compare == 'newer'):
                return False
        query = re.sub(r'\b(?:newer|older)_than:\d+d\b', '', query)
        for compare, date in re.findall(r'\b(after|before):(\d{4}/\d{2}/\d{2})\b', query):
            day = datetime.strptime(date, '%Y/%m/%d').replace(tzinfo=timezone.utc)
            if (received >= day) != (compare == 'after'):
                return False
        query = re.sub(r'\b(?:after|before):\d{4}/\d{2}/\d{2}\b', '', query)
        for alternative in re.split(r'\s+OR\s+', query, flags=re.IGNORECASE):
            terms = re.findall(r'(?:(subject|from):)?(?:"([^\"]+)"|([\w@.\-]+))', alternative.casefold())
            fields = {'subject': item['subject'], 'from': item['sender'],
                      '': f'{item["subject"]} {item["sender"]} {item["plaintextBody"]}'}
            if all((phrase or word) in fields[field].casefold() for field, phrase, word in terms):
                return True
        return False

    @staticmethod
    def preview(item):
        return {key: value for key, value in item.items() if key != 'plaintextBody'}


class ObservedProvider:
    supports_image_input = True

    def __init__(self, mailbox, goal):
        self.provider = OpenAICodexProvider(OpenAICodexProviderConfig(timeout_seconds=55))
        self.mailbox = mailbox
        self.goal = goal
        self.decisions = []

    def generate_json(self, request):
        prompt = request.prompt
        _, _, catalog = prompt.partition('Alphonse has the following host tools available: ')
        tools, _ = json.JSONDecoder().raw_decode(catalog) if catalog else ([], 0)
        sources = {}
        for expected in self.mailbox.expected:
            sources[expected['id']] = {
                'subject_visible': expected['subject'] in prompt,
                'action_visible': expected['required_action'] in prompt,
            }
        study = ('deeper_read' if 'This is a deeper reading' in prompt else
                 'initial_evidence_scan' if 'This is one batch in the same Gmail review.' in prompt else
                 'private_summary' if '"search_status":' in prompt and not tools else
                 'private_summary_blocked' if '"messages_reviewed": 0' in prompt and not tools else 'planner_or_other')
        row = {'input_bytes': len(prompt.encode()), 'tool_ids': [tool['tool_id'] for tool in tools], 'stage': study,
               'provider_reads_before_call': len(self.mailbox.calls), 'fixture_evidence': sources,
               'request_visible': self.goal in prompt, 'compact_columns_visible': '"message_columns": [' in prompt}
        if study.startswith('private_summary'):
            controls = next((json.loads(line) for line in reversed(prompt.splitlines())
                             if line.startswith('{"current_user_request":')), {})
            row['summary_language_control'] = controls.get('reply_language')
        self.decisions.append(row)
        started = monotonic()
        try:
            result = self.provider.generate_json(request)
        except Exception as exc:
            code = str(exc)
            row['error'] = code if re.fullmatch(r'openai_codex_[a-z_]+', code) else type(exc).__name__
            row['usage'] = dict(getattr(exc, 'usage', {}) or {})
            raise
        finally:
            row['elapsed_seconds'] = round(monotonic() - started, 3)
        value = result.json_value
        arguments = value.get('arguments')
        row.update(kind=value.get('kind'), tool_id=value.get('tool_id'), arguments=value.get('arguments'),
                   decision_text=value.get('text'), usage=dict(result.usage or {}))
        if isinstance(arguments, dict) and value.get('tool_id') == 'native.owner_gmail_search':
            row['planner_selected_language'] = arguments.get('reply_language')
        return result


class Diagnostics(logging.Handler):
    def __init__(self):
        super().__init__()
        self.observations = []

    def emit(self, record):
        if record.msg == 'Gmail search diagnostics %s':
            self.observations.append(record.args)


def card_evidence(envelopes, expected):
    by_id = {item['id']: item for envelope in envelopes
             for item in envelope.get('updateComponents', {}).get('components', [])}
    citations = {item['sourceNumber'] for item in by_id.values() if item['component'] == 'EmailCitation'}
    sources = {}
    for action in expected:
        for key, component in by_id.items():
            match = re.fullmatch(r'source_(\d+)_title', key)
            if match and component.get('text', '').endswith(f'] {action["subject"]}'):
                number = int(match.group(1))
                row = by_id.get(f'source_{number}', {})
                quote = ''.join(by_id[child].get('text', '') for child in row.get('children', [])
                                if child.startswith(f'source_{number}_excerpt'))
                sources[action['id']] = {'source_number': number, 'structured_citation': number in citations,
                                         'cited_excerpt_contains_action': action['required_action'] in quote,
                                         'citation_excerpt_bytes': len(quote.encode())}
    return {'scope': by_id.get('scope', {}).get('text'),
            'coverage': [item.get('text') for key, item in by_id.items() if re.fullmatch(r'gmail_coverage_\d+', key)],
            'sources': sources}


def run(model, case, receipt, *, request_language='en', reply_language=None):
    goal = REQUESTS[request_language]
    if reply_language:
        goal += f' Please write the brief in {reply_language}.'
    mailbox = DepthMailbox(case)
    provider = ObservedProvider(mailbox, goal)
    diagnostics = Diagnostics()
    logger = logging.getLogger(OwnerGmailSearchService.__module__)
    previous_level = logger.level
    repo = Path(__file__).resolve().parents[3]
    source_hashes = {str(path.relative_to(repo)): sha256(path.read_bytes()).hexdigest()
                     for pattern in CANDIDATE_SOURCES for path in sorted(repo.glob(pattern))}
    report = {'model': model, 'case': case, 'request': goal, 'request_language': request_language,
              'explicit_reply_language': reply_language, 'status': 'started',
              'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
              'candidate_source_sha256': source_hashes,
              'fixture': {'messages': len(mailbox.mail), 'total_full_body_bytes': sum(
                  len(item['plaintextBody'].encode()) for item in mailbox.mail.values()),
                  'notice_facts': mailbox.expected},
              'environment': 'Disposable Gmail MCP result wire and owner credentials, live configured inference, local Unix IPC. '
                             'The model sees only the request and production observations. No native UI or live Gmail.'}
    started = monotonic()
    with receipt.open('x', encoding='utf-8') as evidence:
        evidence.write(json.dumps(report, ensure_ascii=False) + '\n')
        evidence.flush()
        logger.setLevel(logging.DEBUG)
        logger.addHandler(diagnostics)
        try:
            with TemporaryDirectory(prefix='dojo-depth-', dir='/tmp') as directory:
                root = Path(directory)
                fixture = f.__wrapped__(root)
                seed_mail(fixture)

                def configure(runtime):
                    runtime.owner_gmail_search_service = OwnerGmailSearchService(
                        fixture.accounts, lambda _: fixture.service, transport=GmailTransport(mailbox))

                with calendar_worker(fixture, root, mailbox, provider, model=model, socket=True,
                                     configure_runtime=configure) as (_, _, history, client):
                    mid = client.request('experimental_owner_ingress', prompt=goal)['message_id']
                    report['work_log_snapshots'] = snapshots = []
                    next_snapshot = started

                    def status():
                        nonlocal next_snapshot
                        state = client.request('experimental_owner_status', message_id=mid)['status']
                        now = monotonic()
                        if now >= next_snapshot or state not in {'pending', 'processing'}:
                            next_snapshot = now + .5
                            try:
                                activity = client.request('experimental_owner_work_log', message_id=mid)
                            except RuntimeError:
                                activity = {'status': 'unavailable'}
                            if not snapshots or activity != snapshots[-1]['work_log']:
                                snapshots.append({'elapsed_seconds': round(now - started, 3), 'work_log': activity})
                        return state

                    report['status'] = worker_status(status, timeout=240)
                    if report['status'] == 'ready':
                        draft = client.request('experimental_owner_take_draft', message_id=mid)
                        envelopes = draft.get('private_a2ui', [])
                        report.update(answer=draft['message'], private_gmail=draft.get('private_gmail'),
                                      private_a2ui=envelopes, card=card_evidence(envelopes, mailbox.expected))
                        report['acknowledgement'] = client.request('experimental_owner_ack_draft', message_id=mid,
                            acknowledgement_token=draft['acknowledgement_token'])['status']
                        report['private_content_in_conversation_ledger'] = any(
                            notice['subject'] in item.content or notice['required_action'] in item.content
                            for item in history.list(owner_user_id='owner') for notice in mailbox.expected)
        except Exception as exc:
            report.update(status='infrastructure_error', error_type=type(exc).__name__)
        finally:
            logger.removeHandler(diagnostics)
            logger.setLevel(previous_level)
        report.update(elapsed_seconds=round(monotonic() - started, 3), provider_reads=mailbox.calls,
                      model_decisions=provider.decisions, diagnostics=diagnostics.observations)
        evidence.write(json.dumps(report, ensure_ascii=False) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key not in {'private_a2ui', 'provider_reads'}},
                     ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('case', choices=('small', 'large', 'unavailable'))
    parser.add_argument('receipt', type=Path)
    parser.add_argument('--request-language', choices=REQUESTS, default='en',
                        help='Choose the language of the request while keeping the same English messages.')
    parser.add_argument('--reply-language', help='Append an explicit language preference to the ordinary request.')
    args = parser.parse_args()
    run(args.model, args.case, args.receipt, request_language=args.request_language, reply_language=args.reply_language)
