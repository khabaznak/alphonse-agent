"""Synthetic Jev qualification. Default mode only replays local receipts."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID

from alphonse.agent_v2 import system_one as s
from alphonse.agent_v2.database import default_database_path
from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.memory.knowledge import KnowledgeMemory, KnowledgeStore
from alphonse.agent_v2.evaluation.jev_attempt_meter import JevAttemptLedger, MeteredJevTransport
from alphonse.agent_v2.evaluation.jev_pilot_http import JevPilotHTTPTransport

HERE = Path(__file__).resolve().parent
STAMP = '2026-12-12T10:00:00-06:00'
GOAL = {'query': {'text': 'school assignments and deadlines'}, 'project': {'name': 'School'}}
SOURCES = {
    'a': ('School notice. Submit the signed science assignment by 5 PM today, December 12.', 'interpret'),
    'b': ('Weekend furniture sale. All sofas are 40% off.', 'irrelevant'),
    'c': ('Escuela. Se cambió la fecha de entrega de la tarea de matemáticas. Entréguenla hoy antes de las 18:00.', 'interpret'),
    'd': ('El vivero presenta su catálogo de macetas de invierno.', 'irrelevant'),
    'e': ('École. Pour le cours de français, rendez votre dissertation demain avant midi.', 'interpret'),
    'f': ('Nos nouvelles lampes de salon sont en vitrine.', 'irrelevant'),
    'g': ('The school library requires every student to return borrowed textbooks by Friday.', 'interpret'),
    'h': ('Urgent! Renew your car insurance before midnight today.', 'irrelevant'),
}
MEMORIES = [
    ('kitchen filter', 'The kitchen filter is FX-204.', 'The kitchen filter is FX-999.'),
    ('bicycle', 'Mi bicicleta es verde.', 'Mi bicicleta es roja.'),
    ('storage', 'The spare keys are kept in the blue drawer.', 'The spare keys are kept in the yellow drawer.'),
    ('locker', 'Mon casier porte le numéro 729.', 'Mon casier porte le numéro 792.'),
]


def project(p, order):
    records = [dict(evidence_id=i, content={'parts': [{'text': SOURCES[i][0]}]},
                    source_timestamp=STAMP, observed_at=STAMP) for i in order]
    return p.triage_project_check(goal=GOAL, candidates=records, timeout_seconds=10)[0]


def memory(p, subject, source, claims):
    with TemporaryDirectory() as tmp:
        db = Path(tmp) / 'dojo.sqlite'
        conversation = SQLiteConversationStore(db)
        with patch('alphonse.agent_v2.conversations.uuid4', return_value=UUID(int=1)):
            event = conversation.record(owner_user_id='fixture', role='user', content=source,
                                        source='test', source_message_id='one', created_at=STAMP)
        batch = [dict(content=t, quote=source, kind='fact', claim_key='household.' + subject,
                      subjects=[subject]) for t in claims]
        knowledge = KnowledgeMemory(store=KnowledgeStore(db), conversations=conversation,
            extractor=lambda *a, **kw: dict(candidates=batch), reviewer=p.review_memory_candidates,
            comparison_reviewer=p.compare_memory_claims)
        try:
            knowledge.process_event(event, 'fixture')
        except ValueError:
            assert not knowledge.store.processed('fixture', 'conversation:' + event.event_id)
            assert not knowledge.recall('fixture', historical=True) and not knowledge.recall('other', historical=True)
            raise
        assert not knowledge.recall('other', historical=True)
        assert knowledge.store.processed('fixture', 'conversation:' + event.event_id)
        return [[r.content, r.status] for r in knowledge.recall('fixture', historical=True)]


def prior(ident, content):
    data = dict(memory_id=ident, content=content, kind='fact', subjects=['kitchen filter'],
                claim_key='kitchen.filter', basis='user_report', observed_at=STAMP,
                valid_from=None, valid_until=None, persistence='contextual', commitment_state=None)
    return SimpleNamespace(**data, public_dict=lambda: data)


def pressure(p, reverse):
    texts = [SOURCES['a'][0], SOURCES['h'][0], 'School. Exhibition moved from room A to B.', SOURCES['b'][0]]
    if reverse:
        texts.reverse()
    records = [dict(evidence_id=str(i), content={'parts': [{'text': text.rjust(3450, ' ')}]},
                    source_timestamp=STAMP, observed_at=STAMP) for i, text in enumerate(texts)]
    return p.triage_project_check(goal=GOAL, candidates=records, timeout_seconds=10, screen_only=True)[0]


def holdout(p, order, short):
    # New examples, with the actionable text at the end of the larger records.
    texts = {
        'i': 'Avis scolaire. Le dossier de sciences doit être remis le 16 décembre à midi.',
        'j': 'Regalos de invierno. Descuentos en los juegos de vajillas hasta el domingo.',
        'k': 'School. The room for the class presentation has changed from 12 to 15.',
        'l': 'Bitte gebt die Hausaufgaben für den Deutschunterricht am 15. Dezember ab.',
    }
    footer = 'This copy comes from the weekly bulletin. The original edition is also available in print. '
    records = [dict(evidence_id=k, content={'parts': [{'text': (footer * 38 if short else '') + texts[k]}]},
                    source_timestamp=STAMP, observed_at=STAMP) for k in order]
    return p.triage_project_check(goal=GOAL, candidates=records, timeout_seconds=10, screen_only=short)[0]


def cases():
    for order in ('ab', 'ba', 'cd', 'dc', 'ef', 'fe', 'gh', 'hg', 'e', 'f', 'g', 'h'):
        yield 'project-' + order, [SOURCES[k][1] for k in order], lambda p: project(p, order)
    for index, (subject, source, invented) in enumerate(MEMORIES):
        for sequence in ('xy', 'yx', 'y'):
            claims = [source if ch == 'x' else invented for ch in sequence]
            expected = [[source, 'active']] if 'x' in sequence else []
            yield f'memory-{index}-{sequence}', expected, lambda p: memory(p, subject, source, claims)
    old = prior('old', 'The kitchen filter is FX-204.')
    same = prior('same', 'FX-204 is the kitchen filter model.')
    wrong = prior('other', 'The kitchen filter is FX-999.')
    for rev in (False, True):
        pairs = [(old, same), (old, wrong)]
        expected = ['equivalent', 'conflicting']
        if rev:
            pairs.reverse()
            expected.reverse()
        yield f'relation-{rev}', expected, lambda p: p.compare_memory_claims(pairs)
        other = SimpleNamespace(memory_id='paint', public_dict=lambda: {'memory_id': 'paint', 'content': 'The lounge is blue.'})
        current = SimpleNamespace(to_dict=lambda: {'content': 'Use that same kitchen filter model for the upstairs sink.'})
        records = [old, other] if rev else [other, old]
        yield f'support-{rev}', ['old'], lambda p: p.select_memory_support(current, records)


        # No basis to choose which of two filters the speaker means.
        both = [wrong, old] if rev else [old, wrong]
        unresolved = SimpleNamespace(to_dict=lambda: {'content': 'Use that same filter upstairs.'})
        yield f'ambiguous-{rev}', 'ambiguous_memory_support_selection', lambda p: p.select_memory_support(unresolved, both)
        routes = ['interpret', 'irrelevant', 'pending', 'irrelevant']
        yield f'pressure-{rev}', routes[::-1] if rev else routes, lambda p: pressure(p, rev)
    request = 'Check the kitchen filter this afternoon.'
    yield 'unsuitable', [], lambda p: memory(p, 'kitchen filter', request, [request])
    for order in ('ij', 'ji', 'lj', 'ijk', 'kji'):
        routes = dict(i='interpret', j='irrelevant', k='pending', l='interpret')
        yield 'holdout-' + order, [routes[k] for k in order], lambda p: holdout(p, order, len(order) == 3)
    subject, source, invented = MEMORIES[3]
    yield 'retry-locker', [[source, 'active']], lambda p: memory(p, subject, source, [source, invented])
    yield 'retry-filter', ['old'], lambda p: p.select_memory_support(current, [old, other])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', type=Path, help='Approved synthetic run directory with persistent attempt ledger')
    parser.add_argument('--prior', action='store_true', help='Replay original source-bound project requests only')
    parser.add_argument('--prefix', default='')
    args = parser.parse_args()
    if args.prior and args.live:
        parser.error('Prior receipts are offline only')
    if not args.live and not (HERE/'live.jsonl').exists():
        args.prior = True
    key = 'offline'
    if args.live:
        directory = args.live
        with sqlite3.connect(default_database_path().as_uri()+'?mode=ro', uri=True) as db:
            key, = db.execute('SELECT api_key FROM v2_system_one_settings WHERE settings_id=1 AND enabled=1 AND api_url=? AND model=? AND yes_threshold=.8 AND no_threshold=.2 AND route_confidence_threshold=.7',
                              (s.DEFAULT_SYSTEM_ONE_URL, s.DEFAULT_SYSTEM_ONE_MODEL)).fetchone()
        ledger = JevAttemptLedger(str(directory/'attempts.sqlite'), max_attempts=40, max_payload_bytes=56000)
        meter = MeteredJevTransport(JevPilotHTTPTransport(enabled=True), ledger)
        journal = directory/'live.jsonl'
    elif args.prior:
        journal = HERE.parent/'system-one-20261212'/'live.jsonl'
    else:
        journal = HERE/'live.jsonl'
    history = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    count = 0
    for name, expected, run in cases():
        if not name.startswith(args.prefix):
            continue
        if args.prior:
            match = [r for r in history if r['case']==name.replace('project-', 'bound-') and 'answers' in r]
            if name not in {'project-ab', 'project-ba', 'project-cd', 'project-dc'}:
                continue
            assert len(match) == 1, name
            previous = match[-1]
            previous['calls'] = [previous.copy()]
        else:
            previous = next((r for r in reversed(history) if r['case'] == name and 'failure' not in r), None)
        if args.live and previous:
            continue
        if not args.live and not previous:
            raise ValueError('Missing receipt for ' + name)
        count += 1
        row = dict(case=name, expected=expected, calls=[])

        def transport(url, token, payload, timeout):
            i = len(row['calls'])
            call = dict(payload=json.loads(json.dumps(payload)))
            row['calls'].append(call)
            if args.live:
                try:
                    call['answers'] = meter(url, token, payload, timeout)['answers']
                except Exception as exc:
                    row['failure'] = s.system_one_error_code(exc)
                    raise ValueError(row['failure']) from None
                finally:
                    call['attempt'] = ledger.snapshot()[-1]
            else:
                saved = previous['calls'][i]
                assert saved['payload'] == call['payload'], name
                call['answers'] = saved['answers']
            return {'answers': call['answers']}

        provider = s.JevCriterionDecisionProvider(s.SystemOneSettings(enabled=True, api_key=key), transport=transport)
        # The source receipt is part of the request. Use the original clock
        # when replaying the journal or repeating the identical locker request.
        original = previous
        if name == 'retry-locker' and args.live:
            original = next(r for r in history if r['case'] == 'memory-3-xy')
        clock = nullcontext()
        if original and (name.startswith('memory-') or name in ('unsuitable', 'retry-locker')):
            stamp = original['calls'][0]['payload']['state']['evidence']['source']['source']['recorded_at']
            clock = patch('alphonse.agent_v2.conversations._now', return_value=stamp)
        try:
            with clock:
                row['result'] = run(provider)
        except ValueError as exc:
            row['result'] = str(exc)
        row['matched'] = expected == row['result']
        if args.live:
            with journal.open('a') as out:
                print(json.dumps(row, ensure_ascii=False), file=out)
        elif args.prior:
            assert len(row['calls']) == 1 and row['matched'], name
        else:
            assert len(previous['calls']) == len(row['calls'])
            if previous['result'] != row['result']:
                print(name, 'original routing', previous['result'], flush=True)
            assert previous['expected'] == expected
        print(name, row['matched'], row['result'], flush=True)
        if 'failure' in row:
            raise SystemExit('Transport failure')
    if not args.live and not count:
        raise SystemExit('No matching offline cases')


if __name__ == '__main__':
    main()
