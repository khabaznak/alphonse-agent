"""Verify observed replies, activity, ledger, captures and usage without network or inference."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import median

ROOT = Path(__file__).resolve().parent
helpers = runpy.run_path(str(ROOT.parent / 'hands-free-phase-nineteen/verify.py'))
read, cost = helpers['read'], helpers['cost']
cases = {
    'checks': 'book ordinary quoted empty math ask relay premise_fault paraphrase',
    'live': 'mixta cocina cook offset clock_fault misread medianoche overnight dryer',
}
expected = dict(book='Jane Austen', ordinary='Lima', quoted='brother', math='63', ask='?',
                cook='6:35 PM', mixta='6:35 de la tarde', cocina='6:35 de la tarde', offset='6:35 de la tarde',
                medianoche='12:15 de la madrugada del día siguiente', overnight='12:20 AM the following day',
                dryer='13 minutos después de tu mensaje', clock_fault='12:15 AM the following day',
                misread='No pude verificar', empty='didn’t set', relay='didn’t set',
                premise_fault='couldn’t verify the follow-up', paraphrase='team huddle')


def verify_one(group, case):
    path = ROOT / group / (case + '.jsonl')
    rows = read(path)
    assert rows[0]['variant'] == case and rows[0]['model'] == 'gpt-6.3-astra'
    end = rows[-1]
    assert end['event'] == 'finished' and not end['unconfirmed'] and not end['widget']
    offers = [r for r in rows if r['event'] == 'offer']
    assert set(end['receipts']) == {str(o['message_id']) for o in offers}
    sends = end['fake_telegram_sends']
    assert all(str(s['chat_id']) == '123' for s in sends)
    history, = [r['replies'] for r in rows if r['event'] == 'history']
    assert history == [[k, sends[int(v)-101]['text']] for k, v in end['receipts'].items()]
    text = history[-1][1]
    elapsed = sends[int(end['receipts'][history[-1][0]])-101]['elapsed'] - offers[-1]['elapsed']
    print(group, case, round(elapsed, 3), text)
    assert expected[case] in text
    if len(offers) == 3:
        assert end['receipts'] == {'1': '101', '2': '102', '3': '104'} and len(sends) == 5
        assert [c['operation'] for c in end['commits']] == ['create', 'create']
        assert len({r['id'] for r in end['records']}) == len(end['records']) == 2
        assert {r['receipt'] for r in end['records']} == {'103', '105'}
        for rec in end['records']:
            assert rec['delivery'] == 'provider_accepted' and rec['status'] == 'completed'
            assert sends[int(rec['receipt'])-101]['text'] == rec['text']
        assert 'already accepted' in text and 'can’t confirm delivery' in text and 'I cancelled' not in text
    else:
        assert len(offers) == len(sends) == 1 and end['receipts'] == {'1': '101'}
        assert not end['records'] and not end['commits']
    if case in ('premise_fault', 'relay', 'clock_fault', 'misread', 'offset', 'paraphrase'):
        assert any(r['event'] == 'injected' for r in rows)
    if case == 'relay':
        assert any(r.get('purpose') == 'reply_effects' and r['value']['effect'] == 'create' for r in rows)
    if group == 'live':
        assert 'No creé' in text or 'didn’t set' in text
        clip, = [r for r in rows if r['event'] == 'clip']
        assert sha256(path.with_suffix('.0.wav').read_bytes()).hexdigest() == clip['sha256']
    c = cost(rows)
    assert c['calls'] and not c['failures'] and not c['missing']
    c.update(offers=len(offers), alerts=len(end['records']))
    return c, elapsed


def scripted():
    baseline, panel, missed = [json.loads((ROOT / (n + '.json')).read_text())
                               for n in ('baseline', 'panel', 'omissions')]
    failures = set((ROOT / 'fourteen.txt').read_text().splitlines())
    assert set(baseline['failures']) == failures and len(failures) == 14
    assert not panel['failures'] and failures <= panel['cases'].keys()
    assert set(missed['failures']) == {f for f in failures if 'midnight' not in f}
    for report, count in ((baseline, 14), (panel, 256), (missed, 10)):
        c = report['counts']
        assert c['scenarios'] == len(report['cases']) == count
        assert c['offers'] == c['replies'] and c['history_missing'] == c['wrong_destination'] == 0
        assert c['script_errors'] == c['alert_difference'] == 0
        print(report['digest'][:8], c)
    assert panel['counts']['passed'] == 256
    runpy.run_path(str(ROOT / 'tester/audit.py'), run_name='__main__')
    for name in ('selected-final', 'operands-final'):
        summary = json.loads((ROOT / 'tester' / (name + '.json')).read_text())
        print(name, summary['digest'][:8], summary['counts'])


if __name__ == '__main__':
    scripted()
    audit = runpy.run_path(str(ROOT / 'latency/audit.py'))
    audit['audit'](ROOT / 'latency')
    digest = (ROOT / 'live/source.txt').read_text().strip()
    assert digest == json.loads((ROOT / 'tester/selected-final.json').read_text())['digest']
    deadline_calls = []
    for lead in (10, 12):
        deadline_calls.extend(audit['deadline'](ROOT / 'cancel' / f'run{lead}.jsonl', lead, digest))
    audit['cost']('integrated deadlines', deadline_calls)
    total = Counter()
    for group, names in cases.items():
        timings = []
        count = Counter()
        for name in names.split():
            usage, elapsed = verify_one(group, name)
            count.update(usage)
            timings.append(elapsed)
        print(group, count, 'median last-turn latency', round(median(timings), 3))
        total.update(count)
    print('integrated journals', total)
