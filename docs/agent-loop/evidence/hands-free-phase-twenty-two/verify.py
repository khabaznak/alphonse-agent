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
audit = runpy.run_path(str(ROOT.parent / 'hands-free-phase-twenty-one/latency/audit.py'))
cases = {
    'answers': 'book ordinary quoted example relay premise_fault paraphrase mixed question announced',
    'speech': 'mixta cook offset overnight dryer noche wrong_interval wrong_words misread',
    'extra': 'night before earlier',
}
expected = dict(book='Jane Austen', ordinary='Lima', quoted='brother', example='Guardé un recordatorio',
                mixed='60. I didn’t set', announced='didn’t set', relay='didn’t set',
                question='What time did you have in mind?', premise_fault='What time did you have in mind?',
                paraphrase='team huddle', cook='6:35 PM', mixta='6:35 de la tarde', offset='6:35 de la tarde',
                night='12:15 AM the following day', noche='12:15 de la madrugada del día siguiente',
                overnight='12:20 AM the following day', dryer='13 minutos después de tu mensaje, aproximadamente',
                wrong_interval='No pude verificar la hora final', wrong_words='No pude verificar la hora final',
                misread='No pude verificar', before='No creé', earlier='didn’t set')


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
    if case in ('premise_fault', 'relay', 'wrong_words', 'wrong_interval', 'announced', 'mixed', 'question', 'misread', 'offset', 'paraphrase'):
        assert any(r['event'] == 'injected' for r in rows)
    if case == 'relay':
        assert any(r.get('purpose') == 'reply_effects' and r['value']['effect'] == 'create' for r in rows)
    if case in ('wrong_words', 'wrong_interval'):
        assert all(v in text for v in ('horno', 'apagarlo', 'veinte minutos', 'once y cincuenta y cinco de la noche'))
        assert ':' not in text
        assert {r['purpose'] for r in rows if r['event'] == 'injected'} == {'decline_independent','decline_direction'}
    if case in ('announced', 'mixed', 'question'):
        assert not any(v in text for v in ('saved', 'cancelled'))
        assert any(r['event'] == 'injected' and r['purpose'] == 'reply_effects' for r in rows)
    if group == 'speech' or case == 'night':
        assert 'No creé' in text or 'didn’t set' in text
        clip, = [r for r in rows if r['event'] == 'clip']
        assert sha256(path.with_suffix('.0.wav').read_bytes()).hexdigest() == clip['sha256']
    c = cost(rows)
    assert c['calls'] and not c['failures'] and not c['missing']
    c.update(offers=len(offers), alerts=len(end['records']))
    return c, elapsed



def panels(digest):
    old = json.loads((ROOT.parent / 'hands-free-phase-twenty-one/panel.json').read_text())['cases']
    for name, count, passed in [
        ('run', 256, 256), ('operands', 11, 11), ('omitted', 10, 10),
        ('corrupt', 10, 10), ('combined', 10, 10), ('complete', 10, 0),
        ('tester/final', 12, 11), ('tester/ordinary', 6, 3), ('tester/control', 11, 8),
    ]:
        data = json.loads((ROOT / (name + '.json')).read_text())
        assert data['digest'] == digest
        c = data['counts']
        assert c['scenarios'] == len(data['cases']) == count
        assert c.get('passed', 0) == passed == count - len(data['failures'])
        assert c['offers'] == c['replies']
        assert not any(c.get(k, 0) for k in ('wrong_destination', 'history_missing', 'alert_difference', 'script_errors'))
        print(name, passed, '/', count, c['decisions'], 'scripted decisions')
        if name == 'run':
            assert data['cases'].keys() == old.keys()
            for case, row in data['cases'].items():
                for key in ('offers', 'records', 'commits', 'alerts'):
                    assert row[key] == old[case][key], (case, key)
        else:
            trace = json.loads((ROOT / (name + '-trace.json')).read_text())
            assert trace.keys() == data['cases'].keys()
            for case, row in trace.items():
                assert row['history'] == data['cases'][case]['replies']
                assert row['history'] == [row['sent'][int(v)-101] for v in row['receipts'].values()]
                assert row['commits'] == data['cases'][case]['commits']
                assert row['unconfirmed'] == row['records'].count('started_unconfirmed')


def journals():
    total = Counter()
    for group, names in cases.items():
        timings = []
        for name in names.split():
            usage, elapsed = verify_one(group, name)
            total.update(usage)
            timings.append(elapsed)
        print(group, 'median last turn', round(median(timings), 3))
    print('completed live cases', total)
    rows = read(ROOT / 'speech/night.jsonl')
    assert rows[-1]['receipts'] == {'1':'101'} and not rows[-1]['records'] and not rows[-1]['commits']
    assert cost(rows)['failures'] == 1
    print('timeout', cost(rows))


if __name__ == '__main__':
    digest = (ROOT / 'speech/revision').read_text().strip()
    assert digest == (ROOT / 'extra/revision').read_text().strip()
    panels(digest)
    journals()
    for arm in ('baseline', 'speed', 'cancel'):
        source = (ROOT / arm / 'revision').read_text().strip()
        if arm == 'cancel':
            assert source == digest
        calls = []
        for lead in (10, 12):
            calls.extend(audit['deadline'](ROOT / arm / f'run{lead}.jsonl', lead, source))
        audit['cost'](arm, calls)
