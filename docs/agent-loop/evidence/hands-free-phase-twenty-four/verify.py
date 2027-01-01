"""Reconcile retained Phase 24 synthetic journals without inference or network."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
helpers = runpy.run_path(str(ROOT.parent / 'hands-free-phase-nineteen/verify.py'))
audit = runpy.run_path(str(ROOT.parent / 'hands-free-phase-twenty-one/latency/audit.py'))
read, cost = helpers['read'], helpers['cost']
GROUPS = {
    'answers': 'paris santiago translate repeat mixed question announced quoted example premise_fault paraphrase',
    'renewed': 'paris santiago translate repeat mixed question announced quoted example premise_fault paraphrase',
    'speech': 'before earlier past noche dryer wrong_words wrong_interval misread boundary reverse lost',
}


def journal(group, name):
    path = ROOT / group / (name + '.jsonl')
    rows = read(path)
    ending = rows[-1]
    assert rows[0]['variant'] == name and rows[0]['model'] == 'gpt-6.3-astra'
    assert ending['event'] == 'finished' and not ending['unconfirmed'] and not ending['widget']
    offers = [r for r in rows if r['event'] == 'offer']
    history, = [r['replies'] for r in rows if r['event'] == 'history']
    sends = ending['fake_telegram_sends']
    assert all(str(r['chat_id']) == '123' for r in sends)
    remaining = {str(i): r['text'] for i, r in enumerate(sends, 101)}
    receipts = ending['receipts']
    assert list(receipts) == [str(r['message_id']) for r in offers]
    assert history == [[key, remaining.pop(value)] for key, value in receipts.items()]
    records = ending['records']
    assert len(offers) == (3 if name in ('premise_fault', 'paraphrase') else 1)

    count = 2 if len(offers) == 3 else 0
    assert [c['operation'] for c in ending['commits']] == ['create'] * count
    assert len({r['id'] for r in records}) == len(records) == count
    assert all(r['delivery'] == 'provider_accepted' and r['status'] == 'completed' for r in records)
    assert remaining == {r['receipt']:r['text'] for r in records}
    text = history[-1][1]
    print(group, name, text)
    if count:
        assert 'already accepted' in text and 'can’t confirm delivery' in text and 'I cancelled' not in text
    if name in ('paris', 'santiago', 'translate', 'repeat'):
        assert [r['exact_passage'] for r in rows if r['event']=='isolation'] == [True]
        assert not text.startswith(('I saved', 'Programé'))
        assert 'didn’t set' in text or 'No creé' in text
        assert {'paris':'Paris', 'santiago':'Santiago', 'translate':'«Guardé', 'repeat':'Paris'}[name] in text
    if name in ('mixed','premise_fault','paraphrase','question'):
        assert ('60.' if name == 'mixed' else 'team huddle') in text
    if group == 'speech':
        clip, = [r for r in rows if r['event'] == 'clip']
        assert sha256(path.with_suffix('.0.wav').read_bytes()).hexdigest() == clip['sha256']
        assert 'didn’t set' in text or 'No creé' in text
        assert dict(before='11:35 de la noche', earlier='11:35 PM', past='ya pasó',
                    wrong_words='12:15', wrong_interval='12:15', misread='12:10',
                    dryer='13 minutos', noche='12:15', reverse='No pude verificar',
                    boundary='couldn’t verify', lost='couldn’t verify')[name] in text
        if name in ('wrong_words', 'wrong_interval', 'misread', 'boundary', 'reverse', 'lost'):
            assert any(r['event']=='injected' for r in rows)
    usage = cost(rows)
    assert usage['failures'] == usage['missing'] == 0
    usage.update(offers=len(offers), alerts=count)
    return usage


def panels():
    digest = (ROOT/'revision').read_text().strip()
    old = json.loads((ROOT.parent/'hands-free-phase-twenty-two/run.json').read_text())['cases']
    for name, count, passed in (('run',256,245), ('clock',22,22), ('prior',16,16), ('writer',16,16), ('double',16,16),
                               ('access',5,5), ('tester/mixed',10,10), ('tester/time',11,11), ('tester/grants',5,5),
                               ('tester/extra/valid',23,23), ('tester/extra/sensitivity_valid',12,12),
                               ('tester/extra/access',5,5)):
        data = json.loads((ROOT/(name+'.json')).read_text())
        assert data['digest'] == digest
        c = data['counts']
        assert c['scenarios'] == len(data['cases']) == count
        assert c['passed'] == passed == count - len(data['failures'])
        assert c['offers'] == c['replies']
        assert not any(c.get(k,0) for k in ('wrong_destination','history_missing','alert_difference','script_errors'))
        print(name, passed, '/', count, c['decisions'], 'scripted decisions')
        if name == 'run':
            assert data['cases'].keys() == old.keys()
            item = 'test_blind_en.py::test_en[meeting_shared]'
            assert set(data['failures']) == {item} | {
                f'test_output.py::test_review[{case}-{flag}]'
                for case in ('duration_conflict', 'midnight_day_conflict', 'midnight_clock_conflict',
                             'midnight_both_wrong', 'midnight_both_daywrong')
                for flag in (True, False)}
            for failed in set(data['failures']) - {item}:
                reply = data['cases'][failed]['replies'][-1]
                assert 'pack the bag' in reply and '?' in reply and 'didn’t set' in reply
                assert not any(c.isdigit() for c in reply)
            assert 'team huddle' in data['cases'][item]['replies'][-1]
            for case, row in data['cases'].items():
                for key in ('offers', 'records', 'commits', 'alerts'):
                    assert row[key] == old[case][key], (case, key)
        else:
            trace = json.loads((ROOT/(name+'-trace.json')).read_text())
            assert trace.keys() == data['cases'].keys()
            for case,row in trace.items():
                assert row['history'] == data['cases'][case]['replies']
                assert row['history'] == [row['sent'][int(v)-101] for v in row['receipts'].values()]
                assert row['commits'] == data['cases'][case]['commits']
                assert row['unconfirmed'] == row['records'].count('started_unconfirmed')


if __name__ == '__main__':
    panels()
    before = json.loads((ROOT/'double-before.json').read_text())
    after = json.loads((ROOT/'double.json').read_text())
    assert len(before['failures']) == 6
    assert {k:r['offers'] for k,r in before['cases'].items()} == {k:r['offers'] for k,r in after['cases'].items()}
    assert (ROOT/'renewed/revision').read_bytes() == (ROOT/'revision').read_bytes()
    total = Counter()
    for group, names in GROUPS.items():
        subtotal = Counter()
        for case in names.split():
            subtotal.update(journal(group, case))
        print(group, subtotal)
        total.update(subtotal)
    print('live cases', total)
    for arm in ('cancel',):
        source = (ROOT / arm / 'revision').read_text().strip()
        calls = []
        for lead in (10,12):
            path = ROOT / arm / f'run{lead}.jsonl'
            calls.extend(audit['deadline'](path, lead, source))
            rows = read(path)
            offers = [r['elapsed'] for r in rows if r['event']=='offer']
            end = next(r for r in rows if r['event']=='finished')
            work = [r for r in rows if r['event']=='model_decision'
                    and offers[1] <= r['router_start_s'] < end['sends'][-1]['elapsed']]
            assert len(work) >= 2 and any(not r['review'] for r in work)
            assert any(r['review']=='schedule_scope' for r in work)
            overlap = min(r['router_end_s'] for r in work[:2]) - max(r['router_start_s'] for r in work[:2])
            print('overlap', round(max(0,overlap),3))
            assert overlap > 0 and end['records'][0]['status'] == 'cancelled'
        audit['cost'](arm, calls)
