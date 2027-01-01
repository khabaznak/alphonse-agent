"""Reconcile retained Phase 23 synthetic journals without inference or network."""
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
    'speech': 'before earlier past noche dryer wrong_words wrong_interval misread boundary reverse lost',
    'recheck': 'mixed question premise_fault',
    'retry': 'paraphrase',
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
    timeout = group == 'answers' and name == 'paraphrase'
    count = (1 if timeout else 2) if len(offers) == 3 else 0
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
        assert {'paris':'Paris', 'santiago':'Santiago', 'translate':'«Guardé', 'repeat':'couldn’t verify'}[name] in text
    if group in ('recheck', 'retry'):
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
    assert usage['failures'] == usage['missing'] == int(timeout)
    usage.update(offers=len(offers), alerts=count)
    return usage


def panels():
    digest = (ROOT/'recheck/revision').read_text().strip()
    assert digest == (ROOT/'retry/revision').read_text().strip()
    old = json.loads((ROOT.parent/'hands-free-phase-twenty-two/run.json').read_text())['cases']
    for name, count, passed in (('run',256,255), ('clock',22,22), ('prior',16,16), ('writer',16,2),
                               ('access',5,5), ('tester/mixed',10,4), ('tester/time',11,9), ('tester/grants',5,5)):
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
            item, = data['failures']
            assert item == 'test_blind_en.py::test_en[meeting_shared]'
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
    total = Counter()
    for group, names in GROUPS.items():
        for case in names.split():
            total.update(journal(group, case))
    print('live cases', total)
    for arm in ('baseline', 'parallel', 'fallback'):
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
            assert (overlap > 0) == (arm != 'baseline')
        audit['cost'](arm, calls)
