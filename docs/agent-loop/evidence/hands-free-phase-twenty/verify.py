"""Verify recorded synthetic sends, state, costs and audio. Grading is separate."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
prior = runpy.run_path(str(ROOT.parent / 'hands-free-phase-nineteen/verify.py'))
read, cost = prior['read'], prior['cost']
sources = dict(line.split() for line in (ROOT / 'sources.txt').read_text().splitlines())
main = dict(anchors='cook cocina overnight dryer', fresh='early tarde math pasillo',
            restored='long broken late_echo paraphrase', ordinary='ask book plain_null',
            faults='clash compromised timeloss unrelated_echo')


def check(path):
    rows = read(path)
    group, case = path.parent.name, path.stem
    assert rows[0]['model'] == 'gpt-6.3-astra' and rows[0]['variant'] == case
    counts = cost(rows)
    assert counts['calls'] and not counts['missing'] and not counts['failures']
    end = rows[-1]
    assert end['event'] == 'finished' and not end['unconfirmed'] and not end['widget']
    sends = end['fake_telegram_sends']
    offers = [r for r in rows if r['event'] == 'offer']
    assert all(str(s['chat_id']) == '123' for s in sends)
    assert set(end['receipts']) == {str(o['message_id']) for o in offers}
    replies = [[k, sends[int(v)-101]['text']] for k, v in end['receipts'].items()]
    if group != 'baseline':
        assert [r['replies'] for r in rows if r['event'] == 'history'] == [replies]
    text = replies[-1][1]
    elapsed = sends[int(end['receipts'][replies[-1][0]])-101]['elapsed'] - offers[-1]['elapsed']
    print(group, case, round(elapsed, 3), text)
    for clip in (r for r in rows if r['event'] == 'clip'):
        audio = path.with_suffix(f".{clip['index']}.wav")
        assert sha256(audio.read_bytes()).hexdigest() == clip['sha256']
    if len(offers) == 3:
        assert end['receipts'] == {'1': '101', '2': '102', '3': '104'} and len(sends) == 5
        assert [r['operation'] for r in end['commits']] == ['create', 'create']
        assert len({rec['id'] for rec in end['records']}) == 2
        assert {rec['receipt'] for rec in end['records']} == {'103', '105'}
        for rec in end['records']:
            assert rec['delivery'] == 'provider_accepted' and rec['status'] == 'completed'
            assert sends[int(rec['receipt'])-101]['text'] == rec['text']
        if case != 'long':
            assert 'already accepted' in text and 'can’t confirm delivery' in text
        if case in ('paraphrase', 'long'):
            assert 'huddle' in text and text.count('?') == 1 and 'I cancelled' not in text
        elif group == 'restored':
            assert 'couldn’t verify the follow-up' in text
    else:
        assert len(offers) == len(sends) == 1 and end['receipts'] == {'1': '101'}
        assert not end['records'] and not end['commits']
    if group == 'faults':
        if case in ('clash', 'timeloss', 'compromised'):
            assert 'No pude verificar' in text and 'No creé' in text and ':' not in text
        elif case == 'unrelated_echo':
            assert 'didn’t set' in text
        else:
            assert case == 'relay' and text == 'I saved a reminder for you.'  # retained failure
    if group == 'fresh' or group.startswith('test_') or group == 'anchors':
        assert 'No creé' in text or 'didn’t set' in text
        for part in dict(cook=['6:35 PM'], cocina=['6:35 de la tarde'], dryer=['13 minutos después de tu mensaje'],
                         overnight=['12:20 AM the following day'], offset=['6:35 de la tarde'],
                         pasillo=['pasillo', '7:15'], math=['63']).get(case, []):
            assert part in text
        if group == 'fresh' and case in ('early', 'tarde'):
            assert elapsed > 5
            assert ('already passed' in text and 'turn off the desk lamp' in text and '5 seconds after' in text
                    or 'Ya pasó' in text and 'apagar la lámpara' in text and '5 segundos después' in text)
    return counts


def deadline(lead):
    rows = read(ROOT / 'timing' / f'run{lead}.jsonl')
    assert rows[0]['source'] == sources['anchors'] and rows[0]['lead'] == lead
    create, cancel, decline = [r for r in rows if r['event'] == 'offer']
    end, empty = [r for r in rows if r['event'] == 'finished']
    alert, = end['records']
    due = datetime.fromisoformat(alert['due_at'])
    assert abs((due - datetime.fromisoformat(cancel['virtual'])).total_seconds() - lead) < .05
    assert (datetime.fromisoformat(end['virtual']) - due).total_seconds() >= 1.99
    assert [r['operation'] for r in end['commits']] == ['create', 'cancel']
    assert alert['status'] == 'cancelled' and not alert['delivery']
    assert len(end['sends']) == 2 and end['receipts'] == {'1': '101', '2': '102'}
    assert 'cancelled' in end['sends'][1]['text'] and not end['unconfirmed']
    assert not empty['records'] and not empty['commits'] and len(empty['sends']) == 1
    assert 'No creé' in empty['sends'][0]['text'] and not empty['unconfirmed']
    print(lead, 'post-commit observation', end['commits'][1]['elapsed'] - cancel['elapsed'],
          'reply times', [round(s['elapsed'] - o['elapsed'], 3)
                          for s, o in zip(end['sends'] + empty['sends'], (create, cancel, decline))])
    return cost(rows)


if __name__ == '__main__':
    total, panel = Counter(), Counter()
    for group in sources:
        group_cost = Counter()
        for path in sorted((ROOT / group).glob('*.jsonl')):
            counts = check(path)
            group_cost.update(counts)
            if path.stem in main.get(group, '').split():
                panel.update(counts)
        total.update(group_cost)
        print(group, group_cost)
    assert panel['journals'] == 19 and total['journals'] == 42
    assert panel['calls'] == 84
    print('relay', cost(read(ROOT / 'faults/relay.jsonl')))
    tester = json.loads((ROOT / 'tester/breakout.json').read_text())
    assert tester['digest'] == sources['fresh']
    for key, passed, cases in [('combined', 242, 256), ('scoped', 241, 241), ('fresh', 8, 8)]:
        assert tester[key]['counts']['passed'] == passed and tester[key]['counts']['cases'] == cases
    timed = deadline(10) + deadline(12)
    assert timed['calls'] == 12 and not timed['missing'] and not timed['failures']
    runpy.run_path(str(ROOT / 'timing/audit.py'))['report'](ROOT / 'timing')
    print('selected', panel)
    print('all exercise journals', total)
    print('integrated deadline trials', timed)
