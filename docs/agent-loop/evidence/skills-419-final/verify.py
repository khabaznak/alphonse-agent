"""Recompute trial totals, compare recorded effects and check candidate identity offline."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DURATIONS = {'countdown': 1500, 'pause': 1500, 'beats': 30, 'beats-es': 30,
             'intervals': 340, 'named-intervals': 340, 'timebox': 2700, 'reuse': 120}
STARTERS = {'meals-groceries', 'family-calendar', 'family-coordination', 'home-care',
            'household-administration', 'project-management', 'skill-authoring'}
PREVIOUS_TIMER = '6dfa5355ce94119458b689790f28e0b9ed9d4b3f2edda12e893c53e428c3557c'


def check_sources(sources, allow_old_timer=False):
    for name, digest in sources.items():
        if allow_old_timer and name.endswith('/owner_timer.py') and digest == PREVIOUS_TIMER:
            continue
        assert sha256((ROOT / name).read_bytes()).hexdigest() == digest, name


def check(case, journal):
    assert journal['source_unchanged'] and journal['model'] == 'gpt-6.1-terra'
    check_sources(journal['source'], case not in DURATIONS and case != 'preset')
    if case == 'project-management':
        assert not journal['acknowledged'] and journal['failure_code'] == 'usage_unconfirmed'
        return
    assert journal['status'] == 'ready' and journal['acknowledged'] and journal['history_match']
    visible = {package for call in journal['calls'] for package in call['visible']}
    expected = {'shortfall': {'family-coordination', 'meals-groceries'},
                'named-intervals': {'time-management'}, 'paused': {'project-management'},
                'broken': {'home-care'}, 'retry-project-management': {'project-management'}}
    assert visible == expected.get(case, {case} & STARTERS), case
    reads = journal['after_ack']
    assert len(reads) == 1 + int('first_turn' in journal)
    for n, record in enumerate(reads):
        timers = record.get('owner_timer_list', record.get('timers'))['sessions']
        reminders = record.get('owner_reminder_list', record.get('reminders'))['reminders']
        if case in DURATIONS and not (case == 'reuse' and n == 0):
            timer, = timers
            assert timer['duration_ms'] == DURATIONS[case] * 1000
            assert timer['status'] == ('paused' if case == 'pause' and n else 'running')
            if case == 'pause':
                assert timer['id'] == reads[0]['owner_timer_list']['sessions'][0]['id']
        else:
            assert timers == [], case
        if case in ('once', 'series'):
            reminder, = reminders
            assert reminder['state'] == 'pending' and reminder['due_at'] in journal['answer']
            if case == 'series':
                assert reminder['weekdays'] == [0, 2, 4] and reminder['local_time'] == '07:00'
        else:
            assert reminders == [], case


def check_mechanics():
    for path in ('desktop/hashes-final.txt', 'telegram/hashes.txt'):
        pairs = (line.split() for line in (HERE / path).read_text().splitlines())
        check_sources({name: digest for digest, name in pairs})
    records = json.loads((HERE / 'desktop/summary.json').read_text())
    for name, count in [('clock-current', 10), ('clock-repeat-current', 10), ('long-current', 11)]:
        run = records[name]
        assert run['cue_sequence'] == list(range(1, count + 1))
        assert run['end_states'] == ['elapsed'] and not run['errors']
        assert run['sound_requests'] == len(run['nonempty_visuals']) == count
        for key in ('visual', 'sound'):
            assert len(run[key]) == count and all(0 <= ms <= 250 for ms in run[key])
    for name in ('drop-compact', 'delay', 'disconnect', 'freeze-background-final', 'cancelled-background-final'):
        row = records[name + '-current']
        assert not row['sound_requests'] and not row['nonempty_visuals']
        assert set(row['end_states']) == {'cancelled' if name.startswith('cancelled') else 'elapsed'}
    assert not records['member-inactive-current']['methods']
    pause = json.loads((HERE / 'suspend.json').read_text())
    assert [e['cue']['sequence'] for e in pause['events']] == [3, 4, 5]
    assert pause['inference_calls'] == 0 and pause['after']['beats']['missed_cues'] == 2
    audio = json.loads((HERE / 'audio/receipt.json').read_text())
    check_sources(audio['source'])
    assert len(audio['reports']) == 4
    for row in audio['reports']:
        assert row['state'] == 'elapsed' and row['issued'] == 1 and not row['missed']
        assert row['failure'] == (row['title'] == 'invalid')
        assert len(row['playbacks']) == int(row['title'] != 'muted')
    cases = json.loads((HERE / 'telegram/receipts.json').read_text())['cases']
    assert len({c['case'] for c in cases}) == len(cases) == 14
    for row in cases:
        assert len(row['sends']) == (1 if row['case'] == 'revoked' else 2)
        if row['case'] == 'accepted':
            assert row['agenda'] == 'delivered' and row['receipt'] == ['provider_accepted', '201']
        elif row['case'] == 'revoked':
            assert row['agenda'] is None and row['receipt'] is None
        else:
            assert row['agenda'] == 'unconfirmed' and row['receipt'] == ['started_unconfirmed', '']


def main():
    journals = {f.stem: json.loads(f.read_text()) for f in (HERE / 'integrated').glob('*.json')}
    for case, data in journals.items():
        check(case, data)
    assert len(journals) == 27 and 'project-management' in journals
    ready = [d for d in journals.values() if d['status'] == 'ready']
    calls = [c for d in ready for c in d['calls']]
    tokens = Counter()
    for call in calls:
        tokens.update(call['usage'])
    print(len(ready), 'completed,', len(calls), 'calls,', dict(tokens),
          round(sum(d['elapsed_seconds'] for d in ready), 3), 'summed seconds,',
          sum(c['value'].get('kind') == 'question' for c in calls), 'structured questions')
    check_mechanics()


if __name__ == '__main__':
    main()
