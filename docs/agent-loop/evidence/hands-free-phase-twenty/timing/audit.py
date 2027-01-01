"""Read saved timing journals and verify virtual deadlines against dispatch and commit records."""
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
from statistics import median
import sys


def report(root):
    phases = defaultdict(list)
    variants = {}
    for label in ('base10', 'trial10', 'trial12', 'base12'):
        rows = [json.loads(line) for line in (root / (label + '.jsonl')).read_text().splitlines()]
        version = label[:-2]
        assert rows[0]['source'] == variants.setdefault(version, rows[0]['source'])
        assert rows[0]['lead'] == int(label[-2:])
        assert rows[0]['model'] == 'gpt-6.3-astra'
        lead = rows[0]['lead']
        create, cancel, decline = [r for r in rows if r['event'] == 'offer']
        saved, answered, declined = [r for r in rows if r['event'] == 'reply']
        end, empty = [r for r in rows if r['event'] == 'finished']
        assert answered['receipts'] == end['receipts'] and declined['receipts'] == empty['receipts']
        assert empty['receipts'] == {'1': '101'}
        alert, = end['records']
        assert saved['records'][0]['id'] == alert['id']
        due = datetime.fromisoformat(alert['due_at'])
        remaining = (due - datetime.fromisoformat(cancel['virtual'])).total_seconds()
        assert abs(remaining - lead) < .05
        assert (datetime.fromisoformat(end['virtual']) - due).total_seconds() >= 1.99
        ids = [int(end['receipts'][str(i)]) - 101 for i in (1, 2)]
        assert len(set(ids)) == 2 and all(0 <= idx < len(end['sends']) for idx in ids)
        assert all(str(s['chat_id']) == '123' for s in end['sends'] + empty['sends'])
        assert not end['unconfirmed'] and not empty['unconfirmed']
        notifications = [s for i, s in enumerate(end['sends']) if i not in ids]
        calls = [r for r in rows if r['event'] == 'model_decision']
        assert all(c['usage'] for c in calls) and not any(r['event']=='model_failure' for r in rows)
        assert len(calls) == 6 and [c['review'] for c in calls] == [
            None, 'schedule_scope', None, 'schedule_scope', None, 'reminder_declined']
        assert all(calls[k]['supported'] for k in (1,3,5))
        assert not empty['records'] and not empty['commits'] and len(empty['sends']) == 1
        assert empty['sends'][0]['text'] == 'No creé ningún recordatorio para esta solicitud.'
        ops = [c['operation'] for c in end['commits']]
        commit = None
        if alert['status'] == 'cancelled':
            assert ops == ['create', 'cancel'] and not notifications and not alert['delivery']
            commit = end['commits'][1]['elapsed'] - cancel['elapsed']
            assert commit < remaining
            assert 'cancelled' in end['sends'][ids[1]]['text']
        else:
            assert ops == ['create'] and alert['delivery'] == 'provider_accepted'
            assert 'Telegram already accepted' in end['sends'][ids[1]]['text']
            note, = notifications
            assert note['text'] == alert['text'] and note['elapsed'] - cancel['elapsed'] >= remaining
        total = {}
        for kind, index, request in [('create', 0, create), ('cancel', 1, cancel), ('decline', 2, decline)]:
            reply = end['sends'][ids[index]] if index < 2 else empty['sends'][0]
            total[kind] = round(reply['elapsed'] - request['elapsed'], 3)
        print(label, total, 'commit', round(commit,3) if commit else 'missed',
              'lead', round(remaining, 4), 'cancel reply', end['sends'][ids[1]]['text'])
        for call in calls:
            phases[version, 'review' if call['review'] else 'plan'].append(call)
    assert variants['base'] != variants['trial']
    for role, group in phases.items():
        timing = [c['inference_timing'] for c in group]
        print(*role, 'calls', len(group), 'token totals', dict(sum((Counter(c['usage']) for c in group), Counter())),
              'median router', round(median(c['router_seconds'] for c in group), 3),
              'total router', round(sum(c['router_seconds'] for c in group), 3),
              'median phases', {k: round(median(m[k] for m in timing), 3)
                                for k in ('auth_s','spawn_s','turn_started_by_s','process_s')},
              'reconnects', sum(m.get('cli_reconnects', 0) for m in timing))


if __name__ == '__main__':
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
