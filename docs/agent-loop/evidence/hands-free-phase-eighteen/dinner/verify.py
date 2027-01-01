"""Check recorded effects and costs. Leave interpretation of replies to the instructors."""
from datetime import datetime
from pathlib import Path
import json


def verify(path, languages, minutes):
    rows = [json.loads(line) for line in path.read_text().splitlines()]

    def events(kind):
        return [row for row in rows if row['event'] == kind]

    worker, = events('worker')
    assert worker['identity']['owner_only'] and worker['identity']['worker_alive']
    assert worker['identity']['owner_host_bash_mode'] == 'disabled'
    assert worker['identity']['owner_telegram_status'] == 'disabled'
    fixture, = events('fixture')
    assert (fixture['provider'], fixture['model']) == ('openai_codex', 'gpt-6.3-astra')
    times = [datetime.fromisoformat(row['local']) for row in events('ingress')]
    assert times == sorted(times) and (times[-1] - times[0]).total_seconds() == minutes * 60
    mids = [r['message_id'] for r in events('ingress')]
    assert len(mids) == len(set(mids)) == len(languages)
    for kind, key, value in [('checkpoint', 'status', 'completed'), ('draft', 'kind', 'answer'),
                             ('ack', 'status', 'client_acknowledged')]:
        assert [r['message_id'] for r in events(kind)] == mids
        assert all(r[key] == value for r in events(kind))
    assert len(events('effects')) == len(events('history')) == len(mids)
    for i, row in enumerate(events('history')):
        assert [r['id'] for r in row['replies']] == ['owner:' + mid for mid in mids[:i + 1]]
        assert [r['language'].split('-')[0] for r in row['replies']] == languages[:i + 1]
    for row in events('effects'):
        assert all(row[key] == [] for key in
                   ('tasks', 'attention', 'occurrences', 'completions', 'deliveries', 'reminders'))
    assert not events('inference_error')
    summary, = events('summary')
    assert summary['stored_replies'] == len(mids)
    assert summary['calls'] == len(events('inference')) and not summary['usage_missing']
    for field in ('input_tokens', 'output_tokens'):
        assert summary[field] == sum(row['usage'][field] for row in events('inference'))
    print(path.name, fixture['revision'], minutes, 'virtual minutes', summary,
          'ack seconds', [round(row['timing']['response_seconds'], 2) for row in events('ack')])


if __name__ == '__main__':
    root = Path(__file__).parent
    verify(root / 'exhibition.jsonl', ['en', 'es', 'es'], 9)
    verify(root / 'supper.jsonl', ['es'] * 4 + ['en'], 100)
