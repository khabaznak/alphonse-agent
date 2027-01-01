"""Retain disposable source decisions and provider comparisons without grant IDs."""
from pathlib import Path
import json,sys,collections

for directory in map(Path,sys.argv[1:]):
    observations = {}
    for path in sorted(directory.glob('*/evidence.jsonl')):
        for line in path.read_text().splitlines():
            row=json.loads(line)
            sends=row['sends']
            assert all(str(s['chat_id'])=='123' for s in sends)
            ordered=[sends[int(index)-101]['text'] for index in row['receipts'].values()]
            assert ordered==row['history']
            assert len(ordered)==len(row['offers'])
            alerts=collections.Counter(s['text'] for s in sends)-collections.Counter(ordered)
            records=row['records']
            assert alerts==collections.Counter(r['text'] for r in records if r['delivery'])
            assert sum(r['delivery']=='started_unconfirmed' for r in records)==row['unconfirmed']
            assert sum(c['operation']=='create' for c in row['commits'])==len(records)
            for call in row['calls']:
                assert not call.get('error')
                args=call.get('value',{}).get('arguments') or {}
                if 'reminder_grant' in args: args['reminder_grant']='[synthetic version omitted]'
            assert row['test'] not in observations
            observations[row['test']]=dict(calls=row['calls'],history=row['history'],
                receipts=row['receipts'],sent=[s['text'] for s in sends],
                grants=[r['status'] for r in row['fixture']],
                records=[r['delivery'] or r['status'] for r in records],
                commits=[c['operation'] for c in row['commits']],unconfirmed=row['unconfirmed'])
    assert set(observations)==set(json.loads((directory/'summary.json').read_text())['cases'])
    (directory/'trace.json').write_text(json.dumps(observations,ensure_ascii=False,indent=2)+'\n')
    print(directory.name,len(observations),'ordered history entries and alert counts verified')
