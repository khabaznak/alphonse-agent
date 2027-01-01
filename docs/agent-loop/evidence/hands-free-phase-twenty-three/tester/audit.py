"""Independent raw receipt, ledger and history comparisons across the offline panel."""
from collections import Counter
from pathlib import Path
import json,sys

panel=Path(sys.argv[1])
source=sys.argv[2]
old=json.loads(Path(sys.argv[3]).read_text())['cases']
for folder in map(Path,sys.argv[4:]):
    if not folder.is_absolute():
        folder=panel/folder
    totals=Counter()
    unique=set()
    for path in folder.glob('*/evidence.jsonl'):
        assert path.with_name('digest').read_text().strip()==source
        for line in path.read_text().splitlines():
            row=json.loads(line)
            name=row['test']
            assert name not in unique
            unique.add(name)
            assert all('error' not in c for c in row['calls'])
            for call in row['calls']:
                if call['role']=='standalone_reply':
                    assert set(call['evidence'])=={'owner_request'},name
                    passage=call['evidence']['owner_request']
                    assert passage and passage in row['offers'][call['turn']-1]['text'],name
                    totals['isolated_passages']+=1
            sent=row['sends']
            assert all(str(s['chat_id'])=='123' for s in sent)
            by_id={str(i):s['text'] for i,s in enumerate(sent,101)}
            owner_ids=[str(msg['message_id']) for msg in row['offers']]
            assert set(owner_ids)==row['receipts'].keys()
            delivered=[by_id.pop(row['receipts'][i]) for i in owner_ids]
            assert delivered==row['history'],name
            records=row['records']
            commits=[c['operation'] for c in row['commits']]
            assert len({rec['id'] for rec in records})==len(records)==commits.count('create')
            assert all(r['origin'] in owner_ids for r in records)
            states=[r['delivery'] or r['status'] for r in records]
            assert states.count('started_unconfirmed')==row['unconfirmed']
            alerts=list(by_id.values())
            for rec in records:
                if rec['delivery']=='provider_accepted':
                    assert rec['status']=='completed'
                    assert by_id.pop(rec['receipt'])==rec['text'],name
                else:
                    assert not rec['receipt']
            assert Counter(by_id.values())==Counter(rec['text'] for rec in records if rec['delivery']=='started_unconfirmed')
            if folder.name=='run':
                ref=old[name]
                for key,values in dict(commits=commits,records=states,offers=[o['text'] for o in row['offers']],alerts=alerts).items():
                    assert ref[key]==values, (name,key,ref[key],values)
            totals.update(cases=1,calls=len(row['calls']),offers=len(delivered),sends=len(sent))
            totals.update(states)
            totals.update(commits)
    if folder.name=='run':assert unique==set(old)
    cases=json.loads((folder/'summary.json').read_text())['cases']
    assert unique==set(cases)
    if folder.name=='run':
        for name,values in cases.items():
            if name.startswith('test_size.py'):
                expected=70 if 'parity_long' in name else 10
                assert values['replies']==['\n'.join(f'{n}. Volunteer welcome desk for room {n}.' for n in range(1,expected+1))]
                totals['long_results']+=1
        assert totals['long_results']==4
    print(folder.name,totals)
