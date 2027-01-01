"""Check retained independent replays. Failures under simultaneous interpretation faults are preserved."""
import json
from pathlib import Path

here=Path(__file__).resolve().parent
def load(label):
    return json.loads((here/(label+'.json')).read_text())
def check(label, expected, failures):
    summary=load(label)
    cases=summary['cases']
    traces=load(label+'-trace')
    assert len(cases)==expected and set(cases)==set(traces)
    assert len(summary['failures'])==failures
    for name, data in cases.items():
        t=traces[name]
        assert t['history']==data['replies']==[t['sent'][int(k)-101] for k in t['receipts'].values()]
        assert t['commits']==data['commits'] and t['records']==data['records']
        assert [c['role'] for c in t['calls']]==data['roles']
        assert len(t['sent'])==len(t['history'])+len(data['alerts'])
        if label.startswith('operands'):
            assert not data['commits'] and not data['records'] and not data['alerts']
    print(label,summary['digest'],summary['counts'])
    return summary

if __name__=='__main__':
    initial=check('selected',95,0)
    original=check('operands',11,5)
    final=check('selected-final',95,0)
    extended=check('operands-final',11,2)
    assert initial['digest']==original['digest'] and final['digest']==extended['digest']
    assert initial['digest']!=final['digest']
    assert set(initial['cases'])==set(final['cases'])==set((here/'selected.txt').read_text().splitlines())
    assert set(original['cases'])==set(extended['cases'])
    assert set(extended['failures']) < set(original['failures'])
    assert {k.split('[')[1].split('-')[0] for k in extended['failures']}=={'wrong_words','wrong_interval'}
    for name, data in final['cases'].items():
        for key in ('roles','records','alerts','commits','widget','offers','ok'):
            assert data[key]==initial['cases'][name][key],(name,key)
