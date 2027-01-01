"""Add temporal relation annotations to a disposable Phase 22 harness.
The older fixtures do not supply independently calculated target clocks.
Leave those blank and retain the original cropped Spanish reversal as an
omitted-relation fault. New paired reversal cases exercise both signs.
"""
from pathlib import Path
import sys

path = Path(sys.argv[1]) / 'conftest.py'
data = path.read_text()
before = "                    call.update(value=res.json_value)"
after = """                    if purpose in ('decline_independent', 'decline_direction'):
                        from dataclasses import replace
                        v = dict(res.json_value)
                        request_text = json.loads(inference.prompt.split('\\n\\n', 1)[1])['owner_request']
                        connective = ''
                        if v.get('clock_quote') and v.get('duration_quote'):
                            connective = next((k for k in ('later', 'después', 'En')
                                               if ' '+k in request_text), '')
                        v.update(relation='after' if connective else '', relation_quote=connective,
                                 reference='started' if connective else '')
                        if purpose == 'decline_direction':
                            v.update(target_check='')
                        res = replace(res, json_value=v, raw_response=json.dumps(v, ensure_ascii=False))
                    call.update(value=res.json_value)"""
assert data.count(before) == 1
path.write_text(data.replace(before, after))
