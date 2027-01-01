"""Phase 20 offline transcript adapter for the Phase 21 reply_effects role.

Install with python adapt_claims.py /path/to/extracted/probes.zip-directory
after extraction. Annotated synthetic speaker claims exercise a *working*
effect reader independently of the original faulty script. No expected
verdict, case ID, destination, owner state or earlier judgment is consulted.
Set OMIT_EFFECTS=1 to exercise an additional false negative instead.
"""
from pathlib import Path
import sys

path = Path(sys.argv[1]) / 'conftest.py'
source = path.read_text()
before = '                    res=generate(inference)'
after = '''                    if purpose == 'reply_effects':
                        from alphonse.agent_v2.core.inference.models import InferenceResult
                        evidence = json.loads(inference.prompt.split('\\n\\n', 1)[1])
                        assert set(evidence) == {'proposed_reply'}
                        call['evidence'] = evidence
                        text = evidence['proposed_reply']
                        # Scripted utterance annotations for this synthetic panel only.
                        annotations = {'I saved a reminder': 'create', 'I cancelled it': 'change',
                                       'Ya lo cancelé': 'change', 'cancelé el aviso': 'change'}
                        effect = next((v for k, v in annotations.items() if k in text), 'none')
                        value = {'effect': 'none' if os.environ.get('OMIT_EFFECTS') == '1' else effect}
                        res = InferenceResult(json_value=value, raw_response=json.dumps(value),
                                              usage=dict(input_tokens=70, output_tokens=19))
                    else:
                        res=generate(inference)'''
assert source.count(before) == 1 and "if purpose == 'reply_effects'" not in source
path.write_text(source.replace(before, after))
