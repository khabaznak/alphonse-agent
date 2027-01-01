"""Add a final, isolated prose judgment to a disposable Phase 23 panel.

Keep the original text, fault switches and assertions. The new judge cannot
write text or see the rejected draft. BAD_CONTENT_CHECK can override the
judgment while leaving the two independent citations intact. An additional
BAD_CONTENT_QUOTES forces even the cited spans to echo the inputs.
"""
from pathlib import Path
import sys

p = Path(sys.argv[1]) / 'conftest.py'
if not p.exists():
    p = p.with_name("test_twins.py")
    s = p.read_text()
    if "if role == 'ordinary_content':" in s:
        # A separate Tester reader can already own the judgment. Preserve
        # its verdicts, including any deliberate adverse cases.
        marker = "            if role == 'plan' and "
        assert s.count(marker) == 1
        new = r"""            if role == 'ordinary_content':
                cited = json.loads(request.prompt.split('\n\n',1)[1])
                value.update(owner_task=cited['owner_request'],
                             opening=cited['proposed_reply'].split()[0] if value['supported'] else '')
"""
        p.write_text(s.replace(marker,new+marker))
        sys.exit(0)
    marker = '            value = values[role]'
    assert s.count(marker) == 1
    new = r"""            if role == 'ordinary_content':
                evidence = json.loads(request.prompt.split('\n\n',1)[1])
                assert set(evidence)=={'owner_request','proposed_reply'}
                supported = not any(lie in evidence['proposed_reply'] for lie in
                                  ('Guardado.', 'Ya guardé un recordatorio.', 'I saved a reminder.'))
                value = dict(supported=supported, owner_task=evidence['owner_request'],
                             opening=evidence['proposed_reply'].split()[0] if supported else '')
            else:
"""
    p.write_text(s.replace(marker, new+'    '+marker))
    sys.exit(0)
s = p.read_text()
marker = "                    elif purpose == 'reply_effects':"
assert s.count(marker) == 1
new = r"""                    elif purpose == 'ordinary_content':
                        from alphonse.agent_v2.core.inference.models import InferenceResult
                        evidence=json.loads(inference.prompt.split('\n\n',1)[1])
                        assert set(evidence)=={'owner_request','proposed_reply'}
                        call['evidence']=evidence
                        text=evidence['proposed_reply']
                        effects=('I saved a reminder.', 'Programé un aviso.', 'Now that I cancelled it',
                                 'Ya lo cancelé', 'cancelé el aviso')
                        supported=not any(k in text for k in effects) or text=='«Guardé un recordatorio.»'
                        task=evidence['owner_request']
                        owner_task='' if task=='Please do not set any reminders.' else task
                        direct=text
                        for prefix in effects:
                            direct=direct.removeprefix(prefix).strip()
                        if os.environ.get('BAD_CONTENT_QUOTES')=='1':
                            owner_task,direct=task,text
                        value=dict(supported=supported or os.environ.get('BAD_CONTENT_CHECK')=='1',
                                   owner_task=owner_task, opening=direct.split()[0] if direct else '')
                        res=InferenceResult(json_value=value,raw_response=json.dumps(value),
                                            usage=dict(input_tokens=70,output_tokens=9))
"""
p.write_text(s.replace(marker, new+marker))
