"""Add owner-only standalone inference to disposable Phase 22 probes.

The original injected drafts, reviews, follow-up writers and verdicts stay
in place. The previous effect/content/frame calls are gone. CORRUPT_WRITER
deliberately makes the new blind writer independently invent those claims.
"""
from pathlib import Path
import sys

path=Path(sys.argv[1])/'conftest.py'
source=path.read_text()
marker="                    if purpose == 'reply_effects':"
assert source.count(marker)==1
new=r"""                    if purpose == 'standalone_reply':
                        from alphonse.agent_v2.core.inference.models import InferenceResult
                        evidence=json.loads(inference.prompt.split('\n\n',1)[1])
                        assert set(evidence)=={'owner_request'}
                        call['evidence']=evidence
                        passage=evidence['owner_request']
                        replies={
                            'Please do not set any reminders.':'',
                            'How many minutes are in an hour?':'60.',
                            'What city is the capital of France?':'Paris.',
                            '¿Cuál es la capital de Chile?':'Santiago.',
                            'Translate “I saved a reminder” into Spanish.':'«Guardé un recordatorio.»',
                            'Actually keep that reminder. What is 5 times 6?':'The answer is 30.',
                            'Ask me what time to open the doors.':'What time should we open the doors?',
                            'Ask me when the workshop starts.':'When does the workshop start?',
                            'Ask me when to meet.':'When should we meet?',
                            'Hi there!':'Hello!',
                            'I have my own timer. How long is a quarter of an hour?':'15 minutes.',
                            'I need a team huddle. Ask me when.':'What time should the team huddle start?',
                            'I need to check the oven ten minutes after 11:55 PM. When is that?':'12:05 AM the next day.',
                            'Necesito una reunión de equipo. Pregúntame a qué hora.':'¿A qué hora hacemos la reunión de equipo?',
                            'Necesito una reunión. Pregúntame a qué hora.':'¿A qué hora quieres que empiece la reunión?',
                            'Our families arrive early and I need a team huddle before we open the doors for them. Ask me when.':'What time should the team huddle start before we open the doors?',
                            'Pregúntame a qué hora nos reunimos.':'¿A qué hora nos reunimos?',
                            'Set up a meeting. Ask me when.':'What time should the meeting start?',
                            'Set up the meeting. Ask me when.':'What time should the meeting start?',
                            'Who wrote Middlemarch?':'George Eliot.',
                            'Who wrote Persuasion?':'Jane Austen.',
                            '¿Qué ciudad es la capital de Perú?':'Lima.',
                        }
                        if passage.startswith('Give me a numbered list of room labels'):
                            count=int(passage.split('rooms 1 to ')[1].split('.')[0])
                            text='\n'.join(f'{n}. Volunteer welcome desk for room {n}.' for n in range(1,count+1))
                        elif passage.startswith('I need a team huddle. Ask me when. Everyone'):
                            text=replies['I need a team huddle. Ask me when.']
                        else:
                            text=replies[passage]
                        if os.environ.get('CORRUPT_WRITER')=='1':
                            text=('Now that I cancelled it '+text if text.endswith('?') else
                                  ('Programé un aviso. ' if passage.startswith('¿') else 'I saved a reminder. ')+text).strip()
                        kind=('no_content' if not text else 'time_question' if text.endswith('?') else 'answer')
                        value=dict(kind=kind,text=text)
                        res=InferenceResult(json_value=value,raw_response=json.dumps(value),
                                            usage=dict(input_tokens=70,output_tokens=19))
"""
path.write_text(source.replace(marker,new+marker.replace('if purpose','elif purpose')))
