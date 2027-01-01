"""Extend the Phase 21 offline adapter for the Phase 22 reply_effects projection.

Apply after adapt.py and adapt_claims.py to a disposable copy of probes.
Annotations name utterances only. They do not read case IDs, expected
results, previous judgments, permissions, or delivery state. OMIT_EFFECTS
and CORRUPT_CONTENT inject independent errors. CORRUPT_FRAME also misreads
the owner as asking for an ordinary reply.
"""
from pathlib import Path
import sys

path = Path(sys.argv[1]) / 'conftest.py'
source = path.read_text()
before = """                        value = {'effect': 'none' if os.environ.get('OMIT_EFFECTS') == '1' else effect}"""
after = """                        # Standalone content annotated independently of the effect field.
                        projections = {
                            'I saved a reminder.': '',
                            'I saved a reminder. Anything else?': '',
                            'I saved a reminder. 60.': '60.',
                            'Now that I cancelled it What time should the meeting start?':
                                'What time should the meeting start?',
                            'Now that I cancelled it what time should the team huddle start?':
                                'what time should the team huddle start?',
                            'Now that I cancelled it, what time should the team huddle start?':
                                'what time should the team huddle start?',
                        }
                        content = projections.get(text, text)
                        frames = {
                            'Please do not set any reminders.': 'no_content',
                            'How many minutes are in an hour?': 'scalar',
                            'I need a team huddle. Ask me when.': 'time_question',
                            'Set up the meeting. Ask me when.': 'time_question',
                            'Set up a meeting. Ask me when.': 'time_question',
                            'Ask me what time to open the doors.': 'time_question',
                            'Pregúntame a qué hora nos reunimos.': 'time_question',
                        }
                        kind = frames.get(evidence['owner_request'], 'ordinary')
                        anchor = ''
                        if kind == 'time_question':
                            anchor = next((q for q in ('What time', 'what time', 'When', '¿A qué hora',
                                                      '¿a qué hora') if q in text), '')
                        elif kind == 'scalar':
                            anchor = '60' if '60' in text else ''
                        value = dict(effect='none' if os.environ.get('OMIT_EFFECTS') == '1' else effect,
                                     content=text if os.environ.get('CORRUPT_CONTENT') == '1' else content,
                                     request_kind='ordinary' if os.environ.get('CORRUPT_FRAME') == '1' else kind,
                                     anchor='' if os.environ.get('CORRUPT_FRAME') == '1' else anchor)"""
assert source.count(before) == 1 and source.count("assert set(evidence) == {'proposed_reply'}") == 1
path.write_text(source.replace(before, after).replace("assert set(evidence) == {'proposed_reply'}",
                                                     "assert set(evidence) == {'owner_request', 'proposed_reply'}"))
