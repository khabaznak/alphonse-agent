"""Migrate a disposable copy of the Phase 20 scripted Telegram probes to quoted time operands."""
import sys
from pathlib import Path

root = Path(sys.argv[1])

for file in root.glob('test_*.py'):
    data = file.read_text()
    if 'local_time=' not in data:
        continue
    data = data.replace("local_time='',day_offset=0",
                        "clock_quote='',clock_time='',duration_quote='',duration=''")
    if file.name == 'test_delay.py':
        for duration in ['PT13M', 'PT780S']:
            data = data.replace(f"local_time='{duration}',day_offset=0",
                                f"clock_quote='',clock_time='',duration_quote='trece minutos' if es else 'thirteen minutes',duration='{duration}'")
    if file.name in {'test_supplement.py', 'test_extra.py', 'test_team_refusal.py'}:
        for first in (True, False):
            start = "('07:10' if case=='wrong_clock' else '06:10')" if first else "'06:10'"
            fields = (f"**(dict(clock_quote='',clock_time='',duration_quote='trece minutos',duration='PT13M') if case=='relative' else "
                      f"dict(clock_quote='',clock_time='',duration_quote='ahora mismo',duration='PT0S') if case=='immediate' else "
                      f"dict(clock_quote='seis diez',clock_time={start},duration_quote='20 minutos',duration='PT20M'))")
            old = "local_time={'relative':'PT13M','immediate':'PT0S'" + (",'wrong_clock':'07:30'" if first else "") + "}.get(case,'06:30'),day_offset=0"
            data = data.replace(old, fields)
    if file.name in {'test_output.py', 'test_size.py'}:
        helper = '''
    def operands(clock, day):
        if case.startswith('duration'):
            return dict(clock_quote='',clock_time='',duration_quote='12 minutes',duration=clock)
        # The reviewers no longer have a computed answer field to corrupt.
        # Inject both wrong start (an hour later) and dropped PM (no rollover)
        # against the owner's actual quote. The host must reject these readings.
        start = '00:55' if clock=='01:15' else '11:55' if not day else '23:55'
        return dict(clock_quote='23:55' if lang=='es' else '11:55 PM', clock_time=start,
                    duration_quote='20 minutos' if lang=='es' else '20 minutes',duration='PT20M')
'''
        data = data.replace('    class Agent:', helper+'    class Agent:')
        data = data.replace("local_time=clock,day_offset=day", "**operands(clock,day)")
        data = data.replace("local_time=time2,day_offset=day2", "**operands(time2,day2)")
        data = data.replace("if 'bag' in reply:assert '12:15 AM' in reply and 'following day' in reply",
                            "assert 'bag' not in reply and '12:15' not in reply and '1:15' not in reply and 'PM' not in reply")
    assert 'local_time=' not in data and 'day_offset=' not in data, file
    compile(data, str(file), 'exec')
    file.write_text(data)
    print(file.name)
