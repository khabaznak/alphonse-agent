"""Summarize native view runs. Use from the repository root."""
from collections import Counter
import json
import hashlib
from pathlib import Path
import sys

root = Path(sys.argv[1])
hashes = json.loads((root/'candidate.json').read_text())
diff = [s for s, h in hashes.items() if hashlib.sha256((Path('desktop') / s).read_bytes()).hexdigest() != h]
print('Hash differences from workspace', diff)
report = dict(candidate=hashes, tested=0, passed=0, idle={}, latency={}, cases={}, changedFiles=diff)
methods = dict(household='household_overview', work='work_dashboard', agenda='agenda')
for path in sorted(root.glob('*/*/*/result.json')):
    view, case, size, _ = path.relative_to(root).parts
    test = json.loads(path.read_text())
    report['tested'] += 1
    report['passed'] += int(test['passed'])
    data = {row['op']:row for row in test['records']}
    key = '/'.join([view, case, size])
    report['cases'][key] = dict(passed=test['passed'], rendererCount=len(test['renderer_pids']),
                               sessionReads=test.get('sessionReads', {}), polls=test['calls'].get('desktop_poll', 0),
                               pages=(path.parent/'host.log').read_text().count('page Started'),
                               dimensions=[data.get('visible',{}).get(k) for k in ['width', 'height']])
    if not test['passed']:
        print(key, data.get('fail',{}).get('error','missing verdict or page issue'))
        continue
    if case == 'combined':
        report['cases'][key]['sources'] = {
            step: {field: data[step][field] for field in ('calendarReads', 'agendaReads', 'reminderReads', 'watchReads')}
            for step in ('combinedChange', 'settled')}
    if case == 'scope' and view == 'work':
        report['cases'][key]['explicitReturn'] = 'returned' in data
    if case in ('restore','rollback','watch','combined'):
        ops = {'restore':[('interrupt','replacement')], 'rollback':[('interrupt','replacement')], 'watch':[('delayed','surviving'),('change','updated'),('silent','repaired'),('burst','settled')], 'combined':[('combinedChange','settled')]}[case]
        report['latency'][key] = {a+'Ms': data[b]['ms']-data[a]['ms'] for a,b in ops}
    if case in ('watch','poll'):
        a,b = (test['measurements'][label] for label in ('baseline','idle'))
        def delta(k):
            c = Counter(b[k]) - Counter(a[k])
            c.pop('dojo_observation', None)
            return c
        calls = delta('calls')
        volume = delta('bytes')
        k = methods[view] if case == 'poll' else 'desktop_view_snapshot'
        cpu = {name:round(b[name]['cpu_seconds'] - a[name]['cpu_seconds'], 2) for name in ('host','renderer')}
        rss = {name:[a[name]['rss_KiB'],b[name]['rss_KiB']] for name in ('host','renderer')}
        item = dict(ms=b['ms']-a['ms'], targetReads=calls[k], targetPayloadBytes=volume[k],
                    heartbeatCount=calls['notice.heartbeat'], heartbeatBytes=volume['view_frames'],
                    totalBytes=sum(volume.values()), calls=calls, bytes=volume, cpuSeconds=cpu, rssKiB=rss,
                    scroll=data['idle']['scroll'], violations=data['continuous']['violations'],
                    point=[data['idle']['left'],data['idle']['top']])
        report['idle'][key] = item
        print(key, item['ms'], item['targetReads'], item['targetPayloadBytes'], item['heartbeatCount'], item['heartbeatBytes'], item['totalBytes'], cpu, rss, item['violations'])
print('PASS', report['passed'], '/', report['tested'])
print('LATENCY', json.dumps(report['latency'], indent=1))
(root/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
