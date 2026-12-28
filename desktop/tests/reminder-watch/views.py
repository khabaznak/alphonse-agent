"""Rehearse scoped Household, Work and Agenda subscriptions in the native Desktop."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import json
from pathlib import Path
import tempfile

from run import DESKTOP, HERE, OWNER, Scenario, ViewPeer, build, now, run

LEGACY = {'household': 'household_overview', 'work': 'work_dashboard', 'agenda': 'agenda'}
WATCH = 'desktop_view_snapshot'
CASES = ['scope', 'blur', 'restore', 'wake', 'deny', 'rollback', 'poll', 'watch', 'combined']


class ViewScenario(ViewPeer):
    def __init__(self, mode, output):
        super().__init__(mode, output)
        self.plan = 'Family picnic'

    def validate(self, params):
        assert params['view'] == self.view and params['user'] == OWNER
        scope = params['scope']
        if self.view == 'work':
            assert scope == {}
        elif self.view == 'agenda':
            assert set(scope) == {'start_day', 'end_day'}
            assert datetime.date.fromisoformat(scope['end_day']) - datetime.date.fromisoformat(
                scope['start_day']) == datetime.timedelta(days=7)
        else:
            assert set(scope) == {'include_personal'} and type(scope['include_personal']) is bool

    def step(self, params):
        op = params['op']
        status = dict(ms=now() - self.started, oldReads=self.calls[LEGACY[self.view]],
                      watchReads=self.read_count, registrations=self.generation,
                      peers=len(self.peers), denied=bool(self.calls['notice.denied']),
                      generation=self.generation, revision=self.version)
        if op != 'status':
            self.records.append({**status, **params})
        if op == 'boot':
            return dict(view=self.view, mode=self.case, compact=self.compact, owner=OWNER)
        if op in ('baseline', 'idle'):
            self.measure(op)
        if op in ('delayed', 'silent', 'burst', 'interrupt', 'change'):
            self.plan = params['name']
            self.version += 1
            if op != 'silent':
                self.pending = op
                for peer in self.peers:
                    self.send(peer, 'changed')
        if op == 'restart':
            self.plan = 'Restored lunch'
            self.interrupt('restart')
        if op == 'upgrade':
            self.old = False
        if op in ('fail', 'done'):
            self.done.set()
        return status

    def during_snapshot(self, result):
        op, self.pending = self.pending, None
        if op == 'burst':
            for _ in range(3):
                self.version += 1
                for peer in self.peers:
                    self.send(peer, 'changed')
                    self.send(peer, 'changed')
            self.plan = 'Garden brunch'
            return 0.5
        if op == 'interrupt':
            # Same revision, different contents on the replacement service.
            self.plan = 'Restored lunch'
            self.interrupt(self.case)
            return 1.4
        if op == 'delayed':
            if self.case in ('scope', 'blur'):
                self.plan = 'Fresh shared plan'
            return 1.25
        return 0

    def payload(self, scope):
        if self.view == 'agenda':
            day = datetime.date.fromisoformat(self.dates[0][:10])
            monday = datetime.date.fromisoformat(scope['start_day'])
            displaced = not monday <= day < monday + datetime.timedelta(days=7)
            if displaced:
                day = monday + datetime.timedelta(days=day.weekday())
            names = ['Lunch next week'] if displaced else ['Garden repairs', self.plan, 'Private piano lesson']
            return dict(timezone='UTC', owner_scope=[OWNER], start_day=scope['start_day'], end_day=scope['end_day'],
                        truncated=False, unavailable_sources=[], items=[
                            dict(id=f'item-{i}', scheduled_task_id=f'alert-{i}', project_id='', name=name,
                                 at=f'{day}T{10 + i}:30:00+00:00', day=str(day), schedule_status='active',
                                 timezone='UTC', execution_status=None, run_id=None, kind='projection')
                            for i, name in enumerate(names)])
        personal = scope.get('include_personal')
        member = dict(user_id=OWNER, display_name='Jo Rivera')
        other = dict(user_id='jo-family', display_name='Sam Rivera')
        projects = [
            dict(project_id='garden', name='Garden repairs', status='active',
                 visibility='shared', owner_user_id=other['user_id'], description='', is_system_home=False),
            dict(project_id='picnic', name=self.plan, status='active',
                 visibility='shared', owner_user_id=OWNER, description='', is_system_home=False),
        ]
        if self.view == 'household':
            day = self.dates[0][:10]
            return dict(member=member, members=[member, other], projects=projects,
                        day=day, generated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        timezone='UTC', routines=[], tasks=[], questions=[], unavailable=[], bounded=[],
                        plans=[dict(scheduled_task_id='solo', name='Private piano lesson', status='active',
                                    next_run_at=self.dates[1])] if personal else [])
        projects.append(dict(project_id='solo', name='Private piano lesson', status='active',
                             visibility='private', owner_user_id=OWNER, description='', is_system_home=False))
        removed = self.plan == 'Member left'
        return dict(members=[member] if removed else [member, other], projects=projects[1:] if removed else projects,
                    work_items=[], project_summaries={},
                    schedules=[], events=[], unavailable=[], truncated=False, project_checks_available=False)

    def respond(self, method, params):
        if method == LEGACY[self.view]:
            assert params['actor_user_id'] == OWNER
            return self.payload(params)
        if method == 'desktop_calendar_overlay':
            return dict(owner_scope=[OWNER], start_day=params['start_day'], end_day=params['end_day'], timezone='UTC')
        if method == 'work_dashboard':
            return dict(members=[dict(user_id=OWNER, display_name='Jo Rivera')], projects=[], work_items=[],
                        project_summaries={}, schedules=[], events=[], unavailable=[], truncated=False)
        if method == 'agenda':
            return dict(items=[], timezone='UTC', truncated=False, unavailable_sources=[], calendar_events=[])
        if method == 'owner_reminder_snapshot':
            return dict(owner_id=OWNER, items=[])
        return super().respond(method, params)


class Combined(ViewScenario):
    """Advertise all three Work dependencies and change their local rows together."""

    def __init__(self, mode, output):
        super().__init__(mode, output)
        self.agenda = ViewScenario('agenda-combined', output)
        self.agenda.plan = 'Trail walk'
        self.reminders = Scenario('watch', output)
        for index, source in enumerate([self.agenda, self.reminders], start=1):
            source.lock, source.done = self.lock, self.done
            source.generation = index * 100
            source.calls, source.volume = self.calls, self.volume

    def watch(self, conn, request):
        if request['method'] == 'watch_reminders':
            return self.reminders.watch(conn, request)
        if request['params']['view'] == 'agenda':
            return self.agenda.watch(conn, request)
        return super().watch(conn, request)

    def respond(self, method, params):
        # Keep unrelated commitment review available for the all-sources case.
        # The single-view fixtures leave it unavailable.
        if method == 'owner_commitment_review':
            return dict(items=[], history=[], counts=dict(legacy=0, uncertain=0, pending=0, due=0, resolved=0))
        if method == 'ping':
            if params.get('watch') == 'reminders':
                return self.reminders.respond(method, params)
            if params.get('watch') == 'agenda':
                return self.agenda.respond(method, params)
        if method == WATCH and params['view'] == 'agenda':
            return self.agenda.respond(method, params)
        day = self.dates[0][:10]
        if method == 'owner_reminder_watch_snapshot':
            assert params == {'user': OWNER, 'generation': self.reminders.epoch}
            rows = [dict(id='f' * 32, due_at=f'{day}T15:00:00+00:00', channel='desktop',
                         state='pending', message='Collect parcel', series_id=None)] if self.reminders.version == 1 else []
            return dict(owner_id=OWNER, generation=self.reminders.epoch, revision=self.reminders.version, items=rows)
        if method == 'desktop_calendar_overlay':
            assert params['actor_user_id'] == OWNER
            meeting = dict(id='meeting', title='Calendar call', start=f'{day}T14:00:00+00:00',
                           end=f'{day}T14:30:00+00:00', all_day=False, end_unspecified=False, owner_user_id=OWNER)
            return dict(**super().respond(method, params), calendar_source_status='connected',
                        calendar_event_status='complete', calendar_events=[meeting])
        return super().respond(method, params)

    def step(self, params):
        state = dict(agendaReads=self.agenda.read_count, agendaPeers=len(self.agenda.peers),
                     reminderReads=self.calls['owner_reminder_watch_snapshot'], reminderPeers=len(self.reminders.peers),
                     calendarReads=self.calls['desktop_calendar_overlay'])
        if params['op'] == 'combinedChange':
            self.plan, self.agenda.plan = 'Shared lunch', 'Forest hike'
            for source in (self, self.agenda, self.reminders):
                source.version += 1
                source.delayed_notice()
        return {**super().step({**params, **state}), **state}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=CASES)
    parser.add_argument('--views', nargs='+', choices=list(LEGACY), default=list(LEGACY))
    parser.add_argument('--sizes', nargs='+', choices=['desktop', 'compact'], default=['desktop', 'compact'])
    parser.add_argument('--parallel', type=int, choices=(1, 2, 4, 6), default=1)
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='views-', dir='/private/tmp') as tmp:
        files = ['src/App.tsx', 'src/clientView.ts', 'src/desktopSession.ts', 'src/HouseholdWorkspace.tsx', 'src/WorkDashboard.tsx',
                 'src/reminderWatch.ts', 'src/ReminderWidget.tsx',
                 'src-tauri/src/main.rs', 'src-tauri/src/reminder_watch.rs']
        hashes = {f: hashlib.sha256((DESKTOP / f).read_bytes()).hexdigest() for f in files}
        (output / 'candidate.json').write_text(json.dumps(hashes, indent=2) + '\n')
        exe = build(Path(tmp), HERE / 'views.js')
        ok = True
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            for case in args.cases:
                futures = []
                for view in args.views:
                    if case == 'combined' and view != 'work':
                        continue
                    for size in args.sizes:
                        out = output / view / case / size
                        out.mkdir(parents=True)
                        scenario = Combined if case == 'combined' else ViewScenario
                        futures.append(pool.submit(run, exe, f'{view}-{case}', out, scenario))
                for future in futures:
                    ok = future.result() and ok
        raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
