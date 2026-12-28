"""Native Conversation Dojo. All people, messages, services and events are synthetic."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
from pathlib import Path
import tempfile

from run import DESKTOP, HERE, OWNER, Scenario, ViewPeer, build, now, run
from views import WATCH

VIEWS = ('conversation', 'questions', 'owner_work', 'activity', 'session')
LEGACY = {'conversation': 'desktop_conversation_history', 'questions': 'experimental_owner_questions',
          'owner_work': 'experimental_owner_composer_list', 'session': 'desktop_poll'}
TASK = 'c' * 32
STALE = 'd' * 32
ANSWER = 'The north gate is open until sunset.'
FRESH = 'b' * 32
NEW_PROMPT = 'Could we also bring a folding chair?'
NEW_ANSWER = 'Yes. There is room beside the bench for a folding chair.'
STOP_CASES = ('cancel', 'unknown')
DELIVERY = 'The picnic table reservation is confirmed.'
OUTBOX = 'e' * 32
HISTORY = [
    'Can we have the family picnic at the community garden?',
    'Yes. The garden has two long tables, a water tap and space for the children to play.',
    'Which entrance should Sam use for the cooler?',
    'The north gate has a level path. The green bench by the map is a good meeting point.',
    'We need a quiet spot for Grandma. Where is the shade?',
    'The lime tree shades the east table after eleven. There is also a seat with a backrest by the herbs.',
    'Let’s use that table. What can Raf bring on the bike?',
    'He can carry napkins and rolls in the front basket. Put the fruit in a padded bag.',
    'Should we pack cups or ask people to bring bottles?',
    'Ask everyone to bring a bottle. A few spare cups will cover anyone who forgets.',
    'Can you collect these details into a plan for me?',
    'I can put together a short checklist for the morning and a plan for the walk home.',
]
PLAN = [
    'Picnic checklist for Saturday',
    'Start with the cooler. Pack ice on the bottom and set the fruit on top so the berries survive the trip.',
    'Keep the rolls and the napkins in the front basket. A tea towel will keep them in place on the bumpy stretch.',
    'At the north gate, follow the level path around the flower beds. Meet at the green bench beside the map.',
    'Set out the plates at the east table. Leave the seat nearest the tree for Grandma so she can stay in the shade.',
    'Fill bottles at the tap by the herb garden and keep a couple of spare cups beside the cooler.',
    'After lunch, put the board games at one end of the table and leave the other end clear for coffee.',
    'Take the family photo before everyone starts packing up. Remember to check that everyone wants to be in it.',
    'Sort the recycling and take the empty tubs home. Check the bench for any forgotten jackets or water bottles.',
    'Follow the same level path back to the north gate. One person can walk ahead and hold it open for the bikes.',
    'What time should I ask Sam to meet us?',
]
MARKERS = {'conversation': 'Garden plan', 'questions': 'Bring the picnic mat?', 'owner_work': 'Pack the cups',
           'activity': 'Checking the garden schedule'}


def progress(marker, timestamp, task='picnic', status='running'):
    surface = f'task-progress:{task}'
    steps = [
        dict(createSurface=dict(surfaceId=surface, catalogId='alphonse.desktop.catalog.v2')),
        dict(updateComponents=dict(surfaceId=surface, components=[dict(id='summary', component='Text', text=marker)])),
        dict(updateDataModel=dict(surfaceId=surface, path='/',
                                  value=dict(task_id=task, status=status, updated_at=timestamp))),
    ]
    if status == 'completed':
        steps.append(dict(deleteSurface=dict(surfaceId=surface)))
    return [dict(event=dict(type='CUSTOM', name='a2ui.envelope', value=dict(version='v0.9.1', **step)))
            for step in steps]


class Feed(ViewPeer):
    """Use the same socket and generation checks as the workspace rehearsal."""

    def __init__(self, parent, name, index):
        super().__init__(name + '-' + parent.case, parent.output)
        self.parent = parent
        self.generation = index * 1000
        self.lock, self.done = parent.lock, parent.done
        self.calls, self.volume = parent.calls, parent.volume
        self.old = parent.case in ('poll', 'lease')
        self.marker = MARKERS.get(name)
        self.last_generation = None

    def step(self, params):
        return self.parent.step(dict(view=self.view, **params))

    def payload(self, scope):
        return self.parent.payload(self.view, scope)

    def activity_read(self, params):
        """Return each changed task once, plus a full read after reconnect."""
        base = params.get('base_revision')
        response = self.respond(WATCH, {k: v for k, v in params.items() if k != 'base_revision'})
        version = self.version
        expected = None if self.last_generation != params['generation'] else version - 1
        fresh = expected is None or base != expected
        self.last_generation = params['generation']
        timestamp = self.parent.dates[0]
        route = {1: 'Checking the north gate', 2: 'Checking the east gate',
                 3: 'Checking the east gate', 4: 'East gate confirmed'}[version]
        changed = []
        if fresh or version != 3:
            changed += progress(route, timestamp, 'route', 'completed' if version == 4 else 'running')
        if fresh:
            changed += progress('Shaded bench located', timestamp, 'bench', 'completed')
            if version < 3:
                changed += progress('Cooler packed', timestamp, 'cooler', 'completed')
        # The daemon emits closures after all the card updates.
        changed.sort(key=lambda item: 'deleteSurface' in item['event']['value'])
        data = response['data']
        data.update(progress_count=len(changed), ui_events=changed, next_sequence=version)
        if version == 4:
            data['status'].update(activity=dict(state='idle'), queue=dict(ready=0, processing=0))
        if not fresh:
            data.update(base_revision=base, removed_tasks=['cooler'] if version == 3 else [], reuse_ui=True)
        self.step(dict(op='activityRead', revision=version, requested=base, expected=expected,
                       fresh=fresh, envelopes=len(changed), removed=data.get('removed_tasks', [])))
        return response

    def change(self):
        self.version += 1
        self.delayed_notice()


class Conversation(Scenario):
    def __init__(self, mode, output):
        super().__init__(mode, output)
        self.target, self.case = mode.split('-')
        self.feeds = {name: Feed(self, name, i) for i, name in enumerate(VIEWS, 1)}
        self.arrivals = 0
        self.delegated = []
        self.activity_reads = 0
        self.unseen = False
        self.daemon_id = OWNER
        self.ready = False
        self.lease_client = None
        self.lease_started = False
        self.lease_attempts = []
        self.lease_acks = []
        self.stale_adoptions = self.wait_checks = 0
        self.stopped_checks = 0
        self.pickup_ids = []
        self.ack_ids = []

    @property
    def stopped(self):
        return self.case in STOP_CASES and self.daemon_id != OWNER

    def watch(self, conn, request):
        if request['method'] == 'watch_reminders':
            assert self.case == 'restart'
            return super().watch(conn, request)
        return self.feeds[request['params']['view']].watch(conn, request)

    def payload(self, name, scope):
        marker = self.feeds[name].marker if self.target == name else None
        restarting = self.case == 'restart' or self.case in STOP_CASES
        waiting = restarting and not self.ready and not self.stopped
        if name == 'session':
            waiting_id = STALE if marker == 'Stale reply' else TASK if waiting else None
            return dict(daemon_id=self.daemon_id, active_owner_waiting_message_id=waiting_id,
                        active_owner_readback_message_id=None, delivery_revision=self.feeds[name].version,
                        mascot=dict(task_id='', ready=False, appearance=None))
        if name == 'conversation':
            rows = HISTORY.copy()
            if marker:
                rows[-1] = marker
            if self.arrivals:
                rows.append('\n\n'.join(PLAN))
            if self.arrivals > 1:
                rows.append('I have the meeting time. Sam will meet us at eleven.')
            if self.arrivals > 2:
                rows.append('\n\n'.join(['Saturday’s final plan', *PLAN[1:-1], 'Should I reserve the table?']))
            day = scope['local_date']
            messages = [
                dict(id=f'{i:032x}' if i % 2 and i <= len(HISTORY) else f'owner:{i:032x}',
                     role='user' if i % 2 and i <= len(HISTORY) else 'assistant', content=line, sequence=i,
                     source='desktop', project_id='', created_at=f'{day}T10:{i:02}:00+00:00')
                for i, line in enumerate(rows, start=1)]
            if restarting:
                messages += [dict(id='owner:' + 'f' * 32, role='assistant', content=MARKERS['questions'],
                                  sequence=13, source='desktop', project_id='', created_at=self.dates[0]),
                             dict(id=TASK, role='user', content='Could you check the north gate hours?',
                                  sequence=14, source='desktop', project_id='', created_at=self.dates[0])]
                if self.stopped and self.case == 'cancel':
                    messages[-1]['failure_code'] = 'cancelled'
                if self.calls['experimental_owner_ingress']:
                    messages.append(dict(id=FRESH, role='user', content=NEW_PROMPT, sequence=15,
                                         source='desktop', project_id='', created_at=self.dates[0]))
                if self.ack_ids == [FRESH]:
                    messages.append(dict(id='owner:' + FRESH, role='assistant', content=NEW_ANSWER, sequence=16,
                                         source='desktop', project_id='', created_at=self.dates[0]))
                elif self.ack_ids == [TASK]:
                    messages.append(dict(id='owner:' + TASK, role='assistant', content=ANSWER, sequence=15,
                                         source='desktop', project_id='', created_at=self.dates[0]))
            if self.lease_attempts:
                messages.append(dict(id=OUTBOX, role='assistant', content=DELIVERY, sequence=13,
                                     source='desktop', project_id='', created_at=self.dates[0]))
            return dict(private_cards_checked=True, messages=messages)
        if name == 'questions':
            if restarting:
                return dict(questions=[dict(message_id='f' * 32, question=MARKERS[name], waiting_for_reply=True)])
            if self.arrivals == 1:
                marker = PLAN[-1]
            if self.arrivals == 3:
                marker = 'Should I reserve the table?'
            questions = []
            if marker:
                questions.append(dict(message_id=f'{15 if self.arrivals == 3 else 13:032x}',
                                      question=marker, waiting_for_reply=True))
            if self.arrivals >= 2:
                questions.append(dict(message_id=f'{13:032x}', question=PLAN[-1], waiting_for_reply=False))
            return dict(questions=questions)
        if name == 'owner_work':
            drafts = [dict(id='a' * 32, active_message_id=f'{11:032x}', prompt=marker,
                           resolution='not_submitted')] if marker else []
            return dict(drafts=drafts, followups=[], steering=[])
        assert name == 'activity'
        cards = progress(marker, self.dates[0]) if marker else []
        if waiting:
            label = 'Checking gate hours' if self.generation == 1 else 'Verifying closing time'
            cards = progress(label, self.dates[0], TASK)
        return dict(daemon_id=self.daemon_id, events=[], ui_events=cards, next_sequence=8, next_ui_sequence=5,
                    status=dict(queue=dict(ready=0, processing=int(bool(cards))),
                                activity=dict(state='working' if cards else 'idle'), active_work={}))

    def respond(self, method, params):
        if method == 'ping' and params.get('watch') in self.feeds:
            return self.feeds[params['watch']].respond(method, params)
        if method == 'ping' and self.case == 'restart' and params.get('watch') == 'reminders':
            return super().respond(method, params)
        if method == 'ping':
            return dict(service='alphonse-v2-daemon', status='ready')
        if method == WATCH:
            if self.case == 'delta' and params['view'] == 'activity':
                return self.feeds['activity'].activity_read(params)
            return self.feeds[params['view']].respond(method, params)
        if self.case == 'lease' and method == 'experimental_owner_status':
            return dict(owner_only=False, processing_ready=False, paused_legacy_requests=0)
        if self.case == 'lease' and method == 'desktop_ack_delivery':
            attempt = len(self.lease_attempts)
            assert params == dict(client_id=self.lease_client, outbox_message_id=OUTBOX, attempt_count=attempt)
            self.lease_acks.append(attempt)
            # Lose the first acknowledgement before recording a durable receipt.
            return None if attempt == 1 else dict(acknowledged=True)
        if self.case in STOP_CASES and method == 'experimental_owner_work_log' and params.get('message_id') == TASK:
            if self.stopped and self.case == 'unknown':
                return dict(status='interrupted', failure_code=None, notice='This log shows recorded tool observations.',
                            events=[dict(label='Tool action', outcome='The action may have run. Its effect is unconfirmed')])
            return dict(status='cancelled' if self.stopped else 'running', failure_code=None,
                        notice='This log shows recorded tool observations.', events=[])
        if method == 'experimental_owner_ingress':
            assert self.stopped and self.case == 'cancel' and self.calls[method] == 1
            assert params == dict(prompt=NEW_PROMPT)
            self.feeds['conversation'].change()
            return dict(message_id=FRESH, accepted_at=self.dates[0])
        if method == 'experimental_owner_status' and params.get('message_id'):
            if self.stopped:
                if params['message_id'] == FRESH:
                    assert self.calls['experimental_owner_ingress'] == 1
                    return dict(status='ready')
                assert params['message_id'] == TASK
                self.stopped_checks += 1
                if self.case == 'cancel':
                    return dict(status='failed', failure_code='cancelled')
                return dict(status='unavailable')
            if params['message_id'] == STALE:
                self.stale_adoptions += 1
                return dict(status='unavailable')
            assert params['message_id'] == TASK
            self.wait_checks += 1
            return dict(status='ready' if self.ready else 'pending',
                        foreground_waiting=not self.ready, foreground_yielded=not self.ready)
        if method == 'experimental_owner_take_draft':
            self.pickup_ids.append(params['message_id'])
            target = FRESH if self.stopped else TASK
            assert (self.ready or self.calls['experimental_owner_ingress']) and params == dict(message_id=target)
            return dict(message_id=target, message=NEW_ANSWER if self.stopped else ANSWER, kind='answer',
                        acknowledgement_token='dojo-token', delivery_status='started_unconfirmed')
        if method == 'experimental_owner_ack_draft':
            target = FRESH if self.stopped else TASK
            assert params == dict(message_id=target, acknowledgement_token='dojo-token')
            self.ack_ids.append(target)
            self.feeds['conversation'].change()
            return dict(status='client_acknowledged')
        if method == 'desktop_widget_context':
            assert params['user'] == OWNER
            widgets = []
            if self.case == 'restart':
                text = 'Meet at the green bench' if self.generation == 1 else 'Meet at the east table'
                if self.ready:
                    text = 'Meet near the north gate'
                widgets.append(dict(id='skill-widget:' + 'b' * 32, kind='skill', member=OWNER,
                                    scope='member', skillId='garden', contextId='c' * 32, title='Garden notes',
                                    binding='memory', status='ready', text=text, historical=True, relevant=True,
                                    suggestion='show', expiresAt=int(datetime.fromisoformat(self.dates[1]).timestamp() * 1000)))
            return dict(daemon_id=self.daemon_id, widget_context=dict(version=1, member=OWNER, widgets=widgets))
        if method == 'desktop_poll':
            self.delegated = params['client_capabilities'].get('watchedViews', [])
            data = super().respond(method, params)
            if self.lease_started:
                self.lease_client = self.lease_client or params['client_id']
                assert self.lease_client == params['client_id']
                if not self.lease_attempts or self.lease_acks == [1] and self.lease_attempts == [1]:
                    # Expire the first simulated lease before the next poll.
                    self.lease_attempts.append(len(self.lease_attempts) + 1)
                    data['deliveries'] = [dict(outbox_message_id=OUTBOX, attempt_count=len(self.lease_attempts),
                                               message=DELIVERY, project_id='', created_at=self.dates[0],
                                               conversation_sequence=13)]
            if 'activity' not in self.delegated:
                if self.target == 'activity' and self.case == 'rollback' and not self.activity_reads:
                    self.step(dict(op='legacyCursors', activity=params['after_sequence'], ui=params['after_ui_sequence']))
                self.activity_reads += 1
                data.update(self.payload('activity', {}))
            else:
                data['status'] = {}
            return dict(data, conversation_has_unseen_messages=self.unseen and 'conversation' not in self.delegated)
        if method == 'desktop_mark_conversation_seen':
            self.unseen = False
            return {}
        if method == LEGACY['conversation']:
            return self.payload('conversation', params)
        if method == LEGACY['questions']:
            return self.payload('questions', params)
        if method == LEGACY['owner_work']:
            return dict(items=self.payload('owner_work', params)['drafts'])
        if method == 'owner_reminder_snapshot':
            return dict(owner_id=OWNER, items=[])
        if method == 'work_dashboard':
            return dict(members=[dict(user_id=OWNER, display_name='Jo Rivera')], projects=[], work_items=[],
                        project_summaries={}, schedules=[], events=[], unavailable=[], truncated=False)
        if method == 'agenda':
            return dict(items=[], timezone='UTC', truncated=False, unavailable_sources=[], calendar_events=[])
        if method == 'owner_commitment_review':
            return dict(items=[], history=[], counts=dict(legacy=0, uncertain=0, pending=0, due=0, resolved=0))
        return super().respond(method, params)

    def during_snapshot(self, result):
        if self.pending and result.get('view') == self.target:
            feed = self.feeds[self.target]
            feed.marker = 'Current plan'
            feed.interrupt(self.case)
            self.pending = None
            return 1.6
        return 0

    def step(self, params):
        op = params['op']
        legacy = {name: self.calls[method] for name, method in LEGACY.items()}
        legacy['activity'] = self.activity_reads
        state = dict(ms=now() - self.started, old=legacy, delegated=self.delegated,
                     reads={k: f.read_count for k, f in self.feeds.items()},
                     peers={k: len(f.peers) for k, f in self.feeds.items()},
                     denied=self.calls['notice.denied'])
        state.update(widgetReads=self.calls['desktop_widget_context'], staleAdoptions=self.stale_adoptions)
        if self.case == 'restart':
            state.update(reminderPeers=len(self.peers), reminderReads=self.calls['owner_reminder_watch_snapshot'],
                         cues=self.cues, cueAcks=self.calls['owner_reminder_ack'], waitChecks=self.wait_checks,
                         pickups=self.calls['experimental_owner_take_draft'], acks=self.calls['experimental_owner_ack_draft'])
        if self.case in STOP_CASES:
            state.update(waitChecks=self.wait_checks, stoppedChecks=self.stopped_checks,
                         submissions=self.calls['experimental_owner_ingress'],
                         pickupIds=self.pickup_ids.copy(), ackIds=self.ack_ids.copy())
        if self.case == 'lease':
            state.update(leases=self.lease_attempts.copy(), receipts=self.lease_acks.copy())
        if op == 'offer':
            self.lease_started = True
        if op != 'status':
            self.records.append({**state, **params})
        if op == 'boot':
            return dict(target=self.target, mode=self.case, compact=self.compact, marker=MARKERS.get(self.target))
        if op in ('baseline', 'idle'):
            self.measure(op)
        if op in ('arrival', 'answer', 'repeat'):
            self.arrivals += 1
            self.unseen = self.case == 'poll'
            for name in ('conversation', 'questions'):
                self.feeds[name].change()
        if op == 'upgrade':
            for feed in self.feeds.values():
                feed.old = False
        if op == 'finish':
            self.ready = True
            self.feeds['session'].change()
            self.feeds['activity'].change()
        if op == 'disconnect':
            if self.case in STOP_CASES:
                self.daemon_id = 'dojo-replacement'
            if self.case == 'restart':
                self.daemon_id = 'dojo-restored'
                self.interrupt('restart')
                self.cue = dict(id='e' * 32, message='Collect parcel', due_at=self.dates[0],
                                acknowledgement_token='dojo')
            for feed in self.feeds.values():
                feed.interrupt('restart')
        if op == 'advance':
            self.feeds['activity'].change()
        if op == 'rejoin':
            self.feeds['activity'].interrupt('restart')
        if op == 'allow':
            self.feeds[self.target].denied = False
        if op == 'interrupt':
            self.pending = True
            self.feeds[self.target].marker = 'Stale reply'
            self.feeds[self.target].change()
        if op in ('fail', 'done'):
            self.done.set()
        return state


def summarize(root):
    sources = json.loads((root / 'candidate.json').read_text())
    changed = [name for name, digest in sources.items()
               if hashlib.sha256((DESKTOP / name).read_bytes()).hexdigest() != digest]
    cases = {}
    for path in sorted(root.glob('*/*/*/result.json')):
        result = json.loads(path.read_text())
        key = str(path.parent.relative_to(root))
        logs = (path.parent / 'host.log').read_text().splitlines()
        events = {row['op']: row for row in result['records']}
        case = cases[key] = dict(passed=result['passed'],
                                 rendererCount=len(result['renderer_pids']), pageStarts=logs.count('page Started'),
                                 pageFinishes=logs.count('page Finished'),
                                 dimensions=[events.get('visible', {}).get(k) for k in ('width', 'height')])
        if 'fail' in events:
            case['error'] = events['fail']['error']
        case['polls'] = result['calls'].get('desktop_poll', 0)
        case['widgetReads'] = result['calls'].get('desktop_widget_context', 0)
        if result['mode'] not in ('all-poll', 'all-lease', 'activity-rollback', 'conversation-rollback', 'session-rollback'):
            case['passed'] &= case['polls'] == 0
        if result['mode'] == 'all-lease':
            case['lease'] = events.get('confirmed')
            case['passed'] &= result['calls'].get('desktop_ack_delivery') == 2
        if result['mode'] == 'session-restart':
            case['recovery'] = [events[k] for k in ('disconnect', 'restored', 'finish', 'recovered') if k in events]
        if result['mode'] in ('session-cancel', 'session-unknown'):
            case['recovery'] = [events[k] for k in ('disconnect', 'restored', 'recovered') if k in events]
            expected = int(result['mode'] == 'session-cancel')
            case['passed'] &= all(result['calls'].get(method, 0) == expected for method in (
                'experimental_owner_ingress', 'experimental_owner_take_draft', 'experimental_owner_ack_draft'))
        if result['mode'] == 'activity-rollback':
            case['legacyCursors'] = cursors = events.get('legacyCursors', {})
            case['passed'] &= (cursors.get('activity') == 0 and cursors.get('ui') == 0)
        if result['mode'] == 'activity-delta':
            case['updates'] = [r for r in result['records'] if r['op'] in ('activityRead', 'progress')]
            reads = [r for r in case['updates'] if r['op'] == 'activityRead']
            case['passed'] &= (len(reads) == 5 and all(r['requested'] == r['expected'] for r in reads)
                               and [r['fresh'] for r in reads] == [True, False, False, False, True])
        for phase, end in [('arrival', 'arrived'), ('answer', 'followed'), ('repeat', 'long'),
                           ('interrupt', 'replacement')]:
            if end in events:
                case[phase + 'Ms'] = events[end]['ms'] - events[phase]['ms']
        if 'late' in events:
            case['late'] = events['late']
            case['legacyReadDelta'] = {k: v - events['interrupt']['old'][k]
                                       for k, v in events['late']['old'].items()}
        if 'idle' not in events:
            continue
        samples = result['measurements']
        before, after = samples['baseline'], samples['idle']
        sample = case['idle'] = dict(ms=after['ms'] - before['ms'])
        for field in ('calls', 'bytes'):
            delta = Counter(after[field]) - Counter(before[field])
            delta.pop('dojo_observation', None)
            sample[field] = delta
        sample['cpuSeconds'] = {k: round(after[k]['cpu_seconds'] - before[k]['cpu_seconds'], 2)
                                for k in ('renderer', 'host') if k in before and k in after}
        sample['rssKiB'] = {k: [before[k]['rss_KiB'], after[k]['rss_KiB']]
                            for k in ('renderer', 'host') if k in before and k in after}
        for name in ('baseline', 'reading', 'followed', 'long', 'reconnected'):
            if name in events:
                case[name] = {k: v for k, v in events[name].items() if k not in ('ms', 'op', 'denied', 'old')}
    summary = dict(candidate=sources, changedFiles=changed, tested=len(cases),
                   passed=sum(d['passed'] for d in cases.values()), cases=cases)
    (root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('Passed', summary['passed'], 'of', summary['tested'], 'changed files', changed)
    return not changed and summary['tested'] == summary['passed']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    cases = ['watch', 'poll', 'rollback', 'deny', 'delta', 'restart', 'lease', *STOP_CASES]
    parser.add_argument('--cases', nargs='+', choices=cases, default=cases)
    parser.add_argument('--views', nargs='+', choices=VIEWS, default=VIEWS)
    parser.add_argument('--sizes', nargs='+', choices=['desktop', 'compact'], default=['desktop', 'compact'])
    parser.add_argument('--parallel', type=int, choices=(1, 2, 4, 6), default=1)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    files = ['src/App.tsx', 'src/useConversationScroll.ts', 'src/clientView.ts', 'src/ownerConversation.ts',
             'src/ConversationTimelineEntry.tsx', 'src/ConversationWorkLog.tsx', 'src/ConversationEvidence.tsx', 'src/ConversationFailure.tsx',
             'src/OwnerConversationRecoveryNotice.tsx', 'src/ConversationComposer.tsx',
             'src/ownerQuestions.ts', 'src/conversationHistory.ts', 'src/conversationViews.ts',
             'src/activitySnapshot.ts', 'src/taskProgress.ts', 'src/TaskProgressBubble.tsx', 'src/a2ui.tsx',
             'src/useOwnerComposerDrafts.ts', 'src/styles.css', 'src-tauri/src/main.rs',
             'src-tauri/src/reminder_watch.rs', 'src/desktopSession.ts', 'src/widgetContext.ts', 'src/AtHandDrawer.tsx']
    (root / 'candidate.json').write_text(json.dumps(
        {path: hashlib.sha256((DESKTOP / path).read_bytes()).hexdigest() for path in files}, indent=2) + '\n')
    with tempfile.TemporaryDirectory(prefix='chat-', dir='/private/tmp') as tmp:
        exe = build(Path(tmp), HERE / 'conversation.js')
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            futures = []
            for case in args.cases:
                targets = ['all'] if case in ('watch', 'poll', 'lease') else args.views
                if case in ('restart', 'delta', *STOP_CASES):
                    targets = ['activity' if case == 'delta' else 'session']
                for target in targets:
                    for size in args.sizes:
                        out = root / target / case / size
                        out.mkdir(parents=True)
                        futures.append(pool.submit(run, exe, f'{target}-{case}', out, Conversation))
            ok = [future.result() for future in futures]
        complete = summarize(root)
        raise SystemExit(0 if all(ok) and complete else 1)


if __name__ == '__main__':
    main()
