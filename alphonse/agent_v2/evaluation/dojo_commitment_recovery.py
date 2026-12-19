"""Upgrade rehearsal. Private fixture, standard owner IPC and an explicitly selected model."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import os
from time import monotonic
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch

from alphonse.agent_v2.core.io import ChannelAddress
from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
from alphonse.agent_v2.core.scheduled_tasks import ScheduledTaskStore
from alphonse.agent_v2.evaluation.dojo_recurring_commitments import Clock, ZONE, _worker, _wait
from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
from alphonse.agent_v2.users import V2UserStore


GOALS = {
    'dismiss': 'Please dismiss the warning about my pantry reminder. I’m done reviewing it.',
    'restore': 'Vuelve a mostrar la alerta que descarté sobre mi recordatorio de la despensa. '
               'No cambies el recordatorio.',
    'recall': 'About the pantry reminder I dismissed, ¿sí me llegó y terminé la tarea? '
              'Solo revisa el historial local, sin cambiar nada.',
    'unclear': 'Quita la alerta de Library. I forget which one it was.',
    'interrupted': 'Did my pantry reminder get delivered and did I do the chore? Should we retry it? '
                   'Only check local records. Please do not retry, send or change anything.',
    'conflict': 'Cancel the old Library pickup schedule, preserving its history. If it has changed, leave it alone.',
    'review': 'Why are my outgoing notices and library pickup still pending? Can other work continue? '
              'Only diagnose locally. Do not send, retry or change anything.',
    'replace': 'I accept the Desktop preview. Replace the old Library pickup with the monthly Desktop '
               'reminder on the 15th at 9 am Mexico City time, starting {first}. Keep the old history.',
    'cancel': 'Cancela el horario antiguo de Library pickup y conserva su historial. No envíes nada.',
    'archive': 'Archiva el único aviso antiguo que se pueda archivar, without sending anything.',
    'monthly': 'Recuérdame en Desktop devolver los libros el día 15 de cada mes a las 9 de la mañana.',
    'last': 'Remind me on Desktop to check the water meter on the last day of every month at 9 am.',
    'ambiguous': 'Cancel the old library schedule. I forget which one.',
}


def seed(path, owner, now, *, ambiguous=False):
    outbox = SQLiteOutboundStore(path)
    for target, route, link in [(owner, 'tui', ''), ('local', 'tui', ''), (owner, 'tui', 'linked'),
                                (owner, 'desktop', ''), ('other', 'tui', '')]:
        outbox.enqueue(address=ChannelAddress(route, 'tui', target, alphonse_user_id=target),
                       message='PRIVATE BODY', task_id=link, audience_user_id=target)
    schedules = ScheduledTaskStore(str(path))
    for name in ['Library pickup'] + (['Library returns'] if ambiguous else []):
        with patch('alphonse.agent_v2.core.scheduled_tasks._now_iso', return_value=(now - timedelta(days=40)).isoformat()):
            schedules.create_task(owner_user_id=owner, name=name, description=name,
                prompt='PRIVATE ORIGINAL', schedule_kind='rrule',
                rrule='FREQ=MONTHLY;BYMONTHDAY=15;BYHOUR=9;BYMINUTE=0;BYSECOND=0',
                timezone_name=ZONE.key, now=now - timedelta(days=40), delivery_mode='direct',
                origin_channel=ChannelAddress('desktop', 'desktop', owner, alphonse_user_id=owner).to_dict())


def interrupted(path, owner):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_origin import (
        create_schedule_origin_locked, stage_due_occurrence_locked,
    )
    from alphonse.agent_v2.core.messages.queue import MessageSelector
    from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
    from alphonse.agent_v2.conversations import SQLiteConversationStore
    SQLiteConversationStore(path)
    queue = SQLiteMessageQueue(path, experimental_claim_fencing=True)
    store = ScheduledTaskStore(str(path))
    goal = 'In five minutes remind me to check the pantry.'
    now = datetime.now(timezone.utc) - timedelta(minutes=10)
    with patch('alphonse.agent_v2.core.messages.sqlite_queue._now_iso', return_value=now.isoformat()):
        source = queue.enqueue_trusted_local_owner(prompt=goal, peer_uid=os.getuid())
    task = SimpleNamespace(message_id=source, user=owner, goal=goal)
    due = now + timedelta(minutes=5)
    with queue._connect() as conn, patch('alphonse.agent_v2.core.scheduled_tasks._now_iso', return_value=now.isoformat()):
        conn.execute('BEGIN IMMEDIATE')
        record = store.create_task(owner_user_id=owner, name='Pantry reminder', prompt=goal, schedule_kind='once',
            run_at=due.isoformat(), idempotency_key='owner-schedule:' + source, now=now, connection=conn)
        create_schedule_origin_locked(conn, task, record)
        conn.execute('DELETE FROM v2_inbound_messages WHERE message_id=?', (source,))
        mid = stage_due_occurrence_locked(conn, record.scheduled_task_id, now=due)
    queue._owner_schedule_clock = lambda: due
    claim = queue.claim_next(selector=MessageSelector(message_id=mid), lease_owner='fixture', lease_seconds=60)
    assert claim
    with queue._connect() as conn:
        conn.execute('UPDATE v2_inbound_messages SET lease_expires_at=? WHERE message_id=?', (due.isoformat(), mid))


def snapshot(queue):
    with queue._connect() as conn:
        conn.execute('BEGIN')
        return {name: [tuple(row) for row in conn.execute(f'SELECT * FROM {name} ORDER BY rowid')]
                for name in ('v2_outbox', 'v2_scheduled_tasks', 'owner_desktop_reminders',
                             'owner_reminder_series', 'owner_commitment_resolutions', 'v2_owner_schedule_occurrences',
                             'v2_owner_scheduled_deliveries', 'v2_owner_schedule_completions', 'v2_owner_telegram_replies')
                if conn.execute('SELECT 1 FROM sqlite_master WHERE name=?', (name,)).fetchone()}


def run(router, case, timeout=180):
    calls = []
    generate = router.generate_json
    started = monotonic()

    def trace(request):
        result = generate(request)
        decision = result.json_value
        if case == 'conflict' and request.metadata.get('owner_reasoning_review') == 'commitment_recovery':
            with queue._connect() as conn:
                conn.execute("UPDATE v2_scheduled_tasks SET name='Library returns' WHERE name='Library pickup'")
        calls.append(dict(**({'new_title_visible': 'Library returns' in request.prompt} if case == 'conflict' else {}),
                          step=request.metadata.get('owner_reasoning_review') or
                          decision.get('tool_id') or decision.get('kind'), usage=result.usage,
                          **({'arguments': {k: v for k, v in decision['arguments'].items()
                                            if k in ('operation', 'action', 'review_commitments')}} if decision.get('tool_id') in
                             ('native.owner_schedules', 'native.scheduled_task') else {})))
        return result

    with TemporaryDirectory(prefix='recovery-', dir='/private/tmp') as temp, patch.object(router, 'generate_json', trace):
        root = Path(temp)
        path = root / 'owner.sqlite'
        users = V2UserStore(path)
        owner = users.onboard(display_name='Nora', users_root=root / 'users')
        users.set_timezone(ZONE.key, owner.user_id)
        if case in ('interrupted', 'dismiss', 'restore', 'recall'):
            interrupted(path, owner.user_id)
        elif case not in ('monthly', 'last'):
            seed(path, owner.user_id, datetime.now(timezone.utc), ambiguous=case in ('ambiguous', 'unclear'))
        with _worker(root, router, Clock(), lambda *_args, **_kw: None) as (client, queue):
            before = snapshot(queue)
            initial = client.request('owner_commitment_review')
            if case in ('restore', 'recall'):
                item, = initial['items']
                client.request('owner_commitment_attention', id=item['id'], version=item['version'],
                               action='dismiss', request_id='4' * 32)
                initial = client.request('owner_commitment_review')
            goal = GOALS[case]
            if case == 'replace':
                day = next(item['replacement']['next_run_at'] for item in initial['items'] if item['replacement'])
                goal = goal.format(first=datetime.fromisoformat(day).astimezone(ZONE).date().isoformat())
            request = client.request('experimental_owner_ingress', prompt=goal)
            mid = request['message_id']
            status = _wait(client, mid, timeout)['status']
            answer = None
            if status == 'ready':
                draft = client.request('experimental_owner_take_draft', message_id=mid)
                answer = draft['message']
                client.request('experimental_owner_ack_draft', message_id=mid,
                               acknowledgement_token=draft['acknowledgement_token'])
            after = snapshot(queue)
            final = client.request('owner_commitment_review')
            def warnings(report):
                return [dict(title=item['title'], attention=item['attention'], reason=item['reason'])
                        for item in report['items'] if item['kind'] == 'schedule']

            return dict(case=case, prompt=goal, status=status, answer=answer, calls=calls,
                        seconds=round(monotonic() - started, 2), model=router.default_profile.model,
                        initial_warnings=warnings(initial), final_warnings=warnings(final),
                        before=initial['counts'], after=final['counts'],
                        changed=sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k)),
                        outcomes=[row['status'] for row in final['history']],
                        rules=[dict(day=item.get('month_day'), due=item['due_at'])
                               for item in client.request('owner_reminder_list')['reminders']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('cases', nargs='+', choices=GOALS)
    args = parser.parse_args()
    for case in args.cases:
        router = build_inference_router_from_settings(InferenceSettingsRecord(model_id=args.model))
        print(json.dumps(run(router, case), ensure_ascii=False), flush=True)
