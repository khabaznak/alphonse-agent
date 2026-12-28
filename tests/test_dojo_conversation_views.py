"""Phase 3 S3b/S5a. Actual owner server and journal with no model, contacts or provider."""
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from alphonse.agent_v2 import reminder_watch
from alphonse.agent_v2.core.core import CoreActivityEvent, CoreUiEvent, ImprovementPhase
from alphonse.agent_v2.ipc import V2DaemonClient, V2DaemonServer
from test_desktop_owner_views import held, service
from test_dojo_desktop_views import notice, snapshot, watch


@pytest.fixture
def desktop(held):
    queue, owner, active, _ = held
    daemon = service(queue)
    owner = owner.user_id
    daemon.runtime.user_store.set_timezone("UTC", owner)
    date = datetime.now(ZoneInfo("UTC")).date().isoformat()
    with TemporaryDirectory(dir='/tmp') as folder:
        path = Path(folder) / 'ipc'
        server = V2DaemonServer(daemon, path, experimental_owner_ingress=True)
        server.start()
        try:
            yield SimpleNamespace(owner=owner, daemon=daemon, server=server, client=V2DaemonClient(path),
                                  path=str(path) + '.watch', scope={'local_date': date}, active=active)
        finally:
            server.stop()
            assert server.wait_quiescent(3)


VIEWS = ('conversation', 'questions', 'owner_work', 'activity')


@pytest.mark.parametrize('view', VIEWS)
def test_s5a_authorization_and_independent_rollback(desktop, view, monkeypatch):
    scope = desktop.scope if view == 'conversation' else {}
    with watch(desktop, view, scope, 'different') as reader:
        assert json.loads(reader.readline()) == {'kind': 'denied'}
    with watch(desktop, view, dict(scope, actor='other')) as reader:
        assert json.loads(reader.readline()) == {'kind': 'denied'}
    with watch(desktop, view, scope) as reader:
        first = notice(reader, 'ready')
        snapshot(desktop, first, view, scope)
        with pytest.raises(RuntimeError):
            snapshot(desktop, first, 'activity' if view != 'activity' else 'questions', {})
        if view == 'conversation':
            with pytest.raises(RuntimeError):
                snapshot(desktop, first, view, {'local_date': '2020-01-01'})
        with desktop.daemon.runtime.queue._connect() as conn:
            conn.execute('UPDATE v2_users SET is_active=0 WHERE user_id=?', (desktop.owner,))
        assert json.loads(reader.readline()) == {'kind': 'denied'}
        with pytest.raises(RuntimeError):
            snapshot(desktop, first, view, scope)
    monkeypatch.setenv(f'ALPHONSE_V2_{view.upper()}_WATCH', '0')
    for other in VIEWS:
        assert ('view_watch' in desktop.client.request('ping', watch=other)) == (other != view)
    desktop.server.experimental_owner_ingress = False
    for other in VIEWS:
        assert desktop.client.request('ping', watch=other) == desktop.client.ping()


def test_s3b_history_change_and_seen_cursor(desktop):
    history = desktop.daemon.runtime.conversation_store
    with watch(desktop, 'conversation', desktop.scope) as reader:
        first = notice(reader, 'ready')
        baseline = snapshot(desktop, first, 'conversation', desktop.scope)
        assert baseline['private_cards_checked']
        start = time.monotonic()
        new = history.record(owner_user_id=desktop.owner, role='assistant', content='Garden notes ' * 160,
                             source='desktop', source_message_id='outbound:garden')
        change = notice(reader, 'changed')
        data = snapshot(desktop, change, 'conversation', desktop.scope)
        elapsed = time.monotonic() - start
        assert elapsed < 1
        print(f'history commit to read {elapsed*1000:.1f} ms')
        assert data['messages'][-1]['sequence'] == new.sequence
        assert len(data['messages']) == len(baseline['messages']) + 1
        assert history.user_has_unseen_messages(owner_user_id=desktop.owner, **desktop.scope)
        newest = history.record(owner_user_id=desktop.owner, role='user', content='What time?',
                                source='desktop', source_message_id='inbound:time')
        desktop.client.request('desktop_mark_conversation_seen', user=desktop.owner,
                               through_sequence=new.sequence, **desktop.scope)
        assert history.user_has_unseen_messages(owner_user_id=desktop.owner, **desktop.scope)
        after = snapshot(desktop, notice(reader, 'changed'), 'conversation', desktop.scope)
        assert after['messages'][-1]['sequence'] == newest.sequence


def test_s3b_activity_wakes_without_writes_and_keeps_legacy_journal(desktop):
    runtime = desktop.daemon.runtime
    with watch(desktop, 'activity', {}) as reader:
        first = notice(reader, 'ready')
        assert not snapshot(desktop, first, 'activity', {})['events']
        start = time.monotonic()
        for user in ('another', desktop.owner):
            runtime.activity_events.append(CoreActivityEvent(ImprovementPhase.PLAN, 'Planning', user,
                task_id='test', user=user, integration_id='desktop', channel_target=user, progress={'status': 'running'}))
        runtime.ui_events.append(CoreUiEvent('state_snapshot', {'status': 'working'}))
        read = snapshot(desktop, notice(reader, 'changed'), 'activity', {})
        elapsed = time.monotonic() - start
        print(f'activity event to read {elapsed*1000:.1f} ms')
        assert elapsed < 1 and 'another' not in str(read)
        assert read['events'][0]['user'] == desktop.owner and 'task-progress:test' in str(read['ui_events'])
        assert read['next_ui_sequence'] > 0
        old = desktop.client.request('desktop_poll', user=desktop.owner, client_id='other-client', **desktop.scope)
        assert old['events'] == read['events'] and old['ui_events']
        desktop.daemon._set_activity_status('working')
        current = snapshot(desktop, notice(reader, 'changed'), 'activity', {})
        assert current['status']['activity']['state'] == 'working'


def test_s3b_no_recurring_read_during_idle_poll(desktop, monkeypatch):
    calls = []
    real = reminder_watch.workspace_snapshot

    def measured(*args):
        calls.append(args[3])
        return real(*args)

    monkeypatch.setattr(reminder_watch, 'workspace_snapshot', measured)
    with ExitStack() as stack:
        streams = {}
        for view in VIEWS:
            scope = desktop.scope if view == 'conversation' else {}
            reader = stack.enter_context(watch(desktop, view, scope))
            start = notice(reader, 'ready')
            snapshot(desktop, start, view, scope)
            streams[view] = reader, start
        assert len(calls) == 8
        calls.clear()
        cpu = time.process_time()
        for _ in range(4):
            result = desktop.client.request('desktop_poll', user=desktop.owner, client_id='reader',
                client_capabilities={'watchedViews': list(VIEWS), 'deferredWidgetContext': True}, **desktop.scope)
            assert not result['status'] and not result['events'] and not result['conversation_has_unseen_messages']
            time.sleep(.8)
        for reader, start in streams.values():
            assert notice(reader, 'heartbeat') == dict(start, kind='heartbeat')
        print(f'3.2s idle: {len(calls)} projections, {(time.process_time()-cpu)*1000:.2f} ms process CPU')
        assert not calls


def activity_read(desktop, frame, base=None):
    params = dict(view="activity", scope={}, generation=frame["generation"], user=desktop.owner)
    if base is not None:
        params["base_revision"] = base
    result = desktop.client.request("desktop_view_snapshot", **params)
    assert result["generation"] == frame["generation"] and result["revision"] >= frame["revision"]
    return result


@pytest.mark.parametrize("rows", [200, 2000])
def test_s3b_busy_activity_journal(desktop, rows, monkeypatch):
    """Measure a single fresh progress event after a busy history of distinct tasks."""
    rendered = []
    render = desktop.daemon._a2ui.task_progress

    def count(task, progress):
        rendered.append(task)
        return render(task, progress)

    monkeypatch.setattr(desktop.daemon._a2ui, "task_progress", count)
    monkeypatch.setattr(desktop.daemon.runtime.conversation_store, "event_for_source_message_id",
                        lambda **kwargs: pytest.fail("per-task history lookup"))
    def report(task):
        desktop.daemon.runtime.activity_events.append(CoreActivityEvent(
            ImprovementPhase.PLAN, "Planning", desktop.owner, task_id=task, user=desktop.owner,
            integration_id="desktop", channel_target=desktop.owner, progress={"status": "completed"}))

    for index in range(rows):
        report(f"task-{index}")
    with watch(desktop, "activity", {}) as reader:
        first = notice(reader, "ready")
        initial = activity_read(desktop, first)
        assert initial["data"]["progress_count"] == rows * 4
        assert len(rendered) == rows  # A monitor read builds no cards.
        rendered.clear()
        start = time.monotonic()
        cpu = time.process_time()
        report("fresh")
        data = activity_read(desktop, notice(reader, "changed"), initial["revision"])["data"]
        elapsed, cost = time.monotonic() - start, time.process_time() - cpu
        payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
        print(f"{rows} prior tasks: {elapsed*1000:.1f} ms wall, {cost*1000:.1f} ms process CPU, {len(payload)} B")
        assert data["events"][-1]["task_id"] == "fresh"
        assert b"task-progress:fresh" in payload
        assert rendered == ["fresh"]
        assert data["base_revision"] == initial["revision"]
        assert data["removed_tasks"] == (["task-0"] if rows == 2000 else [])
        assert data["progress_count"] == len(data["ui_events"]) == 4
        assert len(payload) < 4096  # One short synthetic task plus status and optional eviction.
        assert elapsed < 1


def progress_event(home, task, status="running", actor=None):
    owner = actor or home.owner
    home.daemon.runtime.activity_events.append(CoreActivityEvent(
        ImprovementPhase.PLAN, "Planning", task, task_id=task, user=owner, integration_id="desktop",
        channel_target=owner, progress={"status": status, "goal": f"Plan {task}"}))


def test_s3b_delta_requires_last_response_across_loss_and_reconnect(desktop):
    progress_event(desktop, "garden")
    progress_event(desktop, "lost-bag", actor="other")
    progress_event(desktop, "shade")
    with watch(desktop, "activity", {}) as stream:
        first = notice(stream, "ready")
        initial = activity_read(desktop, first, first["revision"])
        assert "base_revision" not in initial["data"]  # No prior successful read.
        assert initial["data"]["progress_count"] == 6
        assert "lost-bag" not in str(initial)
        progress_event(desktop, "garden", "completed")
        frame = notice(stream, "changed")
        dropped = activity_read(desktop, frame, initial["revision"])
        assert dropped["data"]["base_revision"] == initial["revision"]
        assert "shade" not in str(dropped) and dropped["data"]["progress_count"] == 4
        # Simulate losing the socket response and a further change before retry.
        progress_event(desktop, "shade", "failed")
        current = notice(stream, "changed")
        repair = activity_read(desktop, current, initial["revision"])
        assert "base_revision" not in repair["data"]
        assert repair["data"]["progress_count"] == 8
        assert "completed" in str(repair) and "failed" in str(repair)
        assert activity_read(desktop, current) == repair  # Old Phase 3 peer.
        assert activity_read(desktop, current, repair["revision"])["data"]["ui_events"] == []
        with watch(desktop, "activity", {}) as other:
            new = notice(other, "ready")
            assert new["generation"] != first["generation"]
            assert activity_read(desktop, new, new["revision"])["data"] == repair["data"]


def test_s3b_current_positions_deletion_and_compatibility(desktop):
    progress_event(desktop, "keep", "completed")
    progress_event(desktop, "private-garden", "completed")
    store = desktop.daemon.runtime.conversation_store
    with watch(desktop, "activity", {}) as stream:
        initial = activity_read(desktop, notice(stream, "ready"))
        event = store.record(owner_user_id=desktop.owner, role="user", content="Private request",
                             source="desktop", source_message_id="inbound:private-garden")
        updated = activity_read(desktop, notice(stream, "changed"), initial["revision"])
        data = updated["data"]
        assert data["progress_count"] == 4 and "keep" not in str(data)
        model = data["ui_events"][2]["event"]["value"]["updateDataModel"]["value"]
        assert (model["request_sequence"], model["request_created_at"]) == (event.sequence, event.created_at)
        assert store.delete(owner_user_id=desktop.owner, event_id=event.event_id)
        removed = activity_read(desktop, notice(stream, "changed"), updated["revision"])
        assert removed["data"]["removed_tasks"] == ["private-garden"]
        assert removed["data"]["ui_events"] == []
        assert "private-garden" not in str(removed["data"]["events"])
    progress_event(desktop, "private-garden", "failed")
    with watch(desktop, "activity", {}) as stream:
        fresh = activity_read(desktop, notice(stream, "ready"))
        assert "private-garden" not in str(fresh) and "keep" in str(fresh)
    old = desktop.client.request("desktop_poll", user=desktop.owner, client_id="old", **desktop.scope)
    assert "private-garden" not in str(old) and "keep" in str(old)


def test_s3b_status_and_ui_changes_do_not_rebuild_progress(desktop):
    progress_event(desktop, "garden")
    with watch(desktop, "activity", {}) as stream:
        first = activity_read(desktop, notice(stream, "ready"))
        desktop.daemon.runtime.ui_events.append(CoreUiEvent("state_snapshot", {"status": "working"}))
        ui = activity_read(desktop, notice(stream, "changed"), first["revision"])
        assert not ui["data"]["reuse_ui"] and ui["data"]["ui_events"]
        assert ui["data"]["progress_count"] == 0
        desktop.daemon._set_activity_status("working")
        status = activity_read(desktop, notice(stream, "changed"), ui["revision"])
        assert status["data"]["reuse_ui"] and not status["data"]["ui_events"]
        assert status["data"]["status"]["activity"]["state"] == "working"


def test_s3b_eviction_reorders_surviving_tasks_and_skips_unseen_revisions(desktop):
    progress_event(desktop, "gate")
    progress_event(desktop, "chair")
    for _ in range(1998):
        progress_event(desktop, "gate")
    with watch(desktop, "activity", {}) as stream:
        initial = activity_read(desktop, notice(stream, "ready"))
        progress_event(desktop, "table")
        notice(stream, "changed")  # The client missed this change.
        desktop.daemon._set_activity_status("working")
        data = activity_read(desktop, notice(stream, "changed"), initial["revision"])["data"]
        assert data["base_revision"] == initial["revision"]
        assert data["task_order"] == ["chair", "gate", "table"]
        assert data["removed_tasks"] == [] and "task-progress:chair" not in str(data["ui_events"])


def test_s5a_base_cannot_bypass_view_or_owner_checks(desktop):
    with watch(desktop, "activity", {}) as stream:
        ready = notice(stream, "ready")
        initial = activity_read(desktop, ready)
        params = dict(view="activity", user=desktop.owner, scope={},
                      generation=ready["generation"], base_revision=initial["revision"])
        for invalid in ({"user": "other"}, {"scope": {"actor": "other"}}, {"view": "questions"},
                        {"generation": "other"}, *({"base_revision": value} for value in (False, 0, None, 2**53, "1"))):
            with pytest.raises(RuntimeError):
                desktop.client.request("desktop_view_snapshot", **(params | invalid))
        with desktop.daemon.runtime.queue._connect() as conn:
            conn.execute('UPDATE v2_users SET is_active=0 WHERE user_id=?', (desktop.owner,))
        with pytest.raises(RuntimeError):
            desktop.client.request("desktop_view_snapshot", **params)
        assert json.loads(stream.readline()) == {"kind": "denied"}


def test_s3b_unanchored_task_crosses_midnight(desktop):
    before, after = "2026-12-28T23:56:00Z", "2026-12-29T00:03:00Z"

    def report(at):
        desktop.daemon.runtime.activity_events.append(CoreActivityEvent(
            ImprovementPhase.PLAN, "Checking", "Gate", task_id="gate", user=desktop.owner,
            integration_id="desktop", channel_target=desktop.owner, progress={"status": "running"}, occurred_at=at))

    report(before)
    with watch(desktop, "activity", {}) as stream:
        initial = activity_read(desktop, notice(stream, "ready"))
        report(after)
        delta = activity_read(desktop, notice(stream, "changed"), initial["revision"])
    with watch(desktop, "activity", {}) as stream:
        fresh = activity_read(desktop, notice(stream, "ready"))
    for result in (delta, fresh):
        model = result["data"]["ui_events"][2]["event"]["value"]["updateDataModel"]["value"]
        assert model["first_activity_at"] == before and model["updated_at"] == after


def test_s5a_mistargeted_guest_is_withheld_on_both_paths(desktop):
    progress_event(desktop, "own")
    desktop.daemon.runtime.activity_events.append(CoreActivityEvent(
        ImprovementPhase.PLAN, "Checking", "guest-only", task_id="guest-only", user="guest",
        integration_id="desktop", channel_target=desktop.owner, progress={"status": "running"}))
    desktop.daemon._set_active_work(SimpleNamespace(message_id="guest-only",
        message=SimpleNamespace(user="guest", prompt="guest-only")))
    with watch(desktop, "activity", {}) as stream:
        watched = activity_read(desktop, notice(stream, "ready"))
    legacy = desktop.client.request("desktop_poll", user=desktop.owner, client_id="legacy", **desktop.scope)
    for result in (watched["data"], legacy):
        assert "guest-only" not in str(result) and result["events"][0]["task_id"] == "own"
        assert not result["status"]["active_work"]
