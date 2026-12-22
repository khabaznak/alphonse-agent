from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from alphonse.agent_v2.automations import EventAutomationStore
from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.messages import CommunicationChannel, SQLiteMessageQueue
from alphonse.agent_v2.core.projects import ProjectStore
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.core.scheduled_tasks import ScheduledTaskStore
from alphonse.agent_v2.ipc import V2DaemonServer
from alphonse.agent_v2.users import V2UserStore
from alphonse.agent_v2.work_dashboard import work_dashboard


@pytest.fixture
def dashboard(tmp_path):
    users = V2UserStore(":memory:")
    admin = users.onboard(display_name="Alex", users_root=tmp_path / "users")
    member = users.create_user(display_name="Ren", role="member")
    projects = ProjectStore(":memory:")
    private = projects.create_project(name="Private member project", root_path=tmp_path / "private", owner_user_id=member.user_id)
    shared = projects.create_project(name="Shared repair", root_path=tmp_path / "shared", owner_user_id=member.user_id, visibility="shared")
    projects.add_member(shared.project_id, admin.user_id)
    event_store = EventAutomationStore(":memory:")
    event_store.register_event_type(event_type="sensor.water", version="1", schema={"type": "object"})
    runtime = SimpleNamespace(user_store=users, project_store=projects, question_store=SQLiteQuestionStore(":memory:"),
                              schedule_store=ScheduledTaskStore(":memory:"))
    return runtime, event_store, admin.user_id, member.user_id, private.project_id, shared.project_id


def save_work(runtime, owner, project, task_id, status="running"):
    task = TaskState(task_id=task_id, user=owner, project_id=project, goal=task_id, metadata={"private": "private reasoning"})
    runtime.question_store.save_task_checkpoint(task, status=status)


def test_dashboard_exposes_only_authorized_other_owner_work(dashboard):
    runtime, events, admin, member, private, shared = dashboard
    save_work(runtime, admin, "", "everyday")
    save_work(runtime, admin, shared, "owner shared")
    save_work(runtime, member, shared, "member shared")
    save_work(runtime, member, shared, "member completed", status="done")
    save_work(runtime, member, private, "member private")
    save_work(runtime, member, "", "member everyday")
    current = work_dashboard(runtime, events, actor=admin)
    assert {row["task_id"] for row in current["work_items"]} == {"everyday", "owner shared", "member shared", "member completed"}
    assert {row["project_id"] for row in current["projects"]} == {shared}
    assert current["project_summaries"][shared] == {"total": 3, "completed": 1}
    assert all(set(member) == {"user_id", "display_name"} for member in current["members"])
    assert "private reasoning" not in str(current) and "root_path" not in str(current)

    other_view = work_dashboard(runtime, events, actor=member)
    assert {row["task_id"] for row in other_view["work_items"]} == {"member shared", "member private", "member everyday", "member completed"}
    assert other_view["project_summaries"][shared] == {"total": 2, "completed": 1}
    runtime.project_store.remove_member(shared, admin)
    after = work_dashboard(runtime, events, actor=admin)
    assert not after["projects"] and not after["project_summaries"]
    assert [row["task_id"] for row in after["work_items"]] == ["everyday"]


def test_dashboard_filters_runtime_checkpoints_before_paging_active_work(dashboard):
    runtime, events, admin, member, _, shared = dashboard
    store = runtime.question_store
    save_work(runtime, admin, shared, "Earlier delegated work")
    question = store.create_question(
        task=TaskState(task_id="Awaiting family input", user=admin, project_id=shared, goal="Arrange delivery"),
        question="Which delivery window works?", respondent_user_id=member,
    )
    for index in range(101):
        store.save_task_checkpoint(TaskState(
            task_id=f"conversation-{index}", user=admin, goal="An ordinary conversation",
            intelligence_engine="single_loop_experimental",
            metadata={"single_loop_checkpoint": {"state": {"status": "completed"}}},
        ), status="running")
    for task_id, status in (("Retired checkpoint", "waiting_user"), ("Historical project work", "done")):
        store.save_task_checkpoint(TaskState(
            task_id=task_id, user=admin, project_id=shared, goal=task_id,
            intelligence_engine="hierarchical_v3",
        ), status=status)
    save_work(runtime, admin, shared, "Queued without a queue store", status="queued")
    with store._connect() as connection:
        connection.execute(
            "UPDATE v2_task_checkpoints SET task_state_json=json_remove(task_state_json, '$.intelligence_engine') WHERE task_id=?",
            ("Earlier delegated work",),
        )

    result = work_dashboard(runtime, events, actor=admin)
    rows = {row["task_id"]: row for row in result["work_items"]}
    assert set(rows) == {"Earlier delegated work", question.task_id, "Historical project work"}
    assert rows[question.task_id]["status"] == "waiting_user"
    assert rows[question.task_id]["waiting_for_user_id"] == member
    assert [item.question_id for item in store.list_pending_for_respondent(member)] == [question.question_id]
    assert result["project_summaries"][shared] == {"total": 3, "completed": 1}
    assert result["unavailable"] == [] and not result["truncated"] and not result["open_work_truncated"]
    assert store.load_task_checkpoint("conversation-0") is not None
    assert store.load_task_checkpoint("Retired checkpoint") is not None


def test_dashboard_keeps_only_live_queued_work_and_question_blockers(dashboard, tmp_path):
    runtime, events, admin, member, _, shared = dashboard
    path = tmp_path / "active-work.sqlite3"
    store = runtime.question_store = SQLiteQuestionStore(path)
    channel = CommunicationChannel(SQLiteMessageQueue(path))

    def ask(task_id):
        return store.create_question(
            task=TaskState(task_id=task_id, user=admin, project_id=shared, goal="Arrange delivery"),
            question="Which time works?", respondent_user_id=member,
        )

    waiting = ask("Waiting for current decision")
    expired = ask("Expired unswept decision")
    answered = ask("Resume after member answered")
    result = store.route_answer(respondent_user_id=member, question_id=answered.question_id, text="After 1 pm")
    assert result.resumed_task is not None
    channel.queue_message(prompt="After 1 pm", user=member, project_id=shared, metadata={
        "routing_disposition": "correlated_response",
        "task_state": result.resumed_task.to_dict(), "answered_question_id": answered.question_id,
    })
    store.save_task_checkpoint(TaskState(task_id="Queued for the owner", message_id="owner-envelope", user=admin,
                                        project_id=shared, goal="Complete delivery"), status="queued")
    channel.queue_message(prompt="Complete delivery", user=admin, project_id=shared, message_id="owner-envelope")
    store.save_task_checkpoint(TaskState(task_id="Mismatched question", user=admin, project_id=shared, goal="Unrelated",
        metadata={"pending_question_id": waiting.question_id}), status="waiting_user")
    store.save_task_checkpoint(TaskState(task_id="Missing question", user=admin, project_id=shared, goal="Lost blocker",
        metadata={"pending_question_id": "missing"}), status="waiting_user")
    save_work(runtime, admin, shared, "Missing queued message", status="queued")
    save_work(runtime, admin, shared, "Unrelated queued message", status="queued")
    channel.queue_message(prompt="Unrelated work", user=member, project_id=shared, message_id="Unrelated queued message")
    save_work(runtime, admin, shared, "Corrupt running checkpoint")
    save_work(runtime, admin, shared, "Genuine historical failure", status="failed")
    with store._connect() as connection:
        connection.execute("UPDATE v2_questions SET expires_at = ? WHERE question_id = ?",
                           ("2020-01-01T00:00:00+00:00", expired.question_id))
        connection.execute("INSERT INTO v2_scheduled_handoffs(message_id,task_id,owner_id) VALUES(?,?,?)",
                           ("missing-envelope", "Missing queued message", admin))
        connection.execute("UPDATE v2_task_checkpoints SET task_state_json=? WHERE task_id=?",
                           ("{", "Corrupt running checkpoint"))

    dashboard_result = work_dashboard(runtime, events, actor=admin)
    rows = {item["task_id"]: item for item in dashboard_result["work_items"]}
    assert set(rows) == {waiting.task_id, answered.task_id, "Queued for the owner", "Genuine historical failure"}
    assert rows[waiting.task_id]["waiting_for_user_id"] == member
    assert rows[answered.task_id]["status"] == "queued"
    assert dashboard_result["project_summaries"][shared] == {"total": 4, "completed": 0}
    assert dashboard_result["unavailable"] == [] and not dashboard_result["open_work_truncated"]
    attention = store.list_work_checkpoints(owner_id=admin, view="attention")
    assert {item["task_id"] for item in attention} == {waiting.task_id, "Genuine historical failure"}
    assert store.get_question(expired.question_id).status == "pending"
    assert store.load_task_checkpoint("Missing queued message") is not None


def test_dashboard_reports_when_open_work_count_is_truncated(dashboard, monkeypatch):
    runtime, events, admin, _, _, shared = dashboard
    monkeypatch.setattr("alphonse.agent_v2.work_dashboard._WORK_LIMIT", 1)
    save_work(runtime, admin, shared, "Open project work")
    save_work(runtime, admin, shared, "Finished project work", status="done")
    save_work(runtime, admin, shared, "Another finished task", status="done")

    history_limited = work_dashboard(runtime, events, actor=admin)
    assert history_limited["truncated"] and not history_limited["open_work_truncated"]

    save_work(runtime, admin, shared, "Another open task")
    active_limited = work_dashboard(runtime, events, actor=admin)
    assert active_limited["truncated"] and active_limited["open_work_truncated"]


def test_dashboard_preserves_the_cutoff_for_expired_input_in_recent_work(dashboard):
    runtime, events, admin, member, _, shared = dashboard
    store = runtime.question_store

    def question(task_id, owner, project="", *, expires_in_seconds=None):
        return store.create_question(
            task=TaskState(task_id=task_id, user=owner, project_id=project, goal=task_id),
            question="Private question wording", expires_in_seconds=expires_in_seconds,
        )

    own = question("Owner everyday expiry", admin, expires_in_seconds=60)
    shared_question = question("Shared expiry", member, shared, expires_in_seconds=60)
    member_everyday = question("Member everyday expiry", member, expires_in_seconds=60)
    still_pending = question("Still waiting", admin)
    cancelled = question("Manually cancelled", admin)
    assert store.cancel_question(cancelled.question_id)
    save_work(runtime, admin, "", "Ordinary everyday history", status="done")
    store.save_task_checkpoint(TaskState(
        task_id="Wrong task reference", user=admin, goal="Wrong task reference",
        metadata={"pending_question_id": own.question_id},
    ), status="cancelled")

    sweep_at = (max(datetime.fromisoformat(item.expires_at) for item in (own, shared_question, member_everyday))
                + timedelta(seconds=10)).isoformat()
    store.expire_questions(now=sweep_at)
    result = work_dashboard(runtime, events, actor=admin)
    rows = {item["task_id"]: item for item in result["work_items"]}

    assert set(rows) == {own.task_id, shared_question.task_id, still_pending.task_id}
    for question_record in (own, shared_question):
        row = rows[question_record.task_id]
        assert row["status"] == "cancelled"
        assert row["expired_question_at"] == question_record.expires_at
        assert row["updated_at"] == sweep_at
        assert row["waiting_for_user_id"] is None and not row["can_answer"]
    assert rows[still_pending.task_id]["waiting_for_user_id"] == admin
    assert rows[still_pending.task_id]["can_answer"]
    assert "expired_question_at" not in rows[still_pending.task_id]
    assert "Private question wording" not in str(result)

    other_rows = {row["task_id"] for row in work_dashboard(runtime, events, actor=member)["work_items"]}
    assert other_rows == {shared_question.task_id, member_everyday.task_id}


def test_dashboard_uses_exact_reminder_message_and_excludes_raw_schedule_and_event_data(dashboard):
    runtime, events, admin, member, private, shared = dashboard
    task = runtime.schedule_store.create_task(owner_user_id=admin, project_id=shared, name="Prescribed-time reminder",
        description="Follow the care plan you already have.", prompt="private delivery prompt", delivery_mode="direct",
        schedule_kind="once", run_at="2030-12-03T18:00:00Z",
        origin_channel={"reminder_recipient_user_id": member, "delivery_channels": ["private destination"]})
    runtime.schedule_store.create_task(owner_user_id=member, project_id=private, name="Private schedule",
        prompt="private definition prompt", schedule_kind="once", run_at="2030-12-03T18:00:00Z")
    event = events.create_event_automation(owner_user_id=admin, project_id=shared, name="Leak alert",
        prompt="private event prompt", event_type="sensor.water", event_version="1", filters={"source": "private event filter"})
    events.create_event_automation(owner_user_id=admin, project_id=private, name="Inaccessible trigger",
        prompt="private inaccessible event prompt", event_type="sensor.water", event_version="1")

    result = work_dashboard(runtime, events, actor=admin)
    assert result["unavailable"] == [] and not result["truncated"]
    assert [row["scheduled_task_id"] for row in result["schedules"]] == [task.scheduled_task_id]
    [reminder] = result["schedules"]
    assert reminder["reminder_message"] == "Reminder: Follow the care plan you already have."
    assert reminder["reminder_recipient_user_id"] == member
    assert reminder["schedule"]["kind"] == "once"
    assert result["project_summaries"][shared] == {"total": 1, "completed": 0}
    assert result["events"] == [{"automation_id": event.automation_id, "project_id": shared, "owner_user_id": admin,
                                 "name": "Leak alert", "status": "active", "event_type": "sensor.water",
                                 "updated_at": event.updated_at}]
    for forbidden in ("private destination", "private delivery prompt", "private event filter", "private definition prompt", "Inaccessible trigger"):
        assert forbidden not in str(result)


def test_dashboard_ipc_requires_verified_peer_and_current_owner(dashboard):
    runtime, events, admin, member, _, _ = dashboard
    server = object.__new__(V2DaemonServer)
    server.daemon = SimpleNamespace(runtime=runtime, event_store=events)
    request = {"method": "work_dashboard", "params": {"actor_user_id": admin}}
    with pytest.raises(PermissionError, match="work_dashboard_actor_required"):
        server._dispatch(request)
    with pytest.raises(PermissionError, match="work_dashboard_actor_required"):
        server._dispatch({**request, "params": {"actor_user_id": member}}, work_dashboard_peer_verified=True)
    with pytest.raises(PermissionError, match="work_dashboard_actor_required"):
        server._dispatch({**request, "params": {"actor_user_id": admin, "owner_user_id": member}}, work_dashboard_peer_verified=True)
    result = server._dispatch(request, work_dashboard_peer_verified=True)
    assert result["project_checks_available"] is True
    server.daemon.experimental_owner_only = True
    assert server._dispatch(request, work_dashboard_peer_verified=True)["project_checks_available"] is False
    assert result["members"][0] == {"user_id": admin, "display_name": "Alex"}
