from types import SimpleNamespace

import pytest

from alphonse.agent_v2.automations import EventAutomationStore
from alphonse.agent_v2.core.intelligence.task_state import TaskState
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
    assert result["members"][0] == {"user_id": admin, "display_name": "Alex"}
