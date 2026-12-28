"""Read-only, household-scoped sources for the Desktop work dashboard."""
from __future__ import annotations

from typing import Any

from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER, ScheduledTaskRecord
from alphonse.agent_v2.work_items import project_work_items

from .owner_reminder_snapshot import schedule_deadline, visible_schedule


_MEMBER_LIMIT = 100
_PROJECT_LIMIT = 100
_WORK_LIMIT = 99
_SCHEDULE_LIMIT = 1000
_EVENT_LIMIT = 100
_RESULT_LIMIT = 500


def work_dashboard(runtime: Any, event_store: Any, *, actor: str) -> dict[str, Any]:
    member = runtime.user_store.get_user(actor)
    if member is None or not member.is_active:
        raise PermissionError("work_dashboard_actor_required")

    roster = runtime.user_store.list_users(active_only=True)
    members = [member, *(user for user in roster if user.user_id != actor)][:_MEMBER_LIMIT]
    project_rows = runtime.project_store.list_visible_projects(actor, requester_is_admin=False)
    projects = {project.project_id: project for project in project_rows[:_PROJECT_LIMIT]}
    open_work_truncated = len(project_rows) > _PROJECT_LIMIT
    truncated = len(roster) > _MEMBER_LIMIT or open_work_truncated
    unavailable: set[str] = set()

    # Project membership does not grant another member's checkpoints. Only
    # an existing administrator may see another owner's work here, and only
    # within a shared project that both can access.
    owner_projects = {actor: set(projects)}
    if runtime.user_store.is_admin(actor):
        eligible = {user.user_id for user in members if user.user_id != actor}
        omitted_members = {user.user_id for user in roster if user.user_id != actor} - eligible
        for project_id, project in projects.items():
            if project.visibility != "shared" or project.is_system_home:
                continue
            participants = set(runtime.project_store.list_members(project_id)) | {project.owner_user_id}
            open_work_truncated = open_work_truncated or bool(participants & omitted_members)
            for owner in participants & eligible:
                owner_projects.setdefault(owner, set()).add(project_id)

    def allowed(owner: str, project_id: str) -> bool:
        return (owner == actor and not project_id) or project_id in owner_projects[owner]

    work = []
    grant_deadlines = {}
    schedules = []
    summaries = {project_id: {"total": 0, "completed": 0} for project_id in projects}
    for owner in sorted(owner_projects, key=lambda owner: (owner != actor, owner)):
        try:
            page = project_work_items(runtime, actor=actor, owner=owner, view="active", limit=_WORK_LIMIT, offset=0)
            visible_work = [row for row in page["items"] if allowed(owner, row["project_id"])]
            remaining = _RESULT_LIMIT - len(work)
            open_work_truncated = open_work_truncated or page["has_more"] or len(visible_work) > remaining
            if owner == actor or owner_projects[owner]:
                history = project_work_items(runtime, actor=actor, owner=owner, view="history", limit=_WORK_LIMIT, offset=0)
                visible_work.extend(
                    row for row in history["items"]
                    if allowed(owner, row["project_id"])
                    and (not row["everyday"] or (owner == actor and "expired_question_at" in row))
                )
                truncated = truncated or history["has_more"]
            work.extend(visible_work[:remaining])
            truncated = truncated or len(visible_work) > remaining
            for project_id, summary in page["project_summaries"].items():
                if project_id in owner_projects[owner]:
                    summaries[project_id]["total"] += summary["total"]
                    summaries[project_id]["completed"] += summary["completed"]
        except Exception:
            unavailable.add("work")

        try:
            definitions = runtime.schedule_store.list_tasks(owner_user_id=owner, limit=_SCHEDULE_LIMIT)
            truncated = truncated or len(definitions) == _SCHEDULE_LIMIT
            for definition in definitions:
                if not allowed(owner, definition.project_id):
                    continue
                if not visible_schedule(runtime, actor, definition, grant_deadlines):
                    continue
                if len(schedules) < _RESULT_LIMIT:
                    schedules.append(_schedule(definition))
                else:
                    truncated = True
                if definition.status != "cancelled" and definition.project_id in summaries:
                    summaries[definition.project_id]["total"] += 1
                    summaries[definition.project_id]["completed"] += int(definition.status == "completed")
        except Exception:
            unavailable.add("schedules")

    events = []
    try:
        if event_store is not None:
            visible = [event for event in event_store.visible_automations(actor_user_id=actor)
                       if event.owner_user_id == actor and allowed(actor, event.project_id)]
            truncated = truncated or len(visible) > _EVENT_LIMIT
            events = [{"automation_id": event.automation_id, "project_id": event.project_id,
                       "owner_user_id": event.owner_user_id, "name": event.name, "status": event.status,
                       "event_type": str(event.trigger.get("event_type") or ""), "updated_at": event.updated_at}
                      for event in visible[:_EVENT_LIMIT]]
    except Exception:
        unavailable.add("events")

    result = {
        "members": [{"user_id": user.user_id, "display_name": user.display_name} for user in members],
        "projects": [{"project_id": project.project_id, "owner_user_id": project.owner_user_id,
                      "name": project.name, "description": project.description, "visibility": project.visibility,
                      "status": project.status, "is_system_home": project.is_system_home}
                     for project in projects.values()],
        "work_items": work,
        "project_summaries": summaries,
        "schedules": schedules,
        "events": events,
        "open_work_truncated": open_work_truncated,
        "truncated": truncated or open_work_truncated,
        "unavailable": sorted(unavailable),
    }
    return schedule_deadline(result, grant_deadlines, "schedules")


def _schedule(task: ScheduledTaskRecord) -> dict[str, Any]:
    row = {"scheduled_task_id": task.scheduled_task_id, "project_id": task.project_id,
           "owner_user_id": task.owner_user_id, "name": task.name, "description": task.description,
           "schedule": {key: task.schedule[key] for key in ("kind", "run_at", "rrule", "dtstart")
                        if key in task.schedule},
           "timezone": task.timezone, "status": task.status, "next_run_at": task.next_run_at,
           "last_run_at": task.last_run_at, "updated_at": task.updated_at, "job_kind": task.job_kind, "delivery_mode": task.delivery_mode}
    if task.job_kind == OWNER_TELEGRAM_REMINDER and task.delivery_mode == "direct" and task.job_version == 1:
        message = task.payload.get("message")
        if isinstance(message, str) and message.strip():
            row.update(reminder_message=message, reminder_recipient_user_id=task.owner_user_id)
    elif task.job_kind == "prompt" and task.delivery_mode == "direct" and task.job_version == 1:
        row.update(reminder_message="Reminder: " + str(task.description or task.name or "Reminder").strip(),
                   reminder_recipient_user_id=str(task.origin_channel.get("reminder_recipient_user_id") or "").strip()
                   or task.owner_user_id)
    return row
