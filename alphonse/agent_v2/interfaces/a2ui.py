"""Deterministic A2UI v0.9.1 projection for trusted Alphonse UI facts.

The first catalog intentionally projects only persisted question interrupts. It
does not accept model-authored component trees or permit arbitrary actions.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from alphonse.agent_v2.core.intelligence.simple_loop.gmail_digest import GMAIL_DIGEST_MAX_SOURCES
from alphonse.agent_v2.core.questions import QuestionInterrupt


A2UI_VERSION = "v0.9.1"
ALPHONSE_DESKTOP_CATALOG_ID = "alphonse.desktop.catalog.v2"
# Four nodes per source, 12 twelve-node actions, and room for their card wrappers.
MAX_PRIVATE_GMAIL_COMPONENTS = GMAIL_DIGEST_MAX_SOURCES * 4 + 160
SUPPORTED_COMPONENTS = frozenset({"Card", "Row", "Column", "List", "Text", "Button", "TextInput", "Status", "Divider", "Icon", "CheckBox", "ChoicePicker", "DateTimeInput", "Table", "Disclosure", "Markdown", "EmailCitation"})
SUPPORTED_ICONS = frozenset({"check", "info", "warning", "error", "calendar", "clock", "list", "progress"})


class A2UiAdapter:
    """Build a small, validated A2UI stream from known question records."""

    catalog_id = ALPHONSE_DESKTOP_CATALOG_ID

    def server_capabilities(self) -> dict[str, Any]:
        return {"supportedCatalogIds": [self.catalog_id], "inlineCatalogs": False}

    def question_opened(self, question: QuestionInterrupt, *, timezone: str = "UTC") -> list[dict[str, Any]]:
        surface_id = surface_id_for_question(question.question_id)
        components = _question_components(question)
        data_model = {
            "question": {
                "id": question.question_id,
                "task_id": question.task_id,
                "project_id": question.project_id,
                "kind": question.kind,
                "message": question.message,
                "created_at": question.created_at,
                "choices": [choice.to_dict() for choice in question.choices],
            },
            "answer": _initial_answer(question),
            "timezone": str(timezone or "UTC"),
        }
        messages = [
            {
                "version": A2UI_VERSION,
                "createSurface": {
                    "surfaceId": surface_id,
                    "catalogId": self.catalog_id,
                    "sendDataModel": False,
                },
            },
            {"version": A2UI_VERSION, "updateComponents": {"surfaceId": surface_id, "components": components}},
            {"version": A2UI_VERSION, "updateDataModel": {"surfaceId": surface_id, "path": "/", "value": data_model}},
        ]
        for message in messages:
            validate_envelope(message)
        return messages

    def question_closed(self, question_id: str) -> dict[str, Any]:
        message = {"version": A2UI_VERSION, "deleteSurface": {"surfaceId": surface_id_for_question(question_id)}}
        validate_envelope(message)
        return message

    def scheduled_task_created(self, task: dict[str, Any], *, project_name: str = "") -> list[dict[str, Any]]:
        """Project a persisted scheduled-task record into a trusted confirmation card."""
        task_id = str(task.get("scheduled_task_id") or "").strip()
        if not task_id:
            raise ValueError("scheduled_task_id_required")
        surface_id = f"scheduled-task:{task_id}"
        name = str(task.get("name") or "Scheduled task").strip()
        description = str(task.get("description") or "").strip()
        prompt = str(task.get("prompt") or "").strip()
        schedule_summary = str(task.get("schedule_summary") or "Scheduled").strip()
        raw_schedule = dict(task.get("schedule")) if isinstance(task.get("schedule"), dict) else {}
        next_run = str(task.get("next_run_at") or "").strip()
        timezone = str(task.get("timezone") or "UTC").strip() or "UTC"
        month, day, when = _scheduled_date_display(next_run, timezone)
        schedule_detail = "One-time reminder" if str(raw_schedule.get("kind") or "") == "once" else schedule_summary
        details = [schedule_detail, timezone]
        if project_name:
            details.append(f"Project: {project_name}")
        body_children = ["prompt_label", "prompt"]
        components: list[dict[str, Any]] = [
            {"id": "root", "component": "Card", "children": ["header", "body", "actions"]},
            {"id": "header", "component": "Row", "children": ["calendar", "summary"], "align": "center"},
            {"id": "calendar", "component": "Column", "children": ["calendar_month", "calendar_day"]},
            {"id": "calendar_month", "component": "Text", "text": month},
            {"id": "calendar_day", "component": "Text", "text": day},
            {"id": "summary", "component": "Column", "children": ["title", "name", "when", "details"]},
            {"id": "title", "component": "Status", "text": "Scheduled"},
            {"id": "name", "component": "Text", "text": name},
            {"id": "when", "component": "Text", "text": when},
            {"id": "details", "component": "Text", "text": " · ".join(details)},
            {"id": "body", "component": "Column", "children": body_children},
            {"id": "prompt_label", "component": "Text", "text": "What Alphonse will do"},
            {"id": "prompt", "component": "Text", "text": prompt or "No action description was provided."},
            {"id": "actions", "component": "Row", "children": ["view", "dismiss"], "align": "center"},
            {"id": "view", "component": "Button", "label": "View task", "action": {"name": "view_scheduled_task", "context": {"scheduled_task_id": task_id}}},
            {"id": "dismiss", "component": "Button", "label": "Close", "action": {"name": "dismiss_surface", "context": {"surface_id": surface_id}}},
        ]
        if description:
            body_children.append("description")
            components.append({"id": "description", "component": "Text", "text": description})
        messages = [
            {"version": A2UI_VERSION, "createSurface": {"surfaceId": surface_id, "catalogId": self.catalog_id, "sendDataModel": False}},
            {"version": A2UI_VERSION, "updateComponents": {"surfaceId": surface_id, "components": components}},
            {
                "version": A2UI_VERSION,
                "updateDataModel": {
                    "surfaceId": surface_id,
                    "path": "/",
                    "value": {
                        "scheduled_task_id": task_id,
                        "name": name,
                        "description": description,
                        "prompt": prompt,
                        "schedule": raw_schedule,
                        "schedule_summary": schedule_summary,
                        "next_run_at": next_run,
                        "timezone": timezone,
                        "status": str(task.get("status") or "").strip(),
                        "project_id": str(task.get("project_id") or "").strip(),
                        "project_name": project_name,
                        "created_at": str(task.get("created_at") or "").strip(),
                    },
                },
            },
        ]
        for message in messages:
            validate_envelope(message)
        return messages

    def task_progress(self, task_id: str, progress: dict[str, Any]) -> list[dict[str, Any]]:
        """Project a sanitized, server-owned task trace into the Desktop catalog."""
        normalized_task_id = str(task_id or "").strip()
        if not normalized_task_id:
            raise ValueError("task_id_required")
        surface_id = task_progress_surface_id(normalized_task_id)
        status = str(progress.get("status") or "running").strip().replace("_", " ").title()
        goal = str(progress.get("goal") or "").strip()
        criteria = str(progress.get("acceptance_criteria") or "").strip()
        tool_name = str(progress.get("tool_name") or "").strip()
        tool_status = str(progress.get("tool_status") or "").strip()
        children = ["status", "summary"]
        components: list[dict[str, Any]] = [
            {"id": "root", "component": "Card", "children": children},
            {"id": "status", "component": "Status", "text": f"Task status · {status}"},
            {"id": "summary", "component": "Text", "text": goal},
        ]
        if criteria:
            children.append("criteria")
            components.append({"id": "criteria", "component": "Text", "text": f"Acceptance criteria\n{criteria}"})
        intention = str(progress.get("intention") or "").strip()
        if intention:
            children.append("intention")
            components.append({"id": "intention", "component": "Text", "text": f"Intention: {intention}"})
        if tool_name:
            children.append("tool")
            suffix = f" · {tool_status}" if tool_status else ""
            components.append({"id": "tool", "component": "Text", "text": f"Tool: {tool_name}{suffix}"})
        arguments = progress.get("tool_arguments")
        if arguments not in (None, "", {}, []):
            children.append("arguments")
            components.append({"id": "arguments", "component": "Text", "text": f"Input: {_compact_value(arguments)}"})
        result = progress.get("tool_result")
        if result not in (None, "", {}, []):
            children.append("result")
            components.append({"id": "result", "component": "Text", "text": f"Output: {_compact_value(result)}"})
        outcome = progress.get("outcome") if isinstance(progress.get("outcome"), dict) else {}
        reason = str(outcome.get("reason") or "").strip()
        if reason:
            children.append("blocker")
            components.append({"id": "blocker", "component": "Text", "text": f"Outcome: {reason[:500]}"})
        steps = progress.get("steps") if isinstance(progress.get("steps"), list) else []
        step_ids: list[str] = []
        for index, step in enumerate(steps):
            if not isinstance(step, dict):
                continue
            component_id = f"step_{index}"
            step_ids.append(component_id)
            tool_name = str(step.get("tool_name") or "Tool").strip()
            status = str(step.get("status") or "planned").strip()
            attempt = str(step.get("attempt") or index + 1)
            lines = [f"Attempt {attempt} · {tool_name} · {status}", "Details:"]
            if str(step.get("intention") or "").strip():
                lines.append(f"Intention: {str(step.get('intention')).strip()}")
            action = step.get("action")
            if action not in (None, "", {}, []):
                lines.append(f"Action: {_compact_value(action, limit=10_000)}")
            if step.get("arguments") not in (None, "", {}, []):
                lines.append(f"Input: {_compact_value(step.get('arguments'), limit=6_000)}")
            if step.get("result") not in (None, "", {}, []):
                lines.append(f"Output: {_compact_value(step.get('result'))}")
            components.append({"id": component_id, "component": "Text", "text": "\n".join(lines)})
        if step_ids:
            components.append({"id": "steps", "component": "List", "children": step_ids, "direction": "vertical"})
            children.append("steps")
        from alphonse.agent_v2.core.context_manifests import manifest_summary
        children.append("decision_context")
        components.append({"id": "decision_context", "component": "Text", "text": manifest_summary(progress.get("decision_context_manifests", []))})
        messages = [
            {"version": A2UI_VERSION, "createSurface": {"surfaceId": surface_id, "catalogId": self.catalog_id, "sendDataModel": False}},
            {"version": A2UI_VERSION, "updateComponents": {"surfaceId": surface_id, "components": components}},
            {"version": A2UI_VERSION, "updateDataModel": {"surfaceId": surface_id, "path": "/", "value": {
                "task_id": normalized_task_id,
                "project_id": str(progress.get("project_id") or ""),
                "owner_user_id": str(progress.get("owner_user_id") or ""),
                "status": str(progress.get("status") or "running"),
                "updated_at": str(progress.get("updated_at") or ""),
                **({"first_activity_at": str(progress["first_activity_at"])} if progress.get("first_activity_at") else {}),
                "request_created_at": str(progress.get("request_created_at") or ""),
                "request_sequence": int(progress.get("request_sequence") or 0),
                "tool_id": str(progress.get("tool_id") or ""),
                "tool_name": str(progress.get("tool_name") or ""),
                "tool_status": tool_status,
                "steps": steps,
                "decision_context_manifests": progress.get("decision_context_manifests", []),
            }}},
        ]
        for item in messages:
            validate_envelope(item)
        return messages

    def task_progress_closed(self, task_id: str) -> dict[str, Any]:
        message = {"version": A2UI_VERSION, "deleteSurface": {"surfaceId": task_progress_surface_id(task_id)}}
        validate_envelope(message)
        return message


def surface_id_for_question(question_id: str) -> str:
    return f"question:{str(question_id or '').strip()}"


def task_progress_surface_id(task_id: str) -> str:
    return f"task-progress:{str(task_id or '').strip()}"


def _scheduled_date_display(next_run_at: str, timezone_name: str) -> tuple[str, str, str]:
    try:
        source = str(next_run_at or "").strip()
        if not source:
            raise ValueError("next_run_at_missing")
        parsed = datetime.fromisoformat(f"{source[:-1]}+00:00" if source.endswith("Z") else source)
        if parsed.tzinfo is None:
            raise ValueError("next_run_at_timezone_missing")
        local = parsed.astimezone(ZoneInfo(str(timezone_name or "").strip()))
    except (ValueError, TypeError, ZoneInfoNotFoundError):
        return "CAL", "—", "Schedule pending"
    clock = local.strftime("%I:%M %p").lstrip("0")
    return local.strftime("%b").upper(), str(local.day), f"{local.strftime('%A, %B')} {local.day} at {clock}"


def _compact_value(value: Any, *, limit: int = 700) -> str:
    text = str(value)
    return text if len(text) <= limit else f"{text[:limit - 1]}…"


def question_id_from_surface(surface_id: str) -> str:
    value = str(surface_id or "").strip()
    return value.removeprefix("question:") if value.startswith("question:") else ""


def validate_envelope(message: dict[str, Any]) -> None:
    """Reject unsafe or malformed messages before a renderer can see them."""
    if not isinstance(message, dict) or message.get("version") != A2UI_VERSION:
        raise ValueError("a2ui_version_invalid")
    kinds = [key for key in ("createSurface", "updateComponents", "updateDataModel", "deleteSurface") if key in message]
    if len(kinds) != 1:
        raise ValueError("a2ui_envelope_kind_required")
    payload = message[kinds[0]]
    if not isinstance(payload, dict) or not str(payload.get("surfaceId") or "").strip():
        raise ValueError("a2ui_surface_id_required")
    if kinds[0] == "createSurface" and payload.get("catalogId") != ALPHONSE_DESKTOP_CATALOG_ID:
        raise ValueError("a2ui_catalog_not_supported")
    if kinds[0] == "updateComponents":
        components = payload.get("components")
        if not isinstance(components, list) or not components:
            raise ValueError("a2ui_components_required")
        if str(payload["surfaceId"]).startswith("private-gmail:") and len(components) > MAX_PRIVATE_GMAIL_COMPONENTS:
            raise ValueError("a2ui_private_gmail_components_exceeded")
        identifiers: set[str] = set()
        for component in components:
            if not isinstance(component, dict):
                raise ValueError("a2ui_component_invalid")
            component_id = str(component.get("id") or "").strip()
            kind = str(component.get("component") or "").strip()
            if not component_id or component_id in identifiers or kind not in SUPPORTED_COMPONENTS:
                raise ValueError("a2ui_component_not_allowed")
            if kind == "Icon" and str(component.get("name") or "") not in SUPPORTED_ICONS:
                raise ValueError("a2ui_icon_not_allowed")
            if kind == "Disclosure" and (not isinstance(component.get("label"), str)
                    or not component["label"].strip() or not isinstance(component.get("children"), list)):
                raise ValueError("a2ui_disclosure_invalid")
            if kind == "Markdown" and (not isinstance(component.get("text"), str) or len(component["text"]) > 4000):
                raise ValueError("a2ui_markdown_invalid")
            if kind == "EmailCitation" and (type(component.get("sourceNumber")) is not int
                    or not 1 <= component["sourceNumber"] <= GMAIL_DIGEST_MAX_SOURCES):
                raise ValueError("a2ui_email_citation_invalid")
            if kind in {"TextInput", "CheckBox", "DateTimeInput", "ChoicePicker"}:
                value = component.get("value")
                if not isinstance(value, dict) or not str(value.get("path") or "").startswith("/"):
                    raise ValueError("a2ui_binding_invalid")
            if kind == "ChoicePicker":
                options = component.get("options")
                if not isinstance(options, list) or not options or any(not isinstance(option, dict) or not str(option.get("value") or "") or not str(option.get("label") or "") for option in options):
                    raise ValueError("a2ui_choices_invalid")
            if kind == "Table":
                columns, rows = component.get("columns"), component.get("rows")
                if not isinstance(columns, list) or not columns or not isinstance(rows, list):
                    raise ValueError("a2ui_table_invalid")
                column_ids = {str(column.get("id") or "") for column in columns if isinstance(column, dict)}
                if len(column_ids) != len(columns) or "" in column_ids or any(not isinstance(column, dict) or not str(column.get("label") or "") for column in columns):
                    raise ValueError("a2ui_table_invalid")
                if any(not isinstance(row, dict) or not isinstance(row.get("cells"), dict) or any(key not in column_ids or not isinstance(cell, (str, int, float, bool, type(None))) for key, cell in row["cells"].items()) for row in rows):
                    raise ValueError("a2ui_table_invalid")
            identifiers.add(component_id)


def _question_components(question: QuestionInterrupt) -> list[dict[str, Any]]:
    question_id = question.question_id
    items: list[dict[str, Any]] = [
        {"id": "root", "component": "Card", "children": ["title", "message", "body"]},
        {"id": "title", "component": "Status", "text": "Alphonse needs your input"},
        {"id": "message", "component": "Text", "text": question.message},
        {"id": "body", "component": "Column", "children": []},
    ]
    body = items[3]["children"]
    actions: list[str] = []
    if question.kind == "yes_no":
        items.append({"id": "answer_boolean", "component": "CheckBox", "label": "Yes", "value": {"path": "/answer/answer"}})
        body.append("answer_boolean")
        actions.append("submit")
    elif question.kind in {"single_choice", "multi_choice"}:
        items.append({"id": "choices", "component": "ChoicePicker", "label": "Choose an option" if question.kind == "single_choice" else "Choose one or more options", "options": [{"label": choice.label, "value": choice.id} for choice in question.choices], "value": {"path": "/answer/choice_ids"}, "maxAllowedSelections": 1 if question.kind == "single_choice" else len(question.choices)})
        body.append("choices")
        actions.append("submit")
    elif question.kind == "datetime":
        items.append({"id": "answer_datetime", "component": "DateTimeInput", "label": "Date and time", "value": {"path": "/answer/datetime"}, "enableDate": True, "enableTime": True})
        body.append("answer_datetime")
        actions.append("submit")
    else:
        items.append({"id": "answer_text", "component": "TextInput", "label": "Your answer", "value": {"path": "/answer/text"}})
        body.append("answer_text")
        actions.append("submit")
    items.append({"id": "submit", "component": "Button", "label": "Answer", "action": {"name": "answer_question", "context": {"question_id": question_id}}})
    items.extend(
        [
            {
                "id": "cancel",
                "component": "Button",
                "label": "Cancel",
                "action": {"name": "cancel_question", "context": {"question_id": question_id}},
            },
            {"id": "actions", "component": "Row", "children": [*actions, "cancel"], "align": "center"},
        ]
    )
    body.append("actions")
    return items


def _initial_answer(question: QuestionInterrupt) -> dict[str, Any]:
    if question.kind == "yes_no":
        return {"answer": False}
    if question.kind in {"single_choice", "multi_choice"}:
        return {"choice_ids": []}
    if question.kind == "datetime":
        return {"datetime": ""}
    return {"text": ""}
