import { mockIPC, mockWindows } from "@tauri-apps/api/mocks";
import { createRoot } from "react-dom/client";
import App from "../src/App";
import type { Commitment, Inventory } from "../src/CommitmentReview";
import "../src/styles.css";

const state = new URLSearchParams(location.search).get("case");
const user = { user_id: "test-owner", role: "admin", display_name: "Jo Rivera", is_active: true };
const guest = { user_id: "test-member", display_name: "Max Rivera", role: "member", is_active: true };
const timezone = "America/Mexico_City";
const schedule: Commitment = {
  id: "1".repeat(64), schedule_id: "library-pickup", version: "a".repeat(64), kind: "schedule", title: "Library pickup",
  state: "legacy", reason: "legacy_worker", impact: "missed", channel: "Legacy", timezone,
  last_event: "created", last_event_at: "2026-08-12T12:00:00Z", due_at: "2026-11-30T15:00:00Z", attempts: 0,
  private_review_eligible: true, actions: ["cancel", "replace"],
  attention: "active", dismissible: true, can_create_reminder: false,
  replacement: { message: "Reminder: Pick up library holds", day: -1, local_time: "09:00", timezone, next_run_at: "2026-12-31T15:00:00Z" },
};
const notice: Commitment = {
  ...schedule, id: "2".repeat(64), schedule_id: null, kind: "notice", title: "Retired sign-in notice", reason: "retired_route",
  impact: "history", private_review_eligible: false, timezone: null, due_at: null, actions: ["archive"], replacement: null,
  attention: "history", dismissible: false,
};
let items: Commitment[] = [
  schedule,
  { ...schedule, id: "3".repeat(64), schedule_id: "garden", title: "Water the garden", impact: "at_risk", due_at: "2026-12-25T13:00:00Z",
    replacement: null, actions: ["cancel"], reason: "unsupported_recurrence" },
  { ...schedule, id: "4".repeat(64), schedule_id: "piano", title: "Piano practice", impact: "paused", private_review_eligible: false, due_at: null, replacement: null, actions: ["cancel"], attention: "history", dismissible: false },
  notice,
  { ...notice, id: "5".repeat(64), state: "uncertain", title: "Retired notification", reason: "unverified_recipient", actions: [] },
];
if (state === "offline-route") items = [{ ...notice, state: "uncertain", title: "Outbound notification",
  reason: "route_unavailable", channel: "Telegram", impact: "at_risk", actions: [], attention: "active", dismissible: true }];
const interrupted: Commitment = { ...schedule, state: "uncertain", title: "Check the library book return slot",
  last_event: "worker_claimed", last_event_at: "2026-11-30T15:01:00Z", attempts: 1, reason: "execution_unknown", channel: "Telegram",
  impact: "at_risk", actions: [], replacement: null };
if (state === "interrupted") items = [interrupted];
if (state === "backlog") {
  const quiet: Commitment = { ...schedule, attention: "history", dismissible: false, state: "uncertain",
    title: "Schedule", private_review_eligible: false, actions: [], replacement: null };
  items = [
    interrupted,
    ...["07-01", "07-13", "07-22", "08-24", "10-17"].map((day, index): Commitment => ({
      ...notice, id: String(index + 2).repeat(64), title: "Retired notification", reason: "linked_record",
      last_event_at: `2026-${day}T15:20:00Z`, actions: [],
    })),
    { ...quiet, id: "7".repeat(64), schedule_id: "paused", impact: "paused", reason: "linked_record", due_at: null },
    { ...quiet, id: "8".repeat(64), schedule_id: "unknown", impact: "at_risk", reason: "execution_unknown", attempts: 1 },
    { ...quiet, id: "9".repeat(64), schedule_id: "unverified", impact: "paused", reason: "unverified_recipient", due_at: "2026-10-03T17:00:00Z" },
  ];
}
if (state === "warnings") items = [
  interrupted,
  { ...interrupted, id: "6".repeat(64), schedule_id: "climbing", channel: "Desktop",
    title: "Check whether the climbing club has space for another beginner on the Saturday morning trip" },
  { ...interrupted, id: "7".repeat(64), schedule_id: "pantry", title: "Pantry reminder", attention: "history",
    dismissible: false, private_review_eligible: false, can_create_reminder: true, reminder_request_id: "d".repeat(32) },
];
if (state === "empty") items = [];
if (state === "quiet") items = items.slice(2);
const visibilityVersion = () => crypto.randomUUID().replaceAll("-", "").repeat(2);
for (const item of items) {
  if (item.attention === "history") {
    item.cleared = false;
    item.visibility_version = visibilityVersion();
  }
}
let revoked = false;
let savedReminder: { id: string; due_at: string; message: string; state: string } | undefined;
const history: Inventory["history"] = [];
mockWindows("main");
mockIPC(async (command, payload) => {
  if (command !== "daemon_request") return;
  const { method, params } = payload as { method: string; params: Record<string, string> };
  switch (method) {
    case "current_user": return { onboarded: true, workspace_configured: true, user };
    case "desktop_conversation_history": return { private_cards_checked: true, messages: [] };
    case "desktop_poll": return {
      daemon_id: "recovery-fixture", next_sequence: 0, next_ui_sequence: 0, deliveries: [], events: [], ui_events: [], questions: [],
      status: { queue: { ready: 0, processing: 0 }, activity: { state: "idle" }, active_work: {} },
    };
    case "timezone_settings": return { timezone };
    case "manageable_projects": return { projects: [] };
    case "users": return { users: [user, guest] };
    case "scheduled_tasks":
    case "work_dashboard": {
      const tasks = items.filter(item => item.kind === "schedule").map(item => ({
        scheduled_task_id: item.schedule_id, name: item.title, owner_user_id: user.user_id, project_id: "", timezone,
        status: item.impact === "paused" ? "paused" : "active", schedule: item.reminder_request_id
          ? { kind: "once", run_at: item.due_at } : { kind: "rrule", rrule: "FREQ=MONTHLY" }, next_run_at: item.due_at,
        prompt: "Synthetic reminder",
      }));
      return method === "scheduled_tasks" ? { tasks } : { members: [user, guest], projects: [], work_items: [], project_summaries: {},
        schedules: tasks, events: [], truncated: false, unavailable: [] };
    }
    case "agenda": return { items: [], timezone, truncated: false, unavailable_sources: [] };
    case "scheduled_executions": return { executions: [] };
    case "optional_management": return { findings: [], projects: [] };
    case "integrations": return { integrations: [] };
    case "mcp_management": return { servers: [] };
    case "experimental_owner_status": return { processing_ready: state !== "offline-model", owner_only: true, paused_legacy_requests: 0 };
    case "experimental_owner_questions": return { questions: [] };
    case "owner_scheduled_results_list": return { results: [] };
    case "owner_reminder_list": return { reminders: savedReminder ? [savedReminder] : [] };
    case "owner_reminder_lookup": return { reminder: savedReminder ?? null };
    case "owner_commitment_reminder": {
      const item = items.find(i => i.id === params.id && i.version === params.version);
      if (!item?.can_create_reminder || savedReminder || item.reminder_request_id !== params.request_id) throw new Error("Changed draft");
      item.can_create_reminder = false;
      savedReminder = { id: "9".repeat(32), message: params.message, due_at: params.due_at, state: "pending" };
      return savedReminder;
    }
    case "owner_commitment_review":
      if (revoked) throw new Error("Access denied");
      return structuredClone({ items, counts: { legacy: items.filter(i => i.state === "legacy").length,
        uncertain: items.filter(i => i.state === "uncertain").length, pending: 0, due: 0, resolved: history.length }, history });
    case "owner_commitment_visibility": {
      const { action, items: targets } = params as unknown as {
        action: string; items: { id: string; visibility_version: string }[];
      };
      if (revoked || state === "revoked") { revoked = true; throw new Error("Access denied"); }
      if (!["clear", "restore"].includes(action) || !targets.length || new Set(targets.map(t => t.id)).size !== targets.length)
        throw new Error("Invalid selection");
      const selected = targets.map(target => {
        const item = items.find(i => i.id === target.id && i.visibility_version === target.visibility_version);
        if (!item || item.attention !== "history" || item.cleared !== (action === "restore")) throw new Error("Invalid selection");
        return item;
      });
      if (state === "conflict") { selected[0].visibility_version = visibilityVersion(); throw new Error("Conflict"); }
      for (const item of selected) {
        item.cleared = action === "clear";
        item.visibility_version = visibilityVersion();
      }
      return { action, ids: selected.map(item => item.id) };
    }
    case "owner_commitment_attention": {
      const item = items.find(i => i.id === params.id && i.version === params.version);
      if (!item || !(params.action === "dismiss" ? item.dismissible : params.action === "restore" && item.attention === "dismissed"))
        throw new Error("Invalid selection");
      if (state === "conflict") { item.version = "b".repeat(64); throw new Error("Conflict"); }
      if (state === "revoked") { revoked = true; throw new Error("Access denied"); }
      item.attention = params.action === "dismiss" ? "dismissed" : "active";
      item.dismissible = item.attention === "active";
      item.private_review_eligible = item.dismissible && item.reason !== "route_unavailable";
      item.version = params.request_id.repeat(2);
      return { id: item.id, action: params.action, attention: item.attention };
    }
    case "owner_commitment_resolve": {
      const item = items.find(i => i.id === params.id && i.version === params.version);
      const action = params.action as Commitment["actions"][number];
      if (!item?.actions.includes(action) || !/^[a-f0-9]{32}$/.test(params.request_id)) throw new Error("Invalid selection");
      if (state === "conflict") { item.version = "b".repeat(64); throw new Error("Conflict"); }
      if (state === "revoked") { revoked = true; throw new Error("Access denied"); }
      items = items.filter(i => i.id !== item.id);
      const result = { id: item.id, action, title: item.title, status: { archive: "archived", cancel: "cancelled", replace: "replaced" }[action],
        successor_id: action === "replace" ? "new-reminder" : null, next_run_at: action === "replace" ? item.replacement?.next_run_at || null : null,
        resolved_at: "2026-12-18T14:00:00Z" };
      history.push(result);
      return result;
    }
    default: return method.startsWith("experimental_owner_") ? { items: [] } : {};
  }
}, { shouldMockEvents: true });
createRoot(document.getElementById("root")!).render(<App />);
