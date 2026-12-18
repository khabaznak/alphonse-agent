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
  replacement: { message: "Reminder: Pick up library holds", day: -1, local_time: "09:00", timezone, next_run_at: "2026-12-31T15:00:00Z" },
};
const notice: Commitment = {
  ...schedule, id: "2".repeat(64), schedule_id: null, kind: "notice", title: "Retired sign-in notice", reason: "retired_route",
  impact: "history", private_review_eligible: false, timezone: null, due_at: null, actions: ["archive"], replacement: null,
};
let items: Commitment[] = [
  schedule,
  { ...schedule, id: "3".repeat(64), schedule_id: "garden", title: "Water the garden", impact: "at_risk", due_at: "2026-12-25T13:00:00Z",
    replacement: null, actions: ["cancel"], reason: "unsupported_recurrence" },
  { ...schedule, id: "4".repeat(64), schedule_id: "piano", title: "Piano practice", impact: "paused", private_review_eligible: false, due_at: null, replacement: null, actions: ["cancel"] },
  notice,
  { ...notice, id: "5".repeat(64), state: "uncertain", title: "Retired notification", reason: "unverified_recipient", actions: [] },
];
if (state === "offline-route") items = [{ ...notice, state: "uncertain", title: "Outbound notification",
  reason: "route_unavailable", channel: "Telegram", impact: "at_risk", actions: [] }];
if (state === "interrupted") items = [{ ...schedule, state: "uncertain", title: "Pantry reminder",
  last_event: "worker_claimed", last_event_at: "2026-11-30T15:01:00Z", attempts: 1, reason: "execution_unknown", channel: "Desktop",
  impact: "at_risk", actions: [], replacement: null }];
if (state === "empty") items = [];
if (state === "quiet") items = items.slice(2);
let revoked = false;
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
        status: item.impact === "paused" ? "paused" : "active", schedule: { kind: "rrule", rrule: "FREQ=MONTHLY" }, next_run_at: item.due_at,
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
    case "owner_reminder_list": return { reminders: [] };
    case "owner_commitment_review":
      if (revoked) throw new Error("Access denied");
      return structuredClone({ items, counts: { legacy: items.filter(i => i.state === "legacy").length,
        uncertain: items.filter(i => i.state === "uncertain").length, pending: 0, due: 0, resolved: history.length }, history });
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
