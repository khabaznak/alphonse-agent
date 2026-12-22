// Run the real Desktop shell with a fictional account and in-memory IPC only.
import { mockIPC, mockWindows } from "@tauri-apps/api/mocks";
import { createRoot } from "react-dom/client";
import App from "../src/App";
import "../src/styles.css";

const scenario = new URLSearchParams(location.search).get("case") || "overlap-error";
const user = { user_id: "attention-test", role: "admin", display_name: "Jo Rivera", is_active: true };
const project = { project_id: "garden", name: "Community garden", owner_user_id: user.user_id, description: "Spring planting",
  visibility: "private", status: "active", is_system_home: false, root_path: "/fictional/garden" };
const timezone = "America/Mexico_City";
const now = new Date().toISOString();
const future = (minutes: number) => new Date(Date.now() + minutes * 60000).toISOString();
const id = (index: number) => index.toString(16).padStart(32, "0");
const checks = scenario === "checks";
const projects = checks || scenario === "owner" ? [project] : [];
const schedules = projects.map(() => ({ scheduled_task_id: "watering", name: "Check the seedlings",
  project_id: project.project_id, owner_user_id: user.user_id, status: "active", timezone, prompt: "Review the soil",
  schedule: { kind: "rrule", rrule: "FREQ=DAILY" }, next_run_at: future(60) }));
const overlap = scenario.startsWith("overlap");
let questions = (overlap || scenario === "questions" ? ["Which delivery day works for you?"] : [])
  .map(question => ({ message_id: id(900), question, waiting_for_reply: true, question_revision: "d".repeat(64) }));
let scheduled = Array.from({ length: overlap ? 8 : 0 }, (_, i) => ({
  id: id(200 + i), message: "The garden report for plot " + (i + 1) + " is ready.", kind: "answer", created_at: now, sequence: i + 10,
}));
let offered = false;
let reminders = Array.from({ length: scenario === "overcap" ? 101 : overlap ? 1 : 0 }, (_, i) => ({
  id: id(i + 1), message: overlap ? "Return library books" : "Water seedling " + (i + 1),
  state: overlap ? "offered" : "pending", due_at: overlap ? now : future(1440 + i),
}));
const key = "alphonse.desktop.ownerReminder.pending." + user.user_id;
if (scenario === "invalid" && !sessionStorage.getItem("attention-seeded")) {
  localStorage.setItem(key, "{");
  sessionStorage.setItem("attention-seeded", "yes");
}
const drafts = ["drafts", "crowded", "unresolved"].includes(scenario);
let resolution = scenario === "unresolved" ? "unresolved" : "submitted";
let saved = drafts;
const trace: unknown[] = [];
Object.assign(window, { trace });
mockWindows("main");
mockIPC(async (command, payload) => {
  if (command !== "daemon_request") return;
  const { method, params } = payload as { method: string; params: Record<string, string> };
  trace.push({ method, params });
  switch (method) {
    case "current_user": return { onboarded: true, workspace_configured: true, user };
    case "desktop_conversation_history": return { private_cards_checked: true, messages: [] };
    case "desktop_poll": return {
      daemon_id: "attention-fixture", next_sequence: 0, next_ui_sequence: 0, deliveries: [], events: [], ui_events: [], questions: [],
      status: { queue: { ready: 0, processing: 0 }, activity: { state: "idle" }, active_work: {} },
    };
    case "timezone_settings": return { timezone };
    case "users": return { users: [user] };
    case "manageable_projects": return { projects };
    case "project_config": return { config: {} };
    case "project_files": return { files: [] };
    case "project_members": return { members: [] };
    case "project_records": return { todos: [], schedules: [], executions: [] };
    case "scheduled_tasks": return { tasks: schedules };
    case "scheduled_executions": return { executions: [] };
    case "work_items": return { items: [], has_more: false, limit: 50, offset: 0 };
    case "work_dashboard": return { members: [user], project_checks_available: checks, projects, work_items: [], project_summaries: {},
      schedules, events: [], truncated: false, unavailable: [] };
    case "agenda": return { items: [], timezone, truncated: false, unavailable_sources: [] };
    case "optional_management":
      if (!checks && ["project", "findings"].includes(params.action)) throw Error("owner_only_account_action_unavailable");
      return { findings: [], checks: [], projects, members: [user], connections: [], providers: [], grants: [] };
    case "owner_commitment_review": return { items: [], counts: { legacy: 0, uncertain: 0, pending: 0, due: 0, resolved: 0 }, history: [] };
    case "experimental_owner_status": return params.message_id ? { status: "ready" } :
      { processing_ready: !checks, owner_only: !checks, paused_legacy_requests: 0 };
    case "experimental_owner_ingress": return { message_id: id(500) };
    case "experimental_owner_take_draft": return { message_id: params.message_id, kind: "answer", message: "Your new request reached me.",
      delivery_status: "started_unconfirmed", acknowledgement_token: "fixture-token" };
    case "experimental_owner_ack_draft": return { status: "client_acknowledged" };
    case "experimental_owner_questions": return { questions };
    case "experimental_owner_dismiss_question":
      questions = questions.filter(q => q.message_id !== params.message_id);
      return { message_id: params.message_id, status: "dismissed" };
    case "experimental_owner_composer_list": return { items: saved ?
      [{ id: id(2), active_message_id: id(1), prompt: "Add pears.", resolution }] : [] };
    case "experimental_owner_composer_reconcile":
      resolution = "submitted";
      return { id: params.id, resolution };
    case "experimental_owner_composer_delete":
      saved = false;
      return { status: "deleted" };
    case "experimental_owner_followup_list": return { items: scenario === "uncertain" ?
      [{ id: id(8), prompt: "Add a birthday card.", status: "needs_attention", can_remove: false }] :
      Array.from({ length: scenario === "crowded" ? 15 : drafts && resolution === "submitted" ? 1 : 0 }, (_, i) =>
        ({ id: id(i + 2), prompt: i ? "Add item " + (i + 1) : "Add pears.", status: "completed", can_remove: false })) };
    case "experimental_owner_steer_list": return { items: drafts ?
      [{ id: id(40), prompt: "Use green apples.", status: "included_in_planning", request_active: false, request_status: "unavailable",
        can_remove: false, remove_blocked_reason: "dependent_followups" }] : [] };
    case "owner_timer_list": return { sessions: [], cues: [] };
    case "owner_reminder_take":
      if (offered || !overlap || !reminders.length) return { reminder: null };
      offered = true;
      return { reminder: { ...reminders[0], acknowledgement_token: "f".repeat(32) } };
    case "owner_reminder_list": {
      const { cursor } = params as unknown as { cursor?: { id: string; due_at: string } };
      const start = cursor ? reminders.findIndex(r => r.id === cursor.id && r.due_at === cursor.due_at) + 1 : 0;
      if (cursor && !start) throw Error("Unknown cursor");
      const page = reminders.slice(start, start + 100);
      const last = page.at(-1);
      return { reminders: page, next_cursor: last && start + page.length < reminders.length ? { id: last.id, due_at: last.due_at } : null };
    }
    case "owner_reminder_lookup": return { reminder: null };
    case "owner_reminder_create": {
      const reminder = { id: id(150), state: "pending", message: params.message, due_at: params.due_at };
      reminders = [...reminders, reminder];
      return reminder;
    }
    case "owner_reminder_cancel":
    case "owner_reminder_resolve":
    case "owner_reminder_ack":
      if (method === "owner_reminder_ack" && scenario === "overlap-error") throw Error("unavailable");
      reminders = reminders.filter(item => item.id !== params.id);
      return { status: method === "owner_reminder_ack" ? "client_acknowledged" : method === "owner_reminder_resolve" ? "owner_resolved" : "cancelled" };
    case "owner_scheduled_results_list": return { results: scheduled };
    case "owner_scheduled_result_ack":
      if (scenario === "overlap-error") throw Error("unavailable");
      scheduled = scheduled.filter(item => item.id !== params.id);
      return { status: "client_acknowledged" };
    default: return method.startsWith("experimental_owner_") ? { items: [] } : {};
  }
}, { shouldMockEvents: true });
createRoot(document.getElementById("root")!).render(<App />);
