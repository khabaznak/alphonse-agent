import { mockIPC, mockWindows } from "@tauri-apps/api/mocks";
import { createRoot } from "react-dom/client";
import App from "../src/App";
import "../src/styles.css";

const query = new URLSearchParams(location.search);
const language = query.get("lang") === "es" ? "es-MX" : "en-US";
Object.defineProperty(navigator, "language", { configurable: true, value: language });
const user = { user_id: "fixture-owner", role: "admin", display_name: "Fixture Owner", is_active: true };
const timezone = "America/Mexico_City";
const day = new Intl.DateTimeFormat("sv-SE", { timeZone: timezone }).format(new Date());
const start = { run_at: "2026-12-16T12:00:00+00:00", timezone, status: "active" };
const completion = { completed_on: "2026-12-16" };
const cases = {
  daily: ["Send me the plan every day at 6 am.", "Saved a daily task", start],
  once: ["Send me the plan tomorrow at 6 am.", "Saved a one-time task", start],
  logged: ["I did the routine today.", "Recorded a completion", completion],
  already_logged: ["I completed today's routine.", "Completion was already recorded", completion],
  cancelled: ["Stop sending the plan.", "Cancelled a task", { execution_may_have_started: true }],
  uncertain: ["Did you save the plan?", "The action may have run. Its effect is unconfirmed", null],
};
const action = (query.get("action") ?? "daily") as keyof typeof cases;
const [content, outcome, receipt] = cases[action];
const requestId = "a".repeat(32);
mockWindows("main");
mockIPC(async (command, payload) => {
  if (command !== "daemon_request") return;
  const { method } = payload as { method: string };
  switch (method) {
    case "current_user": return { onboarded: true, workspace_configured: true, user };
    case "desktop_conversation_history": return {
      private_cards_checked: true,
      messages: [{ id: requestId, role: "user", source: "desktop", created_at: day + "T15:00:00Z", sequence: 1, content }],
    };
    case "desktop_poll": return {
      daemon_id: "schedule-work-log-fixture", next_sequence: 0, next_ui_sequence: 0,
      deliveries: [], events: [], ui_events: [], questions: [],
      status: { queue: { ready: 0, processing: 0 }, activity: { state: "idle" }, active_work: {} },
    };
    case "timezone_settings": return { timezone };
    case "manageable_projects": return { projects: [] };
    case "integrations": return { integrations: [] };
    case "mcp_management": return { servers: [] };
    case "experimental_owner_status": return { processing_ready: true, owner_only: true, paused_legacy_requests: 0 };
    case "experimental_owner_questions": return { questions: [] };
    case "experimental_owner_work_log": return {
      status: "completed", failure_code: null, notice: "This log shows recorded tool observations; it may not include every activity.",
      events: [
        { label: "Checked the clock", outcome: "Observation recorded" },
        { label: "Checked schedules", outcome: "Observation recorded" },
        { label: "Schedule change", outcome, ...(receipt && { schedule_change: { action, ...receipt } }) },
      ],
      activity: { recorded_action_count: 3, unconfirmed_effect_count: receipt ? 0 : 1, pending_tool: false,
        latest: { tool_kind: "schedule_change", outcome: receipt ? action : "effect_unconfirmed",
          effects: receipt ? "verified" : "unconfirmed" } },
    };
    case "owner_scheduled_results_list": return { results: [] };
    case "owner_reminder_list": return { reminders: [] };
    default: return method.startsWith("experimental_owner_") ? { items: [] } : {};
  }
}, { shouldMockEvents: true });
createRoot(document.getElementById("root")!).render(<App />);
