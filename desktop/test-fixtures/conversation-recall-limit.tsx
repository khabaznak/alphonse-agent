import { mockIPC, mockWindows } from "@tauri-apps/api/mocks";
import { createRoot } from "react-dom/client";
import App from "../src/App";
import "../src/styles.css";

Object.defineProperty(navigator, "language", { configurable: true, value: "en-US" });

const user = { user_id: "fixture-owner", role: "admin", display_name: "Fixture Owner", is_active: true };
const day = new Intl.DateTimeFormat("sv-SE", { timeZone: "America/Mexico_City" }).format(new Date());
const requestId = "a".repeat(32);
const query = new URLSearchParams(location.search);
const success = query.get("outcome") === "success";
const local = query.get("outcome") === "local";
const english = query.get("lang") === "en";
const failureRecovery = local ? {
  kind: "partial", interruption: "answer_unverified", language: english ? "en" : "es",
  rows: [
    { source: "mcp", status: "denied", reason: "effect_reconciliation_required", lookup: "home_assistant" },
    { source: "local", status: "unconfirmed", count: 5, nonzero: 1, timed_out: 0, interrupted: 0 },
  ],
  open_checks: 1, open_criteria: [], unresolved_action: false, next_action: null,
} : {
  kind: "partial", interruption: "input_reservation_limit", language: "es",
  rows: [
    { source: "conversation", status: "incomplete", scope: "search_matches", checked: 30, total: 50 },
    { source: "conversation", status: "incomplete", scope: "message_context",
      checked: 0, total: 548, omitted_ranges: [[0, 548]] },
  ],
  open_checks: 0, open_criteria: [], unresolved_action: false, next_action: null,
};
const history = {
  private_cards_checked: true,
  messages: [
    { id: requestId, role: "user", source: "desktop", created_at: `${day}T15:00:00Z`, sequence: 1,
      content: local ? (english ? "Can you locate my new printer?" : "¿Puedes ubicar mi impresora nueva?") : "¿Recuerdas la IP del boiler?",
      ...(!success && { failure_code: failureRecovery.interruption, failure_recovery: failureRecovery }) },
    ...(success ? [{
      id: `owner:${requestId}`, role: "assistant", source: "desktop", created_at: `${day}T15:00:05Z`, sequence: 2,
      content: "La última IP que me diste para el boiler fue **192.0.2.46** en nuestra conversación del 19 de noviembre.",
    }] : []),
    ...(!local ? [{ id: "b".repeat(32), role: "user", source: "desktop", created_at: `${day}T15:01:00Z`, sequence: 3,
      content: "¿A qué hora empieza la reunión?" }] : []),
  ],
};

mockWindows("main");
mockIPC(async (command, payload) => {
  if (command !== "daemon_request") return;
  const { method } = payload as { method: string };
  switch (method) {
    case "current_user": return { onboarded: true, workspace_configured: true, user };
    case "desktop_conversation_history": return history;
    case "desktop_poll": return {
      daemon_id: "conversation-recall-limit-fixture", next_sequence: 0, next_ui_sequence: 0,
      deliveries: [], events: [], ui_events: [], questions: [],
      status: { queue: { ready: 0, processing: 0 }, activity: { state: "idle" }, active_work: {} },
    };
    case "timezone_settings": return { timezone: "America/Mexico_City" };
    case "manageable_projects": return { projects: [] };
    case "integrations": return { integrations: [] };
    case "mcp_management": return { servers: [] };
    case "experimental_owner_status": return { processing_ready: true, owner_only: true, paused_legacy_requests: 0 };
    case "experimental_owner_questions": return { questions: [] };
    case "experimental_owner_work_log": return {
      status: success ? "completed" : "blocked", failure_code: success ? null : failureRecovery.interruption, notice: "",
      events: local ? [
        { label: "Approved integration check", outcome: "Observation recorded" },
        { label: "Integration action", outcome: "The tool did not run" },
        ...[0, 1, 0, 0, 0].map(code => ({ label: "Local command", outcome: `Command returned exit code ${code}. Effects are unconfirmed.` })),
      ] : [
        { label: "Conversation history search", outcome: "an observation was recorded" },
        { label: "Conversation source", outcome: "an observation was recorded" },
      ],
      activity: { recorded_action_count: local ? 7 : 2, unconfirmed_effect_count: local ? 5 : 0, pending_tool: false },
    };
    case "owner_scheduled_results_list": return { results: [] };
    case "owner_reminder_list": return { reminders: [] };
    default: return method.startsWith("experimental_owner_") ? { items: [] } : {};
  }
}, { shouldMockEvents: true });
createRoot(document.getElementById("root")!).render(<App />);
