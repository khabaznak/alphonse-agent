import { mockIPC, mockWindows } from "@tauri-apps/api/mocks";
import { createRoot } from "react-dom/client";
import App from "../src/App";
import "../src/styles.css";

Object.defineProperty(navigator, "language", { configurable: true, value: "en-US" });

const user = { user_id: "fixture-owner", role: "admin", display_name: "Fixture Owner", is_active: true };
let settings = {
  enabled: !location.search.includes("disabled"), revision: 1, start: "22:00", end: "06:00", idle: true, windowed: true,
  scopes: [{frequency: "daily", days: 1}, {frequency: "weekly", days: 7}],
  timezone: "America/Mexico_City", provider: "Example model", status: "Last review completed today."
};
let dismissed = false;
const offer = {
  id: "demo", title: "Could I get the grocery list ready each Friday?",
  reason: "You’ve been putting the list together before Saturday shopping. I could draft it here every Friday at 5 pm from the shared shopping note. You’d review it before the weekend. I wouldn’t order anything or send the list.",
  draft: "Every Friday at 5 pm Mexico City time, draft a grocery list here from the shared shopping note for my review. Don’t order or send anything.",
  sources: [{date: "Dec 6", text:"I keep rebuilding the grocery list on Saturday mornings."}, {date: "Dec 11", text:"For Saturday — oats, tortillas, dish soap."}]
};
mockWindows("main");
mockIPC(async (command, payload) => {
  if (command !== "daemon_request") return;
  const { method, params } = payload as { method: string; params: Record<string, unknown> };
  switch (method) {
    case "current_user": return { onboarded: true, workspace_configured: true, user };
    case "desktop_conversation_history": return { private_cards_checked: true, messages: [] };
    case "settings": return { workspace_configured: true, workspace_root: "/demo" };
    case "get_dream_settings": return settings;
    case "set_dream_settings": return settings = { ...settings, ...params, revision: settings.revision + 1 };
    case "list_dream_suggestions": return { items: settings.enabled && !dismissed ? [offer] : [] };
    case "dream_suggestion":
      if (params.action === "dismiss" || params.action === "undo") dismissed = params.action === "dismiss";
      return { ok: !location.search.includes("revoked") };
    case "desktop_poll": return {
      daemon_id: "dreaming-fixture", next_sequence: 0, next_ui_sequence: 0,
      deliveries: [], events: [], ui_events: [], questions: [],
      status: { queue: { ready: 0, processing: 0 }, activity: { state: "idle" }, active_work: {} },
    };
    case "timezone_settings": return { timezone: "America/Mexico_City" };
    case "manageable_projects": return { projects: [] };
    case "integrations": return { integrations: [] };
    case "mcp_management": return { servers: [] };
    case "experimental_owner_status": return { processing_ready: true, owner_only: true, paused_legacy_requests: 0 };
    case "experimental_owner_questions": return { questions: [] };
    case "owner_scheduled_results_list": return { results: [] };
    case "owner_reminder_list": return { reminders: [] };
    default: return method.startsWith("experimental_owner_") ? { items: [] } : {};
  }
}, { shouldMockEvents: true });
createRoot(document.getElementById("root")!).render(<App />);
