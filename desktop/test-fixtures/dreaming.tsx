import { mockIPC, mockWindows } from "@tauri-apps/api/mocks";
import { createRoot } from "react-dom/client";
import App from "../src/App";
import "../src/styles.css";

Object.defineProperty(navigator, "language", { configurable: true, value: "en-US" });

const user = { user_id: "fixture-owner", role: "admin", display_name: "Fixture Owner", is_active: true };
const changed = location.search.includes("changed");
const pending = location.search.includes("consent");
const home = { home_assistant: "fixture-home" };
const gmail = { gmail: "fixture-inbox" };
const calendar = { calendar: "fixture-calendar" };
const mixed = location.search.includes("mixed");
const semantic = location.search.includes("semantic");
const google = semantic || mixed || location.search.includes("google");
const offline = location.search.includes("offline");
let settings = {
  enabled: !location.search.includes("disabled"), revision: 1, start: "22:00", end: "06:00", idle: true, windowed: true,
  integrations: offline ? {} : { ...home, ...gmail, ...calendar },
  integration_reasons: {
    outlook: "Scheduled email reviews are unavailable pending provider review.",
    ...(offline && {
      gmail: "Connect Gmail and grant Inbox read access in Settings → Integrations.",
      calendar: "Connect Google Calendar and grant private read access in Settings → Integrations.",
      home_assistant: "Home Assistant requires a verified Codex account and permission for scheduled processing.",
    }),
  },
  ...(location.search.includes("unavailable") && { semantic_unavailable: "Enable Apple Intelligence on this Mac to use on-device analysis." }),
  scopes: [
    {frequency: "daily", days: 1, ...(google && { integrations: gmail })},
    {frequency: "weekly", days: 7,
      ...(pending && { integrations: home }),
      ...(semantic && { semantic: true }),
      ...(google && { integrations: { ...calendar, ...(semantic && gmail), ...(mixed && home) } }),
      ...(changed && { integrations: { home_assistant: "fixture-old", outlook: "fixture-old", gmail: "fixture-old" } })},
  ],
  pending_consent: pending,
  timezone: "America/Mexico_City", provider: "Example model", status: "Last review completed today."
};
function selected(id: string) {
  return settings.scopes.some(s => s.integrations && id in s.integrations);
}
function suggestion() {
  if (settings.scopes.some(s => "semantic" in s && s.semantic)) return {
    id: "local", private_only: true, title: "Compare the renewal before it’s due?",
    reason: "Unverified · The new annual quote is higher than the previous payment. The coverage names match, but the terms may differ. I could help you prepare questions for the insurer.",
    sources: [
      { date: "Jan 8", source: "Gmail", text: "Review the original record on this date." },
      { date: "Jan 9", source: "Google Calendar", text: "Review the original record on this date." },
    ],
  };
  const scope = settings.scopes.find(s => s.integrations && ("gmail" in s.integrations || "calendar" in s.integrations));
  if (!scope?.integrations) return { ...offer, sources: selected("home_assistant") ? offer.sources : offer.sources.slice(0, 1) };
  return {
    id: "demo", title: "Could I keep track of swimming practice?",
    reason: "You wanted a reminder to pack before practice. I could remind you here the night before.",
    draft: "Help me set up a packing reminder before swimming practice.",
    sources: [
      { date: "Dec 11", source: "Conversation", text: "I keep forgetting to pack before swimming practice." },
      ...("gmail" in scope.integrations ? [{ date: "Dec 11", source: "Gmail", text: "2 matching Inbox subjects. Partial review." }] : []),
      ...("calendar" in scope.integrations ? [{ date: "Dec 11", source: "Google Calendar", text: "1 matching past event title. Complete review." }] : []),
    ],
  };
}
let dismissed = false;
const offer = {
  id: "demo", title: "Could I remind you to check the lights before bed?",
  reason: "You mentioned forgetting the lights. I could send a bedtime reminder here at 10 pm. I wouldn’t turn anything off.",
  draft: "Remind me here at 10 pm Mexico City time each night to check the lights. Don’t control any devices.",
  sources: [{date: "Dec 6", source: "Conversation", text:"I keep forgetting to check the lights before bed."}, {date: "Dec 11", source: "Home Assistant", text:"3 matching lights on at the time of review."}]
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
    case "set_dream_settings":
      settings = { ...settings, ...params, revision: settings.revision + 1 };
      settings.pending_consent = settings.enabled && settings.scopes.some(s => Object.keys(s.integrations ?? {}).length > 0);
      return settings;
    case "list_dream_suggestions": return settings.pending_consent
      ? { items: [], consent: { revision: settings.revision, provider: settings.provider, scopes: settings.scopes } }
      : { items: settings.enabled && !dismissed ? [suggestion()] : [] };
    case "dream_consent":
      if ((params.approve && (selected("home_assistant") !== (params.household_permission === true)
        || settings.scopes.some(s => "semantic" in s && s.semantic) !== (params.semantic_review === true)
        || (selected("gmail") || selected("calendar")) !== (params.google_local_only === true)))
        || location.search.includes("revoked") || !settings.pending_consent || settings.revision !== params.revision) return { ok: false };
      settings.pending_consent = false;
      if (!params.approve) settings.scopes = settings.scopes.map(({ frequency, days }) => ({ frequency, days }));
      settings.revision++;
      return { ok: true };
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
