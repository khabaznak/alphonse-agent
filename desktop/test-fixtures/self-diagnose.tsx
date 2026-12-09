import { mockIPC, mockWindows } from "@tauri-apps/api/mocks";
import { createRoot } from "react-dom/client";
import App from "../src/App";
import "../src/styles.css";

const options = new URLSearchParams(location.search);
const scenario = options.get("scenario");
const renewal = scenario === "renewal";
const automatic = scenario === "automatic-zero" || scenario === "automatic-incomplete";
const spanish = options.get("lang") === "es";
const language = spanish ? "es-MX" : "en-US";
Object.defineProperty(navigator, "language", { configurable: true, value: language });
document.documentElement.lang = language;

const owner = "fixture-owner";
const messageId = "a".repeat(32);
const attemptId = "b".repeat(32);
const maintenanceId = "c".repeat(32);
const recheckId = "d".repeat(32);
const actionKind = renewal ? "renew_access" : "grant_access";
const key = `alphonse-self-diagnose-fixture:${location.search}`;
const user = { user_id: owner, role: "admin", display_name: "Fixture Owner", is_active: true };
const calls: Array<{ method: string; action?: string }> = [];
type FixtureState = {
  started: number;
  maintained?: number;
  checkStarted?: number;
  checkStopped?: boolean;
  reads: number;
  grantOperation: "mail_read" | "mail_content_read";
};
let state: FixtureState = JSON.parse(sessionStorage.getItem(key) ?? "null") ?? {
  started: Date.now(), reads: 0, grantOperation: "mail_read",
};
function save(update: Partial<FixtureState>) {
  state = { ...state, ...update };
  sessionStorage.setItem(key, JSON.stringify(state));
}
function at(num: number) { return new Date(num).toISOString(); }
function until(num: number) { return at(num + 300_000); }
function history() {
  const base = {
    version: 1, receipt_id: attemptId, provider: "gmail", capability: "inbox_unread", unit: "messages",
    configured: "yes", contact: "no", attempted_at: at(state.started), expires_at: until(state.started),
    phase: renewal ? "credential" : "preflight", disposition: renewal ? "renewal_required" : "missing_grant",
    authorization: renewal ? "granted" : "missing", credential: renewal ? "expired" : "unknown",
  };
  const automaticReceipt = automatic ? {
    ...base, phase: "verification", disposition: scenario === "automatic-zero" ? "verified" : "incomplete",
    contact: "yes", authorization: "granted", credential: "current",
    ...(scenario === "automatic-zero" ? { count: 0 } : {}),
    maintenance: {
      ...base, receipt_id: maintenanceId, phase: "credential", disposition: "maintenance_confirmed",
      change: "credential", authorization: "granted", credential: "current",
    },
  } : undefined;
  const maintenance = state.maintained ? {
    ...base, receipt_id: maintenanceId, phase: "settings", disposition: "maintenance_confirmed",
    authorization: "granted", credential: "unknown", attempted_at: at(state.maintained), expires_at: until(state.maintained),
    kind: actionKind, completed_at: at(state.maintained),
  } : undefined;
  const checkStarted = state.checkStarted;
  const checkDone = checkStarted !== undefined && Date.now() >= checkStarted + 1600 && !state.checkStopped;
  const recheck = checkDone ? {
    ...base, receipt_id: recheckId, phase: "verification", disposition: renewal ? "incomplete" : "verified",
    contact: "yes", authorization: "granted", credential: "current", attempted_at: at(checkStarted), expires_at: until(checkStarted),
    ...(renewal ? {} : { count: 0 }),
  } : undefined;
  return {
    private_cards_checked: true,
    messages: [
      { id: messageId, role: "user", source: "desktop", created_at: at(state.started - 1000), sequence: 1,
        content: spanish ? "¿Puedes comprobar cuántos mensajes sin leer tengo en Recibidos de Gmail?" : "Could you check the unread count in my Gmail Inbox?" },
      { id: `owner:${messageId}`, role: "assistant", source: "desktop", created_at: at(state.started), sequence: 2,
        content: automatic ? (scenario === "automatic-zero"
          ? (spanish ? "Verifiqué que hay cero mensajes sin leer." : "I verified zero unread messages.")
          : (spanish ? "Recibidos respondió sin un conteo verificable." : "Gmail replied without a verifiable Inbox count."))
          : spanish ? (renewal ? "El acceso a Gmail había vencido cuando intenté comprobar el conteo." : "La cuenta está configurada. Me falta acceso a Recibidos para comprobar el conteo.")
          : (renewal ? "I found that Gmail access had expired when I tried the Inbox check." : "The Gmail account is configured. I need Inbox access to check the count."),
        integration_diagnostic: automaticReceipt ?? { ...base,
          ...(!maintenance ? { action: { kind: actionKind, id: attemptId } }
            : { maintenance, ...(!checkDone && !state.checkStopped ? { action: {
                kind: "recheck", id: maintenanceId, expires_at: maintenance.expires_at,
              } } : {}) }),
          ...(state.checkStopped ? { recheck_status: "cancelled" } : recheck ? { recheck_status: "complete", recheck }
            : checkStarted ? { recheck_status: "checking" } : {}),
        },
      },
    ],
  };
}
function catalog() {
  return {
    actor_user_id: owner, owner_gmail_setup_only: true, owner_google_setup_only: true,
    owner_gmail_content_setup: true, owner_gmail_label_setup: true,
    providers: [{ provider: "google", capabilities: ["mail_read"] }],
    connections: [
      { connection_id: "fixture-other", provider: "google", display_name: "Other Gmail", revision: 1, status: "connected", capabilities: ["mail_read"] },
      { connection_id: "fixture-inbox", provider: "google", display_name: "Household Gmail", revision: 1, status: "connected", capabilities: ["mail_read"],
        access_token_status: renewal && !state.maintained ? "refresh_required" : "current" },
    ],
    grants: renewal || state.maintained ? [{ connection_id: "fixture-inbox", grant_id: "fixture-grant", grantor_user_id: owner,
      beneficiary_user_id: owner, project_id: null, operations: [state.grantOperation], recipient_user_ids: [owner],
      resources: ["INBOX"], expires_at: at(state.started + 86_400_000), revision: 1 }] : [],
    bindings: [], members: [user], projects: [], skills: [], sources: [],
  };
}

Object.assign(window, { __selfDiagnoseFixture: { calls, state: () => ({ ...state }) } });
mockWindows("main");
mockIPC(async (command, payload) => {
  if (command === "ensure_daemon" || command !== "daemon_request") return;
  const { method, params = {} } = payload as { method: string; params?: Record<string, unknown> };
  const action = typeof params.action === "string" ? params.action : undefined;
  calls.push({ method, action });
  if (method === "current_user") return { onboarded: true, workspace_configured: true, user };
  if (method === "desktop_conversation_history") return history();
  if (method === "desktop_integration_diagnostic_action") {
    if (params.user !== owner) throw Error("Unauthorized");
    if (params.action_id === attemptId && !state.maintained) return { status: "settings", connection_id: "fixture-inbox" };
    if (params.action_id !== maintenanceId || !state.maintained) throw Error("Recovery unavailable");
    if (state.checkStopped) return { status: "cancelled" };
    if (!state.checkStarted) save({ checkStarted: Date.now(), reads: state.reads + 1 });
    await new Promise(resolve => setTimeout(resolve, 1800));
    return { status: state.checkStopped ? "cancelled" : "complete" };
  }
  if (method === "desktop_integration_diagnostic_cancel" && params.user === owner && params.action_id === maintenanceId && state.checkStarted) {
    save({ checkStopped: true });
    return { status: "cancelled" };
  }
  if (method === "optional_management") {
    if (action === "catalog") return catalog();
    const values = params.values as Record<string, unknown>;
    if (values.diagnostic_action_id !== attemptId || values.connection_id !== "fixture-inbox" || state.maintained
      || action !== (renewal ? "refresh_gmail_access" : "save_grant")) throw Error("Recovery unavailable");
    const operations = Array.isArray(values.operations) ? values.operations : [];
    save({ maintained: Date.now(), grantOperation: operations[0] === "mail_content_read" ? "mail_content_read" : "mail_read" });
    return { status: "saved" };
  }
  if (method === "desktop_poll") return {
    daemon_id: "self-diagnosis-fixture", next_sequence: 0, next_ui_sequence: 0,
    deliveries: [], events: [], ui_events: [], questions: [], status: { queue: { ready: 0, processing: 0 }, activity: { state: "idle" }, active_work: {} },
  };
  if (method === "timezone_settings") return { timezone: "UTC" };
  if (method === "manageable_projects") return { projects: [] };
  if (method === "integrations") return { integrations: [] };
  if (method === "mcp_management") return { servers: [] };
  if (method === "experimental_owner_status") return { processing_ready: true, owner_only: true, paused_legacy_requests: 0 };
  if (method === "experimental_owner_questions") return { questions: [] };
  if (method === "owner_scheduled_results_list") return { results: [] };
  if (method === "owner_reminder_list") return { reminders: [] };
  if (method.startsWith("experimental_owner_")) return { items: [] };
  return {};
}, { shouldMockEvents: true });
createRoot(document.getElementById("root")!).render(<App />);
