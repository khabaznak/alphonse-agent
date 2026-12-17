// Disposable Desktop shell. Mock IPC throughout, including Calendar setup.
import { mockIPC, mockWindows } from "@tauri-apps/api/mocks";
import { createRoot } from "react-dom/client";
import App from "../src/App";
import "../src/styles.css";

const timers = location.pathname.endsWith("/timers.html");
const query = new URLSearchParams(location.search);

const state = query.get("state") ?? "fresh";
const user = { user_id: "fixture-owner", role: "admin", display_name: "Fixture Owner", is_active: true };
const timezone = "America/Mexico_City";
const day = new Intl.DateTimeFormat("sv-SE", { timeZone: timezone }).format(new Date());
const skills = ["family-calendar", "family-coordination", "home-care", "household-administration", "meals-groceries", "project-management", "skill-authoring"].map(title => ({
  id: "skill:" + title, title, description: "Synthetic package description", bundled: true, editable: false, directory: "fixture/" + title, instructions: "Synthetic workflow for " + title, bindings: [], files: [{path: "SKILL.md", size_bytes: 42, text_editable: true}], lifecycle: {kind: "bundled", local_revision: "abc123", provenance_known: true}
}));
const scopes = state === "fresh" ? [] : state === "read" ? ["calendar_read"] : ["calendar_read", "calendar_write"];
const actor = state === "mismatch" ? "unrelated-account" : user.user_id;
const catalog = {
  actor_user_id: actor, owner_google_setup_only: true, owner_gmail_setup_only: true,
  members: [{...user, user_id: actor}], providers: [{provider:"google", capabilities:["calendar_read", "calendar_write", "mail_read"]}],
  connections: scopes.map(id => ({connection_id:id, display_name:"Fixture account", provider:"google", status:"connected", capabilities:[id], health_code:"healthy", credential_health:"available", access_token_status:"current", revision:1})),
  grants: scopes.map(id => ({connection_id:id, grant_id:"g-" + id, grantor_user_id:actor, beneficiary_user_id:actor, recipient_user_ids:[actor], project_id:null, resources:[state === "different" && id === "calendar_write" ? "different@fixture.invalid" : "example@fixture.invalid"], operations:[id], revoked_at:"", revision:1, expires_at: state === "expired" ? "2000-01-01T00:00:00Z" : "2099-01-01T00:00:00Z"})),
  bindings:[], projects:[], skills:[], sources:[],
};
mockWindows("main");
mockIPC(async (command, payload) => {
  if (timers && command === "play_alert_sound") {
    window.dispatchEvent(new CustomEvent("fixture-sound", {detail:Date.now()}));
    return;
  }
  if (command !== "daemon_request") return;
  const { method, params } = payload as { method: string; params: { skill_id?: string; action?: string } };
  if (timers && (method.startsWith("owner_timer_") || method.startsWith("owner_reminder_"))) {
    if (query.get("bridge") === "1") return (window as any).timerBridge(method, params);
    const { timerFixture } = await import("./timer-fixture");
    return timerFixture(method, params);
  }
  switch (method) {
    case "current_user": return { onboarded: true, workspace_configured: true, user };
    case "desktop_conversation_history": return { private_cards_checked: true, messages: [
      { id: "a".repeat(32), role: "user", source: "desktop", created_at: day + "T15:00:00Z", sequence: 1,
        content: "When would we move if we picked next month?" },
      { id: "owner:" + "a".repeat(32), role: "assistant", source: "desktop", created_at: day + "T15:00:05Z", sequence: 2,
        content: "A plan for January 2027.\n\nHost clock observed as of: 2026-12-17T03:38:30.116924+00:00 (UTC; UTC 2026-12-17T03:38:30.116924+00:00)" },
    ] };
    case "settings": return { workspace_configured:true, workspace_root:"/fixture" };
    case "skills_overview": return { skills };
    case "skills": return { skills:skills.filter(skill => skill.id === params.skill_id) };
    case "read_skill_file": return { content:"# Synthetic starter skill", text_editable:false };
    case "optional_management":
      if (params.action !== "catalog" || state === "unavailable") throw Error("Fixture service unavailable");
      return catalog;
    case "desktop_poll": return {
      daemon_id: "skill-discovery-fixture", next_sequence: 0, next_ui_sequence: 0,
      deliveries: [], events: [], ui_events: [], questions: [],
      status: { queue: { ready: 0, processing: 0 }, activity: { state: "idle" }, active_work: {} },
    };
    case "timezone_settings": return { timezone };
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
