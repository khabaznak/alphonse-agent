import { mockIPC, mockWindows } from "@tauri-apps/api/mocks";
import { createRoot } from "react-dom/client";
import App from "../src/App";
import "../src/styles.css";

// Fictional attachment, rendered offline. No household media or URLs.
const canvas = document.createElement("canvas");
canvas.width = 800;
canvas.height = 600;
const pen = canvas.getContext("2d")!;
pen.fillStyle = "#263c35";
pen.fillRect(0, 0, 800, 600);
pen.fillStyle = "#f0bc7c";
pen.font = "bold 26px sans-serif";
pen.fillText("SÁBADO    /    20:30", 65, 94);
pen.fillStyle = "#fff9ef";
pen.font = "italic 76px Georgia";
pen.fillText("Cena de amigos", 60, 205);
pen.fillRect(65, 250, 661, 2);
pen.font = "34px Georgia";
["Crema de calabaza", "Lasaña de verduras", "Ensalada de manzana", "Tarta de limón"].forEach((item, i) =>
  pen.fillText(item, 65, 326 + 60 * i));
const image = canvas.toDataURL().split(",")[1];
const user = { user_id: "fixture-owner", role: "admin", display_name: "Nora", is_active: true };
const day = new Intl.DateTimeFormat("sv-SE", { timeZone: "America/Mexico_City" }).format(new Date());
const query = new URLSearchParams(location.search);
const widget = query.has("widget");
if (widget) {
  user.user_id = "reminder-widget-fixture";
  localStorage.setItem("alphonse.desktop.atHand.v1." + user.user_id, JSON.stringify({
    open: true, widgets: [{ id: "reminders", kind: "reminders", mode: "pinned" }], dismissed: [],
  }));
}
const epoch = Date.now();
const when = (mins: number) => new Date(epoch + mins * 60000).toISOString();
const desk = { id: "1".repeat(32), channel: "desktop", due_at: when(35), state: "pending", message: "Serve the first course" };
let checks = widget ? [
  { id: "scheduled_task_0123456789abcdef", channel: "telegram", due_at: when(-2), state: "unconfirmed",
    message: "Check the oven", delegated: false, origin_at: day + "T20:00:00Z" },
  { id: "scheduled_task_1234567890abcdef", channel: "telegram", due_at: when(15), state: "pending",
    message: "Revisar el reposo de la lasaña", delegated: true, activity: "Cena", origin_at: day + "T20:00:00Z" },
  desk,
] : [];
const voices = [{ name: "Paulina", lang: "es-MX" }, { name: "Samantha", lang: "en-US" }];
const preferences = { telegram_media: true, telegram_voice: true, voice_available: true,
  telegram_voices: { es: "", en: "" }, available_voices: voices };
Object.defineProperty(window, "SpeechSynthesisUtterance", { value: class {
  constructor(public text: string) {}
}});
Object.defineProperty(window, "speechSynthesis", { value: {
  getVoices: () => voices.map(v => ({ ...v, voiceURI: v.name, localService: true })),
  speak: (utterance: SpeechSynthesisUtterance) => setTimeout(() => utterance.onend?.(new Event("end") as SpeechSynthesisEvent), 1200),
  cancel: () => {},
}});
const grant = { label: "Kitchen · private chat ending 1234", destination: "a".repeat(64), available: true,
  version: null, activity: null, expires_at: null, status: "off", managed: false };
let dismissed = false;
const photos = { available: !query.has("locked"), chats: [
  { address_id: "chat1", label: "Telegram · 1234", enabled: false },
  { address_id: "chat2", label: "Telegram · 5678", enabled: true },
] };
const file = { position: 0, name: "menu.png", mime_type: "image/png", available: true };
const history = {
  private_cards_checked: true,
  messages: [
    { id: "a".repeat(32), role: "user", source: "telegram", created_at: day+"T20:00:00Z", sequence: 1,
      content: "Este es el menú. ¿Qué preparo primero?\n\n[menu.png]", image_event_id: "dinner", images: [file] },
    { id: "owner:"+"a".repeat(32), role: "assistant", source: "telegram", created_at: day+"T20:00:10Z", sequence: 2,
      reply_language: "es-MX", content: "Empieza por **la tarta** para que se enfríe mientras preparas la lasaña." +
        (query.has("clock") ? "\n\nHost clock observed as of: " + day + "T14:00:10-06:00 (America/Mexico_City; UTC " + day + "T20:00:10+00:00)" : "") },
    { id: "b".repeat(32), role: "user", source: "desktop", created_at: day+"T20:14:00Z", sequence: 3,
      content: "[pan.png]", image_event_id: "legacy", images: [{ ...file, name: "pan.png", available: false }] },
  ],
};

mockWindows("main");
mockIPC(async (command, payload) => {
  if (command !== "daemon_request") return;
  const { method, params } = payload as { method: string; params: Record<string, unknown> };
  switch (method) {
    case "current_user": return { onboarded: true, workspace_configured: true, user };
    case "desktop_conversation_history": return history;
    case "owner_timer_list": {
      const ms = Math.max(0, epoch + 1200000 - Date.now());
      return { sessions: widget && ms ? [{ id: "2".repeat(32), title: "Rest the lasagna", phase_label: "Rest the lasagna",
        status: "running", revision: 1, round: 1, repeats: 1, next_label: null, duration_ms: 1200000, remaining_ms: ms,
        phase_remaining_ms: ms, missed_cues: 0, uncertain_cues: 0, clock_uncertain: false }] : [], cues: [] };
    }
    case "owner_reminder_snapshot": return { owner_id: user.user_id, items: structuredClone(checks) };
    case "experimental_owner_cancel_schedule": {
      checks = checks.filter(check => check.id !== params.scheduled_task_id);
      return { scheduled_task_id: params.scheduled_task_id, status: "cancelled", execution_may_have_started: false };
    }
    case "owner_reminder_control": {
      if (params.id !== desk.id || params.action !== "snooze") throw new Error("Only snooze is simulated");
      desk.due_at = new Date(Date.parse(desk.due_at) + 600000).toISOString();
      return { status: "updated" };
    }
    case "owner_reminder_cancel": {
      checks = checks.filter(check => check.id !== params.id);
      return { status: "cancelled" };
    }
    case "owner_image_permissions": {
      if (params.address_id) {
        const chat = photos.chats.find(c => c.address_id === params.address_id);
        if (!chat) throw new Error("Chat unavailable");
        chat.enabled = Boolean(params.enabled);
        chat.address_id = crypto.randomUUID();
      }
      return structuredClone(photos);
    }
    case "owner_media_settings": return preferences;
    case "save_owner_media_settings": return Object.assign(preferences, params);
    case "preview_owner_voice": throw new Error("No audio output in the disposable fixture");
    case "experimental_owner_recovery_list": return { items: query.has("recovery") ? [{
      channel: "telegram", message_id: "scheduled_task_0123456789abcdef", status: "telegram_delivery_unconfirmed",
      reminder_due_at: day+"T20:15:00Z", prompt: "Revisar la tarta", can_abandon: false, can_dismiss: true, dismissed,
    }] : [] };
    case "experimental_owner_recovery_triage":
      dismissed = params.dismissed === true;
      return { message_ids: params.message_ids, dismissed };
    case "experimental_owner_reminder_grants":
      if (params.action !== "list") {
        if (params.action === "allow") Object.assign(grant, { activity: params.activity, expires_at: params.expires_at });
        grant.managed = params.action === "allow" && params.confirm_manage === true;
        grant.status = params.action === "allow" ? "active" : params.action === "pause" ? "paused" : "revoked";
        Object.assign(grant, { version: crypto.randomUUID().replaceAll("-", "") });
      }
      return { destinations: [structuredClone(grant)], cancelled: 0 };
    case "owner_conversation_image":
      if (params.event_id !== "dinner" || params.user !== user.user_id) throw new Error("unavailable");
      return { mime_type: file.mime_type, data_base64: image };
    case "desktop_poll": return {
      daemon_id: "dinner", next_sequence: 0, next_ui_sequence: 0, deliveries: [], events: [], ui_events: [], questions: [],
      status: { queue: { ready: 0, processing: 0 }, activity: { state: "idle" }, active_work: {} },
    };
    case "timezone_settings": return { timezone: "America/Mexico_City" };
    case "manageable_projects": return { projects: [] };
    case "integrations": return { integrations: [] };
    case "mcp_management": return { servers: [] };
    case "experimental_owner_status": return { processing_ready: true, owner_only: true, paused_legacy_requests: 0 };
    case "experimental_owner_questions": return { questions: [] };
    case "experimental_owner_work_log": return { status: "completed", events: [],
      activity: { recorded_action_count: 0, unconfirmed_effect_count: 0, pending_tool: false } };
    case "owner_scheduled_results_list": return { results: [] };
    case "owner_reminder_list": return { reminders: structuredClone(checks.filter(check => check.channel === "desktop")) };
    default: return method.startsWith("experimental_owner_") ? { items: [] } : {};
  }
}, { shouldMockEvents: true });
createRoot(document.getElementById("root")!).render(<App />);
