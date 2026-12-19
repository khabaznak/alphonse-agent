// A real App with fake IPC, a synthetic test tone and a silent speech sink.
import { mockIPC, mockWindows } from "@tauri-apps/api/mocks";

const options = new URLSearchParams(location.search);
const receipt = { created_at: new Date().toISOString(), source: "desktop" };
const messages = [
  { id: "1".repeat(32), role: "user", content: "Which platform does the train leave from?", ...receipt },
  { id: "owner:" + "1".repeat(32), role: "assistant", content: "Your train leaves at **7:15** from platform four.", ...receipt },
];
let media = { telegram_media: false, telegram_voice: false, voice_available: !options.has("unavailable") };
const fixture = window.mediaFixture = { submissions: [], speech: [], stopped: 0, tracks: [] };
Object.defineProperty(navigator, "mediaDevices", { value: {
  async getUserMedia() {
    if (options.has("denied")) throw new DOMException("Denied", "NotAllowedError");
    const context = new AudioContext();
    const destination = context.createMediaStreamDestination();
    const tone = context.createOscillator();
    const volume = context.createGain();
    volume.gain.value = 0.03;
    tone.connect(volume).connect(destination);
    tone.start();
    await context.resume();
    const stream = destination.stream;
    stream.addEventListener("inactive", () => void context.close());
    fixture.tracks.push(...stream.getTracks());
    return stream;
  },
}});
Object.defineProperty(window, "speechSynthesis", { value: {
  getVoices: () => options.has("unavailable") ? [] : [{ lang: "en-US", localService: true, name: "Example", voiceURI: "fixture" }],
  speak: utterance => fixture.speech.push(utterance.text),
  cancel: () => fixture.stopped++,
}});
Object.defineProperty(window, "SpeechSynthesisUtterance", { value: class { constructor(text) { this.text = text; } } });

mockWindows("main");
mockIPC(async (command, payload) => {
  if (command === "desktop_diagnostic_mode") return "normal";
  if (command === "desktop_diagnostic_project_id") return "";
  if (command !== "daemon_request") return null;
  const { method, params } = payload;
  switch (method) {
    case "current_user": return { onboarded: true, workspace_configured: true, user: { user_id: "fixture", display_name: "Jamie", role: "admin", is_active: true } };
    case "timezone_settings": return { timezone: "UTC" };
    case "manageable_projects": return { projects: [] };
    case "desktop_poll": return { daemon_id: "fixture", next_sequence: 0, next_ui_sequence: 0,
      status: { queue: { ready: 0, processing: 0 }, activity: { state: "idle" }, active_work: {} },
      questions: [], events: [], deliveries: [], ui_events: [] };
    case "desktop_conversation_history": return { messages };
    case "experimental_owner_status": return params.message_id ? { status: "pending" } : { processing_ready: true, owner_only: true };
    case "experimental_owner_ingress":
      fixture.submissions.push(params);
      if (options.has("reject")) throw new Error("ValueError: owner_media_invalid");
      return { message_id: "2".repeat(32) };
    case "owner_media_settings": return media;
    case "save_owner_media_settings": return media = { ...media, ...params };
    case "experimental_owner_questions": return { questions: [] };
    case "experimental_owner_work_log": return { status: "complete", events: [], notice: "Rehearsal only." };
    case "owner_scheduled_results_list": return { results: [] };
    case "owner_reminder_list": return { reminders: [] };
    default: return { items: [] };
  }
}, { shouldMockEvents: true });
await import("../../src/main.tsx");
