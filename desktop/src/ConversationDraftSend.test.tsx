// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const service = vi.hoisted(() => ({ dreamList: vi.fn(), dreamAction: vi.fn(), pollState: vi.fn(), workLog: vi.fn(), activeReadback: vi.fn(), activeWaiting: vi.fn(), ackDraft: vi.fn(), stopReadback: vi.fn(), stopParked: vi.fn(), stopConversation: vi.fn(), ingress: vi.fn(), followup: vi.fn(), steer: vi.fn(), followupList: vi.fn(), history: vi.fn(), markSeen: vi.fn(), questions: vi.fn(), timezone: vi.fn(), recoveryList: vi.fn(), drafts: vi.fn(), reconcile: vi.fn(), ownerStatus: vi.fn(), takeDraft: vi.fn(), optionalManagement: vi.fn(), diagnosticAction: vi.fn() }));
vi.mock("./api", () => ({
  ensureDaemon: async () => {}, playAlertSound: async () => {}, showInFinder: async () => {}, stopDaemon: async () => {},
  optionalManagement: service.optionalManagement,
  daemonRequest: async (method: string, params: Record<string, unknown> = {}) => {
    if (method === "list_dream_suggestions") return service.dreamList();
    if (method === "dream_suggestion") return service.dreamAction(params);
    if (method === "current_user") return { onboarded: true, workspace_configured: true, user: { user_id: "fixture", display_name: "Fixture", role: "admin", is_active: true } };
    if (method === "desktop_poll") return { next_sequence: 0, next_ui_sequence: 0, daemon_id: "fixture", active_owner_readback_message_id: params.include_owner_readback === true ? service.activeReadback() : undefined, active_owner_waiting_message_id: params.include_owner_waiting === true ? service.activeWaiting() : undefined, questions: [], events: [], deliveries: [], ui_events: [], status: { queue: { ready: 0, processing: 0 }, activity: { state: "idle" }, active_work: {} }, ...service.pollState(params) };
    if (method === "experimental_owner_status") return params.message_id ? service.ownerStatus(params.message_id) : { processing_ready: true, owner_only: true, paused_legacy_requests: 0 };
    if (method === "experimental_owner_ingress") return service.ingress(params);
    if (method === "experimental_owner_take_draft") return service.takeDraft(params.message_id);
    if (method === "experimental_owner_ack_draft") return service.ackDraft(params);
    if (method === "experimental_owner_stop_readback") return service.stopReadback(params);
    if (method === "experimental_owner_abandon") return service.stopParked(params);
    if (method === "experimental_owner_stop_conversation") return service.stopConversation(params);
    if (method === "experimental_owner_questions") return service.questions();
    if (method === "experimental_owner_followup_list") return service.followupList();
    if (method === "experimental_owner_recovery_list") return service.recoveryList();
    if (method === "experimental_owner_composer_list") return service.drafts();
    if (method === "experimental_owner_composer_reconcile") return service.reconcile(params);
    if (method === "experimental_owner_composer_save") return { id: params.id, status: "saved" };
    if (method === "experimental_owner_followup_add") return service.followup(params);
    if (method === "experimental_owner_steer_add") return service.steer(params);
    if (method === "desktop_integration_diagnostic_action" || method === "desktop_integration_diagnostic_cancel") return service.diagnosticAction(method, params);
    if (method === "desktop_conversation_history") return service.history();
    if (method === "desktop_mark_conversation_seen") return service.markSeen(params);
    if (method === "experimental_owner_work_log") return service.workLog(params.message_id);
    if (method === "owner_scheduled_results_list") return { results: [] };
    if (method === "owner_reminder_list") return { reminders: [] };
    if (method === "owner_reminder_take") return { reminder: null };
    if (method === "timezone_settings") return service.timezone();
    if (method === "manageable_projects") return { projects: [] };
    if (method === "work_dashboard") return { members: [], projects: [], work_items: [], project_summaries: {}, schedules: [], events: [], truncated: false, unavailable: [] };
    if (method === "agenda") return { items: [], timezone: "UTC", truncated: false, unavailable_sources: [] };
    if (method.startsWith("experimental_owner_")) return { items: [] };
    return {};
  },
}));
import App from "./App";
import { INTEGRATION_AUTHORITY_CHANGED } from "./integrationDiagnostic";
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const flush = () => new Promise((resolve) => setTimeout(resolve, 20));
async function waitForAttachment(element: HTMLElement, selector: string) {
  // FileReader may complete on a later event loop turn under test load.
  await vi.waitFor(async () => {
    await act(async () => { await flush(); });
    expect(element.querySelector(selector)).toBeTruthy();
  });
}
function typeValue(textarea: HTMLTextAreaElement, value: string) {
  Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(textarea, value);
  textarea.dispatchEvent(new Event("input", { bubbles: true }));
}

describe("confirmed conversation sends", () => {
  beforeEach(() => {
    const data = new Map<string, string>();
    const storage = { getItem: (key: string) => data.get(key) ?? null, setItem: (key: string, value: string) => data.set(key, String(value)), removeItem: (key: string) => data.delete(key), clear: () => data.clear() };
    Object.defineProperty(window, "localStorage", { configurable: true, value: storage });
    window.matchMedia = vi.fn().mockReturnValue({ matches: false, addEventListener: vi.fn(), removeEventListener: vi.fn() });
    HTMLElement.prototype.scrollTo = vi.fn();
    service.dreamList.mockReset().mockResolvedValue({ items: [] }); service.dreamAction.mockReset();
    service.ingress.mockReset(); service.followup.mockReset(); service.steer.mockReset(); service.followupList.mockReset();
    service.pollState.mockReset(); service.workLog.mockReset();
    service.questions.mockReset(); service.questions.mockResolvedValue({ questions: [] });
    service.timezone.mockReset(); service.timezone.mockResolvedValue({ timezone: "UTC" });
    service.followupList.mockResolvedValue({ items: [] }); service.markSeen.mockReset(); service.history.mockReset(); service.history.mockResolvedValue({ messages: [] }); service.recoveryList.mockReset(); service.recoveryList.mockResolvedValue({ items: [] }); service.drafts.mockReset(); service.drafts.mockResolvedValue({ items: [] });
    service.reconcile.mockReset();
    service.followup.mockImplementation(async ({request_id}) => ({id: request_id, status: "queued"}));
    service.steer.mockImplementation(async ({request_id}) => ({id: request_id, status: "accepted"}));
    service.ownerStatus.mockReset(); service.ownerStatus.mockResolvedValue({ status: "pending" });
    service.takeDraft.mockReset(); service.optionalManagement.mockReset(); service.diagnosticAction.mockReset();
    service.questions.mockReset(); service.questions.mockResolvedValue({ questions: [] });
    service.activeReadback.mockReset(); service.activeWaiting.mockReset(); service.ackDraft.mockReset(); service.stopReadback.mockReset(); service.stopParked.mockReset(); service.stopConversation.mockReset();
    service.ackDraft.mockResolvedValue({ status: "client_acknowledged" });
  });
  afterEach(() => vi.restoreAllMocks());
  it("shows an unconfirmed scheduled Telegram alert even without a matching incoming message", async () => {
    service.recoveryList.mockResolvedValue({ items: [{ message_id: "scheduled_task_0123456789abcdef",
      channel: "telegram", prompt: "Check the oven", status: "telegram_delivery_unconfirmed",
      reminder_due_at: new Date().toISOString(), can_abandon: false, can_dismiss: true }] });
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    try {
      await act(async () => { root.render(<App />); await flush(); });
      await act(async () => { await flush(); });
      const timeline = element.querySelector("#conversation-timeline")!;
      expect(timeline.textContent).toContain("Check the oven");
      expect(timeline.textContent).toContain("backup alarm");
      expect(timeline.textContent).toContain("Dismiss notice");
    } finally {
      await act(async () => root.unmount());
      element.remove();
    }
  });
  it("keeps a rejected image and caption together and retries only on explicit Send", async () => {
    service.ingress.mockRejectedValueOnce(new Error("ValueError: owner_media_invalid")).mockResolvedValue({ message_id: "a".repeat(32) });
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    try {
      await act(async () => { root.render(<App />); await flush(); });
      await act(async () => { await flush(); });
      const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
      const paste = Object.assign(new Event("paste", { bubbles: true, cancelable: true }),
        { clipboardData: { files: [new File(["test"], "pic.png", { type: "image/png" })] } });
      await act(async () => { typeValue(textarea, "What do you see?"); textarea.dispatchEvent(paste); await flush(); });
      expect(paste.defaultPrevented).toBe(true);
      await waitForAttachment(element, ".attachment-chip");
      expect(element.textContent).toContain("OpenAI");
      expect(service.ingress).not.toHaveBeenCalled();
      const submit = () => act(async () => { textarea.form!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
      await submit();
      expect(service.ingress).toHaveBeenCalledExactlyOnceWith({ prompt: "What do you see?",
        attachments: [{ name: "pic.png", mime_type: "image/png", data_base64: "dGVzdA==", kind: "file" }] });
      expect(element.querySelector('button[aria-label="Remove pic.png"]')).toBeTruthy();
      expect(textarea.value).toBe("What do you see?");
      await submit();
      expect(service.ingress).toHaveBeenCalledTimes(2);
      expect(element.querySelector(".attachment-chip")).toBeNull();
      expect(textarea.value).toBe("");
      expect(element.textContent).toContain("[pic.png]");
    } finally { await act(async () => root.unmount()); element.remove(); }
  });
  it("sends a recorded command with no caption and releases the mic before submitting", async () => {
    const stop = vi.fn();
    const stream = { getTracks: () => [{ stop }] };
    const previous = Object.getOwnPropertyDescriptor(navigator, "mediaDevices");
    Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: { getUserMedia: async () => stream } });
    vi.stubGlobal("MediaRecorder", class {
      static isTypeSupported(type: string) { return type === "audio/mp4"; }
      stream = stream;
      state = "inactive";
      ondataavailable?: (event: { data: Blob }) => void;
      onstop?: () => void;
      start() { this.state = "recording"; }
      stop() {
        this.state = "inactive";
        this.ondataavailable?.({ data: new Blob(["audio"]) });
        this.onstop?.();
      }
    });
    service.ingress.mockResolvedValue({ message_id: "a".repeat(32) });
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    const click = (name: string) => act(async () => {
      element.querySelector<HTMLButtonElement>('button[aria-label="' + name + '"]')!.click();
      await flush();
    });
    try {
      await act(async () => { root.render(<App />); await flush(); });
      await act(async () => { await flush(); });
      await click("Record voice note");
      expect(element.querySelector<HTMLButtonElement>(".composer .send")?.disabled).toBe(true);
      await click("Stop recording");
      expect(stop).toHaveBeenCalled();
      await waitForAttachment(element, ".composer audio");
      expect(service.ingress).not.toHaveBeenCalled();
      await click("Send");
      expect(service.ingress).toHaveBeenCalledExactlyOnceWith({ prompt: "",
        attachments: [{ name: "Voice note.m4a", kind: "voice", mime_type: "audio/mp4", data_base64: "YXVkaW8=" }] });
    } finally {
      await act(async () => root.unmount());
      element.remove();
      vi.unstubAllGlobals();
      if (previous) Object.defineProperty(navigator, "mediaDevices", previous);
      else Reflect.deleteProperty(navigator, "mediaDevices");
    }
  });
  it("blocks the caption alone after an unsupported drop until the owner dismisses it", async () => {
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    try {
      await act(async () => { root.render(<App />); await flush(); });
      await act(async () => { await flush(); });
      const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
      await act(async () => {
        typeValue(textarea, "Please make a booking from this itinerary.");
        textarea.dispatchEvent(Object.assign(new Event("drop", { bubbles: true, cancelable: true }),
          { dataTransfer: { files: [new File(["test"], "trip.zip")] } }));
        await flush();
      });
      expect(element.querySelector(".media-preview [role=alert]")?.textContent).toContain("Choose");
      await act(async () => { textarea.form!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
      expect(service.ingress).not.toHaveBeenCalled();
      expect(textarea.value).toContain("booking");
    } finally { await act(async () => root.unmount()); element.remove(); }
  });
  it.each([true, false])("reviews a dream draft and checks access before sending (valid=%s)", async valid => {
    const item = { id: "offer", title: "Prepare a list?", reason: "You asked last week.", draft: "Make a list on Friday.", sources: [{ date: "Monday", text: "I keep rebuilding my list." }] };
    let dismissed = false;
    service.dreamList.mockImplementation(async () => ({ items: dismissed ? [] : [item] }));
    service.dreamAction.mockImplementation(async ({ action }) => {
      if (action === "dismiss" || action === "undo") dismissed = action === "dismiss";
      return { ok: action !== "validate" || valid };
    });
    service.ingress.mockResolvedValue({ message_id: "a".repeat(32) });
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    const click = (name: string) => act(async () => { [...element.querySelectorAll(".dream button")].find(button => button.textContent === name)!.dispatchEvent(new MouseEvent("click", { bubbles: true })); await flush(); });
    try {
      await act(async () => { root.render(<App />); await flush(); });
      await act(async () => { await flush(); });
      const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
      expect(element.textContent).toContain(item.sources[0].text);
      await click("Dismiss");
      expect(element.textContent).not.toContain(item.title);
      await click("Undo");
      await click("Draft a request");
      expect(textarea.value).toBe(item.draft);
      expect(service.ingress).not.toHaveBeenCalled();
      await act(async () => typeValue(textarea, "Make a list on Thursday."));
      await act(async () => { textarea.closest("form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
      expect(service.dreamAction).toHaveBeenCalledWith({ id: "offer", action: "validate" });
      if (valid) {
        expect(service.ingress).toHaveBeenCalledExactlyOnceWith({ prompt: "Make a list on Thursday." });
        expect(dismissed).toBe(true);
      } else {
        expect(service.ingress).not.toHaveBeenCalled();
        expect(element.textContent).toContain("Nothing was sent");
        expect(textarea.value).toBe("");
      }
    } finally { await act(async () => root.unmount()); element.remove(); }
  });
  it.each([
    ["en-US", "Waiting until the next check", "Review or stop request", "Stop this request?", true],
    ["es-MX", "En espera hasta la próxima comprobación", "Revisar o detener la solicitud", "¿Detener esta solicitud?", true],
    ["en-US", "Waiting until the next check", "Review request", "", false],
  ])("restores the allowed parked request actions in %s (%s, %s)", async (locale, title, review, confirm, canAbandon) => {
    vi.spyOn(navigator, "language", "get").mockReturnValue(locale);
    const id = "9".repeat(32);
    const other = "8".repeat(32);
    const resume_at = "2099-01-01T10:00:00Z";
    const created_at = new Date().toISOString();
    service.history.mockResolvedValue({ private_cards_checked: true, messages: [
      { id, role: "user", source: "desktop", created_at, content: "Check the status endpoint later." },
      { id: other, role: "user", source: "desktop", created_at, content: "What is in my calendar?" },
    ] });
    const unrelated = locale === "es-MX" ? [{
      message_id: other, status: "deferred", can_abandon: true, prompt: "What is in my calendar?",
      resume_at: "2099-01-02T10:00:00Z", condition: "Wait for the calendar provider.",
    }] : [];
    service.recoveryList.mockResolvedValue({ items: [{
      message_id: id, status: "deferred", can_abandon: canAbandon, prompt: "Check the status endpoint later.",
      resume_at, condition: "Wait for the service to be ready.",
    }, ...unrelated] });
    service.stopParked.mockImplementation(async () => {
      service.recoveryList.mockResolvedValue({ items: unrelated });
      return { status: "abandoned", delivery_status: "no_pickup_recorded" };
    });
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    try {
      await act(async () => { root.render(<App />); await flush(); });
      const goToRecovery = element.querySelector<HTMLButtonElement>("#owner-recovery-trigger-" + id);
      const alert = goToRecovery?.closest("section");
      expect(alert?.getAttribute("aria-label")).toBe(title);
      expect(alert?.textContent).toContain("Wait for the service to be ready.");
      expect(alert?.querySelector("time")?.dateTime).toBe(resume_at);
      expect(alert?.querySelector("time")?.textContent).toContain("(UTC)");
      expect(goToRecovery?.textContent).toBe(review);
      expect(Boolean(element.querySelector("#owner-recovery-trigger-" + other))).toBe(Boolean(unrelated.length));
      await act(async () => { goToRecovery?.click(); await flush(); });
      await act(async () => { await flush(); });
      const exactCard = element.querySelector("#owner-recovery-" + id);
      expect(document.activeElement).toBe(exactCard);
      expect(exactCard?.querySelector("time")?.textContent).toBe(alert?.querySelector("time")?.textContent);
      const stop = exactCard?.querySelector<HTMLButtonElement>("button");
      if (!canAbandon) {
        expect(stop).toBeNull();
        expect(service.stopParked).not.toHaveBeenCalled();
        return;
      }
      await act(async () => { stop?.click(); await flush(); });
      const heading = [...(exactCard?.querySelectorAll("h4") ?? [])].find((node) => node.textContent === confirm);
      expect(document.activeElement).toBe(heading);
      expect(service.stopParked).not.toHaveBeenCalled();
      await act(async () => { heading?.parentElement?.querySelector("button")?.click(); await flush(); });
      expect(service.stopParked).toHaveBeenCalledExactlyOnceWith({ message_id: id });
      expect(element.querySelector("#owner-recovery-" + id)).toBeNull();
      expect(Boolean(element.querySelector("#owner-recovery-" + other))).toBe(Boolean(unrelated.length));
      expect(document.activeElement?.getAttribute("role")).toBe("status");
      expect(document.activeElement?.textContent).toContain("Request stopped.");
      expect(element.querySelector('[aria-label="Conversation workspace"]:not([hidden])')).not.toBeNull();
      expect(element.querySelector('dialog[open]')).toBeNull();
      expect(service.ingress).not.toHaveBeenCalled();
    } finally {
      await act(async () => root.unmount());
      element.remove();
    }
  });
  it.each([
    ["en-US", "UTC", "Waiting until the next check", "Review request", "Review or stop request"],
    ["es-MX", "Asia/Tokyo", "En espera hasta la próxima comprobación", "Revisar la solicitud", "Revisar o detener la solicitud"],
  ])("shows both live parks on the original turn in %s using the owner zone", async (locale, timezone, title, reviewOnly, reviewOrStop) => {
    vi.spyOn(navigator, "language", "get").mockReturnValue(locale);
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
    const id = "a".repeat(32);
    const prompt = "Check for the workshop confirmation.";
    const first = { status: "deferred", resume_at: "2099-01-02T04:27:53Z", condition: "Wait for the workshop confirmation." };
    const second = { status: "deferred", resume_at: "2099-01-02T10:30:00Z", condition: "Wait for the final confirmation." };
    const checked = (state: typeof first) => ({ items: [{ ...state, message_id: id, prompt, can_abandon: true }] });
    service.timezone.mockResolvedValue({ timezone });
    service.ingress.mockResolvedValue({ message_id: id });
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    const card = () => element.querySelector<HTMLElement>(`section[aria-label="${title}"]`);
    const review = () => element.querySelector<HTMLButtonElement>("#owner-recovery-trigger-" + id);
    try {
      await act(async () => { root.render(<App />); await flush(); });
      let release!: (value: unknown) => void;
      service.recoveryList.mockImplementation(() => new Promise(resolve => { release = resolve; }));
      service.ownerStatus.mockResolvedValue(first);
      const countBeforeSend = service.recoveryList.mock.calls.length;
      const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
      await act(async () => typeValue(textarea, prompt));
      await act(async () => { textarea.closest("form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
      expect(service.recoveryList.mock.calls.length).toBeGreaterThan(countBeforeSend);
      expect(card()?.textContent).toContain(first.condition);
      expect(card()?.querySelector("time")?.dateTime).toBe(first.resume_at);
      expect(card()?.querySelector("time")?.textContent).toContain(`(${timezone})`);
      expect(review()?.textContent).toBe(reviewOnly);
      await act(async () => { review()?.click(); await flush(); });
      const pendingRecovery = element.querySelector(`#owner-recovery-${id}`);
      expect(document.activeElement).toBe(pendingRecovery);
      expect(pendingRecovery?.querySelector("time")?.dateTime).toBe(first.resume_at);
      expect(pendingRecovery?.querySelector(".owner-request-card-actions button")).toBeNull();
      await act(async () => { release(checked(first)); await flush(); });
      expect(review()?.textContent).toBe(reviewOrStop);

      service.ownerStatus.mockResolvedValue({ status: "pending" });
      service.recoveryList.mockResolvedValue({ items: [] });
      await act(async () => { await vi.advanceTimersByTimeAsync(800); await flush(); });
      expect(card()).toBeNull();

      service.ownerStatus.mockResolvedValue(second);
      service.recoveryList.mockResolvedValue(checked(second));
      await act(async () => { await vi.advanceTimersByTimeAsync(800); await flush(); });
      expect(element.querySelectorAll(`section[aria-label="${title}"]`)).toHaveLength(1);
      expect(card()?.textContent).toContain(second.condition);
      expect(card()?.querySelector("time")?.dateTime).toBe(second.resume_at);
      const localized = new Intl.DateTimeFormat(locale.split("-")[0], {
        timeZone: timezone, dateStyle: "medium", timeStyle: "short",
      }).format(new Date(second.resume_at));
      expect(card()?.querySelector("time")?.textContent).toBe(`${localized} (${timezone})`);
      await act(async () => { review()?.click(); await flush(); });
      await act(async () => { await vi.advanceTimersByTimeAsync(50); await flush(); });
      const work = element.querySelector("#owner-recovery-" + id);
      expect(document.activeElement).toBe(work);
      expect(work?.querySelector("time")?.textContent).toBe(`${localized} (${timezone})`);
      expect(work?.closest("details")?.open).toBe(true);
      expect(element.querySelector('[aria-label="Conversation workspace"]:not([hidden])')?.contains(work)).toBe(true);
      expect(element.querySelector('dialog[open]')).toBeNull();
      expect(service.ingress).toHaveBeenCalledExactlyOnceWith({ prompt });
      expect(service.stopParked).not.toHaveBeenCalled();
    } finally {
      await act(async () => root.unmount());
      vi.useRealTimers();
      element.remove();
    }
  });

  it("does not mark a concurrent arrival seen when a fallback read completes", async () => {
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
    let seen = 0;
    let committed = 0;
    service.history.mockImplementation(async () => {
      const messages = Array.from({ length: committed }, (_, i) => ({
        id: String(i + 1), role: "assistant", content: "Garden update " + (i + 1),
        created_at: new Date().toISOString(), sequence: i + 1,
      }));
      committed = Math.min(2, committed + 1); // Each of the first two reads loses a race.
      return { messages, private_cards_checked: true };
    });
    service.markSeen.mockImplementation(params => { seen = params.through_sequence ?? committed; });
    service.pollState.mockImplementation(() => ({ conversation_has_unseen_messages: seen < committed }));
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    try {
      await act(async () => { root.render(<App />); await flush(); });
      for (let i = 0; i < 3; i++) await act(async () => { await vi.advanceTimersByTimeAsync(1000); await flush(); });
      expect(service.markSeen.mock.calls.map(([params]) => params.through_sequence).slice(0, 3)).toEqual([0, 1, 2]);
      expect(element.textContent).toContain("Garden update 2");
    } finally {
      await act(async () => root.unmount());
      vi.useRealTimers();
      element.remove();
    }
  });

  it.each(["same", "replaced", "removed"])("binds a selected live question to its revision (%s)", async (change) => {
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
    const question = { message_id: "b".repeat(32), question: "Track picnic supplies?",
      waiting_for_reply: true, question_revision: "a".repeat(64) };
    service.questions.mockResolvedValue({ questions: [question] });
    service.ingress.mockResolvedValue({ message_id: "5".repeat(32) });
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    try {
      await act(async () => { root.render(<App />); await flush(); });
      const selector = element.querySelector('section[aria-label="Reply to a question"]')!;
      await act(async () => selector.querySelector("summary")!.click());
      await act(async () => selector.querySelector("button")!.click());
      const editor = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
      await act(async () => typeValue(editor, "Yes, please."));
      if (change !== "same") service.questions.mockResolvedValue({ questions: change === "removed" ? []
        : [{ ...question, question_revision: "c".repeat(64) }] });
      await act(async () => { await vi.advanceTimersByTimeAsync(11000); await flush(); });
      await act(async () => { editor.form!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
      if (change === "same") {
        expect(service.ingress).toHaveBeenCalledExactlyOnceWith({ prompt: "Yes, please.", reply_to_message_id: question.message_id,
          require_pending_question: true, pending_question_text: question.question, pending_question_revision: question.question_revision });
      } else {
        expect(service.ingress).not.toHaveBeenCalled();
        expect(editor.value).toBe("Yes, please.");
        expect(element.textContent).toContain("This question changed or is no longer available.");
      }
    } finally {
      await act(async () => root.unmount());
      vi.useRealTimers();
      element.remove();
    }
  });

  it.each(["en-US", "es-MX"])("refreshes the eligible questions immediately after Gmail ACK in %s", async (locale) => {
    vi.spyOn(navigator, "language", "get").mockReturnValue(locale);
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
    const id = "5".repeat(32);
    const older = { message_id: "6".repeat(32), question: "Which refund address should I use?", waiting_for_reply: true };
    const unrelated = { message_id: "7".repeat(32), question: "Which pantry should I check?", waiting_for_reply: true };
    let finish!: (value: unknown) => void;
    service.questions.mockResolvedValue({ questions: [older, unrelated] });
    service.ingress.mockResolvedValue({ message_id: id });
    service.ownerStatus.mockResolvedValue({ status: "ready" });
    service.takeDraft.mockResolvedValue({ message_id: id, kind: "answer", message: "The newer refund email supplies the address.",
      private_gmail: true, delivery_status: "started_unconfirmed", acknowledgement_token: "fixture-token" });
    service.ackDraft.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    const hasOption = (text: string) => [...element.querySelectorAll("button")].some(button => button.textContent?.includes(text));
    try {
      await act(async () => { root.render(<App />); await flush(); });
      expect(hasOption(older.question)).toBe(true);
      expect(hasOption(unrelated.question)).toBe(true);
      const originalReads = service.questions.mock.calls.length;
      const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
      await act(async () => typeValue(textarea, "Check whether the refund question still matters."));
      await act(async () => { textarea.closest("form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
      expect(service.ackDraft).toHaveBeenCalledExactlyOnceWith({ message_id: id, acknowledgement_token: "fixture-token" });
      expect(hasOption(older.question)).toBe(true);
      expect(service.questions.mock.calls.length).toBe(originalReads);
      service.questions.mockResolvedValue({ questions: [unrelated] });
      const historyReads = service.history.mock.calls.length;
      service.history.mockResolvedValue({ private_cards_checked: true, messages: [] });
      await act(async () => { finish({ status: "client_acknowledged" }); await flush(); });
      expect(service.history.mock.calls.length).toBeGreaterThan(historyReads);
      expect(element.textContent).not.toContain("The newer refund email supplies the address.");
      expect(service.questions.mock.calls.length).toBe(originalReads + 1);
      expect(hasOption(older.question)).toBe(false);
      expect(hasOption(unrelated.question)).toBe(true);
      expect(service.ingress).toHaveBeenCalledTimes(1);
      expect(service.takeDraft).toHaveBeenCalledTimes(1);
    } finally {
      await act(async () => root.unmount());
      vi.useRealTimers();
      element.remove();
    }
  });

  it("keeps a pending Calendar approval above the current draft without moving focus", async () => {
    let reveal!: (value: unknown) => void;
    service.optionalManagement.mockImplementation((action: string) => action === "calendar_edit_reviews"
      ? new Promise(resolve => { reveal = resolve; }) : Promise.resolve({}));
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    try {
      await act(async () => { root.render(<App />); await flush(); });
      const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
      textarea.focus();
      await act(async () => typeValue(textarea, "Current draft"));
      await act(async () => reveal({ reviews: [{ review_token: "fixture-review", event_title: "Test event",
        event_id: "fixture-event", calendar_id: "test-calendar", recurrence_scope: "event",
        expires_at: "2099-01-01T00:00:00Z", before: { location: "Old" }, after: { location: "New" } }] }));
      const card = element.querySelector('[aria-label="Calendar edit reviews"]')!;
      expect(card.compareDocumentPosition(textarea) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
      expect(card.closest(".input-dock")).toBeNull();
      expect(document.activeElement).toBe(textarea);
      expect(textarea.value).toBe("Current draft");
      expect(service.optionalManagement).not.toHaveBeenCalledWith("calendar_edit_commit", expect.anything());
    } finally {
      await act(async () => root.unmount());
      element.remove();
    }
  });
  it("rechecks an expanded Work Log when verified history changes its evidence", async () => {
    vi.useFakeTimers();
    const id = "3".repeat(32);
    const source = "Google Calendar check";
    const recorded = { label: source, outcome: "Source reported a pending result" };
    const withheld = { label: "Tool action", outcome: "Earlier evidence is unavailable" };
    const log = (event: typeof recorded) => ({
      status: "blocked", failure_code: "model_unavailable", events: [event], notice: "Recorded evidence.",
    });
    const history = (current: boolean) => ({ private_cards_checked: true, messages: [{
      id, role: "user", source: "desktop", content: "Check Calendar", created_at: new Date().toISOString(),
      failure_recovery: { kind: "partial", interruption: "model_unavailable", open_checks: 1,
        open_criteria: current ? [{ sources: ["calendar"] }] : [],
        rows: [current ? { source: "calendar", status: "pending" } : { source: "evidence", status: "withheld" }],
        unresolved_action: false, next_action: null },
    }] });
    let refresh = false;
    service.pollState.mockImplementation(() => ({ conversation_has_unseen_messages: refresh }));
    service.history.mockResolvedValue(history(true));
    service.workLog.mockResolvedValue(log(recorded));
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    const tick = () => act(async () => { await vi.advanceTimersByTimeAsync(850); });
    const workLog = () => element.querySelector<HTMLDetailsElement>("#conversation-work-log-" + id)!;
    async function refreshHistory() {
      refresh = true;
      await tick();
      refresh = false;
    }
    try {
      await act(async () => root.render(<App />));
      await tick();
      const original = workLog();
      await act(async () => {
        original.open = true;
        original.dispatchEvent(new Event("toggle"));
      });
      const technical = original.querySelector<HTMLDetailsElement>("details")!;
      await act(async () => { technical.open = true; technical.querySelector("summary")!.focus(); });
      expect(original.textContent).toContain(source);

      let stale!: (result: unknown) => void;
      service.workLog.mockImplementationOnce(() => new Promise(resolve => { stale = resolve; }));
      await refreshHistory();
      expect(stale).toBeTypeOf("function");
      service.history.mockResolvedValue(history(false));
      let refreshed!: (result: unknown) => void;
      service.workLog.mockImplementationOnce(() => new Promise(resolve => { refreshed = resolve; }));
      await refreshHistory();
      expect(element.querySelector(".conversation-partial-report")?.textContent).toContain("Some earlier evidence is unavailable.");
      expect(original.textContent).not.toContain(source);
      expect(workLog()).toBe(original);
      expect(original.querySelector("details")).toBe(technical);
      expect(technical.open && original.open).toBe(true);
      expect(document.activeElement).toBe(technical.querySelector("summary"));

      await act(async () => refreshed(log(withheld)));
      await act(async () => stale(log(recorded)));
      expect(original.textContent).toContain(withheld.outcome);
      expect(original.textContent).not.toContain(source);

      service.history.mockResolvedValue(history(true));
      await refreshHistory();
      expect(original.textContent).toContain(source);
      expect(original.textContent).not.toContain(withheld.outcome);
      expect(workLog()).toBe(original);
      expect(original.querySelector("details")).toBe(technical);
      expect(technical.open && original.open).toBe(true);
      const calls = service.workLog.mock.calls.length;
      await tick();
      expect(service.workLog).toHaveBeenCalledTimes(calls);
      expect(workLog()).toBe(original);

      let staleHistory!: (result: unknown) => void;
      service.history.mockImplementationOnce(() => new Promise(resolve => { staleHistory = resolve; }));
      await refreshHistory();
      expect(staleHistory).toBeTypeOf("function");
      service.pollState.mockImplementationOnce(() => { throw new Error("daemon disconnected"); });
      await tick();
      expect(workLog()).toBeNull();
      expect(element.querySelector(".conversation-partial-report")).toBeNull();
      service.history.mockResolvedValue(history(false));
      service.workLog.mockResolvedValue(log(withheld));
      await tick();
      await act(async () => staleHistory(history(true)));
      expect(element.querySelector(".conversation-partial-report")?.textContent).toContain("Some earlier evidence is unavailable.");
      expect(element.querySelector(".conversation-partial-report")?.textContent).not.toContain("Google Calendar");
    } finally {
      await act(async () => root.unmount());
      element.remove();
      vi.useRealTimers();
    }
  });

  it("focuses the composer and Outlook heading when handing off in both directions", async () => {
    service.optionalManagement.mockResolvedValue({
      actor_user_id: "fixture", owner_outlook_inbox_setup: true,
      providers: [{ provider: "microsoft", capabilities: ["outlook_inbox_unread"] }],
      connections: [{ connection_id: "hotmail", provider: "microsoft", display_name: "Hotmail", revision: 1,
        status: "connected", capabilities: ["outlook_inbox_unread"] }],
      grants: [{ grant_id: "inbox", connection_id: "hotmail", grantor_user_id: "fixture", beneficiary_user_id: "fixture",
        project_id: null, operations: ["outlook_inbox_unread"], resources: ["outlook:inbox"], recipient_user_ids: ["fixture"],
        expires_at: "2099-01-01T00:00:00Z", revoked_at: "", revision: 1 }],
      bindings: [], members: [{ user_id: "fixture", display_name: "Fixture" }], projects: [], skills: [], sources: [],
    });
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    try {
      await act(async () => { root.render(<App />); await flush(); });
      const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
      await act(async () => typeValue(textarea, "Existing draft"));
      await act(async () => element.querySelector<HTMLButtonElement>('button[title="Settings"]')!.click());
      await act(async () => element.querySelector<HTMLButtonElement>('button[title="Integrations"]')!.click());
      await act(async () => element.querySelector<HTMLButtonElement>('button[aria-label="Manage Outlook / Hotmail"]')!.click());
      const open = [...element.querySelectorAll("button")].find(button => button.textContent === "Open Conversation")!;
      open.focus();
      // Keyboard input belongs to the composer as soon as navigation commits.
      // No animation frame should be needed to override the workspace focus.
      vi.spyOn(window, "requestAnimationFrame").mockImplementation(() => 1);
      await act(async () => open.click());
      expect(document.activeElement).toBe(textarea);
      expect(textarea.value).toBe("Existing draft");
      expect(service.ingress).not.toHaveBeenCalled();

      const messageId = "a".repeat(32);
      service.ingress.mockResolvedValue({ message_id: messageId });
      service.ownerStatus.mockResolvedValue({ status: "ready" });
      service.takeDraft.mockResolvedValue({ message_id: messageId, message: "Refresh Microsoft access.", kind: "answer",
        outlook_inbox_status: "refresh_required", acknowledgement_token: "fixture-token", delivery_status: "started_unconfirmed" });
      await act(async () => { textarea.closest("form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
      const recover = [...element.querySelectorAll("button")].find(button => button.textContent === "Open Outlook / Hotmail settings")!;
      recover.focus();
      await act(async () => recover.click());
      expect(document.activeElement).toBe(element.querySelector("[data-outlook-settings-heading]"));
      expect(document.activeElement?.textContent).toBe("Outlook / Hotmail");
    } finally {
      await act(async () => root.unmount());
      element.remove();
    }
  });
  it("shows a verified scheduling refusal on the live turn and after clearing local history state", async () => {
    const id = "9".repeat(32);
    const prompt = "At 2099-12-07T10:00:00Z, schedule the pantry check.";
    const refusal = { failure_code: "prerequisite_unavailable", schedule_failure: "supplied_time_unusable" };
    const accepted = new Date().toISOString();
    service.ingress.mockResolvedValue({ message_id: id, accepted_at: accepted });
    service.ownerStatus.mockResolvedValue({ status: "failed", ...refusal });
    const element = document.body.appendChild(document.createElement("div"));
    let root = createRoot(element);
    const mount = () => act(async () => { root.render(<App />); await flush(); });
    const notice = () => element.querySelector('[aria-label="Task wasn’t scheduled"]');
    try {
      await mount();
      const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
      await act(async () => typeValue(textarea, prompt));
      await act(async () => { textarea.closest("form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
      expect(notice()?.previousElementSibling?.textContent).toContain(prompt);
      expect(notice()?.textContent).toContain("Your request includes a date and time.");
      expect(element.textContent).not.toContain("effects may be unconfirmed");

      await act(async () => root.unmount());
      window.localStorage.clear();
      service.history.mockResolvedValue({ private_cards_checked: true, messages: [
        { id, role: "user", content: prompt, created_at: accepted, source: "desktop", ...refusal },
      ] });
      root = createRoot(element);
      await mount();
      expect(notice()?.previousElementSibling?.textContent).toContain(prompt);
      expect(notice()?.textContent).toContain("Review recorded activity");
      expect(service.ingress).toHaveBeenCalledTimes(1);
      expect(service.takeDraft).not.toHaveBeenCalled();
    } finally {
      await act(async () => root.unmount());
      element.remove();
    }
  });

  it("offers the exact ambiguous timing question and removes only the consumed question after the correction", async () => {
    vi.spyOn(navigator, "language", "get").mockReturnValue("es-MX");
    const prior = "b".repeat(32);
    const other = "c".repeat(32);
    const ambiguous = "d".repeat(32);
    const correction = "e".repeat(32);
    const created = new Date().toISOString();
    const question = "¿Qué fecha y hora uso para comprobar la tarjeta B-271?";
    const unrelated = { message_id: other, question: "¿De qué otro asunto hablamos?", waiting_for_reply: true };
    const related = { message_id: prior, question, waiting_for_reply: false };
    const ambiguousReply = { id: ambiguous, role: "user", source: "desktop", content: "En algún momento mañana.",
      created_at: created, failure_code: "unsupported_operation", schedule_failure: "reply_time_unresolved" };
    const oldQuestion = { id: "owner:" + prior, role: "assistant", source: "desktop", content: question, created_at: created };
    const eventualReply = "Programé esta tarea para el 08/12/2026 a las 09:00 (America/Mexico_City).\n\nSolicitud original\n\nConsulta la tarjeta B-271.";
    service.history.mockResolvedValue({ private_cards_checked: true, messages: [oldQuestion,
      { ...ambiguousReply, schedule_reply_to: prior }] });
    service.questions.mockResolvedValue({ questions: [related, unrelated] });
    service.ingress.mockResolvedValue({ message_id: correction, accepted_at: created });
    service.ownerStatus.mockResolvedValue({ status: "ready" });
    service.takeDraft.mockResolvedValue({ message_id: correction, kind: "answer", message: eventualReply,
      delivery_status: "started_unconfirmed", acknowledgement_token: "fixture-confirmation" });
    service.ackDraft.mockImplementation(async () => {
      service.questions.mockResolvedValue({ questions: [unrelated] });
      service.history.mockResolvedValue({ private_cards_checked: true, messages: [oldQuestion, ambiguousReply,
        { id: "owner:" + correction, role: "assistant", source: "desktop", content: eventualReply, created_at: created }] });
      return { status: "client_acknowledged" };
    });

    const element = document.body.appendChild(document.createElement("div"));
    let root = createRoot(element);
    const mount = () => act(async () => { root.render(<App />); await flush(); });
    try {
      await mount();
      const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
      await act(async () => typeValue(textarea, "Mañana a las nueve."));
      const exactReply = [...element.querySelectorAll("button")]
        .find(button => button.textContent === "Responder con una fecha y hora")!;
      await act(async () => { exactReply.focus(); exactReply.click(); });
      expect(document.activeElement).toBe(textarea);
      expect(textarea.value).toBe("Mañana a las nueve.");
      expect(service.ingress).not.toHaveBeenCalled();
      await act(async () => {
        textarea.closest("form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
        await flush();
      });
      expect(service.ingress).toHaveBeenCalledWith({ prompt: "Mañana a las nueve.", reply_to_message_id: prior });
      expect(service.ackDraft).toHaveBeenCalledTimes(1);
      expect(element.textContent).toContain("Programé esta tarea para el");
      expect(element.textContent).toContain("Consulta la tarjeta B-271.");
      expect([...element.querySelectorAll("button")].some(button => button.textContent?.includes(related.question))).toBe(false);
      expect(element.textContent).toContain(unrelated.question);

      await act(async () => root.unmount());
      window.localStorage.clear();
      root = createRoot(element);
      await mount();
      expect(element.textContent).toContain(question);
      expect(element.textContent).toContain("Consulta la tarjeta B-271.");
      expect(element.textContent).not.toContain("Responder con una fecha y hora");
      expect([...element.querySelectorAll("button")].some(button => button.textContent?.includes(related.question))).toBe(false);
      expect(element.textContent).toContain(unrelated.question);
      expect(service.ingress).toHaveBeenCalledTimes(1);
    } finally {
      await act(async () => root.unmount());
      element.remove();
    }
  });

  it.each(["pickup", "ack"])("shows the sourced partial without exposing a private reply revoked at %s", async (boundary) => {
    vi.spyOn(navigator, "language", "get").mockReturnValue(boundary === "ack" ? "es-MX" : "en-US");
    const messageId = "c".repeat(32);
    const prompt = "Check my enabled integrations and Calendar";
    const privateReply = "WITHHELD_CALENDAR_FIXTURE";
    const partial = {
      failure_code: "source_changed",
      failure_recovery: { kind: "partial", interruption: "source_changed", open_checks: 1,
        open_criteria: [], rows: [{ source: "evidence", status: "withheld" },
          { source: "inventory", status: "configured", provider: "google", count: 1 }],
        unresolved_action: false, next_action: null },
    };
    service.ingress.mockResolvedValue({ message_id: messageId });
    service.ownerStatus.mockResolvedValue({ status: "ready" });
    let releaseAck!: () => void;
    if (boundary === "pickup") {
      service.takeDraft.mockResolvedValue({ status: "failed", ...partial });
    } else {
      service.takeDraft.mockResolvedValue({ message_id: messageId, kind: "answer", message: privateReply,
        private_calendar: true, delivery_status: "started_unconfirmed", acknowledgement_token: "fixture-token" });
      service.ackDraft.mockImplementation(() => new Promise(resolve => {
        releaseAck = () => resolve({ status: "started_unconfirmed", ...partial });
      }));
    }

    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    try {
      await act(async () => { root.render(<App />); await flush(); });
      const editor = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
      await act(async () => typeValue(editor, prompt));
      await act(async () => { editor.form!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
      expect(element.textContent).not.toContain(privateReply);
      if (boundary === "ack") {
        expect(service.ackDraft).toHaveBeenCalledTimes(1);
        await act(async () => { releaseAck(); await flush(); });
      } else {
        expect(service.ackDraft).not.toHaveBeenCalled();
      }
      const report = element.querySelector(".conversation-partial-report")!;
      expect(report.textContent).toContain(boundary === "ack" ? "se revocó el acceso" : "access was revoked");
      expect(report.textContent).toMatch(/Google/i);
      expect(element.textContent).not.toContain(privateReply);
      expect(service.takeDraft).toHaveBeenCalledTimes(1);
    } finally {
      await act(async () => root.unmount());
      element.remove();
    }
  });

  it.each([false, true])("returns a targeted Gmail repair to its original turn and separately checks Inbox (%s)", async (spanish) => {
    vi.spyOn(navigator, "language", "get").mockReturnValue(spanish ? "es-MX" : "en-US");
    const messageId = "c".repeat(32);
    const receiptId = "a".repeat(32);
    const maintenanceId = "b".repeat(32);
    const attempt = new Date().toISOString();
    const expiry = new Date(Date.now() + 300_000).toISOString();
    const kind = spanish ? "grant_access" : "renew_access";
    const authored = spanish ? "No pude comprobar cuántos mensajes quedan sin leer." : "I checked the account and found that its access had expired.";
    const base = { version: 1, receipt_id: receiptId, provider: "gmail", capability: "inbox_unread", unit: "messages",
      configured: "yes", contact: "no", attempted_at: attempt, expires_at: expiry,
      phase: "preflight", authorization: spanish ? "missing" : "granted", disposition: spanish ? "missing_grant" : "renewal_required",
      credential: spanish ? "current" : "expired" };
    const maintenance = { ...base, receipt_id: maintenanceId, phase: "settings", disposition: "maintenance_confirmed",
      authorization: "granted", credential: "current", kind, completed_at: attempt };
    let diagnostic: Record<string, unknown> = { ...base, action: { kind, id: receiptId } };
    let repaired = false;
    service.history.mockImplementation(async () => ({ private_cards_checked: true, messages: [
      { id: messageId, role: "user", source: "desktop", content: "Check Gmail Inbox.", created_at: attempt, sequence: 1 },
      { id: "owner:" + messageId, role: "assistant", source: "desktop", content: authored, created_at: attempt, sequence: 2, integration_diagnostic: diagnostic },
    ] }));
    service.optionalManagement.mockImplementation(async (action, values) => {
      if (action === "save_grant" || action === "refresh_gmail_access") {
        expect(values).toMatchObject({ diagnostic_action_id: receiptId, connection_id: "target" });
        repaired = true;
        diagnostic = { ...base, maintenance, action: { kind: "recheck", id: maintenanceId, expires_at: expiry } };
        return { status: "saved" };
      }
      return { actor_user_id: "fixture", owner_gmail_setup_only: true, owner_gmail_content_setup: true, owner_gmail_label_setup: true,
        providers: [{ provider: "google", capabilities: ["mail_read"] }],
        connections: ["other", "target"].map(id => ({ connection_id: id, provider: "google", display_name: id === "target" ? "Household Gmail" : "Other Gmail",
          revision: 1, status: "connected", capabilities: ["mail_read"] })),
        grants: !spanish || repaired ? [{ connection_id: "target", grant_id: "fixture-grant", grantor_user_id: "fixture", beneficiary_user_id: "fixture",
          project_id: null, operations: [spanish ? "mail_content_read" : "mail_read"], recipient_user_ids: ["fixture"],
          resources: ["INBOX"], expires_at: expiry, revision: 1 }] : [],
        bindings: [], members: [{ user_id: "fixture", display_name: "Fixture" }], projects: [], skills: [], sources: [],
      };
    });
    let finishRecheck!: () => void;
    service.diagnosticAction.mockImplementation(async (_, params) => {
      if (params.action_id === receiptId) return { status: "settings", connection_id: "target" };
      return new Promise(resolve => {
        finishRecheck = () => {
          diagnostic = { ...base, maintenance, recheck_status: "complete", recheck: spanish
            ? { ...base, receipt_id: "f".repeat(32), phase: "verification", disposition: "verified", contact: "yes", authorization: "granted", count: 0 }
            : { ...base, receipt_id: "f".repeat(32), phase: "verification", disposition: "incomplete", contact: "yes" } };
          resolve({ status: "complete" });
        };
      });
    });
    const element = document.body.appendChild(document.createElement("div"));
    let root = createRoot(element);
    const mount = async () => { await act(async () => { root.render(<App />); await flush(); }); };
    const card = () => element.querySelector<HTMLElement>(".integration-diagnostic-card")!;
    const visible = () => element.querySelector<HTMLElement>(".workspace-panel:not([hidden])")!;
    const click = async (control: HTMLButtonElement) => await act(async () => { control.click(); await flush(); });
    try {
      await mount();
      expect(visible().textContent).toContain(authored);
      await click(card().querySelector("button")!);
      expect(document.activeElement?.textContent).toBe("Household Gmail");
      expect(visible().textContent).not.toContain("Other Gmail");
      if (spanish) {
        const review = [...visible().querySelectorAll("button")].find(button => button.textContent === "Revisar acceso al contenido de Recibidos")!;
        await click(review);
        expect([...visible().querySelectorAll("select option")].map(option => option.textContent)).toEqual(
          expect.arrayContaining(["Hasta revocarlo", "Elegir fecha de vencimiento"]));
      }
      const confirm = [...visible().querySelectorAll("button")].find(button => button.textContent === (spanish ? "Autorizar acceso al contenido de Recibidos" : "Refresh access"))!;
      await click(confirm);
      expect(visible().textContent).toContain(authored);
      expect(document.activeElement).toBe(card());
      expect(card().textContent).toContain(spanish ? "Se guardó el acceso a Recibidos" : "Gmail access refreshed");
      expect(card().textContent).toContain(spanish ? "Conteo de Recibidos sin verificar" : "Inbox count unverified");
      expect(service.diagnosticAction).toHaveBeenCalledTimes(1);
      const recheck = card().querySelector<HTMLButtonElement>("button")!;
      await act(async () => { recheck.click(); recheck.click(); await flush(); });
      expect(service.diagnosticAction).toHaveBeenCalledTimes(2);
      expect(card().textContent).toContain(spanish ? "Comprobando Recibidos de Gmail…" : "Checking Gmail Inbox…");
      await act(async () => { finishRecheck(); await flush(); });
      const expected = spanish ? "0 mensajes sin leer" : "Gmail replied with insufficient information";
      expect(card().textContent).toContain(expected);
      expect(card().querySelector("button")).toBeNull();
      await act(async () => root.unmount());
      root = createRoot(element);
      await mount();
      expect(visible().textContent).toContain(authored);
      expect(card().textContent).toContain(expected);
      expect(card().querySelector("button")).toBeNull();
      expect(service.ingress).not.toHaveBeenCalled();

      service.history.mockResolvedValue({ private_cards_checked: true, messages: [
        { id: messageId, role: "user", source: "desktop", content: "Check Gmail Inbox.", created_at: attempt, sequence: 1 },
        { id: "owner:" + messageId, role: "assistant", source: "desktop", content: authored, created_at: attempt, sequence: 2 },
      ] });
      await act(async () => {
        window.dispatchEvent(new Event(INTEGRATION_AUTHORITY_CHANGED));
        await flush();
      });
      expect(card()).toBeNull();
      expect(visible().textContent).toContain(authored);
    } finally {
      await act(async () => root.unmount());
      element.remove();
    }
  });

  it("reopens the historical report and focuses Gmail settings and the return control", async () => {
    const messageId = "f".repeat(32);
    service.history.mockResolvedValue({ private_cards_checked: true, messages: [{
      id: messageId, role: "user", source: "desktop", content: "Check my connected services", failure_recovery: {
        kind: "partial", interruption: "model_unavailable", rows: [{ source: "gmail", status: "failed", reason: "renewal_required" }],
        open_checks: 1, open_criteria: [{ hostname: "example.test", status: "unattempted" }],
        unresolved_action: false, next_action: "open_gmail_settings",
      },
    }] });
    service.optionalManagement.mockResolvedValue({ actor_user_id: "fixture", owner_gmail_setup_only: true,
      providers: [{ provider: "google", capabilities: ["mail_read"] }],
      connections: [{ connection_id: "gmail", provider: "google", display_name: "Gmail", revision: 1,
        status: "connected", capabilities: ["mail_read"] }],
      grants: [], bindings: [], members: [{ user_id: "fixture", display_name: "Fixture" }],
      projects: [], skills: [], sources: [],
    });
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    try {
      await act(async () => { root.render(<App />); await flush(); });
      expect(element.textContent).toContain("example.test");
      expect(element.textContent).toContain("I didn’t run this check.");
      const selector = "#partial-report-recovery-" + messageId;
      const recover = element.querySelector<HTMLButtonElement>(selector)!;
      expect(recover.textContent).toBe("Open Gmail settings");
      recover.focus();
      await act(async () => { recover.click(); await flush(); });
      expect(document.activeElement?.textContent).toBe("Gmail");
      expect(element.querySelector(".workspace-panel:not([hidden])")?.textContent).toContain("Gmail");
      const close = element.querySelector<HTMLButtonElement>('button[title="Back to Alphonse"]')!;
      await act(async () => close.click());
      expect(document.activeElement).toBe(element.querySelector(selector));
      expect(service.optionalManagement).not.toHaveBeenCalledWith("refresh_gmail_access", expect.anything());
    } finally {
      await act(async () => root.unmount());
      element.remove();
    }
  });
  it("opens checked Gmail recovery settings when new Google consent is unavailable", async () => {
    const messageId = "f".repeat(32);
    service.history.mockResolvedValue({ private_cards_checked: true, messages: [{
      id: messageId, role: "user", source: "desktop", content: "Review Gmail Inbox",
      failure_recovery: { kind: "partial", interruption: "gmail_review_access_changed",
        scope_unverified: true, rows: [], open_checks: 0, open_criteria: [],
        unresolved_action: false, next_action: "open_gmail_settings" },
    }] });
    service.optionalManagement.mockResolvedValue({ actor_user_id: "fixture", owner_gmail_setup_only: true,
      owner_gmail_content_setup: true, providers: [],
      connections: [{ connection_id: "gmail", provider: "google", display_name: "Household Gmail",
        revision: 2, status: "connected", capabilities: ["mail_read"], provider_configured: false }],
      grants: [], bindings: [], members: [{ user_id: "fixture", display_name: "Fixture" }],
      projects: [], skills: [], sources: [],
    });
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    try {
      await act(async () => { root.render(<App />); await flush(); });
      const recover = element.querySelector<HTMLButtonElement>("#partial-report-recovery-" + messageId)!;
      expect(recover.textContent).toBe("Open Gmail settings");
      recover.focus();
      await act(async () => { recover.click(); await flush(); });
      expect(document.activeElement?.textContent).toBe("Gmail");
      const settings = element.querySelector(".workspace-panel:not([hidden])")!;
      expect(settings.textContent).toContain("Household Gmail");
      expect(settings.textContent).toContain("Provider setup is required before an account can be connected.");
      expect(settings.querySelector<HTMLButtonElement>(".integration-connect-form button")?.disabled).toBe(true);
      const close = element.querySelector<HTMLButtonElement>('button[title="Back to Alphonse"]')!;
      await act(async () => close.click());
      expect(document.activeElement).toBe(recover);
      const accountActions = service.optionalManagement.mock.calls.map(([action]) => action);
      expect(accountActions).toContain("catalog");
      expect(accountActions).not.toContain("begin");
      expect(accountActions).not.toContain("refresh_gmail_access");
      expect(accountActions).not.toContain("save_grant");
      expect(service.ingress).not.toHaveBeenCalled();
    } finally {
      await act(async () => root.unmount());
      element.remove();
    }
  });

  it("binds the selected tool call limit to one new request and preserves invalid drafts", async () => {
    service.ingress.mockResolvedValueOnce({ message_id: "a".repeat(32) })
      .mockResolvedValueOnce({ message_id: "b".repeat(32) });
    service.ownerStatus.mockResolvedValue({ status: "ready" });
    service.takeDraft.mockImplementation(async (messageId: string) => ({
      message_id: messageId, message: "Done.", acknowledgement_token: "1".repeat(48),
      delivery_status: "started_unconfirmed",
    }));
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    try {
      await act(async () => { root.render(<App />); await flush(); });
      const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
      const menu = () => element.querySelector<HTMLDetailsElement>(".composer-action-limit")!;
      const limit = () => menu().querySelector("input")!;
      const submit = () => textarea.closest("form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
      const enterLimit = (value: string) => {
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(limit(), value);
        limit().dispatchEvent(new Event("input", { bubbles: true }));
      };
      await act(async () => {
        typeValue(textarea, "Use the information already here.");
        menu().querySelector("summary")!.click();
        enterLimit("1.5");
      });
      await act(async () => { submit(); await flush(); });
      expect(service.ingress).not.toHaveBeenCalled();
      expect(limit().getAttribute("aria-invalid")).toBe("true");
      expect(textarea.value).toBe("Use the information already here.");
      await act(async () => enterLimit("0"));
      expect(element.textContent).not.toContain("Enter a whole number of zero or more");
      expect(limit().getAttribute("aria-invalid")).toBe("false");
      await act(async () => { submit(); await flush(); });
      expect(service.ingress).toHaveBeenNthCalledWith(1, { prompt: "Use the information already here.", max_tool_actions: 0 });
      expect(limit().value).toBe("");
      await act(async () => typeValue(textarea, "A separate new message."));
      await act(async () => { submit(); await flush(); });
      expect(service.ingress).toHaveBeenNthCalledWith(2, { prompt: "A separate new message." });
    } finally {
      await act(async () => root.unmount());
      element.remove();
    }
  });

  it("clears the exact whitespace-padded draft after confirmed send", async () => {
    let confirm!: (value: unknown) => void;
    service.ingress.mockImplementation(() => new Promise((resolve) => { confirm = resolve; }));
    const element = document.createElement("div"); document.body.appendChild(element); const root = createRoot(element);
    await act(async () => { root.render(<App />); await flush(); });
    await act(async () => { await flush(); });
    const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
    await act(async () => typeValue(textarea, "  A message with space  \n"));
    await act(async () => { textarea.closest("form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
    expect(service.ingress).toHaveBeenCalledWith({ prompt: "A message with space" });
    await act(async () => { confirm({ message_id: "a".repeat(32) }); await flush(); });
    expect(textarea.value).toBe("");
    expect(element.textContent).not.toContain("The active task changed while you were writing.");
    await act(async () => root.unmount()); element.remove();
  });
  it("preserves a draft edited while its earlier submission is in flight", async () => {
    let confirm!: (value: unknown) => void;
    service.ingress.mockImplementation(() => new Promise((resolve) => { confirm = resolve; }));
    const element = document.createElement("div"); document.body.appendChild(element); const root = createRoot(element);
    await act(async () => { root.render(<App />); await flush(); });
    await act(async () => { await flush(); });
    const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
    await act(async () => typeValue(textarea, "  original  "));
    await act(async () => { textarea.closest("form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
    await act(async () => typeValue(textarea, "new text while sending"));
    await act(async () => { confirm({ message_id: "a".repeat(32) }); await flush(); });
    expect(textarea.value).toBe("new text while sending");
    await act(async () => root.unmount()); element.remove();
  });
  it("preserves the draft when submission is not confirmed", async () => {
    service.ingress.mockRejectedValue(new Error("network unavailable"));
    const element = document.createElement("div"); document.body.appendChild(element); const root = createRoot(element);
    await act(async () => { root.render(<App />); await flush(); });
    await act(async () => { await flush(); });
    const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
    await act(async () => typeValue(textarea, "  keep this draft  "));
    await act(async () => { textarea.closest("form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
    expect(textarea.value).toBe("  keep this draft  ");
    expect(element.textContent).toContain("Message submission could not be confirmed");
    expect(element.textContent).not.toMatch(/earlier work and recovery|review earlier work/i);
    await act(async () => root.unmount()); element.remove();
  });
  it.each(["queue", "steer"] as const)("clears a whitespace-padded %s after acceptance", async (mode) => {
    service.ingress.mockResolvedValue({ message_id: "a".repeat(32) });
    const element = document.createElement("div"); document.body.appendChild(element); const root = createRoot(element);
    await act(async () => { root.render(<App />); await flush(); });
    await act(async () => { await flush(); });
    const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
    await act(async () => typeValue(textarea, "first request"));
    await act(async () => { textarea.closest("form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
    expect(textarea.value).toBe("");
    await act(async () => typeValue(textarea, "  later details  \n"));
    await act(async () => {
      if (mode === "queue") textarea.closest("form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
      else element.querySelector<HTMLButtonElement>(".conversation-send-alternative")!.click();
      await flush();
    });
    const sender = mode === "queue" ? service.followup : service.steer;
    expect(sender).toHaveBeenCalledWith(expect.objectContaining({ prompt: "later details", active_message_id: "a".repeat(32) }));
    expect(textarea.value).toBe("");
    await act(async () => root.unmount()); element.remove();
  });

  it.each(["", "A different request"])("clears a confirmed blocked retry after restart and preserves edits (%s)", async edit => {
    const id = "c".repeat(32);
    const draft = {id, active_message_id: "d".repeat(32), prompt: "Add pears", resolution: "unresolved"};
    service.drafts.mockResolvedValue({items: [draft]});
    service.ingress.mockResolvedValue({message_id: "e".repeat(32)});
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    try {
      await act(async () => { root.render(<App />); await flush(); });
      await act(async () => { await flush(); });
      const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
      const submit = async (text: string) => {
        await act(async () => typeValue(textarea, text));
        await act(async () => { textarea.form!.dispatchEvent(new Event("submit", {bubbles: true, cancelable: true})); await flush(); });
      };
      await submit("  Add pears ");
      expect(service.ingress).not.toHaveBeenCalled();
      expect(element.textContent).toContain("before sending it again");
      await submit("Review the garden schedule");
      expect(service.ingress).toHaveBeenCalledExactlyOnceWith({prompt: "Review the garden schedule"});
      expect(service.reconcile).not.toHaveBeenCalled();
      await submit("Add pears");
      expect(service.followup).not.toHaveBeenCalled();
      const check = async () => act(async () => {
        [...element.querySelectorAll("button")].find(button => button.textContent === "Check submission")!.click();
        await flush();
      });
      service.reconcile.mockResolvedValueOnce({id: "wrong", resolution: "submitted"});
      await check();
      expect(element.textContent).toContain("I couldn’t check the submission");
      expect(textarea.value).toBe("Add pears");
      if (edit) await act(async () => typeValue(textarea, edit));
      service.reconcile.mockResolvedValueOnce({id, resolution: "submitted"});
      service.drafts.mockResolvedValue({items: [{...draft, resolution: "submitted"}]});
      await check();
      expect(element.textContent).not.toContain("I couldn’t check the submission");
      expect(element.textContent).not.toContain("Submission needs checking");
      expect(textarea.value).toBe(edit);
      expect(service.followup).not.toHaveBeenCalled();
      expect(service.steer).not.toHaveBeenCalled();
    } finally { await act(async () => root.unmount()); element.remove(); }
  });

  it.each(["queue", "steer"] as const)("keeps a mismatched %s receipt pending until an authoritative check, without replay", async mode => {
    const active = "a".repeat(32);
    service.ingress.mockResolvedValue({message_id: active});
    const sender = mode === "queue" ? service.followup : service.steer;
    sender.mockImplementation(async ({request_id, prompt, active_message_id}) => {
      service.drafts.mockResolvedValue({items: [{id: request_id, prompt, active_message_id, resolution: "unresolved"}]});
      return {id: "different", status: mode === "queue" ? "queued" : "accepted"};
    });
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    try {
      await act(async () => { root.render(<App />); await flush(); });
      await act(async () => { await flush(); });
      const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
      const submit = () => textarea.form!.dispatchEvent(new Event("submit", {bubbles: true, cancelable: true}));
      await act(async () => typeValue(textarea, "First request"));
      await act(async () => { submit(); await flush(); });
      await act(async () => typeValue(textarea, "  Use green apples  "));
      await act(async () => {
        if (mode === "queue") submit();
        else element.querySelector<HTMLButtonElement>(".conversation-send-alternative")!.click();
        await flush();
      });
      expect(textarea.value).toBe("  Use green apples  ");
      expect(element.textContent).toContain("Check it in Saved message drafts.");
      expect(service.reconcile).not.toHaveBeenCalled();
      const {request_id: id, prompt, active_message_id} = sender.mock.calls[0][0];
      service.reconcile.mockResolvedValueOnce({id, resolution: "submitted"});
      service.drafts.mockResolvedValue({items: [{id, prompt, active_message_id, resolution: "submitted"}]});
      await act(async () => {
        [...element.querySelectorAll("button")].find(button => button.textContent === "Check submission")!.click();
        await flush();
      });
      expect(service.reconcile).toHaveBeenCalledExactlyOnceWith({id});
      expect(sender).toHaveBeenCalledTimes(1);
      expect(textarea.value).toBe("");
      expect(element.textContent).not.toContain("Check it in Saved message drafts.");
    } finally { await act(async () => root.unmount()); element.remove(); }
  });

  it.each([false, true])("reconciles an uncertain queued send without erasing later edits: %s", async (edited) => {
    service.ingress.mockResolvedValue({ message_id: "a".repeat(32) });
    service.followup.mockRejectedValue(new Error("reply lost"));
    const element = document.createElement("div"); document.body.appendChild(element); const root = createRoot(element);
    await act(async () => { root.render(<App />); await flush(); });
    await act(async () => { await flush(); });
    const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
    await act(async () => typeValue(textarea, "first request"));
    await act(async () => { textarea.closest("form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
    await act(async () => typeValue(textarea, "  queued message  "));
    await act(async () => { textarea.closest("form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
    expect(textarea.value).toBe("  queued message  ");
    const id = service.followup.mock.calls[0][0].request_id;
    if (edited) await act(async () => typeValue(textarea, "newer draft"));
    service.drafts.mockResolvedValue({items: [{id, prompt: "queued message", active_message_id: "a".repeat(32), resolution: "submitted"}]});
    service.followupList.mockResolvedValue({ items: [{ id, prompt: "queued message", status: "queued", can_remove: true }] });
    await act(async () => { await new Promise(resolve => setTimeout(resolve, 950)); });
    expect(textarea.value).toBe(edited ? "newer draft" : "");
    expect(service.followup).toHaveBeenCalledTimes(1);
    await act(async () => root.unmount()); element.remove();
  });

  it("binds the selected one of two identical failed requests, preserving and clearing draft context safely", async () => {
    const first = "c".repeat(32); const second = "d".repeat(32);
    window.localStorage.setItem("alphonse.desktop.conversationFailures.fixture", JSON.stringify([first, second].map((messageId) => ({ messageId, failureCode: "time_limit", dismissed: false }))));
    service.history.mockResolvedValue({ messages: [first, second].map((id, index) => ({ id, role: "user", source: "desktop", content: "Same request", created_at: new Date(Date.now() + index).toISOString() })) });
    service.ingress.mockResolvedValue({ message_id: "a".repeat(32) });
    const element = document.createElement("div"); document.body.appendChild(element); const root = createRoot(element);
    await act(async () => { root.render(<App />); await flush(); }); await act(async () => { await flush(); });
    const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
    await act(async () => typeValue(textarea, "Existing draft"));
    const buttons = [...element.querySelectorAll("button")].filter((button) => button.textContent === "Reference this failed request in draft");
    expect(buttons).toHaveLength(2);
    await act(async () => { buttons[1].click(); await flush(); });
    expect(textarea.value).toContain("Existing draft"); expect(element.textContent).toContain(`ID: ${second}`);
    expect(service.ingress).not.toHaveBeenCalled();
    await act(async () => { textarea.closest("form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
    expect(service.ingress).toHaveBeenCalledWith(expect.objectContaining({ failed_request_message_id: second }));
    await act(async () => root.unmount()); element.remove();
  });

  it("lets the user remove a failed-request reference without erasing the draft", async () => {
    const id = "f".repeat(32); window.localStorage.setItem("alphonse.desktop.conversationFailures.fixture", JSON.stringify([{ messageId: id, failureCode: "time_limit", dismissed: false }]));
    service.history.mockResolvedValue({ messages: [{ id, role: "user", source: "desktop", content: "Previous request", created_at: new Date().toISOString() }] });
    service.ingress.mockResolvedValue({ message_id: "a".repeat(32) });
    const element = document.createElement("div"); document.body.appendChild(element); const root = createRoot(element);
    await act(async () => { root.render(<App />); await flush(); }); await act(async () => { await flush(); });
    const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
    await act(async () => { [...element.querySelectorAll("button")].find((item) => item.textContent === "Reference this failed request in draft")!.click(); await flush(); });
    const savedDraft = textarea.value;
    await act(async () => { [...element.querySelectorAll("button")].find((item) => item.textContent === "Remove reference")!.click(); });
    expect(textarea.value).toBe(savedDraft); expect(document.activeElement).toBe(textarea); expect(element.textContent).not.toContain(`ID: ${id}`);
    await act(async () => { textarea.closest("form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
    expect(service.ingress).toHaveBeenCalledWith({ prompt: savedDraft.trim() });
    await act(async () => root.unmount()); element.remove();
  });

  it("preserves the draft and allows removal when a failed reference was rejected before enqueue", async () => {
    const id = "1".repeat(32); window.localStorage.setItem("alphonse.desktop.conversationFailures.fixture", JSON.stringify([{ messageId: id, failureCode: "time_limit", dismissed: false }]));
    service.history.mockResolvedValue({ messages: [{ id, role: "user", source: "desktop", content: "Previous request", created_at: new Date().toISOString() }] });
    service.ingress.mockRejectedValueOnce(new Error("ValueError: owner_failure_reference_unavailable")).mockResolvedValueOnce({ message_id: "a".repeat(32) });
    const element = document.createElement("div"); document.body.appendChild(element); const root = createRoot(element);
    await act(async () => { root.render(<App />); await flush(); }); await act(async () => { await flush(); });
    const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
    await act(async () => { [...element.querySelectorAll("button")].find((item) => item.textContent === "Reference this failed request in draft")!.click(); await flush(); });
    const draft = textarea.value;
    await act(async () => { textarea.closest("form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
    expect(textarea.value).toBe(draft); expect(element.textContent).toContain("Your draft was not sent");
    expect(element.textContent).not.toContain("Message submission could not be confirmed");
    await act(async () => { await new Promise(resolve => setTimeout(resolve, 30)); });
    expect(document.activeElement?.textContent).toBe("Remove reference");
    await act(async () => { [...element.querySelectorAll("button")].find((item) => item.textContent === "Remove reference")!.click(); });
    await act(async () => { textarea.closest("form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
    expect(service.ingress).toHaveBeenLastCalledWith({ prompt: draft.trim() });
    await act(async () => root.unmount()); element.remove();
  });

  it("removes a failed-request reference if its quoted text is deleted", async () => {
    const id = "e".repeat(32); window.localStorage.setItem("alphonse.desktop.conversationFailures.fixture", JSON.stringify([{ messageId: id, failureCode: "time_limit", dismissed: false }]));
    service.history.mockResolvedValue({ messages: [{ id, role: "user", source: "desktop", content: "Same request", created_at: new Date().toISOString() }] });
    service.ingress.mockResolvedValue({ message_id: "a".repeat(32) });
    const element = document.createElement("div"); document.body.appendChild(element); const root = createRoot(element);
    await act(async () => { root.render(<App />); await flush(); }); await act(async () => { await flush(); });
    const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
    const button = [...element.querySelectorAll("button")].find((item) => item.textContent === "Reference this failed request in draft")!;
    await act(async () => { button.click(); await flush(); });
    await act(async () => typeValue(textarea, "A different question"));
    expect(element.textContent).not.toContain(`ID: ${id}`);
    await act(async () => { textarea.closest("form")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
    expect(service.ingress).toHaveBeenCalledWith({ prompt: "A different question" });
    await act(async () => root.unmount()); element.remove();
  });

  it("lets the owner open a saved answer from the original conversation request", async () => {
    const id = "2".repeat(32);
    const token = "fixture-token";
    const ready = { message_id: id, prompt: "Previous request", status: "ready", can_abandon: false };
    service.history.mockResolvedValue({ messages: [{ id, role: "user", source: "desktop", content: ready.prompt, created_at: new Date().toISOString() }] });
    service.recoveryList.mockResolvedValue({ items: [ready, { ...ready, message_id: "3".repeat(32), prompt: "Another day’s request" }] });
    service.ownerStatus.mockResolvedValue({ status: "ready" });
    service.takeDraft.mockResolvedValue({ message_id: id, message: "Here is the saved answer.", kind: "answer",
      acknowledgement_token: token, delivery_status: "started_unconfirmed" });
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    try {
      await act(async () => { root.render(<App />); await flush(); });
      const conversation = element.querySelector('[aria-label="Conversation workspace"]:not([hidden])')!;
      const labels = [...conversation.querySelectorAll("summary")].filter(item => item.textContent?.trim() === "Request status");
      expect(labels).toHaveLength(1);
      expect(conversation.textContent).not.toContain("Another day’s request");
      expect(service.takeDraft).not.toHaveBeenCalled();

      await act(async () => { labels[0].click(); await flush(); });
      const showAnswer = [...labels[0].parentElement!.querySelectorAll("button")].find(item => item.textContent?.trim() === "Show answer")!;
      await act(async () => { showAnswer.click(); await flush(); });
      expect(service.takeDraft.mock.calls).toEqual([[id]]);
      expect(service.ackDraft.mock.calls).toEqual([[{ message_id: id, acknowledgement_token: token }]]);
      expect(conversation.textContent).toContain("Here is the saved answer.");
      expect(element.querySelector('dialog[open]')).toBeNull();
      expect(conversation.hasAttribute("hidden")).toBe(false);
    } finally {
      await act(async () => root.unmount());
      element.remove();
    }
  });

  it("sends a separate chat only after the current request yields and keeps its follow-up action", async () => {
    const original = "3".repeat(32);
    const separate = "4".repeat(32);
    service.ingress.mockResolvedValueOnce({ message_id: original }).mockResolvedValueOnce({ message_id: separate });
    service.ownerStatus.mockImplementation(async (messageId: string) => messageId === original
      ? { status: "pending", foreground_waiting: true, foreground_yielded: service.ingress.mock.calls.length === 1 }
      : { status: "ready" });
    service.stopConversation.mockResolvedValue({ status: "cancel_requested", active_task: { message_id: original } });
    service.takeDraft.mockResolvedValue({ message_id: separate, message: "The nickname was Pip.",
      acknowledgement_token: "a".repeat(64), delivery_status: "started_unconfirmed" });
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    try {
      await act(async () => { root.render(<App />); await flush(); });
      const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
      const separateAction = () => [...element.querySelectorAll("button")]
        .find((button) => button.textContent === "Ask separately using chat history");
      expect(separateAction()).toBeUndefined();
      await act(async () => typeValue(textarea, "Check the Calendar"));
      await act(async () => { element.querySelector<HTMLButtonElement>('button[aria-label="Send"]')!.click(); await flush(); });
      expect(separateAction()?.disabled).toBe(true);
      expect(element.querySelector('.conversation-send-active')?.textContent).toBe("Send after the waiting request");
      await act(async () => typeValue(textarea, "What nickname did I use earlier?"));
      await act(async () => { separateAction()!.click(); await flush(); });
      expect(service.ingress.mock.calls).toEqual([
        [{ prompt: "Check the Calendar" }],
        [{ prompt: "What nickname did I use earlier?", separate_conversation: true }],
      ]);
      expect(service.followup).not.toHaveBeenCalled();
      expect(service.steer).not.toHaveBeenCalled();
      expect(service.takeDraft.mock.calls).toEqual([[separate]]);
      expect(service.ackDraft).toHaveBeenCalledWith(expect.objectContaining({ message_id: separate }));
      expect(element.textContent).toContain("The nickname was Pip.");
      expect(element.querySelector('.conversation-send-active')?.textContent).toBe("Send after the waiting request");
      const waiting = element.querySelector('[aria-label="Waiting for the source to respond."]')!;
      expect(waiting?.textContent).toContain("Waiting for the source to respond.");
      expect(separateAction()).toBeUndefined();
      await act(async () => { waiting.querySelector<HTMLButtonElement>("button")!.click(); await flush(); });
      expect(service.stopConversation.mock.calls).toEqual([[{ message_id: original }]]);
      expect(waiting.textContent).toContain("Stop requested.");
    } finally {
      await act(async () => root.unmount());
      element.remove();
    }
  });

  it("restores the server-confirmed waiting turn on a fresh Desktop view", async () => {
    const original = "3".repeat(32);
    const date = new Date().toISOString();
    service.activeWaiting.mockReturnValue(original);
    service.ownerStatus.mockResolvedValue({ status: "pending", foreground_waiting: true, foreground_yielded: true });
    service.history.mockResolvedValue({ messages: [
      { id: original, role: "user", content: "Check the Calendar", created_at: date, project_id: "", source: "desktop" },
      { id: `owner:${"4".repeat(32)}`, role: "assistant", content: "The nickname was Pip.",
        created_at: date, project_id: "", source: "desktop" },
    ] });
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    try {
      await act(async () => { root.render(<App />); await flush(); });
      expect(service.ownerStatus).toHaveBeenCalledWith(original);
      expect(element.querySelector('[aria-label="Waiting for the source to respond."] button')?.textContent).toBe("Stop this request");
      expect(element.textContent).toContain("The nickname was Pip.");
      expect(service.ingress).not.toHaveBeenCalled();
      expect(service.takeDraft).not.toHaveBeenCalled();
    } finally {
      await act(async () => root.unmount());
      element.remove();
    }
  });

  it("keeps the live original-turn check after a separate ACK and opens the exact Spanish Stop control", async () => {
    vi.spyOn(navigator, "language", "get").mockReturnValue("es-MX");
    const id = "7".repeat(32);
    const otherId = "8".repeat(32);
    const prompt = "Comprueba la luz de prueba";
    const history = { id, role: "user", source: "desktop", content: prompt, created_at: new Date().toISOString() };
    service.history.mockResolvedValue({ messages: [history], private_cards_checked: true });
    service.activeReadback.mockReturnValue(id);
    service.ingress.mockResolvedValue({ message_id: otherId });
    service.ownerStatus.mockResolvedValue({ status: "ready" });
    service.takeDraft.mockResolvedValue({ message_id: otherId, message: "Independent reply",
      kind: "answer", acknowledgement_token: "fixture-token", delivery_status: "started_unconfirmed" });
    const checking = { message_id: id, prompt, status: "pending", can_abandon: false, can_cancel_active: true };
    const unrelated = { message_id: otherId, prompt: "Other request", status: "pending", can_abandon: false };
    service.recoveryList.mockResolvedValue({ items: [unrelated, checking] });
    const element = document.body.appendChild(document.createElement("div"));
    let root = createRoot(element);
    const open = async () => {
      await act(async () => { root.render(<App />); await flush(); });
      await act(async () => { await flush(); });
    };
    const notice = () => element.querySelector<HTMLElement>(".conversation-readback-status");
    const review = () => notice()!.querySelector("button")!;
    const click = async (button: HTMLButtonElement) => {
      await act(async () => button.click());
      await act(async () => { await flush(); });
    };
    try {
      await open();
      expect(notice()?.previousElementSibling?.textContent).toContain(prompt);
      expect(notice()?.textContent).toContain("Comprobando la acción anterior");
      expect(notice()?.lang).toBe("es");
      expect(review().textContent).toBe("Revisar el estado de la solicitud");
      const editor = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
      await act(async () => typeValue(editor, "Other request"));
      await act(async () => { editor.form!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
      expect(service.ackDraft).toHaveBeenCalledWith({ message_id: otherId, acknowledgement_token: "fixture-token" });
      expect(element.textContent).toContain("Independent reply");
      expect(notice()?.previousElementSibling?.textContent).toContain(prompt);

      await act(async () => root.unmount());
      root = createRoot(element);
      await open();
      expect(notice()?.previousElementSibling?.textContent).toContain(prompt);
      await click(review());
      const conversation = element.querySelector('[aria-label="Conversation workspace"]:not([hidden])')!;
      const card = conversation.querySelector<HTMLElement>(`#owner-recovery-${id}`)!;
      expect(document.activeElement).toBe(card);
      expect(card.closest("details")?.open).toBe(true);
      expect(card.textContent).toContain("Comprobando la acción anterior");
      expect(conversation.querySelector(`#owner-recovery-${otherId}`)).toBeNull();
      expect(element.querySelector('dialog[open]')).toBeNull();
      const stop = card.querySelector<HTMLButtonElement>(".owner-request-card-actions button")!;
      expect(stop.textContent).toBe("Detener comprobación");
      await click(stop);
      expect(document.activeElement?.textContent).toBe("¿Detener esta comprobación?");
      expect(service.stopReadback).not.toHaveBeenCalled();
      service.stopReadback.mockImplementation(async () => {
        service.activeReadback.mockReturnValue(null);
        service.recoveryList.mockResolvedValue({ items: [{ message_id: id, prompt, status: "action_unconfirmed", can_abandon: false }] });
        return { status: "cancel_requested" };
      });
      await click(card.querySelector<HTMLButtonElement>(".owner-request-confirmation-actions button")!);
      expect(service.stopReadback.mock.calls).toEqual([[{ message_id: id }]]);
      expect(notice()).toBeNull();

      await act(async () => root.unmount());
      root = createRoot(element);
      service.history.mockResolvedValue({ messages: [{ ...history, failure_code: "action_unconfirmed" }], private_cards_checked: true });
      await open();
      expect(notice()).toBeNull();
      expect(element.textContent).toContain("Resultado de la acción sin confirmar");
    } finally {
      await act(async () => root.unmount());
      element.remove();
    }
  });

  it("keeps a contextual failure in order between normal messages and restores it from owner history", async () => {
    const id = "b".repeat(32);
    const nextId = "c".repeat(32);
    const request = "¿Podemos retomar el diagnóstico del boiler sintético? Creo que ayer comprobaste si respondía a la red. ¿Qué sigue?";
    const recovery = {
      reply: "**Todavía no puedo confirmar si puedo controlar el boiler.**\n\nBusqué en el historial y no pude verificar el ping de ayer.\n\n1. Identificar el modelo.\n2. Revisar las opciones documentadas.\n3. Si hay una opción compatible, consultar el estado.\n\n**¿Qué marca y modelo tiene?**",
      language: "es-MX",
      activity: { label: "Ver actividad", detail: "Se registró una búsqueda en el historial. El registro visible no indica el resultado." },
    };
    service.ingress.mockResolvedValueOnce({ message_id: id }).mockResolvedValueOnce({ message_id: nextId });
    service.ownerStatus.mockImplementation(async (messageId) => messageId === id
      ? { status: "failed", failure_code: "source_unavailable", failure_recovery: recovery }
      : { status: "pending" });
    const element = document.createElement("div");
    document.body.appendChild(element);
    let root = createRoot(element);
    const open = async () => {
      await act(async () => { root.render(<App />); await flush(); });
      await act(async () => { await flush(); });
    };
    const send = async (content: string) => {
      const editor = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
      await act(async () => typeValue(editor, content));
      await act(async () => { editor.form!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })); await flush(); });
    };
    const inlineReply = () => element.querySelector<HTMLElement>(".conversation-failure-recovery")!;
    await open();
    await send(request);
    expect(inlineReply().previousElementSibling?.textContent).toContain(request);
    expect(inlineReply().lang).toBe("es-MX");
    expect(inlineReply().querySelectorAll("ol > li")).toHaveLength(3);
    expect(inlineReply().querySelector("details")?.open).toBe(false);
    expect(inlineReply().querySelector("summary")?.textContent).toBe("Ver actividad");
    await act(async () => inlineReply().querySelector("summary")!.click());
    expect(inlineReply().querySelector("details")?.open).toBe(true);
    expect(inlineReply().textContent).toContain(recovery.activity.detail);
    expect(element.querySelector(".conversation-failure")).toBeNull();
    expect(window.localStorage.getItem("alphonse.desktop.conversationFailures.fixture")).not.toContain("boiler");
    await send("Lo controlo desde la app del fabricante.");
    expect(service.ingress.mock.calls).toEqual([[{ prompt: request }], [{ prompt: "Lo controlo desde la app del fabricante." }]]);
    expect(inlineReply().nextElementSibling?.textContent).toContain("Lo controlo desde la app del fabricante.");
    await act(async () => root.unmount());

    window.localStorage.removeItem("alphonse.desktop.conversationFailures.fixture");
    service.history.mockResolvedValue({ messages: [
      { id, content: request, role: "user", source: "desktop", created_at: new Date().toISOString(), failure_recovery: recovery },
    ] });
    root = createRoot(element);
    await open();
    expect(element.querySelectorAll(".conversation-failure-recovery")).toHaveLength(1);
    expect(inlineReply().querySelector("details")?.open).toBe(false);
    await act(async () => root.unmount());
    element.remove();
  });

  it("keeps saved-draft controls accessible separately from the message editor", async () => {
    service.drafts.mockResolvedValue({ items: Array.from({ length: 6 }, (_, index) => ({ id: String(index).repeat(32), active_message_id: "a".repeat(32), prompt: `Saved draft ${index}`, resolution: "not_submitted" })) });
    const element = document.createElement("div"); document.body.appendChild(element); const root = createRoot(element);
    await act(async () => { root.render(<App />); await flush(); }); await act(async () => { await flush(); });
    const context = element.querySelector<HTMLElement>('[aria-label="Request context"]')!;
    const textarea = element.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
    expect(context.tabIndex).toBe(0); expect(context.textContent).toContain("Saved draft 5");
    expect(context.contains(textarea)).toBe(false);
    expect([...context.querySelectorAll("button")].filter((button) => button.textContent === "Restore draft")).toHaveLength(6);
    await act(async () => root.unmount()); element.remove();
  });

  it("replays retained progress from zero when deletion invalidates the legacy journal", async () => {
    vi.useFakeTimers();
    const now = new Date().toISOString();
    const card = (id: string) => {
      const surfaceId = "task-progress:" + id;
      return [
        { createSurface: { surfaceId, catalogId: "alphonse.desktop.catalog.v2" } },
        { updateComponents: { surfaceId, components: [{ id: "summary", component: "Text", text: id }] } },
        { updateDataModel: { surfaceId, path: "/", value: { task_id: id, status: "completed", updated_at: now } } },
        { deleteSurface: { surfaceId } },
      ].map(op => ({ event: { type: "CUSTOM", name: "a2ui.envelope", value: { version: "v0.9.1", ...op } } }));
    };
    let revision = "";
    service.pollState.mockImplementation(({ after_sequence }) => ({
      conversation_deletion_revision: revision, next_sequence: 8,
      ui_events: after_sequence ? [] : revision ? card("retained") : [...card("retained"), ...card("deleted")],
    }));
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    try {
      await act(async () => { root.render(<App />); await vi.advanceTimersByTimeAsync(850); });
      expect(element.querySelector('[data-task-id="deleted"]')).toBeTruthy();
      revision = now;
      await act(async () => { await vi.advanceTimersByTimeAsync(2000); });
      expect(element.querySelector('[data-task-id="deleted"]')).toBeNull();
      expect(element.querySelector('[data-task-id="retained"]')).toBeTruthy();
    } finally {
      await act(async () => root.unmount());
      element.remove();
      vi.useRealTimers();
    }
  });

  it("refreshes checked history when deletion is the only Conversation change", async () => {
    vi.useFakeTimers();
    const created_at = new Date().toISOString();
    const source = { id: "deleted-source", role: "user", source: "desktop", content: "Sensitive note fixture", sequence: 1, created_at };
    const independent = { id: "retained-source", role: "user", source: "desktop", content: "Independent note", sequence: 2, created_at };
    let revision = "";
    service.pollState.mockImplementation(() => ({ conversation_deletion_revision: revision }));
    service.history.mockImplementation(async () => ({
      private_cards_checked: true, messages: revision ? [independent] : [source, independent],
    }));
    const element = document.body.appendChild(document.createElement("div"));
    const root = createRoot(element);
    try {
      await act(async () => { root.render(<App />); await vi.advanceTimersByTimeAsync(850); });
      expect(element.textContent).toContain(source.content);
      revision = created_at;
      await act(async () => { await vi.advanceTimersByTimeAsync(1_100); });
      expect(element.textContent).not.toContain(source.content);
      expect(element.textContent).toContain(independent.content);
    } finally {
      await act(async () => root.unmount());
      element.remove();
      vi.useRealTimers();
    }
  });
});
