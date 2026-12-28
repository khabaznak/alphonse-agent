// @vitest-environment jsdom
/** S5b. Replay the two socket fault traces from test_dojo_desktop_poll_retirement.py in the full App. */
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";

const service = vi.hoisted(() => ({ poll: vi.fn(), ack: vi.fn(), notify: vi.fn(), history: vi.fn() }));
vi.mock("./desktopNotifications", async importOriginal => ({
  ...await importOriginal<typeof import("./desktopNotifications")>(),
  createDesktopNotifier: () => ({ notify: service.notify }),
}));
vi.mock("./api", () => ({
  ensureDaemon: async () => {}, optionalManagement: vi.fn(), playAlertSound: vi.fn(),
  daemonRequest: async (method: string, params: Record<string, unknown>) => {
    switch (method) {
      case "current_user": return { onboarded: true, workspace_configured: true,
        user: { user_id: "jo", display_name: "Jo", role: "admin", is_active: true } };
      case "experimental_owner_status": return { processing_ready: false, owner_only: false };
      case "desktop_poll": return {
        next_sequence: 0, next_ui_sequence: 0, questions: [], events: [], ui_events: [],
        status: { queue: { ready: 0, processing: 0 }, activity: { state: "idle" }, active_work: {} },
        ...service.poll(params),
      };
      case "desktop_ack_delivery": return service.ack(params);
      case "desktop_conversation_history": return service.history();
      case "timezone_settings": return { timezone: "UTC" };
      case "manageable_projects": return { projects: [] };
      case "experimental_owner_questions": return { questions: [] };
      case "owner_reminder_list": return { reminders: [] };
      case "owner_scheduled_results_list": return { results: [] };
      case "work_dashboard": return { members: [], projects: [], work_items: [], project_summaries: {},
        schedules: [], events: [], truncated: false, unavailable: [] };
      default: return { items: [] };
    }
  },
}));
import App from "./App";

it.each(["request", "reply"])("confirms exact attempts but shows one completion after a lost ACK %s", async lost => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener: vi.fn(), removeEventListener: vi.fn() }));
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: vi.fn(), removeItem: vi.fn() });
  HTMLElement.prototype.scrollTo = vi.fn();
  vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
  const element = document.body.appendChild(document.createElement("div"));
  const root = createRoot(element);
  const id = "chairs-ready";
  const message = "The folding chairs are ready.";
  const created_at = new Date().toISOString();
  const delivery = { outbox_message_id: id, conversation_id: id, created_at, project_id: "", message };
  let generation = "first";
  service.notify.mockReset();
  service.poll.mockReset().mockImplementation(() => ({ daemon_id: generation, deliveries: [] }));
  service.ack.mockReset().mockRejectedValueOnce(new Error("Connection closed")).mockResolvedValue({ acknowledged: true });
  service.history.mockReset().mockReturnValue({ messages: [] });
  const cycle = async () => act(async () => { await vi.advanceTimersByTimeAsync(800); });
  try {
    await act(async () => root.render(<App />));
    await cycle();
    const client_id = service.poll.mock.lastCall?.[0].client_id;
    expect(client_id).toBeTruthy();
    service.history.mockReturnValue({ messages: [{ id, role: "assistant", content: message, created_at }] });
    service.poll.mockReturnValueOnce({ daemon_id: generation, deliveries: [{ ...delivery, attempt_count: 1 }] });
    await cycle();
    expect(service.ack).toHaveBeenCalledWith({ client_id, outbox_message_id: id, attempt_count: 1 });
    generation = "second";
    await cycle();
    if (lost === "request") {
      // After lease expiry the server permits the same client to acquire attempt 2.
      service.poll.mockReturnValueOnce({ daemon_id: generation, deliveries: [{ ...delivery, attempt_count: 2 }] });
      await cycle();
      expect(service.ack).toHaveBeenLastCalledWith({ client_id, outbox_message_id: id, attempt_count: 2 });
    }
    await cycle();
    expect(service.ack).toHaveBeenCalledTimes(lost === "request" ? 2 : 1);
    expect(service.notify).toHaveBeenCalledTimes(1);
    expect(service.notify.mock.calls[0][0].body).toBe(message);
    expect(element.querySelector("#conversation-timeline")?.textContent?.split(message)).toHaveLength(2);
  } finally {
    await act(async () => root.unmount());
    element.remove();
    vi.useRealTimers();
    vi.unstubAllGlobals();
  }
});
