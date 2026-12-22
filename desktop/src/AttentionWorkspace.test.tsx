// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { AgendaItem } from "./agendaDates";
import { drawerStorageKey } from "./atHandState";
import type { OwnerRecoveryItem } from "./ownerRecovery";
import type { WidgetContext } from "./widgetContext";
import type { DashboardResponse } from "./workDashboardData";

type WidgetReply = { daemon_id: string; widget_context: WidgetContext | null };
const service = vi.hoisted(() => ({
  request: vi.fn(), recoveryFails: false, pollFails: false,
  quiet: false, pendingQuestion: false,
  questionExtras: [] as Array<Record<string, unknown>>,
  ownerQuestions: [] as Array<{ message_id: string; question: string; waiting_for_reply: boolean }>,
  killSwitchStatus: "cancel_requested",
  dismissQuestionFails: false,
  recoveryItems: undefined as OwnerRecoveryItem[] | undefined,
  legacy: undefined as { owner_scoped: number; ambiguous: number; unassigned: number } | undefined,
  reminders: [] as Array<{ id: string; message: string; due_at: string; state: "pending" | "offered" }>,
  agendaItems: [] as AgendaItem[],
  dashboard: undefined as DashboardResponse | undefined,
  reminderLookup: null as { id: string; message: string; due_at: string; state: "offered" | "pending" } | null,
  daemonId: "fixture", bootstrapFailures: 0, widgetRead: null as (() => Promise<WidgetReply>) | null, embeddedWidgets: undefined as WidgetContext | undefined,
}));
vi.mock("./api", () => ({
  ensureDaemon: async () => {}, playAlertSound: async () => {}, showInFinder: async () => {}, stopDaemon: async () => {},
  daemonRequest: async (method: string, params: Record<string, unknown> = {}) => {
    service.request(method, params);
    if (method === "current_user" && service.bootstrapFailures > 0) {
      --service.bootstrapFailures;
      throw new Error("The daemon is still starting.");
    }
    if (method === "current_user") return { onboarded: true, workspace_configured: true, user: { user_id: "fixture", display_name: "Fixture", role: "admin", is_active: true } };
    if (method === "desktop_poll" && service.pollFails) throw new Error("disconnected");
    if (method === "desktop_poll") return { next_sequence: 0, next_ui_sequence: 0, daemon_id: service.daemonId,
      questions: [...(service.pendingQuestion ? [{ question_id: "a-fixture-question", task_id: "a".repeat(32), project_id: "",
        respondent_user_id: "fixture", message: "Which delivery window works for you?", kind: "open_text", choices: [] }] : []), ...service.questionExtras],
      events: [], deliveries: [], ui_events: [], legacy_notification_review: service.legacy ?? (service.quiet ? null : { owner_scoped: 1, ambiguous: 1, unassigned: 1 }),
      status: { queue: { ready: 0, processing: 0 }, activity: { state: "idle" }, active_work: {} }, ...(service.widgetRead ? { widget_context_deferred: true } : { widget_context: service.embeddedWidgets }) };
    if (method === "desktop_widget_context" && service.widgetRead) return service.widgetRead();
    if (method === "experimental_owner_status") return { processing_ready: true, owner_only: true, paused_legacy_requests: service.quiet ? null : 4 };
    if (method === "experimental_owner_recovery_list") {
      if (service.recoveryFails) throw new Error("unavailable");
      return { items: service.recoveryItems ?? (service.quiet ? [] : [{ message_id: "a".repeat(32), prompt: "Check the fixture device", status: "action_unconfirmed", can_abandon: false }]) };
    }
    if (method === "desktop_conversation_history") return { messages: [] };
    if (method === "experimental_owner_questions") return { questions: service.ownerQuestions };
    if (method === "trigger_killswitch") return { status: service.killSwitchStatus };
    if (method === "experimental_owner_ingress") return { message_id: "f".repeat(32) };
    if (method === "experimental_owner_dismiss_question") {
      if (service.dismissQuestionFails) throw new Error("fixture dismissal unavailable");
      service.ownerQuestions = service.ownerQuestions.filter(question => question.message_id !== params.message_id);
      return { message_id: params.message_id, status: "dismissed" };
    }
    if (method === "owner_reminder_list") {
      const rows = service.reminders;
      if (rows.length <= 100) return { reminders: rows };
      if (params.cursor) return { reminders: rows.slice(100) };
      return { reminders: rows.slice(0, 100), next_cursor: { id: rows[99].id, due_at: rows[99].due_at } };
    }
    if (method === "owner_reminder_take") return { reminder: null };
    if (method === "owner_reminder_lookup") return { reminder: service.reminderLookup };
    if (method === "owner_reminder_resolve") {
      service.reminders = service.reminders.filter(item => item.id !== params.id);
      return { status: "owner_resolved" };
    }
    if (method === "owner_scheduled_results_list") return { results: [] };
    if (method === "timezone_settings") return { timezone: "UTC" };
    if (method === "manageable_projects") return { projects: [] };
    if (method === "work_dashboard") return service.dashboard ?? { members: [], projects: [], work_items: [], project_summaries: {}, schedules: [], events: [], truncated: false, unavailable: [] };
    if (method === "answer_question") {
      const question = service.questionExtras.find(item => item.question_id === params.question_id);
      service.questionExtras = service.questionExtras.filter(item => item !== question);
      return { handled: true, question_id: params.question_id, task_id: question?.task_id, answer: params.payload };
    }
    if (method === "agenda") return { items: service.agendaItems, timezone: "UTC", truncated: false, unavailable_sources: [] };
    if (method.startsWith("experimental_owner_")) return { items: [] };
    return {};
  },
}));
import App from "./App";
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const flush = () => new Promise(resolve => setTimeout(resolve, 30));
const fixtureWidgetId = `skill-widget:${"a".repeat(32)}`;
const widgetSnapshot = (daemonId: string, title: string, member = "fixture"): WidgetReply => ({daemon_id: daemonId,
  widget_context: {version: 1, member, widgets: [{id: fixtureWidgetId, skillId: "skill:fixture", contextId: "",
    member, scope: "member", kind: "skill", title, binding: "memory", status: "ready", text: "Fixture context",
    relevant: true, suggestion: "show", expiresAt: Date.now() + 120000}]},
});
function pinFixtureWidget() {
  window.localStorage.setItem(drawerStorageKey("fixture"), JSON.stringify({
    open: true, widgets: [{id: fixtureWidgetId, kind: "skill", mode: "pinned"}], dismissed: [],
  }));
}

async function mountApp() {
  const el = document.createElement("div"); document.body.appendChild(el); const root = createRoot(el);
  await act(async () => { root.render(<App />); await flush(); });
  await act(async () => { await flush(); });
  return { el, root };
}

describe("work dashboard attention integration", () => {
  beforeEach(() => {
    const data = new Map<string, string>();
    Object.defineProperty(window, "localStorage", { configurable: true, value: { getItem: (key: string) => data.get(key) ?? null, setItem: (key: string, value: string) => data.set(key, String(value)), removeItem: (key: string) => data.delete(key) } });
    window.matchMedia = vi.fn().mockReturnValue({ matches: false, addEventListener: vi.fn(), removeEventListener: vi.fn() });
    HTMLElement.prototype.scrollTo = vi.fn(); service.request.mockReset(); service.recoveryFails = false; service.pollFails = false;
    service.daemonId = "fixture"; service.bootstrapFailures = 0; service.widgetRead = null; service.embeddedWidgets = undefined;
    service.quiet = false; service.pendingQuestion = false;
    service.questionExtras = []; service.ownerQuestions = []; service.dismissQuestionFails = false; service.killSwitchStatus = "cancel_requested";
    service.recoveryItems = undefined; service.legacy = undefined; service.reminders = []; service.reminderLookup = null; service.agendaItems = [];
    service.dashboard = undefined;
  });
  it("engages the kill switch from a selected owner reply and keeps other slash text as a reply", async () => {
    service.quiet = true;
    const messageId = "a".repeat(32);
    const question = "Which path should I use?";
    service.ownerQuestions = [{ message_id: messageId, question, waiting_for_reply: true }];
    const { el, root } = await mountApp();
    try {
      await act(async () => { el.querySelector<HTMLButtonElement>('button[title="Alphonse’s work"]')!.click(); await flush(); });
      const reply = [...el.querySelectorAll("button")].find(button => button.textContent?.trim() === "Reply in Conversation")!;
      await act(async () => { reply.click(); await flush(); });
      const editor = el.querySelector<HTMLTextAreaElement>('textarea[aria-label="Message Alphonse"]')!;
      const submit = async (text: string) => {
        await act(async () => {
          Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(editor, text);
          editor.dispatchEvent(new Event("input", { bubbles: true }));
        });
        const button = editor.closest("form")!.querySelector<HTMLButtonElement>('button[type="submit"]')!;
        if (text === "/killswitch") expect(button.textContent).toBe("Cancel conversation task");
        await act(async () => { button.click(); await flush(); });
      };
      const outcomes = [
        ["cancel_requested", "Kill switch engaged. The conversation task is being cancelled."],
        ["cancel_unconfirmed", "Cancellation was requested, but recovery protection could not be confirmed."],
        ["effect_already_committed", "The task already took its action. Cancellation was too late."],
        ["denied", "Only an administrator can use the kill switch."],
        ["unrecognized_fixture_status", "The kill switch result could not be confirmed."],
        ["no_active_task", "Kill switch checked: no conversation task is running."],
      ];
      for (const [status, message] of outcomes) {
        service.killSwitchStatus = status;
        await submit("/killswitch");
        expect(el.textContent).toContain(message);
        expect(el.textContent).toContain(`Replying to: ${question}`);
      }
      expect(service.request.mock.calls.filter(([method]) => method === "trigger_killswitch")).toEqual(
        outcomes.map(() => ["trigger_killswitch", { actor_user_id: "fixture" }]),
      );
      expect(service.request).not.toHaveBeenCalledWith("experimental_owner_ingress", expect.anything());
      await submit("/settings");
      expect(service.request).toHaveBeenCalledWith("experimental_owner_ingress", {
        prompt: "/settings", reply_to_message_id: messageId, require_pending_question: true, pending_question_text: question,
      });
    } finally {
      await act(async () => root.unmount());
      el.remove();
    }
  });
  it("shows the full owner question once and clears only a confirmed dismissal from the attention count", async () => {
    service.quiet = true;
    const messageId = "a".repeat(32);
    const question = `${"¿Podrías indicar el horario exacto de cada recordatorio y cómo quieres recibirlo? ".repeat(4)}Usaré la hora local de Ciudad de México.`;
    service.ownerQuestions = [
      { message_id: messageId, question, waiting_for_reply: true },
      { message_id: "b".repeat(32), question: "¿Cuál de las opciones prefieres?", waiting_for_reply: true },
    ];
    const { el, root } = await mountApp();
    const button = (inside: ParentNode, label: string) => [...inside.querySelectorAll("button")].find(element => element.textContent?.trim() === label)!;
    const click = async (element: HTMLElement) => { await act(async () => { element.click(); await flush(); }); };
    const nav = el.querySelector<HTMLButtonElement>('button[title="Alphonse’s work"]')!;
    const badge = () => nav.querySelector(".work-navigation-count")?.textContent;
    const dialog = () => el.querySelector("dialog[open]")!;
    const openQuestion = () => click([...dialog().querySelectorAll("button")].find(row => row.textContent?.includes("¿Podrías indicar"))!);
    const dispatches = () => service.request.mock.calls.filter(([name]) => name === "experimental_owner_dismiss_question");
    try {
      await click(nav);
      expect(badge()).toBe("2");
      await click(button(el, "Review requests"));
      await openQuestion();
      expect(dialog().textContent?.split(question)).toHaveLength(2);
      expect(dialog().querySelector("h2")?.textContent).not.toContain("¿Podrías indicar");
      await click(button(dialog(), "Dismiss question…"));
      expect(badge()).toBe("2");
      expect(dispatches()).toHaveLength(0);
      expect(document.activeElement).toBe(button(dialog(), "Keep pending"));
      await click(button(dialog(), "Keep pending"));
      expect(dispatches()).toHaveLength(0);

      service.dismissQuestionFails = true;
      await click(button(dialog(), "Dismiss question…"));
      await click(button(dialog(), "Dismiss question"));
      expect(dialog().querySelector('[role="alert"]')?.textContent).toContain("could not confirm dismissal");
      expect(badge()).toBe("2");
      service.dismissQuestionFails = false;
      if (!button(dialog(), "Dismiss question")) await click(button(dialog(), "Dismiss question…"));
      await click(button(dialog(), "Dismiss question"));
      expect(dispatches()).toEqual(Array.from({ length: 2 }, () => ["experimental_owner_dismiss_question", { message_id: messageId }]));
      expect(badge()).toBe("1");
      expect(dialog().textContent).toContain("¿Cuál de las opciones prefieres?");
      expect(dialog().textContent).not.toContain("¿Podrías indicar");
      await click(dialog().querySelector<HTMLButtonElement>('button[aria-label="Close"]')!);
      await click(el.querySelector<HTMLButtonElement>(".wd-notice")!);
      expect(dialog().textContent).toContain("¿Cuál de las opciones prefieres?");
      expect(button(dialog(), "Dismiss question…")).toBeDefined();
      await click(dialog().querySelector<HTMLButtonElement>('button[aria-label="Close"]')!);
      await click(button(el, "Review or dismiss"));
      expect(dispatches()).toHaveLength(2);
      await click(button(dialog(), "Dismiss question…"));
      await click(button(dialog(), "Dismiss question"));
      expect(badge()).toBeUndefined();
      expect(button(el, "Review or dismiss")).toBeUndefined();
    } finally {
      await act(async () => root.unmount());
      el.remove();
    }
  });
  it("keeps private reminders beyond the first page on today’s Work agenda", async () => {
    service.quiet = true;
    const due_at = new Date().toISOString();
    service.reminders = Array.from({ length: 101 }, (_, index) => ({
      id: String(index).padStart(32, "0"), message: "Water seedling " + (index + 1), due_at, state: "pending",
    }));
    const { el, root } = await mountApp();
    try {
      await act(async () => { el.querySelector<HTMLButtonElement>('button[title="Alphonse’s work"]')!.click(); await flush(); });
      expect(el.querySelector(".wd-summary-cell strong")?.textContent).toBe("101");
      expect(service.request).toHaveBeenCalledWith("owner_reminder_list", { cursor: { id: service.reminders[99].id, due_at } });
    } finally {
      await act(async () => root.unmount());
      el.remove();
    }
  });
  it("refreshes the existing reminder occurrence and its open detail when a send is recorded", async () => {
    service.quiet = true;
    const day = new Date().toISOString().slice(0, 10);
    service.agendaItems = [{ id: `reminder:${day}`, scheduled_task_id: "reminder", project_id: "",
      name: "Meet the technician", at: `${day}T00:00:00Z`, day, schedule_status: "active", timezone: "UTC",
      execution_status: null, run_id: null, kind: "occurrence" }];
    const { el, root } = await mountApp();
    try {
      const click = async (button: HTMLButtonElement) => { await act(async () => { button.click(); await flush(); }); };
      await click(el.querySelector<HTMLButtonElement>('button[title="Alphonse’s work"]')!);
      const row = () => el.querySelector<HTMLButtonElement>('[data-agenda-placement="timeline"]')!;
      expect(row().textContent).toContain("No run recorded");
      await click(row());
      const detail = () => el.querySelector("dialog[open]")!.textContent;
      expect(detail()).toContain("No execution is recorded for this occurrence.");

      service.agendaItems = [{ ...service.agendaItems[0], execution_status: "delivered", schedule_status: "completed" }];
      await act(async () => { window.dispatchEvent(new Event("focus")); await flush(); });
      expect(detail()).toContain("Sent");
      expect(detail()).not.toContain("No execution is recorded");
      expect(el.querySelectorAll('[data-agenda-placement="timeline"]')).toHaveLength(1);
      expect(row().textContent).toContain("Sent");
      expect(row().querySelector("[data-tone='done']")).toBeTruthy();
      await click(el.querySelector<HTMLButtonElement>('dialog[open] button[aria-label="Close"]')!);
      const week = [...el.querySelectorAll<HTMLButtonElement>(".work-agenda-switch button")].find(button => button.textContent === "Week")!;
      await click(week);
      expect(el.querySelector('[data-agenda-placement="week"]')?.getAttribute("aria-label")).toContain("Sent");
    } finally {
      await act(async () => { root.unmount(); });
      el.remove();
    }
  });
  it("shows both attention indicators only while there is a confirmed request", async () => {
    service.quiet = true;
    service.recoveryFails = true;
    const { el, root } = await mountApp();
    try {
      const nav = el.querySelector<HTMLButtonElement>('button[title="Alphonse’s work"]')!;
      await act(async () => { nav.click(); await flush(); });
      const workspace = el.querySelector('[aria-label="Alphonse’s work workspace"]')!;
      const ribbon = () => workspace.querySelector('[aria-label="Needs your attention"]');
      const headerButton = () => workspace.querySelector(".wd-topbar .wd-notice");
      const badge = () => nav.querySelector(".work-navigation-count");
      expect(ribbon()).toBeNull();
      expect(headerButton()).toBeNull();
      expect(badge()).toBeNull();
      expect(nav.getAttribute("aria-label")).toBe("Alphonse’s work");

      service.pendingQuestion = true;
      await act(async () => { await new Promise(resolve => setTimeout(resolve, 950)); });
      expect(ribbon()?.textContent).toContain("1 item needs your input");
      expect(headerButton()?.getAttribute("aria-label")).toBe("1 needs you");
      expect(badge()?.textContent).toBe("1");
      expect(badge()?.getAttribute("aria-hidden")).toBe("true");
      expect(nav.getAttribute("aria-label")).toBe("Alphonse’s work, 1 item needs your input");

      service.pendingQuestion = false;
      await act(async () => { await new Promise(resolve => setTimeout(resolve, 950)); });
      expect(ribbon()).toBeNull();
      expect(headerButton()).toBeNull();
      expect(badge()).toBeNull();
      expect(workspace.querySelector('[aria-label="Whose work to show"], .wd-scope select')).not.toBeNull();
    } finally {
      await act(async () => root.unmount()); el.remove();
    }
  });
  it("opens the exact project blocker in Conversation and clears live attention after a verified answer", async () => {
    const createdAt = new Date().toISOString();
    const expiresAt = new Date(Date.now() + 60_000).toISOString();
    const task = { owner_user_id: "fixture", project_id: "guest-visit", project_name: "Guest visit", everyday: false,
      blocked: false, next_action: "", completed_criteria: 0, criteria: [], created_at: createdAt, updated_at: createdAt, conversation_day: null };
    service.dashboard = {
      members: [], projects: [{ project_id: task.project_id, name: task.project_name, owner_user_id: "fixture",
        description: "", visibility: "private", status: "active" }],
      work_items: [
        { ...task, task_id: "instructions", goal: "Send arrival instructions", status: "waiting_user" },
        { ...task, task_id: "old-window", goal: "Earlier arrival slot", status: "cancelled", expired_question_at: createdAt },
      ],
      project_summaries: {}, schedules: [], events: [], truncated: false, unavailable: [],
    };
    service.questionExtras = [{
      question_id: "parking-question", task_id: "instructions", project_id: task.project_id, respondent_user_id: "fixture",
      created_at: createdAt, expires_at: expiresAt, message: "Where should the guests park?",
      context: { text: "I need the parking choice to send the arrival instructions." }, kind: "single_choice",
      choices: [{ id: "garage", label: "Garage" }, { id: "street", label: "Street parking" }],
    }];
    const { el, root } = await mountApp();
    const click = async (button: HTMLElement) => { await act(async () => { button.click(); await flush(); }); };
    const nav = el.querySelector<HTMLButtonElement>(".work-navigation-link")!;
    try {
      await click(nav);
      const projects = el.querySelector("#wd-projects")!.closest("section")!;
      expect(projects.textContent).toContain("Needs your reply · Send arrival instructions");
      expect(projects.textContent).toContain("Question expired · Earlier arrival slot");
      expect(nav.querySelector(".work-navigation-count")?.textContent).toBe("1");
      await click(projects.querySelector<HTMLButtonElement>(".wd-item-button")!);
      expect(el.querySelector('dialog[open]')).toBeNull();
      const question = el.querySelector<HTMLElement>('[data-question-id="parking-question"]')!;
      expect(question.closest('[aria-label="Conversation workspace"]')?.hasAttribute("hidden")).toBe(false);
      expect(document.activeElement).toBe(question);
      expect(question.textContent).toContain("I need the parking choice to send the arrival instructions.");
      await click(question.querySelector<HTMLInputElement>('input[value="garage"]')!);
      await click(question.querySelector<HTMLButtonElement>('button[type="submit"]')!);
      expect(service.request).toHaveBeenCalledWith("answer_question", {
        user: "fixture", question_id: "parking-question", payload: { choice_id: "garage" },
      });
      expect(nav.querySelector(".work-navigation-count")).toBeNull();
      await click(nav);
      expect(projects.textContent).not.toContain("Needs your reply");
      expect(projects.textContent).toContain("Question expired · Earlier arrival slot");
    } finally {
      await act(async () => root.unmount());
      el.remove();
    }
  });
  it("shares one confirmed count across the sidebar and dashboard while deduplicating requests", async () => {
    service.pendingQuestion = true;
    service.questionExtras = [
      { question_id: "a-fixture-question", task_id: "a".repeat(32), respondent_user_id: "fixture", message: "Which delivery window works for you?", choices: [] },
      { question_id: "expired", respondent_user_id: "fixture", message: "Expired question", expires_at: "2020-01-01T00:00:00Z", choices: [] },
      { question_id: "other-member", respondent_user_id: "other", message: "Someone else’s question", choices: [] },
    ];
    service.ownerQuestions = [
      { message_id: "b".repeat(32), question: "Which room?", waiting_for_reply: true },
      { message_id: "c".repeat(32), question: "Already answered", waiting_for_reply: false },
    ];
    const recovery = (id: string, status: string, can_abandon = false) => ({ message_id: id.repeat(32), prompt: "Fixture", status, can_abandon });
    service.recoveryItems = [
      recovery("a", "ready"), recovery("b", "ready"),
      recovery("d", "action_unconfirmed"), recovery("d", "action_unconfirmed"),
      recovery("e", "unavailable", true), recovery("f", "pending", true),
      recovery("0", "unavailable"), recovery("1", "continuation_declined"),
    ];
    service.legacy = { owner_scoped: 12, ambiguous: 20, unassigned: 30 };
    service.reminders = [
      { id: "pending", message: "Scheduled reminder", due_at: "2099-01-01T00:00:00Z", state: "pending" },
      { id: "offered", message: "Unconfirmed reminder", due_at: "2020-01-01T00:00:00Z", state: "offered" },
    ];
    const { el, root } = await mountApp();
    try {
      const nav = el.querySelector<HTMLButtonElement>(".work-navigation-link")!;
      expect(nav.querySelector(".work-navigation-count")?.textContent).toBe("2");
      expect(nav.getAttribute("aria-label")).toBe("Alphonse’s work, 2 items need your input");
      await act(async () => { nav.click(); await flush(); });
      const headerCount = () => el.querySelector(".wd-notice")?.getAttribute("aria-label");
      expect(nav.getAttribute("aria-current")).toBe("page");
      expect(headerCount()).toBe("2 need you");
      service.pollFails = true;
      await act(async () => { await new Promise(resolve => setTimeout(resolve, 950)); });
      expect(nav.querySelector(".work-navigation-count")).toBeNull();
      expect(headerCount()).toBeUndefined();
    } finally {
      await act(async () => root.unmount()); el.remove();
    }
  });
  it("keeps historical notices and paused requests out of Work attention and Open tasks", async () => {
    service.recoveryItems = [
      { message_id: "b".repeat(32), prompt: "Previously attempted fixture", status: "action_unconfirmed",
        can_abandon: false, can_dismiss: true },
      { message_id: "c".repeat(32), prompt: "Paused fixture", status: "pending", can_abandon: true },
    ];
    service.legacy = { owner_scoped: 1, ambiguous: 3, unassigned: 2 };
    const { el, root } = await mountApp();
    try {
      const nav = el.querySelector<HTMLButtonElement>(".work-navigation-link")!;
      await act(async () => { nav.click(); await flush(); });
      const workspace = el.querySelector('[aria-label="Alphonse’s work workspace"]:not([hidden])')!;
      expect(nav.querySelector(".work-navigation-count")).toBeNull();
      expect(workspace.querySelector(".wd-attention")).toBeNull();

      const openTasks = [...workspace.querySelectorAll<HTMLButtonElement>(".wd-summary-link")]
        .find(button => button.textContent?.includes("Open tasks"))!;
      await act(async () => { openTasks.click(); await flush(); });
      const dialog = workspace.querySelector("dialog[open]")!;
      expect(dialog.querySelector("h2")?.textContent).toBe("Open tasks");
      expect(dialog.textContent).toContain("No open tasks in this view.");
      expect(dialog.textContent).not.toMatch(/review earlier work|previously attempted fixture|paused fixture|notifications to review/i);
      expect(workspace.querySelector('[aria-label="Earlier work and recovery"]')).toBeNull();
      expect(service.request.mock.calls.some(([method]) => [
        "legacy_state_inventory", "legacy_state_items", "legacy_notification_list",
        "experimental_owner_recovery_triage", "experimental_owner_abandon",
      ].includes(method))).toBe(false);
    } finally {
      await act(async () => root.unmount()); el.remove();
    }
  });
  it("counts delegated tasks separately from schedules and links to the counted projects", async () => {
    const createdAt = new Date().toISOString();
    const project = { project_id: "guest-visit", name: "Guest visit", owner_user_id: "fixture",
      description: "", visibility: "private" as const, status: "active" as const };
    const task = { owner_user_id: "fixture", project_id: project.project_id, project_name: project.name, everyday: false,
      blocked: false, next_action: "", completed_criteria: 0, criteria: [], created_at: createdAt,
      updated_at: createdAt, conversation_day: null };
    service.dashboard = {
      members: [],
      projects: [project, { ...project, project_id: "completed", name: "Finished trip", status: "completed" },
        { ...project, project_id: "home", name: "Home", is_system_home: true }],
      work_items: [
        { ...task, task_id: "arrival", goal: "Send arrival instructions", status: "waiting_user" },
        { ...task, task_id: "done", goal: "Confirm the address", status: "done" },
        { ...task, task_id: "old", project_id: "completed", goal: "Book another flight", status: "running" },
      ],
      schedules: [{ scheduled_task_id: "repeating", owner_user_id: "fixture", project_id: "", name: "Weekly reminder",
        schedule: { kind: "rrule" }, status: "active" }],
      events: [{ automation_id: "watch", owner_user_id: "fixture", project_id: "", name: "Leak watcher",
        status: "active", event_type: "sensor.water" }],
      project_summaries: {}, truncated: true, open_work_truncated: false, unavailable: [],
    };
    service.reminders = [{ id: "desktop", message: "Unconfirmed reminder", due_at: createdAt, state: "offered" }];
    const { el, root } = await mountApp();
    const click = async (button: HTMLElement) => { await act(async () => { button.click(); await flush(); }); };
    try {
      await click(el.querySelector<HTMLButtonElement>(".work-navigation-link")!);
      const summary = el.querySelector('[aria-label="Work overview"]')!;
      const tile = (label: string) => [...summary.querySelectorAll("button")].find(button => button.textContent?.includes(label))!;
      expect(tile("Active projects").querySelector("strong")?.textContent).toBe("1");
      expect(tile("Open tasks").querySelector("strong")?.textContent).toBe("1");
      await click(tile("Active projects"));
      const heading = el.querySelector("#wd-projects")!;
      expect(document.activeElement).toBe(heading);
      expect(heading.closest("section")?.textContent).toMatch(/Guest visit/);
      expect(heading.closest("section")?.textContent).not.toMatch(/Finished trip|Home/);

      await click(tile("Open tasks"));
      const dialog = el.querySelector("dialog[open]")!;
      expect([...dialog.querySelectorAll(".wd-item-main strong")].map(item => item.textContent)).toEqual(["Send arrival instructions"]);
      expect(dialog.textContent).not.toMatch(/Weekly reminder|Leak watcher|Unconfirmed reminder|outside the returned results/);
      const routines = el.querySelector("#wd-routines")?.closest("section");
      expect(routines?.textContent).toContain("Weekly reminder");
      expect(routines?.textContent).toContain("Leak watcher");
    } finally {
      await act(async () => root.unmount());
      el.remove();
    }
  });

  it.each(["shared", "independent"])("checks saved reminder identity without marking the reminder as a question (%s)", async (recordId) => {
    service.quiet = true;
    const details = { message: "Review the fixture", due_at: "2020-01-01T00:00:00Z" };
    const requestId = "a".repeat(32);
    window.localStorage.setItem("alphonse.desktop.ownerReminder.pending.fixture", JSON.stringify({ ...details, request_id: requestId }));
    service.reminders = [{ ...details, id: "shared", state: "offered" }];
    service.reminderLookup = { ...details, id: recordId, state: recordId === "shared" ? "offered" : "pending" };
    const { el, root } = await mountApp();
    try {
      expect(el.querySelector(".work-navigation-count")).toBeNull();
      expect(service.request).toHaveBeenCalledWith("owner_reminder_lookup", { request_id: requestId });
      expect(service.request.mock.calls.some(([method]) => ["owner_reminder_resolve", "owner_reminder_create", "owner_reminder_ack"].includes(method))).toBe(false);
    } finally {
      await act(async () => root.unmount()); el.remove();
    }
  });

  it("checks the workspace while one widget read is pending and rejects snapshots from earlier daemons", async () => {
    pinFixtureWidget();
    let finish!: (reply: WidgetReply) => void;
    service.widgetRead = () => new Promise(resolve => { finish = resolve; });
    const calls = (name: string) => service.request.mock.calls.filter(([method]) => method === name);
    const { el, root } = await mountApp();
    try {
      expect(calls("desktop_poll")[0][1].client_capabilities.deferredWidgetContext).toBe(true);
      expect(calls("desktop_widget_context")).toEqual([["desktop_widget_context", {user: "fixture", widget_ids: [fixtureWidgetId]}]]);
      const startingPolls = calls("desktop_poll").length;
      service.daemonId = "restarted-fixture";
      await act(async () => { await new Promise(resolve => setTimeout(resolve, 900)); });
      expect(calls("desktop_poll").length).toBeGreaterThan(startingPolls);
      expect(calls("desktop_widget_context")).toHaveLength(1);
      expect(el.querySelector(".agent-status")?.textContent).toContain("Connected locally");
      service.widgetRead = async () => widgetSnapshot("restarted-fixture", "Wrong-member widget", "another-member");
      await act(async () => { finish(widgetSnapshot("fixture", "Old daemon widget")); await flush(); });
      await act(async () => { await new Promise(resolve => setTimeout(resolve, 900)); });
      expect(el.textContent).not.toContain("Old daemon widget");
      expect(el.textContent).not.toContain("Wrong-member widget");
      service.widgetRead = async () => widgetSnapshot("restarted-fixture", "Current widget");
      await act(async () => { await new Promise(resolve => setTimeout(resolve, 900)); });
      expect(el.querySelector('[aria-label="Current widget"]')).not.toBeNull();
    } finally {
      await act(async () => root.unmount()); el.remove();
    }
  });

  it("accepts the older daemon's embedded widgets without requesting the new method", async () => {
    pinFixtureWidget();
    service.embeddedWidgets = widgetSnapshot("fixture", "Embedded widget").widget_context ?? undefined;
    const { el, root } = await mountApp();
    try {
      expect(el.querySelector('[aria-label="Embedded widget"]')).not.toBeNull();
      expect(service.request.mock.calls.some(([method]) => method === "desktop_widget_context")).toBe(false);
    } finally {
      await act(async () => root.unmount()); el.remove();
    }
  });

  it("recovers when the local owner is unavailable at startup", async () => {
    service.bootstrapFailures = 1;
    const el = document.createElement("div"); document.body.appendChild(el); const root = createRoot(el);
    try {
      await act(async () => { root.render(<App />); await flush(); });
      expect(service.request.mock.calls.filter(([method]) => method === "current_user")).toHaveLength(1);
      expect(service.request.mock.calls.some(([method]) => method === "desktop_poll")).toBe(false);
      await act(async () => { await new Promise(resolve => setTimeout(resolve, 1125)); });
      expect(service.request.mock.calls.filter(([method]) => method === "current_user")).toHaveLength(2);
      expect(el.querySelector(".agent-status")?.textContent).toContain("Connected locally");
    } finally {
      await act(async () => root.unmount()); el.remove();
    }
  });

});
