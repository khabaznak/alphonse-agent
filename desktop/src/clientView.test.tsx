// @vitest-environment jsdom
import { act, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, onTestFinished, vi } from "vitest";
import { clearMocks, mockIPC } from "@tauri-apps/api/mocks";
import type { Channel } from "@tauri-apps/api/core";
import { HouseholdWorkspace } from "./HouseholdWorkspace";
import { WorkDashboard } from "./WorkDashboard";
import { ReminderWidget } from "./ReminderWidget";
import { CALENDAR_CONFIGURATION_CHANGED } from "./agendaDates";
import * as api from "./api";
import { useConversationViews } from "./conversationViews";
import { useDesktopSession } from "./desktopSession";

const generation = "a".repeat(32);
const day = "2026-12-26";
const ready = { kind: "ready", generation, revision: 1 };
const project = { project_id: "p", owner_user_id: "nora", name: "Arrange dinner", status: "active" };
const home = { member: { user_id: "nora", display_name: "Nora" }, day, timezone: "UTC", generated_at: day,
  projects: [project], plans: [], tasks: [], questions: [], routines: [], unavailable: [], bounded: [] };
const work = { members: [home.member], projects: [project], schedules: [], events: [], work_items: [], unavailable: [], project_summaries: {} };
const event = (name: string) => act(async () => { window.dispatchEvent(new Event(name)); });
const homeProps = { user: "nora", active: true, connected: true, isAdmin: false,
  onProject: vi.fn(), onAgenda: vi.fn(), onMembers: vi.fn(), onQuestions: vi.fn(), onConversation: vi.fn() };
const dashboard = <WorkDashboard actor="nora" active connected memberName="Nora" timezone="UTC" ownerRemindersEnabled
  questions={[]} questionsReady onRefreshQuestions={vi.fn()} onQuestion={vi.fn()} onDismissQuestion={vi.fn()}
  onAsk={vi.fn()} onConversation={vi.fn()} renderScheduleManager={vi.fn()} renderProjectManager={vi.fn()} />;

function mount() {
  vi.spyOn(document, "hasFocus").mockReturnValue(true);
  vi.useFakeTimers({ now: Date.parse(day + "T12:00:00Z") });
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("isTauri", true);
  const streams: { user: string; view: string; scope: Record<string, unknown>; watchId: string; onEvent: Channel<unknown> }[] = [];
  const stopped: string[] = [];
  mockIPC((command, payload) => {
    const stream = payload as unknown as typeof streams[number];
    if (command === "watch_view" || command === "watch_reminders") streams.push({ ...stream, view: stream.view ?? "reminders" });
    else if (command === "unwatch_view" || command === "unwatch_reminders") stopped.push(stream.watchId);
    else throw new Error(command);
  });
  const request = vi.spyOn(api, "daemonRequest");
  const element = document.body.appendChild(document.createElement("div"));
  const root = createRoot(element);
  const render = (node: ReactNode) => act(async () => root.render(node));
  onTestFinished(async () => {
    await act(async () => root.unmount());
    element.remove();
    clearMocks();
    vi.restoreAllMocks();
    vi.useRealTimers();
    vi.unstubAllGlobals();
    expect(stopped.sort()).toEqual(streams.map(stream => stream.watchId).sort());
  });
  const stream = (view: string) => streams.filter(s => s.view === view).at(-1)!;
  const emit = (view: string, notice: unknown) => act(async () => { stream(view).onEvent.onmessage(notice); });
  const envelope = (view: string, data: unknown, revision = 1) => ({ user: "nora", view, scope: stream(view).scope, generation, revision, data });
  function hold() {
    let finish!: (result: unknown) => void;
    request.mockReturnValueOnce(new Promise(resolve => { finish = resolve; }));
    return (result: unknown) => act(async () => finish(result));
  }
  return { request, streams, stopped, render, element, stream, emit, envelope, hold };
}

it("shares one watch and read until last release, preserves focus and reauthorizes before navigation", async () => {
  const { request, streams, stopped, render, element, emit, envelope, hold } = mount();
  const one = <HouseholdWorkspace {...homeProps} />;
  await render(<>{one}{one}</>);
  expect(streams).toHaveLength(1);
  expect(request).not.toHaveBeenCalled();
  request.mockResolvedValueOnce(envelope("household", home));
  await emit("household", ready);
  expect(element.querySelectorAll(".household-efforts")).toHaveLength(2);
  expect(element.textContent).toContain("Current member: Nora");
  await render(<>{one}</>);
  expect(stopped).toHaveLength(0);
  const button = element.querySelector<HTMLButtonElement>(".household-efforts button")!;
  button.focus();
  const finish = hold();
  await emit("household", { ...ready, kind: "heartbeat", revision: 2 });
  await emit("household", { ...ready, kind: "changed", revision: 3 });
  expect(document.activeElement).toBe(button);
  await act(async () => button.click());
  expect(request).toHaveBeenCalledTimes(2);
  request.mockResolvedValueOnce(envelope("household", home, 3));
  await finish(envelope("household", { ...home, projects: [] }, 2));
  expect(request).toHaveBeenCalledTimes(3);
  expect(document.activeElement).toBe(button);
  request.mockResolvedValueOnce(envelope("household", { ...home, projects: [] }, 4));
  await act(async () => button.click());
  expect(request).toHaveBeenCalledTimes(4);
  expect(homeProps.onProject).not.toHaveBeenCalled();
  expect(element.textContent).not.toContain(project.name);
  await render(null);
  expect(stopped).toEqual([streams[0].watchId]);
});

it("fences personal, hidden and denied scopes, even when an old command completes late", async () => {
  const { request, render, element, emit, envelope, hold, streams } = mount();
  await render(<HouseholdWorkspace {...homeProps} />);
  const select = (index: number) => act(async () => element.querySelectorAll("button")[index].click());
  await select(1);
  expect(streams[1].scope).toEqual({ include_personal: true });
  const personal = envelope("household", { ...home, questions: [{ question_id: "q", message: "Private question" }] });
  const finish = hold();
  await emit("household", ready);
  await select(0);
  await finish(personal);
  expect(element.textContent).not.toContain("Private question");
  request.mockResolvedValueOnce(personal);
  await emit("household", ready);
  expect(element.querySelector('[role="alert"]')).toBeTruthy();
  await select(1);
  request.mockResolvedValueOnce(personal);
  await emit("household", ready);
  expect(element.textContent).toContain("Private question");
  await event("blur");
  expect(element.textContent).not.toContain("Private question");
  await event("focus");
  await emit("household", { kind: "denied" });
  await act(async () => vi.advanceTimersByTimeAsync(60000));
  expect(request).toHaveBeenCalledTimes(3);
  expect(element.textContent).not.toContain("Private question");
});

it("recovers a failed manual refresh on an unchanged heartbeat without polling", async () => {
  const { request, render, element, emit, envelope } = mount();
  await render(<HouseholdWorkspace {...homeProps} />);
  request.mockResolvedValue(envelope("household", home));
  await emit("household", ready);
  request.mockRejectedValueOnce(new Error("transport interrupted"));
  await act(async () => element.querySelectorAll("button")[2].click());
  expect(element.textContent).not.toContain(project.name);
  await emit("household", { ...ready, kind: "heartbeat" });
  expect(element.textContent).toContain(project.name);
  await emit("household", { ...ready, kind: "heartbeat" });
  expect(request).toHaveBeenCalledTimes(3);
});

it("keeps calendar reads independent of local changes and clears private dialogs on blur", async () => {
  const { request, render, element, emit, envelope, stream, streams } = mount();
  await render(<>{dashboard}<ReminderWidget owner="nora" timezone="UTC" manage={vi.fn()} onConversation={vi.fn()} /></>);
  request.mockResolvedValueOnce(envelope("work", work));
  await emit("work", ready);
  expect(streams.map(s => s.view).sort()).toEqual(["agenda", "reminders", "work"]);
  request.mockResolvedValueOnce({ owner_id: "nora", generation, revision: 1, items: [] });
  await emit("reminders", ready);
  const local = { ...stream("agenda").scope, timezone: "UTC", owner_scope: ["nora"], items: [], unavailable_sources: [] };
  const overlay = { ...local, calendar_source_status: "connected", calendar_event_status: "complete",
    calendar_events: [{ id: "call", title: "Private call", start: day + "T12:30:00Z", end: day + "T13:00:00Z" }] };
  request.mockResolvedValueOnce(envelope("agenda", local)).mockResolvedValue(overlay);
  await emit("agenda", ready);
  const overlays = () => request.mock.calls.filter(([command]) => command === "desktop_calendar_overlay").length;
  expect(overlays()).toBe(1);
  expect(element.textContent).toContain("Private call");
  request.mockResolvedValueOnce(envelope("agenda", local, 2));
  await emit("agenda", { ...ready, kind: "changed", revision: 2 });
  expect(overlays()).toBe(1);
  for (let i = 0; i < 6; ++i) {
    await act(async () => vi.advanceTimersByTimeAsync(5000));
    for (const view of ["work", "agenda", "reminders"]) {
      await emit(view, { ...ready, kind: "heartbeat", revision: view === "agenda" ? 2 : 1 });
    }
  }
  expect(overlays()).toBe(2);
  expect(request).toHaveBeenCalledTimes(6);
  request.mockResolvedValueOnce({ ...overlay, timezone: "America/Toronto" });
  await event(CALENDAR_CONFIGURATION_CHANGED);
  expect(overlays()).toBe(3);
  expect(element.textContent).not.toContain("Private call");
  await act(async () => element.querySelector("#wd-projects")!.closest("section")!.querySelector("button")!.click());
  expect(document.querySelector('dialog')?.textContent).toContain(project.name);
  await event("blur");
  expect(document.body.textContent).not.toContain(project.name);
  expect(document.querySelector('dialog')).toBeNull();
});

it("keeps live reminder delivery under independent Work rollback and repairs missing Phase 1 series data", async () => {
  const { request, render, emit, streams } = mount();
  await render(<>{dashboard}<ReminderWidget owner="nora" timezone="UTC" manage={vi.fn()} onConversation={vi.fn()} /></>);
  request.mockResolvedValueOnce(work);
  await emit("work", { kind: "unsupported" });
  expect(streams.map(s => s.view).sort()).toEqual(["agenda", "reminders", "work"]);
  const row = { id: "1".repeat(32), channel: "desktop", message: "Dinner", due_at: day + "T20:00:00Z", state: "pending" };
  request.mockResolvedValueOnce({ owner_id: "nora", generation, revision: 1, items: [{ ...row, series_id: null }] });
  await emit("reminders", ready);
  expect(request.mock.calls.map(([command]) => command)).toEqual(["work_dashboard", "owner_reminder_watch_snapshot"]);
  request.mockResolvedValueOnce({ owner_id: "nora", generation, revision: 2, items: [row] })
    .mockResolvedValueOnce({ reminders: [{ ...row, series_id: "repeat" }] });
  await emit("reminders", { ...ready, kind: "changed", revision: 2 });
  expect(request).toHaveBeenLastCalledWith("owner_reminder_list", {});
});

it.each(["household", "work", "agenda"])("retires a delayed %s watch on rollback and never falls back on denial", async view => {
  const { request, render, emit, envelope, stream, stopped, element, hold } = mount();
  await render(view === "household" ? <HouseholdWorkspace {...homeProps} /> : dashboard);
  if (view === "agenda") {
    request.mockResolvedValueOnce(envelope("work", work));
    await emit("work", ready);
  }
  const command = { household: "household_overview", work: "work_dashboard", agenda: "agenda" }[view]!;
  const data = view === "household" ? home : view === "work" ? work : {
    ...stream("agenda").scope, timezone: "UTC", owner_scope: ["nora"], items: [], unavailable_sources: [],
    calendar_source_status: "connected", calendar_event_status: "complete",
    calendar_events: [{ id: "call", title: "Legacy appointment", start: day + "T12:30:00Z", end: day + "T13:00:00Z" }],
  };
  const visible = view === "agenda" ? "Legacy appointment" : project.name;
  const finish = hold();
  await emit(view, ready);
  request.mockResolvedValueOnce(data);
  await emit(view, { kind: "unsupported" });
  expect(stopped).toContain(stream(view).watchId);
  expect(request).toHaveBeenLastCalledWith(command, expect.objectContaining({ actor_user_id: "nora" }));
  expect(element.textContent).toContain(visible);
  await finish(envelope(view, { ...data, projects: [], calendar_events: undefined }));
  expect(element.textContent).toContain(visible);
  await event("blur");
  await event("focus");
  if (view === "agenda") {
    request.mockResolvedValueOnce(envelope("work", work));
    await emit("work", ready);
  }
  await emit(view, { kind: "denied" });
  expect(element.textContent).not.toContain(visible);
  expect(request.mock.calls.filter(([name]) => name === command)).toHaveLength(1);
});

it("keeps a removed member selected until an explicit change, including after an in-flight read", async () => {
  const { request, render, element, emit, envelope, hold } = mount();
  await render(dashboard);
  const member = { user_id: "sam", display_name: "Sam" };
  const garden = { ...project, project_id: "shared", owner_user_id: "sam", name: "Garden repairs" };
  request.mockResolvedValueOnce(envelope("work", { ...work, members: [home.member, member], projects: [project, garden] }));
  await emit("work", ready);
  const finish = hold();
  await emit("work", { ...ready, kind: "changed", revision: 2 });
  const select = element.querySelector<HTMLSelectElement>(".wd-scope select")!;
  const choose = (id: string) => act(async () => {
    select.value = id;
    select.dispatchEvent(new Event("change", { bubbles: true }));
  });
  await choose("sam");
  expect(element.textContent).toContain(garden.name);
  await finish(envelope("work", work, 2));
  expect(select.value).toBe("sam");
  expect(element.textContent).toContain("member’s work is unavailable");
  expect(element.textContent).not.toContain(project.name);
  await choose("");
  expect(element.textContent).toContain(project.name);
});

it("withholds empty-day claims until Calendar responds", async () => {
  const { request, render, element, emit, envelope, stream, hold } = mount();
  await render(dashboard);
  request.mockResolvedValueOnce(envelope("work", work));
  await emit("work", ready);
  request.mockResolvedValueOnce({ owner_id: "nora", generation, revision: 1, items: [] });
  await emit("reminders", ready);
  const local = { ...stream("agenda").scope, timezone: "UTC", owner_scope: ["nora"], items: [], unavailable_sources: [] };
  request.mockResolvedValueOnce(envelope("agenda", local));
  const finish = hold();
  await emit("agenda", ready);
  expect(element.textContent).toContain("Loading agenda");
  expect(element.textContent).not.toContain("Nothing is on the agenda");
  expect(element.querySelector(".wd-summary-cell strong")?.textContent).toBe("—");
  await finish({ ...local, calendar_source_status: "connected", calendar_event_status: "complete",
    calendar_events: [{ id: "call", title: "Calendar lunch", start: day + "T12:30:00Z", end: day + "T13:00:00Z" }] });
  expect(element.textContent).toContain("Calendar lunch");
  expect(element.querySelector(".wd-summary-cell strong")?.textContent).toBe("1");
});

it.each(["ready", "unsupported"])("clears a visible grant during a delayed refresh on %s", async kind => {
  const { request, render, element, emit, envelope, hold } = mount();
  await render(<HouseholdWorkspace {...homeProps} />);
  await act(async () => { element.querySelectorAll("button")[1].click(); });
  const plan = { scheduled_task_id: "s", name: "Check the oven", next_run_at: null };
  const data = { ...home, plans: [plan] };
  const snapshot = { ...(kind === "ready" ? envelope("household", data) : data),
    expires_at: new Date(Date.now() + 2000).toISOString() };
  request.mockResolvedValueOnce(snapshot);
  await emit("household", kind === "ready" ? ready : { kind });
  expect(element.textContent).toContain(plan.name);
  const release = hold();
  await act(async () => { element.querySelectorAll("button")[2].click(); });
  request.mockResolvedValueOnce(home);
  await act(async () => { await vi.advanceTimersByTimeAsync(2000); });
  expect(element.textContent).not.toContain(plan.name);
  await release(snapshot);
  expect(element.textContent).not.toContain(plan.name);
});

function Activity() {
  const { activity } = useConversationViews("nora", day, true);
  return <output>{activity.data?.status.activity.state}</output>;
}

const activity = (state: string) => ({ daemon_id: "one", events: [], ui_events: [], progress_count: 0,
  status: { activity: { state }, active_work: {} } });
const change = (revision: number) => ({ ...ready, kind: "changed", revision });

it("requests a delta from the last applied revision and discards superseded or retired responses", async () => {
  const { request, render, element, emit, envelope, hold } = mount();
  const params = { generation, user: "nora", scope: {}, view: "activity" };
  await render(<Activity />);
  request.mockResolvedValueOnce(envelope("activity", activity("busy")));
  await emit("activity", ready);
  expect(request).toHaveBeenLastCalledWith("desktop_view_snapshot", params);
  const finish = hold();
  await emit("activity", change(2));
  await emit("activity", change(3));
  expect(request).toHaveBeenLastCalledWith("desktop_view_snapshot", { ...params, base_revision: 1 });
  const patch = { ...activity("working"), removed_tasks: [], reuse_ui: true, base_revision: 1 };
  request.mockResolvedValueOnce(envelope("activity", patch, 3));
  await finish(envelope("activity", { ...activity("late"), removed_tasks: [], base_revision: 1 }, 2));
  expect(element.textContent).toBe("working");
  expect(request).toHaveBeenLastCalledWith("desktop_view_snapshot", { ...params, base_revision: 1 });
  const denied = hold();
  await emit("activity", change(4));
  expect(request).toHaveBeenLastCalledWith("desktop_view_snapshot", { ...params, base_revision: 3 });
  await emit("activity", { kind: "denied" });
  await denied(envelope("activity", { ...patch, base_revision: 3 }, 4));
  expect(element.textContent).toBe("");
  expect(request).toHaveBeenCalledTimes(4);
});

it("requests a fresh snapshot on mismatch, after reconnect and from full-only peers", async () => {
  const { request, render, element, emit, envelope } = mount();
  const params = { generation, user: "nora", scope: {}, view: "activity" };
  await render(<Activity />);
  request.mockResolvedValueOnce(envelope("activity", activity("busy")));
  await emit("activity", ready);
  request.mockResolvedValueOnce(envelope("activity", { ...activity("wrong"), base_revision: 0, removed_tasks: [] }, 2))
    .mockResolvedValueOnce(envelope("activity", activity("repaired"), 2));
  await emit("activity", change(2));
  expect(element.textContent).toBe("repaired");
  expect(request.mock.calls[1][1]).toEqual({ ...params, base_revision: 1 });
  expect(request).toHaveBeenLastCalledWith("desktop_view_snapshot", params);
  await emit("activity", { kind: "disconnected" });
  const restart = { ...params, generation: "b".repeat(32) };
  const old = { ...activity("old"), progress_count: undefined };
  request.mockResolvedValueOnce({ ...restart, data: old, revision: 1 });
  await emit("activity", { ...ready, generation: restart.generation });
  expect(element.textContent).toBe("old");
  expect(request).toHaveBeenLastCalledWith("desktop_view_snapshot", restart);
  request.mockResolvedValueOnce({ ...restart, data: old, revision: 2 });
  await emit("activity", { ...change(2), generation: restart.generation });
  expect(request).toHaveBeenLastCalledWith("desktop_view_snapshot", restart);
});

it("bootstraps one session, ignores quiet heartbeats and catches up a missed delivery hint", async () => {
  const { request, streams, render, element, emit, envelope } = mount();
  function Session() {
    const session = useDesktopSession("nora", true);
    return <output>{session.legacy ? "poll" : session.failed ? "unavailable" : session.data?.delivery_revision}</output>;
  }
  await render(<Session />);
  expect(streams.map(s => s.view)).toEqual(["session"]);
  const snapshot = (revision: number) => envelope("session", {
    daemon_id: "new", delivery_revision: revision, mascot: { task_id: "", ready: false, appearance: null },
    active_owner_waiting_message_id: null, active_owner_readback_message_id: null,
  }, revision);
  request.mockResolvedValueOnce(snapshot(1)).mockResolvedValueOnce(snapshot(3));
  await emit("session", ready);
  expect(element.textContent).toBe("1");
  await emit("session", { ...ready, kind: "heartbeat" });
  expect(request).toHaveBeenCalledTimes(1);
  await emit("session", { ...ready, kind: "heartbeat", revision: 3 });
  expect(element.textContent).toBe("3");
  expect(request).toHaveBeenCalledTimes(2);
  await emit("session", { kind: "denied" });
  expect(element.textContent).toBe("unavailable");
  await event("blur");
  await event("focus");
  await emit("session", { kind: "unsupported" });
  expect(element.textContent).toBe("poll");
  await event("blur");
  await event("focus");
  request.mockResolvedValueOnce(envelope("session", { daemon_id: "partial" }));
  await emit("session", ready);
  expect(element.textContent).toBe("unavailable");
});
