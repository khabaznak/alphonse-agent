// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, describe, expect, it, onTestFinished, vi } from "vitest";
import { duration, planDuration, presentCue, OwnerTimers, type TimerSession, type TimerCue } from "./OwnerTimers";
import { DEFAULT_DESKTOP_NOTIFICATION_PREFERENCES } from "./desktopNotifications";
import * as api from "./api";
import { OwnerReminders } from "./OwnerReminders";
import { ReminderSchedule } from "./ReminderSchedule";

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
afterEach(() => { vi.restoreAllMocks(); vi.unstubAllGlobals(); });
const running = { id: "timer", revision: 2, status: "running" } as TimerSession;
const cue: TimerCue = { session_id: "timer", title: "Test", revision: 2, sequence: 1,
  kind: "phase", round: 1, label: "First", next_label: "Second", expires_at_ms: 110 };

describe("Reminders & timers", () => {
  it("previews exactly six work intervals with five rests", () => {
    const plan = { title: "Workout", phases: [{ label: "Work", duration_ms: 40000 },
      { label: "Rest", duration_ms: 20000 }], repeats: 6, omit_last: true };
    expect(duration(planDuration(plan))).toBe("05:40");
    expect(duration(61001)).toBe("01:02");
    expect(duration(3600000)).toBe("01:00:00");
  });
  it("drops expired, superseded and interrupted cues", () => {
    expect(presentCue(cue, [running], 105)).toBe(true);
    expect(presentCue(cue, [running], 111)).toBe(false);
    expect(presentCue(cue, [{...running, revision:3}], 105)).toBe(false);
    expect(presentCue(cue, [{...running, status:"paused"}], 105)).toBe(false);
    expect(presentCue(cue, [], 105)).toBe(false);
    expect(presentCue({...cue, kind:"elapsed"}, [], 105)).toBe(true);
  });
  it.each([true, false])("retains visual alert with device sound preference %s", async sound => {
    const request = vi.spyOn(api, "daemonRequest").mockResolvedValue({ sessions: [],
      cues: [{...cue, kind:"elapsed", expires_at_ms:Date.now() + 5000}] });
    const play = vi.spyOn(api,"playAlertSound").mockResolvedValue();
    const root = createRoot(document.createElement("div"));
    const ui = (connected: boolean) => <OwnerTimers connected={connected} owner="fixture" timezone="UTC"
      preferences={{...DEFAULT_DESKTOP_NOTIFICATION_PREFERENCES,sound}} />;
    await act(async () => root.render(ui(false)));
    expect(request).not.toHaveBeenCalled();
    await act(async () => root.render(ui(true)));
    expect(play).toHaveBeenCalledTimes(sound ? 1 : 0);
    expect(document.body.textContent).toContain("Time elapsed");
    await act(async () => root.render(ui(false)));
    expect(document.body.textContent).not.toContain("Time elapsed");
    await act(async () => root.unmount());
  });
});

it("recovers an interrupted save in Reminders and clears confirmation on cancel", async () => {
  const storage = new Map<string, string>();
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => storage.get(key) ?? null,
    setItem: (key: string, value: string) => storage.set(key, value),
    removeItem: (key: string) => storage.delete(key),
  });
  const key = "alphonse.desktop.ownerReminder.pending.fixture";
  const pending = {request_id:"a".repeat(32), message:"Tea", due_at:"2031-01-01T00:00:00.000Z"};
  localStorage.setItem(key, JSON.stringify(pending));
  let saved = false;
  const item = {...pending, id:"b".repeat(32), state:"pending"};
  vi.spyOn(api, "daemonRequest").mockImplementation(async (method, params) => {
    if (method === "owner_reminder_take") return {reminder:null};
    if (method === "owner_reminder_list") return {reminders:saved ? [item] : []};
    if (method === "owner_reminder_create") {
      expect(params).toEqual(pending);
      saved = true;
      return item;
    }
    if (method === "owner_reminder_cancel") {
      saved = false;
      return {status:"cancelled"};
    }
    throw new Error(method);
  });
  const target = document.createElement("div");
  const body = document.createElement("div");
  const root = createRoot(body);
  await act(async () => root.render(<>
    <OwnerReminders active request={api.daemonRequest} ownerId="fixture" pendingTarget={target} />
    <ReminderSchedule owner="fixture" timezone="UTC" />
  </>));
  expect(target.textContent).toContain("Check saved reminder");
  expect(saved).toBe(false);
  const click = async (parent: HTMLElement, label: string) => act(async () =>
    Array.from(parent.querySelectorAll("button")).find(button => button.textContent === label)!.click());
  await click(target, "Retry same request");
  expect(target.textContent).toContain("Reminder saved");
  expect(body.textContent).toContain("Tea");
  expect(body.textContent).not.toContain("No upcoming");
  expect(localStorage.getItem(key)).toBeNull();
  await click(body, "Cancel alert");
  expect(body.textContent).toContain("Cancelled.");
  expect(target.textContent).not.toContain("Reminder saved");
  await act(async () => root.unmount());
});

function mockDialog() {
  const dialog = HTMLDialogElement.prototype;
  for (const key of ["showModal", "close"] as const) {
    const original = Object.getOwnPropertyDescriptor(dialog, key);
    Object.defineProperty(dialog, key, {value:vi.fn(), configurable:true});
    onTestFinished(() => {
      if (original) Object.defineProperty(dialog, key, original);
      else Reflect.deleteProperty(dialog, key);
    });
  }
}

it.each(["elapsed", "cancelled", "late arrival"])("checks a disappeared timer without replay on %s", async status => {
  mockDialog();
  const host = document.createElement("div");
  const root = createRoot(host);
  const run = {...running, title:"Tea", remaining_ms:1000, phase_remaining_ms:1000, duration_ms:1000};
  const play = vi.spyOn(api, "playAlertSound").mockResolvedValue();
  let reads = 0;
  let resolveEnd!: (value: unknown) => void;
  const end = new Promise(resolve => { resolveEnd = resolve; });
  const request = vi.spyOn(api, "daemonRequest").mockImplementation(async method => {
    if (method === "owner_timer_get") return end;
    reads++;
    return {sessions:reads === 1 ? [run] : [], cues:reads === 4 && status === "late arrival"
      ? [{...cue, title:"Tea", kind:"elapsed", expires_at_ms:Date.now() + 500}] : []};
  });
  const ui = (connected: boolean) => <OwnerTimers connected={connected} owner="fixture" timezone="UTC"
    preferences={{...DEFAULT_DESKTOP_NOTIFICATION_PREFERENCES, sound:true}} />;
  await act(async () => root.render(ui(true)));
  await act(async () => root.render(ui(false)));
  await act(async () => root.render(ui(true)));
  await act(async () => host.querySelector("button")!.click());
  expect(request).toHaveBeenCalledWith("owner_timer_get", {session_id:"timer"});
  await act(async () => { window.dispatchEvent(new Event("focus")); });
  await act(async () => resolveEnd({session: {...run, status:status === "cancelled" ? status : "elapsed"}}));
  expect(document.body.textContent?.includes("No final cue")).toBe(status === "elapsed");
  expect(play).toHaveBeenCalledTimes(status === "late arrival" ? 1 : 0);
  if (status === "elapsed") {
    await act(async () => document.querySelector<HTMLButtonElement>('[aria-label="Dismiss update for Tea"]')!.click());
    expect(document.body.textContent).not.toContain("No final cue");
  }
  await act(async () => root.unmount());
});

it.each(["manual", "reconnect", "dismiss"])("keeps unverified timer IDs private across restart and %s", async action => {
  mockDialog();
  const storage = new Map<string, string>();
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => storage.get(key) ?? null,
    setItem: (key: string, value: string) => storage.set(key, value),
    removeItem: (key: string) => storage.delete(key),
  });
  const id = "b".repeat(32);
  const item = {...running, id, title:"Tea", remaining_ms:1000, phase_remaining_ms:1000, duration_ms:1000};
  let active = true;
  const get = vi.fn().mockResolvedValueOnce({session:{...item, id:"other", status:"elapsed"}})
    .mockResolvedValue({session:{...item, status:"elapsed"}});
  vi.spyOn(api, "daemonRequest").mockImplementation(async (method, params) => method === "owner_timer_get"
    ? get(params) : {sessions:active ? [item] : [], cues:[]});
  const play = vi.spyOn(api, "playAlertSound").mockResolvedValue();
  const host = document.createElement("div");
  const root = createRoot(host);
  const render = (owner: string, connected = true) => act(async () => root.render(
    <OwnerTimers key={owner} connected={connected} owner={owner} timezone="UTC"
      preferences={{...DEFAULT_DESKTOP_NOTIFICATION_PREFERENCES, sound:true}} />));
  const open = () => act(async () => host.querySelector("button")!.click());
  await render("first");
  expect([...storage.values()]).toEqual([JSON.stringify([id])]);
  active = false;
  await render("second");
  await open();
  expect(get).not.toHaveBeenCalled();
  expect(document.body.textContent).not.toContain("Tea");
  await render("first");
  await open();
  expect(get).toHaveBeenCalledWith({session_id:id});
  expect(document.body.textContent).toContain("Could not verify");
  expect(document.body.textContent).not.toContain("Tea");
  await act(async () => { window.dispatchEvent(new Event("focus")); });
  expect(get).toHaveBeenCalledTimes(1);
  if (action === "manual") {
    await act(async () => Array.from(document.querySelectorAll("button")).find(b => b.textContent === "Check again")!.click());
  } else if (action === "reconnect") {
    await render("first", false);
    await render("first");
    await act(async () => { window.dispatchEvent(new Event("focus")); });
  } else {
    await act(async () => document.querySelector<HTMLButtonElement>('[aria-label="Dismiss unverified timer checks"]')!.click());
  }
  expect(document.body.textContent).not.toContain("Could not verify");
  if (action !== "dismiss") {
    expect(document.body.textContent).toContain("No final cue");
    await act(async () => document.querySelector<HTMLButtonElement>('[aria-label="Dismiss update for Tea"]')!.click());
  }
  expect(get).toHaveBeenCalledTimes(action === "dismiss" ? 1 : 2);
  expect(storage.size).toBe(0);
  expect(play).not.toHaveBeenCalled();
  await act(async () => root.unmount());
});
