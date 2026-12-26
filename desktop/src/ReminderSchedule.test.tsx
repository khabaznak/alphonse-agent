// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, onTestFinished, vi } from "vitest";
import * as api from "./api";
import { ReminderSchedule } from "./ReminderSchedule";
import { OwnerReminders } from "./OwnerReminders";

const key = "alphonse.desktop.ownerReminder.pending.fixture";

async function mountReminders() {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const storage = new Map<string, string>();
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => storage.get(key) ?? null,
    setItem: (key: string, value: string) => storage.set(key, value),
    removeItem: (key: string) => storage.delete(key),
  });
  const host = document.createElement("section");
  const target = document.createElement("section");
  document.body.append(target, host);
  const root = createRoot(host);
  onTestFinished(async () => {
    await act(async () => root.unmount());
    target.remove();
    host.remove();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });
  const render = (version: number) => act(async () => root.render(<div key={version}>
    <OwnerReminders active ownerId="fixture" request={api.daemonRequest} pendingTarget={target} />
    <ReminderSchedule owner="fixture" timezone="UTC" />
  </div>));
  const click = (label: string) => act(async () => {
    Array.from(document.querySelectorAll("button")).find(button => button.textContent?.trim() === label)!.click();
  });
  return { host, target, render, click };
}

it("keeps reminder 101 manageable after restart, and never retires an offer on a failed second page", async () => {
  const { host, render, click } = await mountReminders();
  const due_at = "2031-01-01T00:00:00Z";
  const reminders = Array.from({ length: 100 }, (_, i) => ({ id: String(i), message: `Item ${i+1}`, due_at, state: "pending" }));
  const cursor = { due_at, id: "99" };
  const offered = { id: "100", message: "Item 101", due_at, state: "offered" };
  let resolved = false;
  let broken = true;
  let pickedUp = false;
  const request = vi.spyOn(api, "daemonRequest").mockImplementation(async (method, params) => {
    if (method === "owner_reminder_take") {
      const reminder = pickedUp ? null : { ...offered, acknowledgement_token: "private" };
      pickedUp = true;
      return { reminder };
    }
    if (method === "owner_reminder_list") {
      if (!params?.cursor) return { reminders, next_cursor: resolved ? null : cursor };
      if (broken) throw Error("connection lost");
      return { reminders: [offered], next_cursor: null };
    }
    if (method === "owner_reminder_resolve") {
      resolved = true;
      return { status: "owner_resolved" };
    }
    throw Error("acknowledgement unavailable");
  });
  await render(1);
  expect(host.querySelector(".owner-reminder-alert")?.textContent).toContain("Item 101");
  expect(host.textContent).not.toContain("private");
  expect(host.textContent).toContain("Reminder status unavailable");
  broken = false;
  await act(async () => { window.dispatchEvent(new Event("owner-reminders-changed")); });
  expect(request).toHaveBeenCalledWith("owner_reminder_list", { cursor });
  expect(host.querySelector(".owner-reminder-alert")?.textContent).toContain("Item 101");
  await click("Dismiss");
  await click("Put away");
  expect(host.querySelector(".owner-reminder-alert")).toBeNull();
  expect(resolved).toBe(false);
  await render(2);
  expect(host.querySelectorAll("article")).toHaveLength(25);
  for (let i = 0; i < 4; i++) await click("Next");
  expect(host.querySelector("article")?.textContent).toContain("Item 101");
  await click("Mark reviewed");
  expect(request).toHaveBeenCalledWith("owner_reminder_resolve", { id: offered.id });
  expect(host.textContent).toContain("76–100 of 100");
  expect(host.textContent).not.toContain("Item 101");
});

it.each(["{broken", "", '{"request_id":"wrong"}'])("preserves a draft while setting aside an unreadable entry %j", async raw => {
  const { host, target, render, click } = await mountReminders();
  const request = vi.spyOn(api, "daemonRequest").mockImplementation(async (method, params) => {
    if (method === "owner_reminder_take") return { reminder: null };
    if (method === "owner_reminder_list") return { reminders: [] };
    if (method === "owner_reminder_create") return { id: "d".repeat(32), due_at: params?.due_at, state: "pending" };
    throw Error(method);
  });
  localStorage.setItem(key, raw);
  await render(1);
  await render(2);
  expect(target.textContent).toContain("A saved reminder may still appear");
  expect(target.textContent).not.toContain("Retry same request");
  await click("New reminder");
  const message = host.querySelector<HTMLInputElement>('[name="message"]')!;
  const due = host.querySelector<HTMLInputElement>('[name="due"]')!;
  message.value = "Water plants";
  due.value = new Date(Date.now() + 7 * 86400000).toISOString().slice(0, 16);
  await click("Save reminder");
  expect(localStorage.getItem(key)).toBe(raw);
  expect(host.textContent).toContain("hasn’t been sent");
  await click("Set aside unreadable request");
  expect(localStorage.getItem(key)).toBeNull();
  expect(message.isConnected && message.value).toBe("Water plants");
  expect(due.isConnected && due.value).toBeTruthy();
  expect(request.mock.calls.every(([method]) => ["owner_reminder_take", "owner_reminder_list"].includes(method))).toBe(true);
  await click("Save reminder");
  expect(request.mock.calls.filter(([method]) => method === "owner_reminder_create")).toEqual([
    ["owner_reminder_create", { message: "Water plants", due_at: new Date(due.value).toISOString(), request_id: expect.any(String) }],
  ]);
  expect(host.textContent).toContain("Desktop reminders updated");
});

it("never removes a newer pending request when an old set-aside button is clicked", async () => {
  const { target, render, click } = await mountReminders();
  vi.spyOn(api, "daemonRequest").mockImplementation(async () => ({ reminder: null, reminders: [] }));
  localStorage.setItem(key, "{");
  await render(1);
  const current = JSON.stringify({ message: "Tea", request_id: "a".repeat(32), due_at: "2031-01-01T00:00:00Z" });
  localStorage.setItem(key, current);
  await click("Set aside unreadable request");
  expect(localStorage.getItem(key)).toBe(current);
  expect(target.textContent).toContain("Check saved reminder");
  expect(target.textContent).toContain("Retry same request");
  expect(target.textContent).toContain("Stop tracking");
});

it("requires a current monthly preview and ignores an older response", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  let finishFirst!: (result: unknown) => void;
  const first = new Promise(resolve => { finishFirst = resolve; });
  const preview = { due_at: "2028-02-29T07:00:00+00:00", timezone: "UTC" };
  const request = vi.spyOn(api, "daemonRequest").mockImplementation(async (method, params) => {
    if (method === "owner_reminder_list") return { reminders: [] };
    if (method === "owner_reminder_monthly_preview") {
      if (params?.month_day === 31) return first;
      if (params?.month_day === -1) return preview;
    }
    if (method === "owner_reminder_series_create") return { ...preview, series_id: "series" };
    throw Error("Unavailable");
  });
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  const button = (label: string) => Array.from(container.querySelectorAll("button"))
    .find(button => button.textContent?.trim() === label)!;
  const choose = (index: number, value: string) => act(async () => {
    const select = container.querySelectorAll("select")[index];
    select.value = value;
    select.dispatchEvent(new Event("change", { bubbles: true }));
  });
  try {
    await act(async () => root.render(<ReminderSchedule owner="fixture" timezone="UTC" />));
    await act(async () => button("New reminder").click());
    container.querySelector<HTMLInputElement>('[name="message"]')!.value = "Budget";
    await choose(0, "monthly");
    expect(button("Save series").disabled).toBe(true);
    await choose(1, "31");
    expect(container.textContent).toContain("Months without day 31 are skipped");
    await choose(1, "15");
    expect(container.textContent).toContain("Preview unavailable");
    expect(button("Save series").disabled).toBe(true);
    await choose(1, "-1");
    await act(async () => finishFirst({ ...preview, due_at: "2028-03-31T07:00:00+00:00" }));
    expect(button("Save series").disabled).toBe(false);
    await act(async () => button("Save series").click());
    expect(request).toHaveBeenCalledWith("owner_reminder_series_create", {
      message: "Budget", local_time: "07:00", weekdays: [], month_day: -1, preview,
      request_id: expect.stringMatching(/^[0-9a-f]{32}$/),
    });
  } finally {
    await act(async () => root.unmount());
    container.remove();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  }
});

it("requires explicit grant consent, keeps cancellation separate and refreshes after an uncertain change", async () => {
  const { host, render, click } = await mountReminders();
  const destination = "d".repeat(64);
  const version = "b".repeat(32);
  const changes: unknown[] = [];
  const row = { destination, label: "Private chat ending 9988", available: true, activity: null, expires_at: null, managed: false };
  let paused = false;
  vi.spyOn(api, "daemonRequest").mockImplementation(async (method, params) => {
    if (method === "owner_reminder_take") return { reminder: null };
    if (method === "owner_reminder_list") return { reminders: [] };
    if (method !== "experimental_owner_reminder_grants") throw Error();
    if (params?.action === "list") {
      return { destinations: [{ ...row, version: paused ? "c".repeat(32) : null, status: paused ? "paused" : "off" }] };
    }
    changes.push(params);
    if (params?.action === "pause") {
      paused = true;
      throw Error("Timed out");
    }
    return { destinations: [{ ...row, status: "active", version }], cancelled: 0 };
  });
  await render(1);
  await act(async () => {
    const details = host.querySelector("details")!;
    details.open = true;
    await new Promise(resolve => setTimeout(resolve, 5));
  });
  await click("Set up");
  expect(host.querySelector("select")?.value).toBe("activity");
  await click("Cancel");
  expect(changes).toEqual([]);
  await click("Set up");
  await act(async () => {
    const select = host.querySelector("select")!;
    select.value = "standing";
    select.dispatchEvent(new Event("change", { bubbles: true }));
  });
  await click("Allow proactive reminders");
  expect(changes).toEqual([{ action: "allow", confirm_create: true, destination, version: null,
    activity: null, expires_at: null }]);
  expect(host.textContent).toContain("can only create proactive reminders");
  await click("Pause");
  expect(changes[1]).toEqual({ action: "pause", destination, version });
  expect(host.textContent).toContain("Change unconfirmed");
  await click("Check again");
  expect(changes).toHaveLength(2);
  expect(host.textContent).toContain("Paused");
});

it("requires fresh opt-in to manage pending checks and verifies the saved permission", async () => {
  const { host, render, click } = await mountReminders();
  const destination = "e".repeat(64);
  const version = "a".repeat(32);
  const changes: unknown[] = [];
  const row = { destination, label: "Private chat ending 9988", available: true, activity: null, expires_at: null };
  vi.spyOn(api, "daemonRequest").mockImplementation(async (method, params) => {
    if (method === "owner_reminder_take") return { reminder: null };
    if (method === "owner_reminder_list") return { reminders: [] };
    if (method !== "experimental_owner_reminder_grants") throw Error();
    if (params?.action === "list") return { destinations: [{ ...row, status: "off", version: null, managed: false }] };
    changes.push(params);
    return { destinations: [{ ...row, status: "active", version: changes.length === 1 ? version : "b".repeat(32),
      managed: true }], cancelled: 0 };
  });
  await render(1);
  await act(async () => {
    host.querySelector("details")!.open = true;
    await new Promise(resolve => setTimeout(resolve, 5));
  });
  const checkbox = () => host.querySelector<HTMLInputElement>("article .time-check input")!;
  await click("Set up");
  expect(checkbox().checked).toBe(false);
  await act(async () => checkbox().click());
  await act(async () => {
    const select = host.querySelector("select")!;
    select.value = "standing";
    select.dispatchEvent(new Event("change", { bubbles: true }));
  });
  expect(checkbox().checked).toBe(false);
  await act(async () => checkbox().click());
  await click("Allow reminders and changes");
  expect(changes).toEqual([{ action: "allow", confirm_create: true, confirm_manage: true, destination,
    version: null, activity: null, expires_at: null }]);
  expect(host.textContent).toContain("create, update and cancel its proactive reminders");
  await click("Review and change");
  expect(checkbox().checked).toBe(false);
  expect(host.textContent).toContain("Saving replaces your current permission");
  await click("Allow proactive reminders");
  expect(changes[1]).toEqual({ action: "allow", confirm_create: true, destination, version,
    activity: null, expires_at: null });
  expect(host.textContent).toContain("Change unconfirmed");
});
