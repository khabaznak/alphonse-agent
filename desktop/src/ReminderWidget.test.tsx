// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, expect, it, vi } from "vitest";
import { ReminderWidget } from "./ReminderWidget";
import { INTEGRATION_AUTHORITY_CHANGED } from "./integrationDiagnostic";
import * as api from "./api";

(globalThis as typeof globalThis & {IS_REACT_ACT_ENVIRONMENT: boolean}).IS_REACT_ACT_ENVIRONMENT = true;
const check = { id: "scheduled_task_0123456789abcdef", state: "pending", channel: "telegram",
  message: "Check the oven", delegated: true, activity: "Dinner", due_at: "2026-12-26T00:15:00Z", origin_at: "2026-12-26T00:00:00Z" };
const local = { id: "0".repeat(32), state: "paused", channel: "desktop",
  message: "Stretch", due_at: "2026-12-26T00:45:00Z" };
const snapshot = { owner_id: "nora", items: [check, local] };
const manage = vi.fn();
async function mount() {
  const element = document.createElement("div");
  const root = createRoot(element);
  const onConversation = vi.fn();
  const render = async (owner = "nora", dialog = false) => act(async () => {
    root.render(<ReminderWidget owner={owner} timezone="America/Mexico_City" manage={dialog ? undefined : manage}
      onConversation={onConversation} />);
  });
  await render();
  const click = async (label: string) => act(async () => {
    Array.from(element.querySelectorAll("button")).find(button => button.textContent?.trim() === label)!.click();
  });
  return { element, root, render, onConversation, click };
}
afterEach(() => { vi.restoreAllMocks(); vi.useRealTimers(); manage.mockReset(); });

it("counts down, refreshes a changed due time and rechecks on wake without consuming an alert", async () => {
  vi.useFakeTimers({ now: Date.parse("2026-12-26T00:00:00Z") });
  const request = vi.spyOn(api, "daemonRequest").mockResolvedValueOnce(snapshot)
    .mockResolvedValueOnce({ owner_id: "nora", items: [{ ...check, due_at: "2026-12-26T00:30:00Z" }] })
    .mockResolvedValue({ owner_id: "nora", items: [] });
  const { element, root, click, onConversation } = await mount();
  try {
    expect(element.textContent).toContain("15:00");
    expect(element.textContent).toContain("Delegated · Dinner");
    expect(element.textContent).toContain("Paused");
    await act(async () => vi.advanceTimersByTimeAsync(1000));
    expect(element.textContent).toContain("14:59");
    await click("Conversation");
    expect(onConversation).toHaveBeenCalledWith(check.origin_at);
    await click("Manage reminders");
    expect(manage).toHaveBeenCalledWith("reminders");
    await act(async () => vi.advanceTimersByTimeAsync(4000));
    expect(element.textContent).toContain("29:55");
    expect(element.textContent).not.toContain("Stretch");
    vi.setSystemTime(Date.parse("2026-12-26T00:55:00Z"));
    await act(async () => { window.dispatchEvent(new Event("focus")); });
    expect(element.textContent).toContain("No active reminders");
    expect(request.mock.calls.every(([method]) => method === "owner_reminder_snapshot")).toBe(true);
  } finally { await act(async () => root.unmount()); }
});

it("withholds cancelled or stale owner records and never offers replay on an ambiguous send", async () => {
  let complete!: (value: unknown) => void;
  const request = vi.spyOn(api, "daemonRequest").mockResolvedValueOnce(snapshot)
    .mockImplementationOnce(() => new Promise(resolve => { complete = resolve; }))
    .mockResolvedValueOnce({ owner_id: "nora", items: [{ ...check, state: "unconfirmed" }] })
    .mockResolvedValue(snapshot);
  const { element, root, render } = await mount();
  try {
    expect(element.textContent).toContain(check.message);
    await act(async () => { window.dispatchEvent(new Event(INTEGRATION_AUTHORITY_CHANGED)); });
    expect(element.textContent).not.toContain(check.message);
    await act(async () => { window.dispatchEvent(new Event("owner-reminders-changed")); });
    await act(async () => { complete(snapshot); });
    expect(element.textContent).toContain("backup alarm");
    expect(element.textContent).not.toContain("Cancel alert");
    expect(request).toHaveBeenCalledTimes(3);
    await render("bob");
    expect(element.textContent).not.toContain(check.message);
    expect(element.textContent).toContain("Couldn’t check");
  } finally { await act(async () => root.unmount()); }
});

it("confirms only one targeted cancellation and reflects the new snapshot in the dialog", async () => {
  const request = vi.spyOn(api, "daemonRequest").mockResolvedValueOnce(snapshot)
    .mockResolvedValueOnce({ status: "cancelled", scheduled_task_id: check.id, execution_may_have_started: false })
    .mockResolvedValue({ owner_id: "nora", items: [local] });
  const { element, root, render, click } = await mount();
  try {
    await render("nora", true);
    expect(element.textContent).not.toContain(local.message);
    await click("Cancel alert");
    await click("Keep");
    expect(request).toHaveBeenCalledTimes(1);
    await click("Cancel alert");
    await click("Yes, cancel");
    expect(request).toHaveBeenNthCalledWith(2, "experimental_owner_cancel_schedule", { scheduled_task_id: check.id });
    expect(request).toHaveBeenCalledTimes(3);
    expect(element.textContent).toContain("Telegram reminder cancelled");
    expect(element.textContent).not.toContain(check.message);
  } finally { await act(async () => root.unmount()); }
});
