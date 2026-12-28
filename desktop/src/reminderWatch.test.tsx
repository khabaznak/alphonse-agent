// @vitest-environment jsdom
import { act, StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, onTestFinished, vi } from "vitest";
import { clearMocks, mockIPC } from "@tauri-apps/api/mocks";
import type { Channel } from "@tauri-apps/api/core";
import { ReminderWidget } from "./ReminderWidget";
import { INTEGRATION_AUTHORITY_CHANGED } from "./integrationDiagnostic";
import * as api from "./api";

const now = Date.parse("2026-12-26T00:00:00Z");
const generation = "a".repeat(32);
const ready = { kind: "ready", generation, revision: 1 };
const oven = { id: "scheduled_task_0123456789abcdef", state: "pending", channel: "telegram",
  message: "Check oven", delegated: true, due_at: "2026-12-26T00:15:00Z", origin_at: "2026-12-26T00:00:00Z" };
const soup = { ...oven, id: "scheduled_task_abcdef0123456789", message: "Stir soup" };
const snapshot = { owner_id: "nora", generation, revision: 1, items: [oven, soup] };
const advance = (ms: number) => act(async () => vi.advanceTimersByTimeAsync(ms));
const event = (type: string) => act(async () => { window.dispatchEvent(new Event(type)); });
function delayed() {
  let resolve!: (response: unknown) => void;
  const promise = new Promise(done => { resolve = done; });
  return { promise, finish: (response: unknown) => act(async () => { resolve(response); }) };
}

async function mount(strict = false, focused = true) {
  vi.spyOn(document, "hasFocus").mockReturnValue(focused);
  vi.useFakeTimers({ now });
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("isTauri", true);
  const streams: { user: string; watchId: string; onEvent: Channel<unknown> }[] = [];
  const stopped: string[] = [];
  mockIPC((command, payload) => {
    const watch = payload as unknown as typeof streams[number];
    if (command === "watch_reminders") streams.push(watch);
    else if (command === "unwatch_reminders") stopped.push(watch.watchId);
    else throw new Error(command);
  });
  const request = vi.spyOn(api, "daemonRequest").mockResolvedValue(snapshot);
  const element = document.body.appendChild(document.createElement("div"));
  const root = createRoot(element);
  const onConversation = vi.fn();
  const render = (owner = "nora") => act(async () => {
    const widget = <ReminderWidget owner={owner} timezone="UTC" manage={vi.fn()} onConversation={onConversation} />;
    root.render(strict ? <StrictMode>{widget}</StrictMode> : widget);
  });
  onTestFinished(async () => {
    await act(async () => root.unmount());
    element.remove();
    clearMocks();
    vi.restoreAllMocks();
    vi.useRealTimers();
    vi.unstubAllGlobals();
    expect(stopped.sort()).toEqual(streams.map(stream => stream.watchId).sort());
  });
  await render();
  const emit = (notice: unknown, stream = streams.at(-1)!) => act(async () => { stream.onEvent.onmessage(notice); });
  return { element, request, render, emit, streams, stopped, onConversation };
}

it("registers before reading, collapses a burst during startup and rejects a stale catch-up", async () => {
  const { request, element, emit, streams, stopped } = await mount(true);
  expect(stopped).toEqual([streams[0].watchId]);
  expect(request).not.toHaveBeenCalled();
  const first = delayed(), last = delayed();
  request.mockReturnValueOnce(first.promise).mockReturnValueOnce(last.promise);
  await emit(ready);
  expect(request).toHaveBeenCalledWith("owner_reminder_watch_snapshot", { user: "nora", generation });
  for (const revision of [2, 2, 5, 3]) await emit({ kind: "changed", generation, revision });
  expect(request).toHaveBeenCalledTimes(1);
  await first.finish(snapshot);
  expect(element.textContent).not.toContain("Cancel alert");
  expect(request).toHaveBeenCalledTimes(2);
  await last.finish({ ...snapshot, revision: 5, items: [oven] });
  expect(element.textContent).toContain(oven.message);
  expect(element.textContent).not.toContain(soup.message);
  await emit({ kind: "changed", generation, revision: 5 });
  expect(request).toHaveBeenCalledTimes(2);
});

it("ticks locally, repairs a missed notice via heartbeat and keeps focus while guarding stale actions", async () => {
  const { request, element, emit, onConversation } = await mount();
  await emit(ready);
  const button = element.querySelector("li button")!;
  (button as HTMLButtonElement).focus();
  for (let i = 0; i < 6; i++) {
    await advance(3000);
    await emit({ ...ready, kind: "heartbeat" });
  }
  expect(element.querySelector('[role="timer"]')?.textContent).toBe("14:42");
  expect(request).toHaveBeenCalledTimes(1);
  const changed = delayed();
  request.mockReturnValueOnce(changed.promise);
  await emit({ kind: "heartbeat", generation, revision: 2 });
  expect(button.getAttribute("aria-disabled")).toBe("true");
  (button as HTMLButtonElement).click();
  expect(onConversation).not.toHaveBeenCalled();
  await changed.finish({ ...snapshot, revision: 2, items: [oven] });
  expect(element.textContent).not.toContain(soup.message);
  expect(document.activeElement).toBe(button);
  (button as HTMLButtonElement).click();
  expect(onConversation).toHaveBeenCalledWith(oven.origin_at);
  expect(request).toHaveBeenCalledTimes(2);
});

it("clears on disconnect and rejects old reads after a restore reuses a revision", async () => {
  const { request, element, emit } = await mount();
  await emit(ready);
  const old = delayed();
  request.mockReturnValueOnce(old.promise);
  await emit({ kind: "changed", generation, revision: 2 });
  await emit({ kind: "disconnected" });
  expect(element.textContent).not.toContain(oven.message);
  const restored = "b".repeat(32);
  request.mockResolvedValueOnce({ ...snapshot, generation: restored, items: [oven] });
  await emit({ ...ready, generation: restored });
  await old.finish({ ...snapshot, revision: 2 });
  expect(element.textContent).toContain(oven.message);
  expect(element.textContent).not.toContain(soup.message);
  await emit({ kind: "changed", generation, revision: 3 });
  expect(request).toHaveBeenCalledTimes(3);
});

it("recovers if the read fails first and re-registers after a silent channel", async () => {
  const { request, element, emit, streams } = await mount();
  request.mockRejectedValueOnce(new Error("EOF"));
  await emit(ready);
  expect(element.textContent).toContain("Couldn’t check");
  await emit({ kind: "disconnected" });
  await emit(ready);
  expect(element.textContent).toContain(oven.message);
  await advance(6000);
  expect(streams).toHaveLength(2);
  expect(element.textContent).not.toContain(oven.message);
  await emit(ready, streams[0]);
  expect(request).toHaveBeenCalledTimes(2);
  await emit(ready);
  expect(element.textContent).toContain(oven.message);
});

it("switches only on explicit unsupported, retires the pending read and probes again on wake", async () => {
  const { request, element, emit, streams } = await mount();
  const old = delayed();
  request.mockReturnValueOnce(old.promise).mockResolvedValue({ owner_id: "nora", items: [oven] });
  await emit(ready);
  await emit({ kind: "unsupported" });
  await old.finish(snapshot);
  expect(element.textContent).not.toContain(soup.message);
  expect(element.textContent).toContain(oven.message);
  await advance(4999);
  expect(request).toHaveBeenCalledTimes(2);
  await advance(1);
  expect(request).toHaveBeenNthCalledWith(3, "owner_reminder_snapshot", { user: "nora" });
  await event("focus");
  expect(streams).toHaveLength(2);
  request.mockResolvedValue(snapshot);
  await emit(ready);
  await advance(5000);
  expect(request).toHaveBeenCalledTimes(4);
  expect(element.textContent).toContain(soup.message);
});

it("invalidates the session on blur, hiding, authority or identity change and never polls after denial", async () => {
  const { request, element, emit, streams, render } = await mount();
  await emit(ready);
  await event("blur");
  expect(element.textContent).not.toContain(oven.message);
  await event(INTEGRATION_AUTHORITY_CHANGED);
  expect(streams).toHaveLength(1);
  await event("focus");
  await emit(ready);
  const hidden = vi.spyOn(document, "hidden", "get").mockReturnValue(true);
  await act(async () => { document.dispatchEvent(new Event("visibilitychange")); });
  expect(element.textContent).not.toContain(oven.message);
  hidden.mockReturnValue(false);
  await act(async () => { document.dispatchEvent(new Event("visibilitychange")); });
  await emit(ready);
  await event(INTEGRATION_AUTHORITY_CHANGED);
  expect(element.textContent).not.toContain(oven.message);
  await emit(ready);
  await render("bob");
  expect(streams.at(-1)?.user).toBe("bob");
  expect(element.textContent).not.toContain(oven.message);
  await emit({ kind: "denied" });
  await emit({ kind: "unsupported" });
  await advance(15000);
  expect(request).toHaveBeenCalledTimes(4);
  expect(element.textContent).toContain("Couldn’t check");
});

it("expires a grant offline, retiring pending reads, and rejects an already expired response", async () => {
  const { request, element, emit, streams } = await mount();
  const expired = { ...snapshot, expires_at: new Date(now + 2000).toISOString() };
  const pending = delayed();
  request.mockResolvedValueOnce(expired).mockReturnValueOnce(pending.promise).mockResolvedValueOnce(expired);
  await emit(ready);
  await emit({ kind: "changed", generation, revision: 2 });
  await advance(1999);
  expect(element.textContent).toContain(oven.message);
  await advance(1);
  expect(element.textContent).not.toContain(oven.message);
  expect(streams).toHaveLength(2);
  await pending.finish({ ...snapshot, revision: 2 });
  expect(element.textContent).not.toContain(oven.message);
  await emit(ready);
  expect(element.textContent).not.toContain(oven.message);
  expect(element.textContent).toContain("Couldn’t check");
  expect(request).toHaveBeenCalledTimes(3);
});

it("keeps an unfocused window private across visibility changes and pageshow", async () => {
  const { request, element, emit, streams } = await mount(false, false);
  expect(streams).toHaveLength(0);
  await event("focus");
  await emit(ready);
  expect(element.textContent).toContain(oven.message);
  await event("blur");
  const hidden = vi.spyOn(document, "hidden", "get").mockReturnValue(true);
  await act(async () => { document.dispatchEvent(new Event("visibilitychange")); });
  hidden.mockReturnValue(false);
  await act(async () => { document.dispatchEvent(new Event("visibilitychange")); });
  await event("pageshow");
  await advance(15000);
  expect(element.textContent).not.toContain(oven.message);
  expect(streams).toHaveLength(1);
  expect(request).toHaveBeenCalledTimes(1);
  await event("focus");
  await emit(ready);
  expect(element.textContent).toContain(oven.message);
});

it("repairs a failed command on a healthy stream but stops on permission loss", async () => {
  const { request, element, emit, streams, stopped } = await mount();
  request.mockRejectedValueOnce(new Error("EOF"));
  await emit(ready);
  await advance(3000);
  await emit({ ...ready, kind: "heartbeat" });
  expect(element.textContent).toContain(oven.message);
  expect(request).toHaveBeenCalledTimes(2);
  request.mockRejectedValueOnce(new Error("PermissionError: owner_reminder_unavailable"));
  await emit({ ...ready, kind: "changed", revision: 2 });
  expect(stopped).toEqual([streams[0].watchId]);
  await advance(9000);
  await emit({ ...ready, kind: "heartbeat", revision: 2 });
  expect(request).toHaveBeenCalledTimes(3);
  expect(element.textContent).not.toContain(oven.message);
});

it("keeps focus on local edits and clears immediately for grant changes", async () => {
  const { element, emit, streams } = await mount();
  await emit(ready);
  const first = element.querySelector("button")!;
  first.focus();
  await event("owner-reminders-changed");
  expect(document.activeElement).toBe(first);
  expect(streams).toHaveLength(1);
  await act(async () => {
    window.dispatchEvent(new CustomEvent("owner-reminders-changed", { detail: "authority" }));
  });
  expect(element.textContent).not.toContain(oven.message);
  expect(streams).toHaveLength(2);
});

it("retires a confirmed cancellation immediately even if its notice is lost", async () => {
  const { request, element, emit } = await mount();
  await emit(ready);
  const first = element.querySelector("li");
  const click = (label: string) => act(async () => {
    Array.from(element.querySelectorAll("button")).filter(b => b.textContent === label).at(-1)!.click();
  });
  await click("Cancel alert");
  request.mockResolvedValueOnce({ scheduled_task_id: soup.id, status: "cancelled", execution_may_have_started: false });
  await click("Yes, cancel");
  await advance(2000);
  expect(element.textContent).toContain("Telegram reminder cancelled.");
  expect(element.textContent).not.toContain(soup.message);
  expect(element.querySelector("li")).toBe(first);
  expect(request).toHaveBeenCalledTimes(2);
  request.mockResolvedValueOnce({ ...snapshot, items: [oven], revision: 2 });
  await emit({ ...ready, kind: "heartbeat", revision: 2 });
  expect(element.textContent).not.toContain(soup.message);
});

it("ignores a cancellation receipt from before a restore reused the reminder ID", async () => {
  const { request, element, emit } = await mount();
  await emit(ready);
  const click = (label: string) => act(async () => {
    Array.from(element.querySelectorAll("button")).filter(b => b.textContent === label).at(-1)!.click();
  });
  await click("Cancel alert");
  const old = delayed();
  request.mockReturnValueOnce(old.promise);
  await click("Yes, cancel");
  await emit({ kind: "disconnected" });
  const restored = "b".repeat(32);
  request.mockResolvedValueOnce({ ...snapshot, generation: restored, items: [{ ...soup, message: "Restored" }] });
  await emit({ ...ready, generation: restored });
  await old.finish({ scheduled_task_id: soup.id, status: "cancelled", execution_may_have_started: false });
  expect(element.textContent).toContain("Restored");
  expect(element.textContent).not.toContain("Telegram reminder cancelled.");
  expect(element.textContent).toContain("Cancel alert");
});
