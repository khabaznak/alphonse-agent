// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, onTestFinished, vi } from "vitest";
import type { OwnerRequest } from "./ownerConversation";
import { OwnerScheduledResults, type ScheduledResult } from "./OwnerScheduledResults";

function notices() {
  vi.useFakeTimers();
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const storage = new Map<string, string>();
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => storage.get(key) ?? null,
    setItem: (key: string, value: string) => storage.set(key, value),
    removeItem: (key: string) => storage.delete(key),
  });
  vi.spyOn(document, "visibilityState", "get").mockReturnValue("visible");
  const host = document.body.appendChild(document.createElement("div"));
  const root = createRoot(host);
  onTestFinished(async () => {
    await act(async () => root.unmount());
    host.remove();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });
  const service = {
    results: Array.from({length: 8}, (_, sequence): ScheduledResult => ({
      id: String(sequence), message: "Private answer " + sequence, kind: "answer", sequence, created_at: "2026-12-01T10:00:00Z",
    })),
    offline: true,
  };
  const present = vi.fn(), replace = vi.fn();
  const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method === "owner_scheduled_results_list") return {results: structuredClone(service.results)};
    if (method !== "owner_scheduled_result_ack" || service.offline) throw Error("unavailable");
    service.results = service.results.filter(row => row.id !== params?.id);
    return {status: "client_acknowledged"};
  });
  const render = (owner = "jo") => act(async () => root.render(
    <OwnerScheduledResults key={owner} ownerId={owner} active request={request as OwnerRequest}
      onPresented={present} onReplacement={replace} />));
  const click = (label: string) => act(async () => {
    const dialog = host.querySelector("dialog")!;
    dialog.showModal = () => { dialog.open = true; };
    dialog.close = () => { dialog.open = false; };
    [...host.querySelectorAll("button")].find(button => button.textContent === label
      && (!button.closest("dialog") || dialog.open))!.click();
  });
  const poll = () => act(async () => { await vi.advanceTimersByTimeAsync(5000); });
  const acks = () => request.mock.calls.filter(([method]) => method === "owner_scheduled_result_ack");
  return { host, storage, service, present, replace, render, click, poll, acks };
}

it("clears notices through an outage and retries acknowledgements independently of presentation", async () => {
  const { host, service, storage, present, render, click, poll, acks } = notices();
  await render();
  expect(acks()).toHaveLength(8);
  expect(host.textContent).toContain("Sync pending");
  await click("Review results");
  await click("Dismiss");
  expect(host.textContent).toContain("7 scheduled results");
  await click("Clear all answers");
  expect(host.textContent).toBe("");
  expect(acks()).toHaveLength(8);
  expect([...storage.values()].join("")).not.toContain("Private");
  await poll();
  expect(acks()).toHaveLength(16);
  expect(present).toHaveBeenCalledTimes(8);
  expect(host.textContent).toBe("");
  await render("sam");
  expect(host.textContent).toContain("8 scheduled results");
  await render();
  expect(host.textContent).toBe("");
  service.results.push({...service.results[0], id: "new", message: "A later answer"});
  service.offline = false;
  await poll();
  expect(host.textContent).toContain("1 scheduled result");
  expect(host.textContent).toContain("A later answer");
  expect(host.textContent).not.toContain("Private answer");
  expect(storage.size).toBe(0);
  await click("Clear answer");
  expect(host.childElementCount).toBe(0);
  expect(service.results).toHaveLength(0);
});

it("refreshes revoked text in place and never bulk clears a question", async () => {
  const { host, service, present, replace, render, click, poll } = notices();
  service.results[1].kind = "question";
  await render();
  service.results[0].message = "The earlier Conversation source is unavailable.";
  await poll();
  expect(host.textContent).not.toContain("Private answer 0");
  expect(host.textContent).toContain("source is unavailable");
  expect(replace).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({id: "scheduled:0", content: service.results[0].message}));
  expect(present).toHaveBeenCalledTimes(8);
  await click("Clear answers");
  expect(host.textContent).toContain("1 scheduled result");
  expect(host.textContent).toContain("Hide notice");
  expect(host.textContent).not.toContain("Clear answer");
  expect(service.results).toHaveLength(8);
});

it("lets the owner clear notices even when both delivery and saving the preference fail", async () => {
  const { host, render, click, poll, acks } = notices();
  vi.spyOn(localStorage, "setItem").mockImplementation(() => { throw Error("no space"); });
  await render();
  await click("Clear answers");
  expect(host.textContent).toContain("may return after restart");
  expect(host.textContent).not.toContain("Private");
  await poll();
  expect(acks()).toHaveLength(16);
  await poll();
  expect(host.textContent).toBe("");
});
