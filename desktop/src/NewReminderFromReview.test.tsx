// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { NewReminderFromReview } from "./NewReminderFromReview";
import type { Commitment } from "./CommitmentReview";

const request = vi.hoisted(() => vi.fn());
vi.mock("./api", () => ({ daemonRequest: request }));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const item: Commitment = {
  id: "1".repeat(64), version: "2".repeat(64), kind: "schedule", schedule_id: "pantry", title: "Pantry",
  reason: "execution_unknown", state: "uncertain", channel: "Telegram", last_event: "attention",
  last_event_at: "2026-11-30T16:00:00Z", due_at: "2026-11-30T16:00:00Z", timezone: "America/Mexico_City",
  impact: "history", private_review_eligible: false, attempts: 1, replacement: null, actions: [],
  attention: "history", dismissible: false, can_create_reminder: true, reminder_request_id: "d".repeat(32),
};

describe("a separate Desktop reminder from history", () => {
  let el: HTMLDivElement;
  let root: Root;
  const back = vi.fn(), changed = vi.fn();
  const tomorrow = new Date();
  tomorrow.setDate(tomorrow.getDate() + 1);
  tomorrow.setHours(12, 30, 0, 0);
  const local = new Date(tomorrow.getTime() - tomorrow.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
  const receipt = { id: "4".repeat(32), message: "Check pantry", due_at: tomorrow.toISOString(), state: "pending" };
  const render = async (record = item) => act(async () => root.render(<NewReminderFromReview item={record} onBack={back} onChanged={changed} />));
  const button = (label: string) => [...el.querySelectorAll("button")].find(b => b.textContent === label)!;
  const click = async (label: string) => act(async () => button(label).click());
  async function fill(selector: string, value: string) {
    const input = el.querySelector(selector)!;
    await act(async () => {
      Object.getOwnPropertyDescriptor(Object.getPrototypeOf(input), "value")!.set!.call(input, value);
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
  }
  async function preview() {
    await render();
    await fill("textarea", receipt.message);
    await fill("input", local);
    await click("Review reminder");
  }
  beforeEach(() => {
    el = document.createElement("div");
    document.body.appendChild(el);
    root = createRoot(el);
    request.mockReset();
    changed.mockClear();
    back.mockClear();
  });
  afterEach(async () => {
    await act(async () => root.unmount());
    el.remove();
  });
  it("requires a future time, names the owner and destination and abandons a draft quietly", async () => {
    await render();
    await click("Review reminder");
    expect(el.textContent).toContain("valid local time");
    await fill("input", "2000-10-01T01:00");
    await click("Review reminder");
    expect(el.textContent).toContain("future time");
    await preview();
    expect(el.textContent).toContain("One reminder for you on Desktop");
    expect(el.textContent).toContain(Intl.DateTimeFormat().resolvedOptions().timeZone);
    expect(el.textContent).toContain(receipt.message);
    await click("Edit");
    await click("Cancel");
    expect(back).toHaveBeenCalledOnce();
    expect(request).not.toHaveBeenCalled();
  });
  it("reads back after a lost reply and ignores double confirmation", async () => {
    request.mockRejectedValueOnce(new Error("dropped")).mockResolvedValueOnce({ reminder: receipt });
    await preview();
    await act(async () => { button("Create reminder").click(); button("Create reminder").click(); });
    expect(request.mock.calls).toEqual([
      ["owner_commitment_reminder", { id: item.id, version: item.version, request_id: item.reminder_request_id,
        message: receipt.message, due_at: receipt.due_at }],
      ["owner_reminder_lookup", { request_id: item.reminder_request_id }],
    ]);
    expect(el.textContent).toContain("Saved for you");
    expect(changed).toHaveBeenCalledOnce();
    expect(button("Create reminder")).toBeUndefined();
  });
  it("does not report success for a competing draft or lost authorization", async () => {
    request.mockResolvedValueOnce(receipt).mockResolvedValueOnce({ reminder: { ...receipt, message: "Other" } });
    await preview();
    await click("Create reminder");
    expect(el.textContent).toContain("couldn’t verify");
    expect(el.textContent).not.toContain("Saved for you");
    request.mockRejectedValue(new Error("revoked"));
    await click("Create reminder");
    expect(el.textContent).toContain("couldn’t verify");
    expect(el.textContent).not.toContain("Saved for you");
  });
  it("reopens a committed decision as a receipt without creating a second reminder", async () => {
    request.mockResolvedValueOnce({ reminder: receipt });
    await render({ ...item, can_create_reminder: false });
    expect(el.textContent).toContain(receipt.message);
    expect(el.textContent).not.toContain("Checking the saved reminder");
    await click("Back to review");
    expect(back).toHaveBeenCalledOnce();
    expect(button("Create reminder")).toBeUndefined();
    expect(request).toHaveBeenCalledExactlyOnceWith("owner_reminder_lookup", { request_id: item.reminder_request_id });
  });
});
