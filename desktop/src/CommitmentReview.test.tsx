// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CommitmentBanner, CommitmentPanel, type Commitment, type Inventory, scheduleReviewStatus, useCommitments } from "./CommitmentReview";

const request = vi.hoisted(() => vi.fn());
vi.mock("./api", () => ({ daemonRequest: request }));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const item: Commitment = {
  id: "1".repeat(64), version: "2".repeat(64), kind: "notice", title: "Earlier sign-in",
  channel: "Legacy", last_event: "created", last_event_at: "2026-12-01T18:00:00Z", due_at: null,
  timezone: null, reason: "retired_route", state: "legacy", impact: "history", actions: ["archive"],
  schedule_id: null, private_review_eligible: false, attempts: 0, replacement: null,
  attention: "history", dismissible: false, can_create_reminder: false, cleared: false, visibility_version: "a".repeat(64),
};
const risk: Commitment = { ...item, title: "Library pickup", kind: "schedule", schedule_id: "library", channel: "Telegram",
  state: "uncertain", reason: "execution_unknown", impact: "at_risk", last_event: "worker_claimed", attempts: 1,
  actions: [], attention: "active", dismissible: true, cleared: undefined, visibility_version: undefined };
const protectedNotice: Commitment = { ...item, id: "4".repeat(64), title: "Retired notification", reason: "linked_record", actions: [] };
const paused: Commitment = { ...item, id: "5".repeat(64), title: "Paused schedule", kind: "schedule", schedule_id: "paused",
  impact: "paused", reason: "unverified_recipient", actions: [], visibility_version: "b".repeat(64) };
const target = ({ id, visibility_version }: Commitment) => ({ id, visibility_version });
const dismissed: Commitment = { ...risk, attention: "dismissed", dismissible: false, version: "3".repeat(64) };
const initial: Inventory = { items: [item], history: [], counts: { legacy: 1, uncertain: 0, pending: 0, due: 0, resolved: 0 } };
const archived = { id: item.id, title: item.title, status: "archived", action: "archive", resolved_at: "2026-12-18T12:00:00Z" };
const changed = vi.fn();
const integrations = vi.fn();

function Fixture({ owner }: { owner: string }) {
  const review = useCommitments(owner);
  return owner ? <>
    <CommitmentBanner review={review} open={() => {}} />
    <CommitmentPanel key={owner} review={review} onChanged={changed} onOpenIntegrations={integrations} />
  </> : null;
}

describe("private commitment review", () => {
  let root: Root;
  let el: HTMLDivElement;
  beforeEach(() => {
    el = document.createElement("div");
    document.body.appendChild(el);
    root = createRoot(el);
    request.mockReset();
    changed.mockClear();
    integrations.mockClear();
  });
  afterEach(async () => {
    await act(async () => root.unmount());
    el.remove();
  });
  const mount = async (owner = "first") => act(async () => root.render(<Fixture owner={owner} />));
  const button = (label: string) => [...el.querySelectorAll("button")].find(node => node.textContent?.includes(label))!;
  const click = async (label: string) => act(async () => button(label).click());
  const preview = async () => { await mount(); await click("Other records"); await click(item.title); await click("Preview archive"); };

  it("keeps history quiet, previews without effects and requires independent readback for success", async () => {
    request.mockResolvedValueOnce(initial).mockResolvedValueOnce(archived).mockResolvedValueOnce({
      items: [], counts: { ...initial.counts, legacy: 0, resolved: 1 }, history: [archived],
    });
    await preview();
    expect(el.querySelector(".cr-warning")).toBeNull();
    expect(el.textContent).toContain("Earlier delivery is unconfirmed");
    expect(request).toHaveBeenCalledTimes(1);
    await click("Leave unchanged");
    await click(item.title);
    await click("Preview archive");
    const confirm = button("Archive without sending");
    await act(async () => { confirm.click(); confirm.click(); });
    expect(request.mock.calls.map(([name]) => name)).toEqual(["owner_commitment_review", "owner_commitment_resolve", "owner_commitment_review"]);
    expect(request.mock.calls[1][1]).toEqual({ id: item.id, version: item.version, action: "archive", request_id: expect.stringMatching(/^[a-f0-9]{32}$/) });
    expect(el.textContent).toContain("Archived without sending");
    await click("History");
    expect(el.textContent).toContain("1 resolved");
    expect(changed).toHaveBeenCalledOnce();
  });

  it("does not trust a reply if the record is still pending", async () => {
    request.mockResolvedValueOnce(initial).mockResolvedValueOnce(archived).mockResolvedValueOnce(initial);
    await preview();
    await click("Archive without sending");
    expect(el.textContent).toContain("couldn’t be verified");
    expect(el.textContent).not.toContain("Archived without sending");
  });

  it("withdraws a stale preview and withholds inaccessible items", async () => {
    request.mockResolvedValueOnce(initial).mockResolvedValueOnce({ ...initial, items: [{ ...item, version: "3".repeat(64) }] })
      .mockRejectedValueOnce(new Error("private server error"));
    await preview();
    await act(async () => { window.dispatchEvent(new Event("focus")); });
    expect(el.textContent).toContain("has changed");
    expect(button("Archive without sending")).toBeUndefined();
    await click("Refresh review");
    expect(el.textContent).toContain("owner access");
    expect(el.textContent).not.toContain(item.title);
    expect(el.textContent).not.toContain("private server error");
  });

  it("keeps protected records clearable without offering recovery actions", async () => {
    request.mockResolvedValueOnce({ ...initial, items: [item,
      { ...item, id: "3".repeat(64), title: "Unknown", impact: "at_risk", reason: "unverified_recipient", actions: [] },
      { ...item, id: "4".repeat(64), impact: "missed", private_review_eligible: true, attention: "active" },
      { ...item, id: "5".repeat(64), impact: "at_risk", reason: "delivery_unknown", attention: "active" },
      { ...item, id: "6".repeat(64), impact: "at_risk", reason: "provider_accepted", actions: [] },
    ] });
    await mount();
    expect(el.querySelectorAll(".cr-warning")).toHaveLength(1);
    expect(el.textContent).toContain("2 commitments");
    await click("Other records");
    await click("Unknown");
    expect(el.textContent).toContain("withheld");
    expect(button("Clear from review")).toBeDefined();
    expect(button("Preview")).toBeUndefined();
    await mount("");
    expect(el.textContent).toEqual("");
  });

  it("dismisses and restores without changing delivery outcomes or requiring a recovery action", async () => {
    const second = { ...risk, id: "4".repeat(64), title: "Garden", schedule_id: "garden" };
    let items = [risk, second];
    request.mockImplementation(async (name, args) => {
      if (name === "owner_commitment_review") return { ...initial, items };
      if (name !== "owner_commitment_attention") throw new Error("unexpected operation");
      const row = items.find(entry => entry.id === args.id && entry.version === args.version)!;
      const attention = args.action === "dismiss" ? "dismissed" : "active";
      items = items.map(entry => entry === row
        ? { ...row, attention, dismissible: attention === "active", version: args.request_id.repeat(2) } : entry);
      return { id: row.id, action: args.action, attention };
    });
    await mount();
    expect(el.textContent).toContain("Needs attention (2)");
    expect(scheduleReviewStatus(items[0])).toBe("Review required");
    await click(risk.title);
    expect(button("Preview")).toBeUndefined();
    expect(button("New reminder")).toBeUndefined();
    expect(el.querySelector(".cr-outcome")?.textContent).toContain("can’t confirm whether this reached Telegram");
    expect(el.querySelector("details")?.open).toBe(false);
    expect(el.querySelector("details")?.textContent).toContain("attempt alone");
    await click("Back to review");
    expect(request).toHaveBeenCalledOnce();
    expect(document.activeElement).toBe(button(risk.title));
    await click(risk.title);
    const dismiss = button("Dismiss warning");
    await act(async () => { dismiss.click(); dismiss.click(); });
    expect(request.mock.calls[1]).toEqual(["owner_commitment_attention", {
      id: risk.id, version: risk.version, action: "dismiss", request_id: expect.stringMatching(/^[0-9a-f]{32}$/),
    }]);
    expect(el.textContent).toContain("1 commitment at risk");
    expect(button(risk.title)).toBeUndefined();
    expect(scheduleReviewStatus(items[0])).toBe("Warning dismissed");
    await click("Undo");
    expect(el.textContent).toContain("Needs attention (2)");
    for (const row of items) { await click(row.title); await click("Dismiss warning"); }
    expect(el.querySelector(".cr-warning")).toBeNull();
    expect(el.textContent).toContain("No schedules or notices need review");
    await mount("");
    await mount();
    await act(async () => { window.dispatchEvent(new Event("focus")); });
    expect(el.querySelector(".cr-warning")).toBeNull();
    expect(button("Undo")).toBeUndefined();
    await click("History");
    expect(el.textContent).toContain("Warning dismissed · Delivery unconfirmed");
    await click(risk.title);
    await click("Restore warning");
    expect(el.textContent).toContain("Needs attention (1)");
    expect(request.mock.calls.filter(([name]) => name !== "owner_commitment_review").map(([name, args]) =>
      [name, args.action])).toEqual(["dismiss", "restore", "dismiss", "dismiss", "restore"].map(action => ["owner_commitment_attention", action]));
    expect(changed).not.toHaveBeenCalled();
  });

  it("withdraws Undo when new evidence warrants renewed attention", async () => {
    request.mockResolvedValueOnce({ ...initial, items: [risk] })
      .mockResolvedValueOnce({ id: risk.id, action: "dismiss", attention: "dismissed" })
      .mockResolvedValueOnce({ ...initial, items: [dismissed] })
      .mockResolvedValueOnce({ ...initial, items: [{ ...risk, version: "b".repeat(64) }] });
    await mount();
    await click(risk.title);
    await click("Dismiss warning");
    expect(button("Undo")).toBeDefined();
    await act(async () => { window.dispatchEvent(new Event("focus")); });
    expect(button("Undo")).toBeUndefined();
    expect(el.textContent).toContain("Needs attention (1)");
    expect(el.textContent).not.toContain("Warning dismissed");
  });

  it("keeps the warning on a mismatched readback and hides data if access is lost", async () => {
    request.mockResolvedValueOnce({ ...initial, items: [risk] })
      .mockResolvedValueOnce({ id: risk.id, action: "dismiss", attention: "dismissed" })
      .mockResolvedValueOnce({ ...initial, items: [risk] })
      .mockRejectedValueOnce(new Error("no access")).mockRejectedValueOnce(new Error("no access"));
    await mount();
    await click(risk.title);
    await click("Dismiss warning");
    expect(el.textContent).toContain("couldn’t be verified");
    expect(el.textContent).toContain("Needs attention (1)");
    expect(button("Undo")).toBeUndefined();
    await click(risk.title);
    await click("Dismiss warning");
    expect(el.textContent).toContain("owner access");
    expect(el.textContent).not.toContain(risk.title);
    expect(button("Refresh review")).toBeDefined();
  });

  it("opens integrations independently from acknowledgment and keeps quiet history available", async () => {
    const old: Commitment = { ...risk, attention: "history", dismissible: false, reminder_request_id: "d".repeat(32), can_create_reminder: true };
    const unavailable = { ...risk, id: "6".repeat(64), reason: "route_unavailable", title: "Connection" };
    request.mockResolvedValueOnce({ ...initial, items: [old, unavailable] });
    await mount();
    expect(el.textContent).toContain("Needs attention (1)");
    expect(scheduleReviewStatus(old)).toBe("Delivery unconfirmed");
    await click("Other records");
    await click(old.title);
    expect(button("Dismiss warning")).toBeUndefined();
    expect(button("New reminder…")).toBeDefined();
    await click("Back to review");
    await click("Connection");
    await click("Check integrations");
    expect(integrations).toHaveBeenCalledExactlyOnceWith(unavailable.channel);
    expect(request).toHaveBeenCalledOnce();
  });

  it("clears a protected notice and restores it later without changing an active warning", async () => {
    const cleared = { ...protectedNotice, cleared: true, visibility_version: "c".repeat(64) };
    const before = { ...initial, items: [risk, protectedNotice, paused] };
    const after = { ...initial, items: [risk, cleared, paused] };
    request.mockResolvedValueOnce(before)
      .mockResolvedValueOnce({ action: "clear", ids: [protectedNotice.id] }).mockResolvedValueOnce(after)
      .mockResolvedValueOnce(after)
      .mockResolvedValueOnce({ action: "restore", ids: [protectedNotice.id] }).mockResolvedValueOnce({
        ...before, items: [risk, { ...protectedNotice, visibility_version: "d".repeat(64) }, paused],
      });
    await mount();
    expect(button(risk.title)).toBeDefined();
    expect(button(protectedNotice.title)).toBeUndefined();
    await click("Other records");
    await click(protectedNotice.title);
    expect(button("Dismiss warning")).toBeUndefined();
    expect(button("Preview")).toBeUndefined();
    await click("Back to review");
    expect(request).toHaveBeenCalledOnce();
    expect(document.activeElement).toBe(button(protectedNotice.title));
    await click(protectedNotice.title);
    await click("Clear from review");
    expect(button("Undo")).toBeDefined();
    expect(button(protectedNotice.title)).toBeUndefined();
    expect(el.textContent).toContain("Needs attention (1)");
    await mount("");
    await mount();
    expect(button("Undo")).toBeUndefined();
    expect(button(protectedNotice.title)).toBeUndefined();
    await click("History");
    await click(protectedNotice.title);
    expect(button("Restore warning")).toBeUndefined();
    await click("Restore to review");
    expect(el.textContent).toContain("Needs attention (1)");
    expect(button(protectedNotice.title)).toBeDefined();
    expect(button(paused.title)).toBeDefined();
    expect(request.mock.calls.filter(([method]) => method !== "owner_commitment_review")).toEqual([
      ["owner_commitment_visibility", { action: "clear", items: [target(protectedNotice)] }],
      ["owner_commitment_visibility", { action: "restore", items: [target(cleared)] }],
    ]);
    expect(changed).not.toHaveBeenCalled();
  });

  it("clears and undoes only the visible other records in one operation each", async () => {
    const older = { ...item, id: "6".repeat(64), cleared: true };
    const quiet = [protectedNotice, paused];
    const cleared = quiet.map(row => ({ ...row, cleared: true, visibility_version: "c".repeat(64) }));
    const report = (rows: Commitment[]) => ({ ...initial, items: [risk, ...rows, older, { ...dismissed, id: "7".repeat(64) }] });
    const ids = quiet.map(row => row.id);
    request.mockResolvedValueOnce(report(quiet))
      .mockResolvedValueOnce({ action: "clear", ids }).mockResolvedValueOnce(report(cleared))
      .mockResolvedValueOnce({ action: "restore", ids }).mockResolvedValueOnce(report(quiet.map(row => ({
        ...row, visibility_version: "d".repeat(64),
      }))));
    await mount();
    await click("Other records");
    expect(button(paused.title)).toBeDefined();
    expect(button(older.title)).toBeUndefined();
    const clear = button("Clear all 2");
    await act(async () => { clear.click(); clear.click(); });
    expect(button("Other records")).toBeUndefined();
    expect(button(protectedNotice.title)).toBeUndefined();
    expect(button(paused.title)).toBeUndefined();
    expect(el.textContent).toContain("Needs attention (1)");
    await click("Undo");
    expect(button(protectedNotice.title)).toBeDefined();
    expect(button(paused.title)).toBeDefined();
    expect(request.mock.calls.filter(([method]) => method !== "owner_commitment_review")).toEqual([
      ["owner_commitment_visibility", { action: "clear", items: quiet.map(target) }],
      ["owner_commitment_visibility", { action: "restore", items: cleared.map(target) }],
    ]);
    expect(changed).not.toHaveBeenCalled();
  });

  it("withdraws the clear control if a second window has already cleared the selected record", async () => {
    request.mockResolvedValueOnce(initial)
      .mockResolvedValueOnce({ ...initial, items: [{ ...item, cleared: true, visibility_version: "c".repeat(64) }] });
    await mount();
    await click("Other records");
    await click(item.title);
    expect(button("Clear from review")).toBeDefined();
    await act(async () => { window.dispatchEvent(new Event("focus")); });
    expect(el.textContent).toContain("has changed");
    expect(button("Clear from review")).toBeUndefined();
    expect(button("Restore to review")).toBeUndefined();
    expect(button("Refresh review")).toBeDefined();
  });

  it("rejects a partial readback and keeps a newly active warning visible", async () => {
    const renewed = { ...risk, id: paused.id, title: "Renewed warning" };
    request.mockResolvedValueOnce({ ...initial, items: [protectedNotice, paused] })
      .mockResolvedValueOnce({ action: "clear", ids: [protectedNotice.id, paused.id] })
      .mockResolvedValueOnce({ ...initial, items: [{ ...protectedNotice, cleared: true, visibility_version: "c".repeat(64) }, renewed] });
    await mount();
    await click("Other records");
    await click("Clear all");
    expect(el.textContent).toContain("couldn’t be verified");
    expect(button("Undo")).toBeUndefined();
    expect(button(renewed.title)).toBeDefined();
    expect(el.textContent).toContain("Needs attention (1)");
  });

  it("withdraws a prior owner's pending Undo and private rows on switch", async () => {
    request.mockResolvedValueOnce({ ...initial, items: [protectedNotice] })
      .mockResolvedValueOnce({ action: "clear", ids: [protectedNotice.id] })
      .mockResolvedValueOnce({ ...initial, items: [{ ...protectedNotice, cleared: true, visibility_version: "c".repeat(64) }] })
      .mockResolvedValueOnce({ ...initial, items: [] });
    await mount();
    await click("Other records");
    await click(protectedNotice.title);
    await click("Clear from review");
    expect(button("Undo")).toBeDefined();
    await mount("second");
    expect(button("Undo")).toBeUndefined();
    expect(button("History")).toBeUndefined();
    expect(el.textContent).not.toContain(protectedNotice.title);
  });

  it("discards late reports on owner or daemon change", async () => {
    let release!: (inventory: Inventory) => void;
    request.mockReturnValueOnce(new Promise<Inventory>(resolve => { release = resolve; }))
      .mockResolvedValueOnce({ ...initial, items: [] });
    await mount();
    await mount("second");
    await act(async () => release(initial));
    expect(el.textContent).toContain("No schedules or notices");
    expect(el.textContent).not.toContain(item.title);
  });
});
